#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Electrical-Safety Visual Audit  -  v2 pipeline (single file, Kaggle 2 x T4)
===========================================================================
Goal : push END-TO-END (image, ES-code, status) F1 as high as possible.

What is new compared with the ResNet / ConvNeXt-Tiny notebook
--------------------------------------------------------------
 1. Label audit      : conflicting duplicates, near-duplicate images with different labels.
 2. Honest protocol  : near-duplicate-grouped split -> 14% untouched HOLD-OUT
                       + 5-fold grouped/stratified CV on the rest (out-of-fold = OOF).
 3. Strong backbones : ConvNeXt-Small@384 and DINOv2-ViT-B@448 (timm), full fine-tune,
                       layer-wise LR decay, EMA weights, fp16 AMP, grad-checkpointing.
 4. Query head       : one learnable query per ES code cross-attends to image tokens
                       (ML-Decoder style, with self-attention between queries =
                       ES co-occurrence). The same query yields ES presence AND the
                       3-class status  -> status is truly ES-conditioned.
 5. Losses           : Asymmetric Loss (ASL) for ES, weighted CE + label smoothing for status,
                       rare-ES oversampling.
 6. Both T4 GPUs     : (backbone, fold) jobs are pulled from a shared queue by one worker
                       process per GPU  (much faster than DataParallel, resumable).
 7. Decoding         : score = P(ES) * P(status|ES), threshold tuned on OOF for E2E F1
                       (global or per-ES with shrinkage; chosen by nested CV),
                       backbone-subset ensembling, flip TTA.
 8. Reports          : OOF + hold-out metrics, per-ES table, confusion matrix, saved
                       checkpoints, predict-mode for new images.

USAGE (Kaggle notebook cell, GPU T4 x2, Internet ON so timm weights can download)
-------------------------------------------------------------------------------
    !python unified_audit_v2_kaggle.py                      # full run
    !python unified_audit_v2_kaggle.py --smoke              # 3-minute sanity check first
    !python unified_audit_v2_kaggle.py --backbones convnext_s_384,dinov2_b_448,eva02_b_448
    !python unified_audit_v2_kaggle.py --skip-train         # only re-run evaluation
    !python unified_audit_v2_kaggle.py --predict /path/to/new_images --predict-out out.xlsx

The run is resumable: finished (backbone, fold) jobs are skipped when you re-run.
"""
import os
import sys
import re
import json
import math
import time
import copy
import pickle
import random
import shutil
import argparse
import itertools
import subprocess
import threading
import traceback
import warnings

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

warnings.filterwarnings("ignore")

# =============================================================================
# 0. CONFIGURATION
# =============================================================================
IS_KAGGLE = os.path.exists("/kaggle/working")
LOCAL_BASE = r"f:\Priya Apu\Dataset"
WORK = "/kaggle/working/run_v2" if IS_KAGGLE else os.path.join(LOCAL_BASE, "run_v2")

KG = "/kaggle/input/datasets/sanjeedaafrose"
if IS_KAGGLE:
    SOURCES = [
        dict(name="Phase1", prefix="p1",
             excel=f"{KG}/dataset/phase1.xlsx",
             img_dir=f"{KG}/dataset/Phase1-20261125T190005Z-1-001/Phase1",
             img_col="Img Reference", es_col="ES Reference", st_col="Status"),
        dict(name="Phase2", prefix="p2",
             excel=f"{KG}/dataset/Phase2.xlsx",
             img_dir=f"{KG}/dataset/Phase2-20261125T190139Z-1-001/Phase2",
             img_col="Photo", es_col="ES Checkpoint", st_col="Status"),
        dict(name="BD_Phase1", prefix="bd1",
             excel=f"{KG}/1-280-excel-bd-phase1/1_280 final_BDPHASE1.xlsx",
             img_dir=f"{KG}/bd-phase-1/BD_PHASE1_CLEANED",
             img_col="Image Name", es_col="ES", st_col="Status"),
    ]
else:  # local fallback (BD phase skipped automatically if the folder is missing)
    SOURCES = [
        dict(name="Phase1", prefix="p1",
             excel=os.path.join(LOCAL_BASE, "phase1.xlsx"),
             img_dir=os.path.join(LOCAL_BASE, r"Phase1-20261125T190005Z-1-001\Phase1"),
             img_col="Img Reference", es_col="ES Reference", st_col="Status"),
        dict(name="Phase2", prefix="p2",
             excel=os.path.join(LOCAL_BASE, "Phase2.xlsx"),
             img_dir=os.path.join(LOCAL_BASE, r"Phase2-20261125T190139Z-1-001\Phase2"),
             img_col="Photo", es_col="ES Checkpoint", st_col="Status"),
    ]

CLASS_NAMES = ["Acceptable", "Unacceptable", "Onsite Verification"]
STATUS_TO_ID = {c: i for i, c in enumerate(CLASS_NAMES)}
STATUS_MAP = {
    "acceptable": "Acceptable", "accepted": "Acceptable",
    "unacceptable": "Unacceptable", "unaccepted": "Unacceptable", "not acceptable": "Unacceptable",
    "onsite verification required": "Onsite Verification",
    "need onsite verification": "Onsite Verification",
    "onsite verification needed": "Onsite Verification",
    "onsite verification": "Onsite Verification",
}
PRIORITY = {"Unacceptable": 0, "Onsite Verification": 1, "Acceptable": 2}  # for conflicting duplicates

CACHE_RES = 512          # every image is squashed once to 512x512 and cached (like earlier notebooks)
DUP_HAM_GROUP = 8        # dHash hamming distance <= this -> same group (never split across folds)
DUP_HAM_AUDIT = 6        # report near-duplicates with different labels at this distance

# ---- backbone registry (timm names). res = training/inference resolution -----
BACKBONES = {
    "convnext_s_384": dict(timm="convnext_small.in12k_ft_in1k_384", res=384, bs=12, accum=1,
                           lr=1e-4, ld=0.85, ckpt=False, drop_path=0.2),
    "dinov2_b_448":   dict(timm="vit_base_patch14_dinov2.lvd142m", res=448, bs=8, accum=2,
                           lr=4e-5, ld=0.75, ckpt=True, drop_path=0.1, img_size=448),
    "eva02_b_448":    dict(timm="eva02_base_patch14_448.mim_in22k_ft_in22k_in1k", res=448, bs=6, accum=3,
                           lr=3e-5, ld=0.75, ckpt=True, drop_path=0.1),
    "siglip_b_384":   dict(timm="vit_base_patch16_siglip_384.webli", res=384, bs=8, accum=2,
                           lr=3e-5, ld=0.75, ckpt=True, drop_path=0.0),
    "effv2_s_384":    dict(timm="tf_efficientnetv2_s.in21k_ft_in1k", res=384, bs=12, accum=1,
                           lr=2e-4, ld=1.0, ckpt=False, drop_path=0.2),
    "tiny":           dict(timm="resnet18.a1_in1k", res=160, bs=16, accum=1,
                           lr=3e-4, ld=1.0, ckpt=False, drop_path=0.0),   # smoke test only
}
DEFAULT_BACKBONES = ["convnext_s_384", "dinov2_b_448"]

RUN_DEFAULTS = dict(
    seed=42, n_folds=5, hold_splits=7,        # hold_splits=7 -> ~14% hold-out, 0 disables
    min_es=20, epochs=40, warmup=3, head_lr=5e-4, wd=0.05, head_wd=0.01,
    ema_decay=0.985, alpha_es=1.0, label_smooth=0.05, rare_sampling=True,
    asl_gamma_neg=4.0, asl_gamma_pos=0.0, asl_clip=0.05,
    eval_every=5, tta=True, save_ckpt=True, no_pretrained=False,
    head_dim=256, head_layers=2, head_heads=8, head_drop=0.2,
    num_workers=2,
)


def log(msg=""):
    print(msg, flush=True)


# =============================================================================
# 1. DATA  (merge -> clean -> filter -> cache -> audit -> splits)
# =============================================================================
def normalize_es(val):
    s = str(val).strip().upper()
    m = re.match(r"^ES[-\s]*0*(\d+)$", s)
    return f"ES{m.group(1)}" if m else s


def load_sources():
    frames = []
    for s in SOURCES:
        if not (os.path.exists(s["excel"]) and os.path.isdir(s["img_dir"])):
            log(f"  [WARN] source {s['name']} not found -> skipped ({s['excel']})")
            continue
        disk = {f.strip().lower(): f for f in os.listdir(s["img_dir"])
                if os.path.isfile(os.path.join(s["img_dir"], f))}
        df = pd.read_excel(s["excel"])[[s["img_col"], s["es_col"], s["st_col"]]].rename(
            columns={s["img_col"]: "orig", s["es_col"]: "es", s["st_col"]: "status"})
        df = df.dropna(subset=["orig", "es", "status"]).copy()
        df["es"] = df["es"].apply(normalize_es)
        df = df[df["es"].str.match(r"^ES\d+$")].copy()              # drops 'NONE IDENTIFIED'
        raw = df["status"].astype(str).str.strip()
        df["status"] = raw.str.lower().map(STATUS_MAP)
        bad = raw[df["status"].isna()].unique().tolist()
        assert not bad, f"Unmapped status values in {s['name']}: {bad}"
        df["real"] = df["orig"].astype(str).str.strip().str.lower().map(disk)
        miss = int(df["real"].isna().sum())
        df = df.dropna(subset=["real"]).copy()
        df["Image"] = df["real"].apply(lambda x: f"{s['prefix']}_{os.path.splitext(x)[0].lower()}.jpg")
        df["src_path"] = df["real"].apply(lambda x: os.path.join(s["img_dir"], x))
        df["phase"] = s["name"]
        log(f"  -> {s['name']}: {df['Image'].nunique()} images | {len(df)} rows | {miss} unmatched rows dropped")
        frames.append(df[["Image", "es", "status", "phase", "src_path"]])
    assert frames, "No data source found - check the paths in SOURCES."
    return pd.concat(frames, ignore_index=True)


def resolve_conflicts(df):
    """Same (image, ES) listed more than once: keep the safest status (Unacceptable > Onsite > Acceptable)."""
    g = df.groupby(["Image", "es"])["status"].nunique()
    n_conf = int((g > 1).sum())
    n_dup = int(df.duplicated(["Image", "es"]).sum())
    df = df.assign(_p=df["status"].map(PRIORITY)).sort_values("_p")
    df = df.drop_duplicates(["Image", "es"], keep="first").drop(columns="_p")
    log(f"  -> duplicate (image,ES) rows removed: {n_dup} | of which with CONFLICTING status: {n_conf}")
    return df.sort_values(["Image", "es"]).reset_index(drop=True)


def cache_images(df, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    uniq = df[["Image", "src_path"]].drop_duplicates("Image")
    for i, (name, path) in enumerate(uniq.itertuples(index=False), 1):
        out = os.path.join(cache_dir, name)
        if not os.path.exists(out):
            with Image.open(path) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.resize((CACHE_RES, CACHE_RES), Image.Resampling.BICUBIC).save(out, quality=95)
        if i % 100 == 0 or i == len(uniq):
            log(f"  -> cached {i}/{len(uniq)} images ({CACHE_RES}x{CACHE_RES})")


def dhash_bits(path):
    a = np.asarray(Image.open(path).convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.float32)
    return (a[:, 1:] > a[:, :-1]).flatten()


def group_near_duplicates(names, cache_dir):
    bits = np.stack([dhash_bits(os.path.join(cache_dir, n)) for n in names])
    ham = (bits[:, None, :] != bits[None, :, :]).sum(-1)
    n = len(names)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    ii, jj = np.where(np.triu(ham <= DUP_HAM_GROUP, 1))
    for i, j in zip(ii, jj):
        parent[find(i)] = find(j)
    groups = np.array([find(i) for i in range(n)])
    _, groups = np.unique(groups, return_inverse=True)
    return groups, ham


def label_audit(names, y_es, y_st, es_list, ham, out_dir):
    """Visually near-identical images whose labels disagree  -> suspicious labels (CSV)."""
    rows = []
    ii, jj = np.where(np.triu(ham <= DUP_HAM_AUDIT, 1))
    for i, j in zip(ii, jj):
        a, b = y_es[i] > 0.5, y_es[j] > 0.5
        union = (a | b).sum()
        jac = (a & b).sum() / max(1, union)
        both = a & b
        st_diff = int((y_st[i][both] != y_st[j][both]).sum())
        if jac < 1.0 or st_diff > 0:
            rows.append(dict(img_a=names[i], img_b=names[j], hamming=int(ham[i, j]), es_jaccard=round(float(jac), 3),
                             es_a=",".join(np.array(es_list)[a]), es_b=",".join(np.array(es_list)[b]),
                             n_status_disagree=st_diff))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "label_audit_near_duplicates.csv"), index=False)
    n_pairs = int(np.triu(ham <= DUP_HAM_AUDIT, 1).sum())
    log(f"  -> near-duplicate image pairs (hamming<={DUP_HAM_AUDIT}): {n_pairs} | with inconsistent labels: {len(df)}"
        f"  (see label_audit_near_duplicates.csv)")


def prepare_data(rc, force=False):
    from sklearn.model_selection import StratifiedGroupKFold
    os.makedirs(WORK, exist_ok=True)
    meta_path = os.path.join(WORK, "meta.pkl")
    sig = dict(min_es=rc["min_es"], seed=rc["seed"], n_folds=rc["n_folds"], hold_splits=rc["hold_splits"],
               sources=[s["name"] for s in SOURCES if os.path.exists(s["excel"])])
    if os.path.exists(meta_path) and not force:
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)
        if meta.get("sig") == sig:
            log("[Step 1-3/7] Re-using prepared data (meta.pkl matches current settings).")
            return meta

    log("[Step 1/7] Merging sources & cleaning labels ...")
    df = resolve_conflicts(load_sources())
    log(f"  -> total: {df['Image'].nunique()} images | {len(df)} rows | {df['es'].nunique()} ES codes")

    log(f"[Step 2/7] Filtering ES >= {rc['min_es']} images, caching images ...")
    cnt = df.groupby("es")["Image"].nunique()
    df = df[df["es"].isin(cnt[cnt >= rc["min_es"]].index)].reset_index(drop=True)
    es_list = sorted(df["es"].unique(), key=lambda e: int(e[2:]))
    es_idx = {e: i for i, e in enumerate(es_list)}
    names = sorted(df["Image"].unique())
    img_idx = {n: i for i, n in enumerate(names)}
    N, K = len(names), len(es_list)
    y_es = np.zeros((N, K), np.float32)
    y_st = np.full((N, K), -100, np.int64)
    for r in df.itertuples():
        y_es[img_idx[r.Image], es_idx[r.es]] = 1.0
        y_st[img_idx[r.Image], es_idx[r.es]] = STATUS_TO_ID[r.status]
    log(f"  -> kept {N} images | {len(df)} pairs | {K} ES codes")
    log("  -> status distribution: " + ", ".join(f"{c}={int((y_st == i).sum())}" for i, c in enumerate(CLASS_NAMES)))
    log("  -> images per ES: " + ", ".join(f"{e}:{int(y_es[:, i].sum())}" for i, e in enumerate(es_list)))
    cache_dir = os.path.join(WORK, f"cache_{CACHE_RES}")
    cache_images(df, cache_dir)

    log("[Step 3/7] Label audit & leak-free splits (near-duplicate groups) ...")
    groups, ham = group_near_duplicates(names, cache_dir)
    sizes = np.bincount(groups)
    log(f"  -> {len(sizes)} visual groups (largest: {sizes.max()} images)")
    label_audit(names, y_es, y_st, es_list, ham, WORK)

    freq = y_es.sum(0)
    strat = np.array([int(np.argmin(np.where(y_es[i] > 0.5, freq, 1e9))) for i in range(N)])
    fold_id = np.zeros(N, np.int64)
    X = np.zeros((N, 1))
    if rc["hold_splits"] and rc["hold_splits"] > 1:
        sg = StratifiedGroupKFold(n_splits=rc["hold_splits"], shuffle=True, random_state=rc["seed"])
        pool, hold = next(iter(sg.split(X, strat, groups)))
        fold_id[hold] = -1
    else:
        pool = np.arange(N)
    sg = StratifiedGroupKFold(n_splits=rc["n_folds"], shuffle=True, random_state=rc["seed"])
    for f, (_, va) in enumerate(sg.split(X[pool], strat[pool], groups[pool])):
        fold_id[pool[va]] = f
    n_hold = int((fold_id == -1).sum())
    log(f"  -> hold-out: {n_hold} images | CV folds: " +
        ", ".join(f"f{f}={int((fold_id == f).sum())}" for f in range(rc["n_folds"])))
    cov = int((y_es[fold_id == -1].sum(0) > 0).sum()) if n_hold else 0
    log(f"  -> ES codes present in hold-out: {cov}/{K}")

    meta = dict(sig=sig, names=names, es_list=es_list, y_es=y_es, y_st=y_st, fold_id=fold_id,
                groups=groups, cache_dir=cache_dir)
    with open(meta_path, "wb") as f:
        pickle.dump(meta, f)
    return meta


# =============================================================================
# 2. MODEL / LOSS / TRAINING  (torch is imported lazily)
# =============================================================================
def import_torch():
    global torch, nn, F, timm
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    try:
        import timm
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "timm"])
        import timm
    globals().update(torch=torch, nn=nn, F=F, timm=timm)


def build_model_classes():
    """Defined inside a function so torch is only imported when needed."""
    global AuditNet, EMA

    class QueryHead(nn.Module):
        def __init__(self, in_dim, K, priors, d=256, layers=2, heads=8, drop=0.2):
            super().__init__()
            self.kv = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, d), nn.Dropout(drop * 0.5))
            self.g = nn.Linear(d, d)
            self.q = nn.Parameter(torch.randn(K, d) * 0.02)
            layer = nn.TransformerDecoderLayer(d, heads, d * 4, drop, activation="gelu",
                                               batch_first=True, norm_first=True)
            self.dec = nn.TransformerDecoder(layer, layers)
            self.es_norm, self.es_fc = nn.LayerNorm(d), nn.Linear(d, 1)
            pri = np.clip(np.asarray(priors, np.float64), 1e-3, 0.99)
            self.es_bias = nn.Parameter(torch.tensor(np.log(pri / (1 - pri)), dtype=torch.float32))
            self.st_norm, self.st_drop, self.st_fc = nn.LayerNorm(d), nn.Dropout(drop), nn.Linear(d, 3)

        def forward(self, tok):
            kv = self.kv(tok)                                          # (B, T, d)
            q = self.q.unsqueeze(0) + self.g(kv.mean(1)).unsqueeze(1)  # queries + global context
            h = self.dec(q, kv)                                        # (B, K, d)  (self-attn = co-occurrence)
            es = self.es_fc(self.es_norm(h)).squeeze(-1) + self.es_bias
            st = self.st_fc(self.st_drop(self.st_norm(h)))
            return es, st

    class _AuditNet(nn.Module):
        def __init__(self, cfg, K, priors, rc, pretrained=True):
            super().__init__()
            kw = dict(pretrained=pretrained, num_classes=0, global_pool="")
            if cfg.get("img_size"):
                kw["img_size"] = cfg["img_size"]
            if cfg.get("drop_path"):
                kw["drop_path_rate"] = cfg["drop_path"]
            self.backbone = timm.create_model(cfg["timm"], **kw)
            if cfg.get("ckpt"):
                self.backbone.set_grad_checkpointing(True)
            self.head = QueryHead(self.backbone.num_features, K, priors, rc["head_dim"],
                                  rc["head_layers"], rc["head_heads"], rc["head_drop"])

        def forward(self, x):
            f = self.backbone.forward_features(x)
            if f.ndim == 4:
                f = f.flatten(2).transpose(1, 2)
            return self.head(f)

    class _EMA:
        def __init__(self, model, decay):
            self.m = copy.deepcopy(model).eval()
            for p in self.m.parameters():
                p.requires_grad_(False)
            self.decay = decay

        @torch.no_grad()
        def update(self, model, step):
            d = min(self.decay, (1 + step) / (10 + step))
            for e, p in zip(self.m.state_dict().values(), model.state_dict().values()):
                if e.dtype.is_floating_point:
                    e.mul_(d).add_(p.detach(), alpha=1 - d)
                else:
                    e.copy_(p)

    AuditNet, EMA = _AuditNet, _EMA


def asl_loss(logits, y, gamma_neg=4.0, gamma_pos=0.0, clip=0.05, eps=1e-8):
    """Asymmetric Loss (Ridnik et al.), normalised by the number of positives."""
    p = torch.sigmoid(logits)
    p_m = (p - clip).clamp(min=0) if clip > 0 else p
    lp = y * torch.log(p.clamp(min=eps)) * (1 - p).pow(gamma_pos)
    ln = (1 - y) * torch.log((1 - p_m).clamp(min=eps)) * p_m.pow(gamma_neg)
    return -(lp + ln).sum() / y.sum().clamp(min=1.0)


def get_norm(model):
    cfg = getattr(model.backbone, "pretrained_cfg", {}) or {}
    return tuple(cfg.get("mean", (0.485, 0.456, 0.406))), tuple(cfg.get("std", (0.229, 0.224, 0.225)))


def make_tfms(res, mean, std):
    from torchvision import transforms as T
    train = T.Compose([
        T.RandomResizedCrop(res, scale=(0.55, 1.0), ratio=(0.85, 1.18),
                            interpolation=T.InterpolationMode.BICUBIC),
        T.RandomHorizontalFlip(0.5),
        T.RandomApply([T.RandomRotation(10)], p=0.4),
        T.ColorJitter(0.25, 0.25, 0.15, 0.02),
        T.RandomApply([T.GaussianBlur(3, (0.1, 1.2))], p=0.15),
        T.ToTensor(), T.Normalize(mean, std),
        T.RandomErasing(p=0.25, scale=(0.02, 0.10)),
    ])
    test = T.Compose([T.Resize((res, res), interpolation=T.InterpolationMode.BICUBIC),
                      T.ToTensor(), T.Normalize(mean, std)])
    return train, test


class AuditDS(object):
    """Minimal map-style dataset (kept torch-free at import time)."""
    pass


def make_dataset_class():
    global AuditDS
    from torch.utils.data import Dataset

    class _DS(Dataset):
        def __init__(self, idx, imgs, y_es, y_st, tf):
            self.idx, self.imgs, self.y_es, self.y_st, self.tf = idx, imgs, y_es, y_st, tf

        def __len__(self):
            return len(self.idx)

        def __getitem__(self, i):
            j = self.idx[i]
            return self.tf(self.imgs[j]), torch.from_numpy(self.y_es[j]), torch.from_numpy(self.y_st[j])

    AuditDS = _DS


def predict_probs(model, pil_list, res, mean, std, device, bs=16, tta=True):
    """Returns (es_prob (N,K), status_prob (N,K,3)) - flip-TTA averaged."""
    _, tf = make_tfms(res, mean, std)
    model.eval()
    use_amp = device.type == "cuda"
    es_out, st_out = [], []
    with torch.no_grad():
        for i in range(0, len(pil_list), bs):
            x = torch.stack([tf(im) for im in pil_list[i:i + bs]]).to(device)
            views = [x, torch.flip(x, dims=[3])] if tta else [x]
            es_acc, st_acc = 0, 0
            for v in views:
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    el, sl = model(v)
                es_acc = es_acc + torch.sigmoid(el.float())
                st_acc = st_acc + torch.softmax(sl.float(), -1)
            es_out.append((es_acc / len(views)).cpu().numpy())
            st_out.append((st_acc / len(views)).cpu().numpy())
    return np.concatenate(es_out), np.concatenate(st_out)


def run_job(bb_name, fold, meta, imgs, rc, device, out_path):
    from torch.utils.data import DataLoader, WeightedRandomSampler
    t0 = time.time()
    cfg = BACKBONES[bb_name]
    res = cfg["res"]
    seed = rc["seed"] + 100 * fold
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

    fid, y_es, y_st = meta["fold_id"], meta["y_es"], meta["y_st"]
    tr = np.where((fid >= 0) & (fid != fold))[0]
    va = np.where(fid == fold)[0]
    ho = np.where(fid == -1)[0]
    K = y_es.shape[1]
    use_amp = device.type == "cuda"

    model = AuditNet(cfg, K, y_es[tr].mean(0), rc, pretrained=not rc["no_pretrained"]).to(device)
    mean, std = get_norm(model)
    tr_tf, _ = make_tfms(res, mean, std)

    bs = min(cfg["bs"], max(2, len(tr) // 2))
    accum = cfg.get("accum", 1)
    ds = AuditDS(tr, imgs, y_es, y_st, tr_tf)
    if rc["rare_sampling"]:
        freq = np.maximum(y_es[tr].sum(0), 1.0)
        w = np.array([(freq[y_es[i] > 0.5] ** -0.5).mean() for i in tr], np.float64)
        sampler = WeightedRandomSampler(torch.tensor(w / w.sum()), num_samples=len(tr), replacement=True)
        loader = DataLoader(ds, batch_size=bs, sampler=sampler, drop_last=True,
                            num_workers=rc["num_workers"], pin_memory=use_amp,
                            persistent_workers=rc["num_workers"] > 0)
    else:
        loader = DataLoader(ds, batch_size=bs, shuffle=True, drop_last=True,
                            num_workers=rc["num_workers"], pin_memory=use_amp,
                            persistent_workers=rc["num_workers"] > 0)

    # status class weights from the training fold
    valid = y_st[tr][y_st[tr] != -100]
    cnt = np.maximum(np.bincount(valid, minlength=3), 1)
    ce_fn = nn.CrossEntropyLoss(weight=torch.tensor(len(valid) / (3.0 * cnt), dtype=torch.float32, device=device),
                                ignore_index=-100, label_smoothing=rc["label_smooth"])

    # optimiser: layer-wise LR decay on the backbone, higher LR on the head
    groups = []
    try:
        from timm.optim import param_groups_layer_decay
        for g in param_groups_layer_decay(model.backbone, weight_decay=rc["wd"], layer_decay=cfg["ld"]):
            g["base_lr"] = cfg["lr"] * g.get("lr_scale", 1.0)
            g["lr"] = g["base_lr"]
            groups.append(g)
    except Exception as e:  # pragma: no cover
        log(f"    [warn] layer-decay unavailable ({e}); using a single backbone LR group")
        groups.append(dict(params=[p for p in model.backbone.parameters() if p.requires_grad],
                           weight_decay=rc["wd"], base_lr=cfg["lr"], lr=cfg["lr"]))
    groups.append(dict(params=list(model.head.parameters()), weight_decay=rc["head_wd"],
                       base_lr=rc["head_lr"], lr=rc["head_lr"]))
    opt = torch.optim.AdamW(groups)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    ema = EMA(model, rc["ema_decay"])

    steps_ep = max(1, len(loader) // accum)
    total, warm = steps_ep * rc["epochs"], steps_ep * rc["warmup"]

    def lr_factor(s):
        if s < warm:
            return (s + 1) / warm
        p = (s - warm) / max(1, total - warm)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * p))

    tag = f"{bb_name}|fold{fold}"
    log(f"  [{tag}] train={len(tr)} val={len(va)} hold={len(ho)} | bs={bs}x{accum} res={res} "
        f"| steps/ep={steps_ep} | params={sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
    step = 0
    for ep in range(1, rc["epochs"] + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        run, seen, te = 0.0, 0, time.time()
        for bi, (x, ye, ys) in enumerate(loader):
            x, ye, ys = x.to(device, non_blocking=True), ye.to(device), ys.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                el, sl = model(x)
            el, sl = el.float(), sl.float()
            loss = rc["alpha_es"] * asl_loss(el, ye, rc["asl_gamma_neg"], rc["asl_gamma_pos"], rc["asl_clip"]) \
                + ce_fn(sl.reshape(-1, 3), ys.reshape(-1))
            scaler.scale(loss / accum).backward()
            if (bi + 1) % accum == 0:
                f = lr_factor(step)
                for g in opt.param_groups:
                    g["lr"] = g["base_lr"] * f
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                ema.update(model, step)
                step += 1
            run += loss.item() * x.size(0)
            seen += x.size(0)
        msg = f"  [{tag}] ep {ep:2d}/{rc['epochs']} loss {run / max(1, seen):.4f} | {time.time() - te:.0f}s"
        if len(va) and (ep % rc["eval_every"] == 0 or ep == rc["epochs"]):
            ep_p, st_p = predict_probs(ema.m, [imgs[j] for j in va], res, mean, std, device, tta=False)
            m = quick_metrics(ep_p, st_p, y_es[va], y_st[va])
            msg += f" | VAL(EMA) ES_F1 {m['ES_F1']:.3f} StAcc {m['Status_Acc']:.3f} E2E_F1 {m['E2E_F1']:.3f}"
        log(msg)

    va_es, va_st = predict_probs(ema.m, [imgs[j] for j in va], res, mean, std, device, tta=rc["tta"])
    if len(ho):
        ho_es, ho_st = predict_probs(ema.m, [imgs[j] for j in ho], res, mean, std, device, tta=rc["tta"])
    else:
        ho_es, ho_st = np.zeros((0, K), np.float32), np.zeros((0, K, 3), np.float32)
    np.savez_compressed(out_path, va_idx=va, va_es=va_es, va_st=va_st, ho_idx=ho, ho_es=ho_es, ho_st=ho_st,
                        seconds=time.time() - t0)
    if rc["save_ckpt"]:
        ck = os.path.join(WORK, "ckpt")
        os.makedirs(ck, exist_ok=True)
        torch.save({k: (v.half() if v.dtype == torch.float32 else v) for k, v in ema.m.state_dict().items()},
                   os.path.join(ck, f"{bb_name}_fold{fold}.pt"))
    log(f"  [{tag}] DONE in {(time.time() - t0) / 60:.1f} min")
    del model, ema, opt, loader
    torch.cuda.empty_cache()


def worker_main(work):
    """Runs inside a subprocess pinned to one GPU; pulls (backbone, fold) jobs from a shared queue."""
    import_torch()
    build_model_classes()
    make_dataset_class()
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rc = json.load(open(os.path.join(work, "run_cfg.json")))
    with open(os.path.join(work, "meta.pkl"), "rb") as f:
        meta = pickle.load(f)
    jobs = json.load(open(os.path.join(work, "jobs.json")))
    imgs = []
    for n in meta["names"]:
        with Image.open(os.path.join(meta["cache_dir"], n)) as im:
            imgs.append(im.convert("RGB").copy())
    run_dir = os.path.join(work, "runs")
    os.makedirs(run_dir, exist_ok=True)
    log(f"  [worker] device={device} images in RAM={len(imgs)} jobs={len(jobs)}")
    for bb, fold in jobs:
        out = os.path.join(run_dir, f"{bb}_fold{fold}.npz")
        if os.path.exists(out):
            continue
        try:
            os.mkdir(out + ".claim")           # atomic claim -> only one worker takes the job
        except FileExistsError:
            continue
        try:
            run_job(bb, fold, meta, imgs, rc, device, out)
        except Exception:
            tb = traceback.format_exc()
            log(f"  [ERROR] job {bb} fold{fold} failed:\n{tb}")
            open(out + ".err", "w").write(tb)
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass


def script_path():
    """Path of this script. Works when run as `python file.py` AND when the whole file
    was pasted into a notebook cell (where __file__ does not exist)."""
    try:
        return os.path.abspath(__file__)
    except NameError:
        pass
    # Notebook cell: ipykernel stores the executed cell as a real .py file (the one shown in tracebacks)
    try:
        fn = script_path.__code__.co_filename
        if os.path.isfile(fn) and "def worker_main" in open(fn, encoding="utf-8", errors="ignore").read():
            return fn
    except Exception:
        pass
    try:                                              # Jupyter / Kaggle: recover the cell source from history
        ip = get_ipython()                            # noqa: F821
        cells = list(ip.user_ns.get("In", [])) + list(getattr(ip.history_manager, "input_hist_raw", []))
        for src in reversed(cells):
            if "def worker_main" in src and "def launch_workers" in src:
                p = os.path.join(WORK, "_audit_v2_script.py")
                os.makedirs(WORK, exist_ok=True)
                with open(p, "w", encoding="utf-8") as f:
                    f.write(src)
                return p
    except Exception:
        pass
    for p in ("/kaggle/working/unified_audit_v2_kaggle.py", "unified_audit_v2_kaggle.py"):
        if os.path.exists(p):
            return os.path.abspath(p)
    raise RuntimeError("Cannot locate the script file. Save it as /kaggle/working/unified_audit_v2_kaggle.py "
                       "and run it with `!python /kaggle/working/unified_audit_v2_kaggle.py`.")


def preflight(backbones, rc):
    """Download / verify the pretrained weights ONCE (in a clean subprocess) before the two GPU
    workers start, so that wrong model names or missing internet fail fast with a clear message."""
    if rc.get("no_pretrained"):
        return
    log("  -> preflight: checking pretrained weights (first download can take a few minutes) ...")
    for bb in backbones:
        cfg = BACKBONES[bb]
        kw = {k: cfg[k] for k in ("img_size",) if cfg.get(k)}
        code = ("import timm,sys;m=timm.create_model(%r,pretrained=True,num_classes=0,global_pool=''%s);"
                "print('ok',round(sum(p.numel() for p in m.parameters())/1e6,1),'M params')"
                % (cfg["timm"], "".join(f",{k}={v!r}" for k, v in kw.items())))
        try:
            out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=1500)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"preflight timeout while downloading {cfg['timm']} - check Internet is ON")
        if out.returncode != 0:
            raise RuntimeError(f"preflight FAILED for {bb} ({cfg['timm']}):\n{out.stderr[-1500:]}")
        log(f"     {bb}: {out.stdout.strip().splitlines()[-1]}")


def _fork_worker(g, n_gpu, work, logpath):
    """Entry point of a forked worker (used when the code was pasted into notebook cells).
    Pins the process to GPU g BEFORE torch touches CUDA and writes all output to a log file
    (the notebook cannot show output of forked children) which the parent tails."""
    if n_gpu > 0:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(g)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    fh = open(logpath, "w", buffering=1)
    sys.stdout = sys.stderr = fh
    try:
        worker_main(work)
    except Exception:
        traceback.print_exc()
    finally:
        fh.flush()


def launch_workers(rc, backbones):
    run_dir = os.path.join(WORK, "runs")
    os.makedirs(run_dir, exist_ok=True)
    for c in os.listdir(run_dir):                       # drop stale claims/errors from crashed runs
        p = os.path.join(run_dir, c)
        if c.endswith(".claim") and not os.path.exists(p[:-6]):
            shutil.rmtree(p, ignore_errors=True)
        if c.endswith(".err"):
            os.remove(p)
    jobs = [(bb, f) for f in range(rc["n_folds"]) for bb in backbones]
    jobs.sort(key=lambda j: -BACKBONES[j[0]]["res"])    # heavy jobs first -> better balance
    todo = [j for j in jobs if not os.path.exists(os.path.join(run_dir, f"{j[0]}_fold{j[1]}.npz"))]
    log(f"  -> {len(jobs)} jobs total, {len(jobs) - len(todo)} already finished, {len(todo)} to run")
    if not todo:
        return
    json.dump(jobs, open(os.path.join(WORK, "jobs.json"), "w"))
    json.dump(rc, open(os.path.join(WORK, "run_cfg.json"), "w"))
    try:   # count GPUs without creating a CUDA context in the main process
        n_gpu = len([l for l in subprocess.check_output(["nvidia-smi", "-L"], text=True).splitlines() if l.startswith("GPU")])
    except Exception:
        n_gpu = 0
    n_workers = max(1, n_gpu)
    log(f"  -> launching {n_workers} worker process(es) on {n_gpu} GPU(s)")
    procs = []
    try:
        sp = script_path()          # script file available -> clean subprocess workers
    except RuntimeError:
        sp = None                   # code lives in notebook cells -> forked workers (see below)
    log(f"  -> worker mode: {'subprocess (script file)' if sp else 'fork (notebook cells)'}")
    if not sp and "torch" in sys.modules:
        raise RuntimeError(
            "\n\nThis notebook kernel has already imported torch (and probably used the GPU), so forked workers "
            "will HANG (CUDA / OpenMP are not fork-safe).\nDo this instead:\n"
            "  1) Run > Restart session  (also frees the GPU memory held by the kernel)\n"
            "  2) New cell:  %%writefile /kaggle/working/unified_audit_v2_kaggle.py   <- paste the WHOLE script below that line\n"
            "  3) New cell:  !python /kaggle/working/unified_audit_v2_kaggle.py\n")
    preflight(backbones, rc)

    def pump(pipe, label):
        for line in iter(pipe.readline, ""):
            print(f"[{label}] {line.rstrip()}", flush=True)

    def tail(path, label, stop):
        while not os.path.exists(path):
            time.sleep(0.2)
        with open(path, "r") as fh:
            while True:
                line = fh.readline()
                if line:
                    print(f"[{label}] {line.rstrip()}", flush=True)
                elif stop.is_set():
                    break
                else:
                    time.sleep(0.5)

    stop = threading.Event()
    tails = []
    for g in range(n_workers):
        if sp:
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["TOKENIZERS_PARALLELISM"] = "false"
            if n_gpu > 0:
                env["CUDA_VISIBLE_DEVICES"] = str(g)
            cmd = [sys.executable, sp, "--worker", "--work", WORK]
            p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, bufsize=1)
            threading.Thread(target=pump, args=(p.stdout, f"GPU{g}"), daemon=True).start()
        else:
            import multiprocessing as mp
            logp = os.path.join(WORK, f"worker_gpu{g}.log")
            if os.path.exists(logp):
                os.remove(logp)
            p = mp.get_context("fork").Process(target=_fork_worker, args=(g, n_gpu, WORK, logp))
            p.start()
            t = threading.Thread(target=tail, args=(logp, f"GPU{g}", stop), daemon=True)
            t.start()
            tails.append(t)
        procs.append(p)
    for p in procs:
        p.join() if hasattr(p, "join") else p.wait()
    stop.set()
    for t in tails:
        t.join(timeout=5)
    time.sleep(1)


# =============================================================================
# 3. METRICS / DECODING / THRESHOLD TUNING (numpy only)
# =============================================================================
GRID = np.round(np.arange(0.05, 0.951, 0.025), 3)


def decode(es_p, st_p, th, mode):
    """mode 'es'   : score = P(ES)
       mode 'joint': score = P(ES) * max_c P(status=c | ES)"""
    cls = st_p.argmax(-1)
    score = es_p if mode == "es" else es_p * st_p.max(-1)
    pred = score >= th
    none = ~pred.any(1)
    if none.any():
        pred[none, score[none].argmax(1)] = True
    return pred, cls


def e2e_f1(y_es, y_st, pred, cls):
    gt = y_es > 0.5
    tp = (pred & gt & (cls == y_st)).sum()
    d = pred.sum() + gt.sum()
    return 2.0 * tp / d if d else 0.0


def metrics(y_es, y_st, pred, cls):
    from sklearn.metrics import f1_score
    gt = y_es > 0.5
    ok = pred & gt & (cls == y_st)
    tp, fp, fn = int(ok.sum()), int(pred.sum() - ok.sum()), int(gt.sum() - ok.sum())
    es_tp = int((pred & gt).sum())
    es_f1 = 2.0 * es_tp / max(1, pred.sum() + gt.sum())
    st_acc = float((cls[gt] == y_st[gt]).mean()) if gt.any() else 0.0
    st_f1 = float(f1_score(y_st[gt], cls[gt], average="macro", zero_division=0)) if gt.any() else 0.0
    return dict(ES_F1=round(es_f1, 4), Status_Acc=round(st_acc, 4), Status_F1=round(st_f1, 4),
                E2E_Acc=round(tp / max(1, tp + fp + fn), 4), E2E_Prec=round(tp / max(1, tp + fp), 4),
                E2E_Rec=round(tp / max(1, tp + fn), 4), E2E_F1=round(2 * tp / max(1, 2 * tp + fp + fn), 4))


def quick_metrics(es_p, st_p, y_es, y_st, th=0.5):
    pred, cls = decode(es_p, st_p, th, "es")
    return metrics(y_es, y_st, pred, cls)


def tune_global(es_p, st_p, y_es, y_st, mode):
    cls = st_p.argmax(-1)
    best, best_th = -1, 0.5
    for th in GRID:
        pred, _ = decode(es_p, st_p, th, mode)
        f = e2e_f1(y_es, y_st, pred, cls)
        if f > best + 1e-9:
            best, best_th = f, th
    return float(best_th)


def tune_per_es(es_p, st_p, y_es, y_st, mode, th0, passes=2, max_dev=0.25, min_pos=8, shrink=0.5):
    K = y_es.shape[1]
    cls = st_p.argmax(-1)
    th = np.full(K, th0, np.float64)
    pos = (y_es > 0.5).sum(0)
    cur = e2e_f1(y_es, y_st, decode(es_p, st_p, th, mode)[0], cls)
    for _ in range(passes):
        for k in range(K):
            if pos[k] < min_pos:
                continue
            best_c, best_f = th[k], cur
            for c in GRID[(GRID >= th0 - max_dev) & (GRID <= th0 + max_dev)]:
                t2 = th.copy()
                t2[k] = c
                f = e2e_f1(y_es, y_st, decode(es_p, st_p, t2, mode)[0], cls)
                if f > best_f + 1e-9 or (abs(f - best_f) < 1e-9 and abs(c - th0) < abs(best_c - th0)):
                    best_c, best_f = c, f
            th[k], cur = best_c, best_f
    return th0 + shrink * (th - th0)


DECODERS = {                      # name -> (mode, per_es)
    "es_global": ("es", False), "joint_global": ("joint", False),
    "es_perES": ("es", True), "joint_perES": ("joint", True),
}


def tune_decoder(name, es_p, st_p, y_es, y_st):
    mode, per = DECODERS[name]
    th0 = tune_global(es_p, st_p, y_es, y_st, mode)
    return tune_per_es(es_p, st_p, y_es, y_st, mode, th0) if per else th0


def nested_eval(name, es_p, st_p, y_es, y_st, fid, n_folds):
    """Honest estimate: tune thresholds on 4 folds' OOF, apply to the 5th."""
    mode, _ = DECODERS[name]
    pool = fid >= 0
    pred = np.zeros(y_es.shape, bool)
    cls = st_p.argmax(-1)
    for f in range(n_folds):
        trm, tem = pool & (fid != f), fid == f
        th = tune_decoder(name, es_p[trm], st_p[trm], y_es[trm], y_st[trm])
        pred[tem] = decode(es_p[tem], st_p[tem], th, mode)[0]
    return metrics(y_es[pool], y_st[pool], pred[pool], cls[pool])


def per_es_table(es_list, y_es, y_st, pred, cls):
    rows = []
    for k, e in enumerate(es_list):
        g, p = y_es[:, k] > 0.5, pred[:, k]
        tp = int((g & p).sum())
        prec, rec = tp / max(1, p.sum()), tp / max(1, g.sum())
        ok = int((g & p & (cls[:, k] == y_st[:, k])).sum())
        rows.append(dict(ES=e, support=int(g.sum()), predicted=int(p.sum()),
                         ES_Prec=round(prec, 3), ES_Rec=round(rec, 3),
                         ES_F1=round(2 * prec * rec / max(1e-9, prec + rec), 3),
                         Status_Acc_on_hits=round((cls[g & p, k] == y_st[g & p, k]).mean(), 3) if tp else 0.0,
                         E2E_F1=round(2 * ok / max(1, p.sum() + g.sum()), 3)))
    return pd.DataFrame(rows)


# =============================================================================
# 4. AGGREGATION / FINAL REPORT
# =============================================================================
def collect(bb, meta, rc):
    fid, K = meta["fold_id"], len(meta["es_list"])
    N = len(fid)
    oof_es, oof_st = np.zeros((N, K), np.float32), np.zeros((N, K, 3), np.float32)
    seen = np.zeros(N, bool)
    ho_es, ho_st, n_ho = 0, 0, 0
    for f in range(rc["n_folds"]):
        p = os.path.join(WORK, "runs", f"{bb}_fold{f}.npz")
        if not os.path.exists(p):
            return None
        z = np.load(p)
        oof_es[z["va_idx"]], oof_st[z["va_idx"]], seen[z["va_idx"]] = z["va_es"], z["va_st"], True
        if len(z["ho_idx"]):
            ho_es, ho_st, n_ho = ho_es + z["ho_es"], ho_st + z["ho_st"], n_ho + 1
            ho_idx = z["ho_idx"]
    if not seen[fid >= 0].all():
        return None
    out = dict(oof_es=oof_es, oof_st=oof_st)
    if n_ho:
        out.update(ho_idx=ho_idx, ho_es=ho_es / n_ho, ho_st=ho_st / n_ho)
    return out


def evaluate_all(meta, rc, backbones):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix, classification_report

    es_list, fid, y_es, y_st = meta["es_list"], meta["fold_id"], meta["y_es"], meta["y_st"]
    pool = fid >= 0
    res = {bb: collect(bb, meta, rc) for bb in backbones}
    for bb, r in res.items():
        if r is None:
            log(f"  [WARN] backbone {bb}: not all folds finished -> excluded")
    res = {b: r for b, r in res.items() if r is not None}
    assert res, "No finished backbone to evaluate."
    has_ho = any("ho_es" in r for r in res.values())
    ho_idx = next(r["ho_idx"] for r in res.values() if "ho_es" in r) if has_ho else np.array([], int)

    def ens(names):
        e = np.mean([res[n]["oof_es"] for n in names], 0)
        s = np.mean([res[n]["oof_st"] for n in names], 0)
        he = np.mean([res[n]["ho_es"] for n in names], 0) if has_ho else None
        hs = np.mean([res[n]["ho_st"] for n in names], 0) if has_ho else None
        return e, s, he, hs

    def report_row(label, names):
        e, s, he, hs = ens(names)
        th = tune_global(e[pool], s[pool], y_es[pool], y_st[pool], "joint")
        po, co = decode(e[pool], s[pool], th, "joint")
        row = dict(Experiment=label, Decoder="joint_global", Threshold=round(th, 3))
        row.update({f"OOF_{k}": v for k, v in metrics(y_es[pool], y_st[pool], po, co).items()})
        if has_ho:
            ph, ch = decode(he, hs, th, "joint")
            row.update({f"HOLD_{k}": v for k, v in metrics(y_es[ho_idx], y_st[ho_idx], ph, ch).items()})
        return row, e, s

    log("[Step 6/7] Evaluating single backbones and ensembles ...")
    rows, best = [], None
    names_all = list(res.keys())
    for r_ in range(1, len(names_all) + 1):
        for sub in itertools.combinations(names_all, r_):
            row, e, s = report_row(" + ".join(sub), sub)
            rows.append(row)
            if best is None or row["OOF_E2E_F1"] > best[0] + 1e-6:
                best = (row["OOF_E2E_F1"], sub)
    summary = pd.DataFrame(rows)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    log(summary.to_string(index=False))
    sub = best[1]
    log(f"\n  -> best backbone subset by OOF E2E-F1: {' + '.join(sub)}")
    e, s, he, hs = ens(sub)

    log("\n  Decoder comparison (nested CV on OOF = honest):")
    nest = {}
    for d in DECODERS:
        m = nested_eval(d, e, s, y_es, y_st, fid, rc["n_folds"])
        nest[d] = m
        log(f"    {d:13s} nested E2E_F1={m['E2E_F1']:.4f}  ES_F1={m['ES_F1']:.4f}  StatusAcc={m['Status_Acc']:.4f}")
    dec = max(nest, key=lambda d: nest[d]["E2E_F1"])
    mode, _ = DECODERS[dec]
    th = tune_decoder(dec, e[pool], s[pool], y_es[pool], y_st[pool])
    log(f"  -> chosen decoder: {dec}")

    log("\n[Step 7/7] Final numbers + files ...")
    po, co = decode(e[pool], s[pool], th, mode)
    final = [dict(Split="OOF (5-fold, in-sample thr.)", Images=int(pool.sum()), **metrics(y_es[pool], y_st[pool], po, co))]
    final.append(dict(Split="OOF nested (honest)", Images=int(pool.sum()), **nest[dec]))
    if has_ho:
        ph, ch = decode(he, hs, th, mode)
        final.append(dict(Split="HOLD-OUT (untouched)", Images=len(ho_idx),
                          **metrics(y_es[ho_idx], y_st[ho_idx], ph, ch)))
    final_df = pd.DataFrame(final)
    log("\n================  FINAL RESULTS  ================")
    log(final_df.to_string(index=False))
    f1_target = final_df["E2E_F1"].iloc[-1]
    log(f"\nTARGET E2E F1 >= 0.90 : {'REACHED' if f1_target >= 0.90 else 'not reached'}  (last row = {f1_target:.4f})")

    out_dir = os.path.join(WORK, "reports")
    os.makedirs(out_dir, exist_ok=True)
    summary.to_csv(os.path.join(out_dir, "ensemble_comparison.csv"), index=False)
    final_df.to_csv(os.path.join(out_dir, "final_results.csv"), index=False)
    per_oof = per_es_table(es_list, y_es[pool], y_st[pool], po, co)
    per_oof.to_csv(os.path.join(out_dir, "per_es_oof.csv"), index=False)
    log("\nPer-ES (OOF) - weakest codes first:")
    log(per_oof.sort_values("E2E_F1").head(10).to_string(index=False))
    if has_ho:
        pd.concat([pd.DataFrame(dict(Image=[meta["names"][i] for i in ho_idx])),
                   pd.DataFrame({"pred_ES_status": [
                       "; ".join(f"{es_list[k]}:{CLASS_NAMES[ch[i, k]]}" for k in np.where(ph[i])[0]) for i in range(len(ho_idx))],
                       "true_ES_status": [
                       "; ".join(f"{es_list[k]}:{CLASS_NAMES[y_st[j, k]]}" for k in np.where(y_es[j] > 0.5)[0]) for j in ho_idx]})],
                  axis=1).to_csv(os.path.join(out_dir, "holdout_predictions.csv"), index=False)
    try:
        with pd.ExcelWriter(os.path.join(out_dir, "results.xlsx")) as xw:
            final_df.to_excel(xw, sheet_name="final", index=False)
            summary.to_excel(xw, sheet_name="ensembles", index=False)
            per_oof.to_excel(xw, sheet_name="per_ES_OOF", index=False)
    except Exception as ex:
        log(f"  (excel export skipped: {ex})")

    gt = y_es[pool] > 0.5
    cm = confusion_matrix(y_st[pool][gt], co[gt], labels=[0, 1, 2])
    log("\nStatus classification report (OOF, ground-truth pairs):")
    log(classification_report(y_st[pool][gt], co[gt], target_names=CLASS_NAMES, digits=4))
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, cmap="Blues")
    plt.xticks(range(3), CLASS_NAMES, rotation=15)
    plt.yticks(range(3), CLASS_NAMES)
    plt.xlabel("Predicted"); plt.ylabel("Ground truth"); plt.title("Status confusion matrix (OOF)")
    for i_ in range(3):
        for j_ in range(3):
            plt.text(j_, i_, cm[i_, j_], ha="center", va="center", color="white" if cm[i_, j_] > cm.max() / 2 else "black")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "confusion_matrix_oof.png"), dpi=200)
    plt.close()

    np.savez_compressed(os.path.join(out_dir, "final_probs.npz"), oof_es=e, oof_st=s,
                        ho_idx=ho_idx, ho_es=he if has_ho else 0, ho_st=hs if has_ho else 0, fold_id=fid)
    cfgj = dict(backbones=list(sub), decoder=dec, mode=mode,
                threshold=th.tolist() if hasattr(th, "tolist") else float(th),
                es_list=es_list, class_names=CLASS_NAMES, n_folds=rc["n_folds"], run_cfg=rc)
    json.dump(cfgj, open(os.path.join(WORK, "final_config.json"), "w"), indent=2)
    log(f"\nAll reports saved in: {out_dir}\nInference config: {os.path.join(WORK, 'final_config.json')}")


# =============================================================================
# 5. PREDICT MODE (new, unlabeled images)
# =============================================================================
def predict_main(args):
    import_torch()
    build_model_classes()
    cfgj = json.load(open(os.path.join(WORK, "final_config.json")))
    rc = cfgj["run_cfg"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    files = sorted(f for f in os.listdir(args.predict) if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")))
    assert files, f"No images in {args.predict}"
    pils = []
    for f in files:
        with Image.open(os.path.join(args.predict, f)) as im:
            pils.append(ImageOps.exif_transpose(im).convert("RGB").resize((CACHE_RES, CACHE_RES), Image.Resampling.BICUBIC))
    K = len(cfgj["es_list"])
    es_acc, st_acc = [], []
    for bb in cfgj["backbones"]:
        cfg = BACKBONES[bb]
        for f in range(cfgj["n_folds"]):
            ck = os.path.join(WORK, "ckpt", f"{bb}_fold{f}.pt")
            if not os.path.exists(ck):
                continue
            model = AuditNet(cfg, K, np.full(K, 0.1), rc, pretrained=False).to(device)
            model.load_state_dict({k: v.float() if v.dtype == torch.float16 else v
                                   for k, v in torch.load(ck, map_location="cpu").items()})
            mean, std = get_norm(model)
            e, s = predict_probs(model, pils, cfg["res"], mean, std, device, tta=True)
            es_acc.append(e); st_acc.append(s)
            del model
            torch.cuda.empty_cache()
    assert es_acc, "No checkpoints found (was --no-ckpt used?)."
    e, s = np.mean(es_acc, 0), np.mean(st_acc, 0)
    th = np.array(cfgj["threshold"]) if isinstance(cfgj["threshold"], list) else cfgj["threshold"]
    pred, cls = decode(e, s, th, cfgj["mode"])
    rows = []
    for i, f in enumerate(files):
        for k in np.where(pred[i])[0]:
            rows.append(dict(Image=f, ES=cfgj["es_list"][k], Status=CLASS_NAMES[cls[i, k]],
                             ES_prob=round(float(e[i, k]), 3), Status_prob=round(float(s[i, k, cls[i, k]]), 3)))
    out = pd.DataFrame(rows)
    out.to_excel(args.predict_out, index=False) if args.predict_out.endswith(".xlsx") else out.to_csv(args.predict_out, index=False)
    log(f"Saved {len(out)} predicted (image, ES, status) rows for {len(files)} images -> {args.predict_out}")


# =============================================================================
# 6. MAIN
# =============================================================================
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", default=",".join(DEFAULT_BACKBONES), help=f"comma list from {list(BACKBONES)}")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--folds", type=int)
    ap.add_argument("--min-es", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--no-holdout", action="store_true")
    ap.add_argument("--no-ckpt", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tiny fast run to validate the whole pipeline")
    ap.add_argument("--skip-train", action="store_true", help="only evaluate finished jobs")
    ap.add_argument("--force-prep", action="store_true")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--work", default=WORK)
    ap.add_argument("--predict", default=None, help="folder with new images")
    ap.add_argument("--predict-out", default=os.path.join(WORK, "predictions.xlsx"))
    return ap.parse_known_args()[0]   # parse_known_args: tolerant of Jupyter's extra argv


def main():
    global WORK
    args = parse_args()
    WORK = args.work
    if args.worker:
        worker_main(WORK)
        return
    if args.predict:
        predict_main(args)
        return

    rc = dict(RUN_DEFAULTS)
    if args.epochs: rc["epochs"] = args.epochs
    if args.folds: rc["n_folds"] = args.folds
    if args.min_es: rc["min_es"] = args.min_es
    if args.seed: rc["seed"] = args.seed
    if args.no_holdout: rc["hold_splits"] = 0
    if args.no_ckpt: rc["save_ckpt"] = False
    if args.no_pretrained: rc["no_pretrained"] = True
    backbones = [b.strip() for b in args.backbones.split(",") if b.strip()]
    if args.smoke:
        WORK = WORK.rstrip("/\\") + "_smoke"
        rc.update(epochs=2, n_folds=2, hold_splits=5, eval_every=1, min_es=max(5, rc["min_es"] // 2),
                  save_ckpt=False, warmup=1)
        backbones = ["tiny"]
    for b in backbones:
        assert b in BACKBONES, f"unknown backbone {b}; choose from {list(BACKBONES)}"
    os.makedirs(WORK, exist_ok=True)

    log("=" * 78)
    log(f"Unified Audit v2 | work dir: {WORK}")
    log(f"backbones={backbones} | folds={rc['n_folds']} | epochs={rc['epochs']} | hold-out={'on' if rc['hold_splits'] else 'off'}")
    try:
        log("GPUs: " + subprocess.check_output(["nvidia-smi", "-L"], text=True).strip().replace("\n", " | "))
    except Exception:
        log("GPUs: nvidia-smi not available (running on CPU?)")
    log("=" * 78)

    meta = prepare_data(rc, force=args.force_prep)
    # the worker subprocesses read WORK from --work, so make sure meta.pkl lives there
    log("\n[Step 4-5/7] Training CV jobs on all GPUs (resumable) ...")
    t0 = time.time()
    if not args.skip_train:
        launch_workers(rc, backbones)
    log(f"  -> training stage finished in {(time.time() - t0) / 60:.1f} min")
    errs = [f for f in os.listdir(os.path.join(WORK, "runs")) if f.endswith(".err")] if os.path.isdir(os.path.join(WORK, "runs")) else []
    if errs:
        log(f"  [WARN] failed jobs: {errs}  (open the .err files in {os.path.join(WORK, 'runs')})")
    evaluate_all(meta, rc, backbones)


if __name__ == "__main__":
    main()
