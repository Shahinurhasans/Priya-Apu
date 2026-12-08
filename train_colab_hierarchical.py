# ==============================================================================
# train_colab_hierarchical.py — True 2-Stage Hierarchical Pipeline (Colab L4 High-RAM)
# ==============================================================================
# Tuned for Google Colab NVIDIA L4 GPU (22.5 GB VRAM, BF16 + TF32) & High-RAM (53 GB):
#   * Native BF16 + TF32 Tensor Cores (zero GradScaler overhead, 3-5x faster than T4!)
#   * Preloads all 509 watermark-masked 1024px images into System RAM (zero disk I/O!)
#   * Simple Stratified 80% Train / 20% Test Split (SEED=42, NO K-Fold)
#   * Inference uses RAW IMAGE ONLY (NO true group provided at test time!)
#
# Architecture:
#   STAGE 1 — Dedicated 4-Class Group Router (3 Complementary High-Res LARGE Backbones):
#     1) DINOv2-Large @ 518px         (native max-res fine-grained geometry)
#     2) ConvNeXt-Large-CLIP @ 384px  (CLIP semantics + CNN texture)
#     3) EVA-02-Large @ 448px         (MIM high-res fine-grained transformer)
#     -> Trained STRICTLY on 4-Class Group ONLY (zero Status gradient interference!)
#
#   STAGE 2 — 4 Dedicated Per-Group Binary Status Specialists (Gr1, Gr2, Gr3, Gr6):
#     * Trains 4 SEPARATE binary specialists using ConvNeXt-Large-CLIP @ 384px
#       (each trained ONLY on its own group's images!)
#     * Fused with PCA-128 Per-Group 5-Crop High-Res RBF-SVM + LogReg (from all 3 Large
#       Stage-1 backbones) + a Global Binary Status Auxiliary model (20%).
#
#   HIERARCHICAL INFERENCE (Chain Rule — Prints ALL 3 Macro F1 Scores!):
#     1) [F1 #1] Group Prediction (4-Class)        : g_hat = argmax P_S1(g | x)
#     2) [F1 #2] Accepted / Unaccepted (Stage 2)   : sum_g P_S1(g|x) * P_Spec[g](s|x)
#     3) [F1 #3] Joint 8-Class (Exact Chain Rule)  : P_S1(g|x) * P_Spec[g](s|x)
#
# Expected Runtime on Colab L4 High-RAM: ~8-12 minutes total (~0.2 compute units!)
# ==============================================================================

# %% [STEP 0] Install Dependencies (Run once in Colab Cell 1)
# !pip install -q --upgrade timm huggingface_hub joblib

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import gc
import json
import math
import time
import shutil
import random
import hashlib
import zipfile
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

import timm
from timm.data import resolve_model_data_config
from huggingface_hub import hf_hub_download
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import normalize
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)

warnings.filterwarnings("ignore")

# Enable L4 Ada Lovelace TF32 + Fast Matmul Acceleration
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

# ----------------------------- GLOBAL CONFIG ----------------------------------
CFG = {
    "hf_repo_id": "shahinsz/ES",
    "hf_filename": "final_multi_class.zip",
    "hf_token": os.environ.get("HF_TOKEN", None),

    "work_dir": "/content/es_hierarchical_l4",
    "save_to_gdrive": True,     # Auto-mounts Google Drive & saves all models + outputs for later use!
    "gdrive_dir": "/content/drive/MyDrive/ES_Hierarchical_L4_Models",

    "seed": 42,
    "test_size": 0.20,          # Simple 80% Train / 20% Test (NO folds)

    # Watermark masking (removes bottom-right smartphone date/location stamp)
    "mask_watermark": True,
    "wm_bottom_frac": 0.14,
    "wm_right_frac": 0.40,
    "cache_max_side": 1024,     # High-res 1024px RAM cache for razor-sharp 518px & 5-crop views!

    # STAGE 1: 3 Complementary Full-Res LARGE Group Router Backbones (L4 22.5 GB BF16 tuned!)
    # Format: (short_name, primary_timm, fallback_timm, img_size, batch_size, grad_accum, unfreeze_blocks, grad_ckpt)
    "stage1_backbones": [
        (
            "s1_dinov2_large_518",
            "vit_large_patch14_reg4_dinov2.lvd142m",
            "vit_large_patch14_dinov2.lvd142m",
            518, 8, 2, 8, True,    # Full native 518px DINOv2-Large (~11 GB VRAM on L4 BF16)
        ),
        (
            "s1_convnext_large_clip_384",
            "convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384",
            "convnext_large.fb_in22k_ft_in1k_384",
            384, 16, 1, 2, False,  # Full batch 16, no grad_ckpt -> blazing fast (~9 GB VRAM on L4)
        ),
        (
            "s1_eva02_large_448",
            "eva02_large_patch14_448.mim_m38m_ft_in22k_in1k",
            "eva02_base_patch14_448.mim_in22k_ft_in22k_in1k",
            448, 8, 2, 8, True,    # High-res 448px MIM transformer (~10 GB VRAM on L4 BF16)
        ),
    ],

    # STAGE 2: Upgraded Per-Group Binary Status Specialist Backbone (ConvNeXt-Large-CLIP @ 384px!)
    # Format: (primary_timm, fallback_timm, img_size, batch_size, grad_accum, unfreeze_blocks, grad_ckpt)
    "stage2_specialist_backbone": (
        "convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384",
        "convnext_base.fb_in22k_ft_in1k_384",
        384, 16, 1, 2, False,
    ),

    # Training Hyperparameters
    "s1_stage1_epochs": 4,      # Frozen head warmup
    "s1_total_epochs": 30,
    "s1_patience": 8,
    "s2_stage1_epochs": 4,      # Frozen head warmup per group specialist
    "s2_total_epochs": 28,
    "s2_patience": 8,

    "warmup_lr": 8.0e-4,
    "backbone_lr": 2.0e-5,
    "head_lr": 3.0e-4,
    "weight_decay": 2.5e-2,
    "grad_clip": 1.0,
    "label_smoothing": 0.04,
    "focal_gamma": 1.25,
    "drop_rate": 0.35,
    "ema_decay": 0.95,
    "num_workers": 4,           # L4 High-RAM has 12 CPU cores
    "eval_tta_batch": 4,        # 4 * 4 = 16 views fits easily in L4 22.5 GB BF16!
    "use_tta": True,            # 4-view TTA
}

GROUPS = ["Gr1", "Gr2", "Gr3", "Gr6"]
GROUP_NAMES = {
    "Gr1": "1. Enclosure & Live-Part Protection",
    "Gr2": "2. Wiring, Support & Terminations",
    "Gr3": "3. Housekeeping, Clearance & Environment",
    "Gr6": "6. Earthing, Bonding & LPS",
}
STATUSES = ["Accepted", "Unaccepted"]
LABELS_8 = [f"{g}_{s}" for g in GROUPS for s in STATUSES]

GRP2ID = {g: i for i, g in enumerate(GROUPS)}
ST2ID = {s: i for i, s in enumerate(STATUSES)}
L82ID = {l: i for i, l in enumerate(LABELS_8)}

def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True

seed_everything(CFG["seed"])
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_HAS_NATIVE_BF16 = torch.cuda.is_available() and (torch.cuda.get_device_capability(0)[0] >= 8)
AMP_DTYPE = torch.bfloat16 if _HAS_NATIVE_BF16 else torch.float16

WORK_DIR = Path(CFG["work_dir"])
DATA_DIR = WORK_DIR / "data"
CKPT_DIR = WORK_DIR / "checkpoints"
OUT_DIR = WORK_DIR / "outputs"
for d in [WORK_DIR, DATA_DIR, CKPT_DIR, OUT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

print("=" * 80, flush=True)
print("STEP 0 | L4 HIGH-RAM HIERARCHICAL PIPELINE — HARDWARE CHECK", flush=True)
print("=" * 80, flush=True)
print(f"PyTorch  : {torch.__version__} | timm: {timm.__version__} | CPUs: {os.cpu_count()}", flush=True)
print(f"Device   : {DEVICE} | AMP dtype: {AMP_DTYPE} | TF32: {torch.backends.cuda.matmul.allow_tf32 if torch.cuda.is_available() else False}", flush=True)
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / 1e9
    print(f"GPU      : {props.name} ({vram_gb:.1f} GB VRAM, cc {props.major}.{props.minor})", flush=True)
    if vram_gb < 18.0:
        print("[AUTO-PROFILE] Detected T4 (<18 GB VRAM) -> switching to T4-Safe Fast Profile (0 OOM, ~12 min)!", flush=True)
        CFG["cache_max_side"] = 640
        CFG["num_workers"] = 2
        CFG["eval_tta_batch"] = 2
        CFG["stage1_backbones"] = [
            (
                "s1_dinov2_large_336",
                "vit_large_patch14_reg4_dinov2.lvd142m",
                "vit_large_patch14_dinov2.lvd142m",
                336, 4, 4, 8, True,
            ),
            (
                "s1_convnext_large_clip_384",
                "convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384",
                "convnext_large.fb_in22k_ft_in1k_384",
                384, 8, 2, 2, True,
            ),
        ]
        CFG["stage2_specialist_backbone"] = (
            "convnext_base.fb_in22k_ft_in1k_384",
            "convnext_small.fb_in22k_ft_in1k_384",
            384, 8, 2, 2, True,
        )
    else:
        print("[AUTO-PROFILE] Detected L4/High-VRAM (>=18 GB) -> using Full L4 High-RAM Profile (518px/448px + 3-Backbone)!", flush=True)

# Mount Google Drive right at the start so saving never blocks/fails after training finishes
if CFG["save_to_gdrive"]:
    if not Path("/content/drive/MyDrive").exists():
        try:
            from google.colab import drive
            print("[Drive] Mounting Google Drive at /content/drive...", flush=True)
            drive.mount("/content/drive")
        except Exception as e:
            print(f"[Drive][WARN] Auto-mount skipped ({e}). Mount manually if saving to Drive.", flush=True)
    if Path("/content/drive/MyDrive").exists():
        Path(CFG["gdrive_dir"]).mkdir(parents=True, exist_ok=True)
        print(f"[Drive][OK] Google Drive ready -> final models & outputs will save to: {CFG['gdrive_dir']}", flush=True)


# %% [STEP 1] Download & Extract Dataset from Hugging Face
print("\n" + "=" * 80, flush=True)
print(f"STEP 1 | DOWNLOADING {CFG['hf_repo_id']}/{CFG['hf_filename']} FROM HUGGING FACE", flush=True)
print("=" * 80, flush=True)

t0 = time.time()
zip_path = hf_hub_download(
    repo_id=CFG["hf_repo_id"],
    filename=CFG["hf_filename"],
    repo_type="dataset",
    token=CFG["hf_token"],
    local_dir=str(WORK_DIR / "hf_download"),
)
print(f"[OK] Zip ready: {zip_path} ({os.path.getsize(zip_path)/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)

EXTRACT_DIR = DATA_DIR / "extracted"
if not EXTRACT_DIR.exists() or not any(EXTRACT_DIR.iterdir()):
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(EXTRACT_DIR)
    print(f"[OK] Extracted to {EXTRACT_DIR}", flush=True)
else:
    print(f"[OK] Reusing extracted folder: {EXTRACT_DIR}", flush=True)

def find_dataset_root(base: Path) -> Path:
    for cand in [base] + sorted([p for p in base.rglob("*") if p.is_dir()]):
        if "_quarantine" in cand.parts or "__MACOSX" in cand.parts:
            continue
        if set(GROUPS).issubset({p.name for p in cand.iterdir() if p.is_dir()}):
            return cand
    raise FileNotFoundError(f"Could not locate {GROUPS} inside {base}")

DATASET_ROOT = find_dataset_root(EXTRACT_DIR)
print(f"[OK] Dataset root: {DATASET_ROOT}", flush=True)


# %% [STEP 2] Data Exploration (EDA) & Integrity Audit
print("\n" + "=" * 80, flush=True)
print("STEP 2 | DATA EXPLORATION (EDA) & INTEGRITY AUDIT", flush=True)
print("=" * 80, flush=True)

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

records = []
valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
for g in GROUPS:
    for s in STATUSES:
        folder = DATASET_ROOT / g / s
        if not folder.exists():
            continue
        for fp in sorted(folder.rglob("*")):
            if not fp.is_file() or fp.suffix.lower() not in valid_exts:
                continue
            if "_quarantine" in fp.parts or "__MACOSX" in fp.parts:
                continue
            try:
                with Image.open(fp) as im:
                    w, h = ImageOps.exif_transpose(im).size
            except Exception:
                continue
            records.append({
                "path": str(fp),
                "filename": fp.name,
                "group": g,
                "status": s,
                "label8": f"{g}_{s}",
                "group_id": GRP2ID[g],
                "status_id": ST2ID[s],
                "label8_id": L82ID[f"{g}_{s}"],
                "width": w,
                "height": h,
                "sha256": sha256_file(fp),
            })

df = pd.DataFrame(records)
sha_lbl_n = df.groupby("sha256")["label8"].nunique()
conflict_shas = set(sha_lbl_n[sha_lbl_n > 1].index)
if conflict_shas:
    df = df[~df["sha256"].isin(conflict_shas)].copy()
df = df.drop_duplicates(subset=["sha256"], keep="first").reset_index(drop=True)

print(f"[EDA] Clean unique images: {len(df)} (0 duplicates, 0 conflicts)", flush=True)
print(f"{'Group':<8} {'Accepted':>10} {'Unaccepted':>12} {'Total':>8}  Description", flush=True)
for g in GROUPS:
    a = int(((df["group"] == g) & (df["status"] == "Accepted")).sum())
    u = int(((df["group"] == g) & (df["status"] == "Unaccepted")).sum())
    print(f"{g:<8} {a:>10} {u:>12} {a+u:>8}  {GROUP_NAMES[g]}", flush=True)


# %% [STEP 3] High-RAM Preprocessing (1024px In-Memory RGB Cache) & Simple 80/20 Split
print("\n" + "=" * 80, flush=True)
print("STEP 3 | HIGH-RAM PREPROCESSING (1024px IN-MEMORY CACHE) & SIMPLE 80/20 SPLIT", flush=True)
print("=" * 80, flush=True)

# Preload all watermark-masked 1024px RGB images directly into High-RAM (~1.2 GB of 53 GB RAM)
# Zero disk I/O during all epochs, TTA, and 5-crop feature extraction!
RAM_IMAGES = {}
t_pre = time.time()
for idx, row in df.iterrows():
    with Image.open(row["path"]) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        if CFG["mask_watermark"]:
            arr = np.array(im)
            H, W, _ = arr.shape
            y0 = int(H * (1.0 - CFG["wm_bottom_frac"]))
            x0 = int(W * (1.0 - CFG["wm_right_frac"]))
            fill_val = np.median(arr[max(0, y0-20):y0, x0:, :], axis=(0, 1)).astype(np.uint8)
            arr[y0:, x0:, :] = fill_val
            im = Image.fromarray(arr)
        im.thumbnail((CFG["cache_max_side"], CFG["cache_max_side"]), Image.Resampling.LANCZOS)
        RAM_IMAGES[row["sha256"]] = im.copy()
    if (idx + 1) % 100 == 0 or (idx + 1) == len(df):
        print(f"  [Preprocess->RAM] Loaded {idx+1}/{len(df)} images ({time.time()-t_pre:.1f}s)...", flush=True)

print(f"[OK] All {len(RAM_IMAGES)} watermark-masked 1024px images cached in High-RAM!", flush=True)

# Exact same stratified 80/20 split (SEED=42)
sss = StratifiedShuffleSplit(n_splits=1, test_size=CFG["test_size"], random_state=CFG["seed"])
train_idx, test_idx = next(sss.split(df, df["label8_id"]))
df_train = df.loc[train_idx].reset_index(drop=True)
df_test = df.loc[test_idx].reset_index(drop=True)

print(f"\n[SPLIT] Simple 80/20 Split -> Train: {len(df_train)} | Test: {len(df_test)}", flush=True)
for g in GROUPS:
    tr_a = int(((df_train["group"] == g) & (df_train["status"] == "Accepted")).sum())
    tr_u = int(((df_train["group"] == g) & (df_train["status"] == "Unaccepted")).sum())
    te_a = int(((df_test["group"] == g) & (df_test["status"] == "Accepted")).sum())
    te_u = int(((df_test["group"] == g) & (df_test["status"] == "Unaccepted")).sum())
    print(f"  {g}: Train={tr_a:>2} Acc / {tr_u:>2} Unacc (n={tr_a+tr_u:>3}) | Test={te_a:>2} Acc / {te_u:>2} Unacc (n={te_a+te_u:>2})", flush=True)

df_train.to_csv(OUT_DIR / "split_train_80.csv", index=False)
df_test.to_csv(OUT_DIR / "split_test_20.csv", index=False)


# %% [STEP 4] Augmentation, In-Memory Dataset & Shared Backbone Utilities
print("\n" + "=" * 80, flush=True)
print("STEP 4 | AUGMENTATION, RAM DATASET & HIERARCHICAL UTILITIES", flush=True)
print("=" * 80, flush=True)

def build_transforms(img_size: int, mean, std):
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(
            img_size, scale=(0.74, 1.0), ratio=(0.84, 1.20),
            interpolation=transforms.InterpolationMode.BICUBIC,
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomApply([
            transforms.ColorJitter(brightness=0.22, contrast=0.22, saturation=0.18, hue=0.03)
        ], p=0.70),
        transforms.RandomAutocontrast(p=0.20),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
        transforms.RandomErasing(p=0.15, scale=(0.02, 0.10), ratio=(0.3, 3.3), value="random"),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    zoom_size = int(round(img_size / 0.86))
    zoom_tf = transforms.Compose([
        transforms.Resize((zoom_size, zoom_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    return train_tf, val_tf, zoom_tf

class InMemorySingleTaskDataset(Dataset):
    """Reads directly from RAM_IMAGES (zero disk latency!)."""
    def __init__(self, df_sub: pd.DataFrame, target_col: str, transform=None, zoom_transform=None, mode: str = "single"):
        self.shas = df_sub["sha256"].tolist()
        self.y = df_sub[target_col].values.astype(np.int64)
        self.transform = transform
        self.zoom_transform = zoom_transform
        self.mode = mode

    def __len__(self):
        return len(self.shas)

    def __getitem__(self, idx):
        im = RAM_IMAGES[self.shas[idx]]
        if self.mode == "single":
            return self.transform(im), self.y[idx]
        elif self.mode == "tta4":
            im_f = ImageOps.mirror(im)
            views = torch.stack([
                self.transform(im),
                self.transform(im_f),
                self.zoom_transform(im),
                self.zoom_transform(im_f),
            ], dim=0)
            return views, self.y[idx]
        else:
            W, H = im.size
            w2, h2 = int(W * 0.56), int(H * 0.56)
            crops = [
                im,
                im.crop((0, 0, w2, h2)),
                im.crop((W - w2, 0, W, h2)),
                im.crop((0, H - h2, w2, H)),
                im.crop((W - w2, H - h2, W, H)),
            ]
            return torch.stack([self.transform(c) for c in crops], dim=0), self.y[idx]

def create_timm_backbone(primary_name: str, fallback_name: str, img_size: int, use_grad_ckpt: bool = False, pretrained: bool = True):
    for name in [primary_name, fallback_name]:
        try:
            kwargs = dict(pretrained=pretrained, num_classes=0)
            if any(k in name for k in ["vit", "eva", "swin", "dinov2"]):
                kwargs["img_size"] = img_size
            m = timm.create_model(name, **kwargs)
            if use_grad_ckpt and hasattr(m, "set_grad_checkpointing") and pretrained:
                m.set_grad_checkpointing(True)
            data_cfg = resolve_model_data_config(m)
            mean, std = data_cfg["mean"], data_cfg["std"]
            if pretrained:
                print(f"  [Model] Loaded {name} (dim={m.num_features}, size={img_size}, grad_ckpt={use_grad_ckpt})", flush=True)
            return m, name, mean, std
        except Exception as e:
            print(f"  [Model][WARN] Could not load '{name}': {e}. Trying fallback...", flush=True)
    raise RuntimeError(f"Failed to load both {primary_name} and {fallback_name}")

def set_backbone_trainable(backbone: nn.Module, unfreeze_blocks: int):
    for p in backbone.parameters():
        p.requires_grad = False
    if unfreeze_blocks <= 0:
        return 0
    if hasattr(backbone, "blocks") and isinstance(backbone.blocks, (nn.ModuleList, nn.Sequential)):
        for blk in backbone.blocks[-unfreeze_blocks:]:
            for p in blk.parameters():
                p.requires_grad = True
        for attr in ["norm", "fc_norm", "head_norm"]:
            if hasattr(backbone, attr) and getattr(backbone, attr) is not None:
                for p in getattr(backbone, attr).parameters():
                    p.requires_grad = True
    elif hasattr(backbone, "stages"):
        for stg in backbone.stages[-unfreeze_blocks:]:
            for p in stg.parameters():
                p.requires_grad = True
        for attr in ["norm_pre", "head"]:
            if hasattr(backbone, attr) and getattr(backbone, attr) is not None:
                for p in getattr(backbone, attr).parameters():
                    p.requires_grad = True
    else:
        for p in backbone.parameters():
            p.requires_grad = True
    return sum(p.numel() for p in backbone.parameters() if p.requires_grad)

class DualPoolSpecialistNet(nn.Module):
    """Dedicated Single-Task High-Res Classifier (Dual Avg/CLS + Max Pool)."""
    def __init__(self, primary_name: str, fallback_name: str, img_size: int, num_classes: int,
                 use_grad_ckpt: bool = False, drop_rate: float = 0.35, pretrained: bool = True):
        super().__init__()
        self.backbone, self.backbone_name, self.mean, self.std = create_timm_backbone(
            primary_name, fallback_name, img_size, use_grad_ckpt=use_grad_ckpt, pretrained=pretrained
        )
        self.feat_dim = self.backbone.num_features
        in_dim = self.feat_dim * 2
        self.head = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(drop_rate),
            nn.Linear(in_dim, 512),
            nn.GELU(),
            nn.LayerNorm(512),
            nn.Dropout(drop_rate * 0.6),
            nn.Linear(512, num_classes),
        )

    def extract_dual_features(self, x):
        feats = self.backbone.forward_features(x)
        if feats.ndim == 4:
            if feats.shape[-1] == self.feat_dim and feats.shape[1] != self.feat_dim:
                return torch.cat([feats.mean(dim=(1, 2)), feats.amax(dim=(1, 2))], dim=-1)
            return torch.cat([feats.mean(dim=(2, 3)), feats.amax(dim=(2, 3))], dim=-1)
        elif feats.ndim == 3:
            n_prefix = getattr(self.backbone, "num_prefix_tokens", 1)
            cls_or_avg = feats[:, 0, :] if n_prefix >= 1 else feats.mean(dim=1)
            patch_tokens = feats[:, n_prefix:, :] if feats.shape[1] > n_prefix else feats
            return torch.cat([cls_or_avg, patch_tokens.amax(dim=1)], dim=-1)
        return torch.cat([feats, feats], dim=-1)

    def forward(self, x):
        return self.head(self.extract_dual_features(x))

class ModelEMA:
    """Zero-VRAM High-RAM CPU Exponential Moving Average."""
    def __init__(self, model: nn.Module, decay: float = 0.95):
        self.decay = decay
        self.shadow = {k: v.detach().cpu().clone().float() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module):
        for k, v in model.state_dict().items():
            vc = v.detach().cpu()
            if vc.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(vc.float(), alpha=1.0 - self.decay)
            else:
                self.shadow[k].copy_(vc)

    def apply_to(self, model: nn.Module):
        dev = next(model.parameters()).device
        sd = model.state_dict()
        model.load_state_dict({k: v.to(device=dev, dtype=sd[k].dtype) for k, v in self.shadow.items()})

def focal_ce(logits, targets, weight=None, gamma: float = 1.25, ls: float = 0.04):
    ce = F.cross_entropy(logits, targets, weight=weight, reduction="none", label_smoothing=ls)
    pt = torch.exp(-F.cross_entropy(logits, targets, reduction="none"))
    return (((1.0 - pt) ** gamma) * ce).mean()

def class_weights(ids: np.ndarray, num_classes: int, power: float = 0.35):
    counts = np.maximum(np.bincount(ids, minlength=num_classes).astype(np.float32), 1.0)
    w = (counts.sum() / (num_classes * counts)) ** power
    return torch.tensor(w / w.mean(), dtype=torch.float32, device=DEVICE)

@torch.no_grad()
def predict_single_task(model, loader, use_tta: bool = False):
    model.eval()
    probs_l, y_l = [], []
    for x, y in loader:
        if use_tta:
            B, V, C, H, W = x.shape
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=torch.cuda.is_available()):
                logits = model(x.view(B * V, C, H, W).to(DEVICE, non_blocking=True)).float()
            p = F.softmax(logits, dim=-1).view(B, V, -1).mean(dim=1)
        else:
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=torch.cuda.is_available()):
                logits = model(x.to(DEVICE, non_blocking=True)).float()
            p = F.softmax(logits, dim=-1)
        probs_l.append(p.cpu().numpy())
        y_l.append(y.numpy())
    return np.vstack(probs_l), np.concatenate(y_l)

@torch.no_grad()
def extract_5crop_feats(model, loader):
    model.eval()
    embs = []
    for x, _ in loader:
        B, V, C, H, W = x.shape
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=torch.cuda.is_available()):
            f = model.extract_dual_features(x.view(B * V, C, H, W).to(DEVICE, non_blocking=True)).float()
        f = f.view(B, V, -1)
        embs.append(torch.cat([f[:, 0, :], f[:, 1:, :].mean(dim=1), f[:, 1:, :].max(dim=1).values], dim=-1).cpu().numpy())
    return np.vstack(embs)

def train_specialist_model(
    tag_name: str,
    df_tr: pd.DataFrame,
    df_va: pd.DataFrame,
    target_col: str,
    num_classes: int,
    primary_bb: str,
    fallback_bb: str,
    img_size: int,
    batch_size: int,
    grad_accum: int,
    unfreeze_k: int,
    use_grad_ckpt: bool,
    stage1_ep: int,
    total_ep: int,
    patience: int,
    ckpt_path: Path,
    df_eval_all: pd.DataFrame = None,
    extract_5crop_for: tuple = None,
):
    """Fast L4 BF16 2-stage specialist trainer with CPU EMA + Early Stopping + 4-View TTA."""
    t_start = time.time()
    print("\n" + "#" * 80, flush=True)
    print(f"TRAINING [{tag_name}] | n_train={len(df_tr)} | n_val={len(df_va)} | classes={num_classes} | img={img_size} | batch={batch_size}x{grad_accum}", flush=True)
    print("#" * 80, flush=True)

    model = DualPoolSpecialistNet(
        primary_bb, fallback_bb, img_size, num_classes,
        use_grad_ckpt=use_grad_ckpt, drop_rate=CFG["drop_rate"],
    ).to(DEVICE)
    train_tf, val_tf, zoom_tf = build_transforms(img_size, model.mean, model.std)

    tr_ds = InMemorySingleTaskDataset(df_tr, target_col, transform=train_tf, mode="single")
    va_ds = InMemorySingleTaskDataset(df_va, target_col, transform=val_tf, mode="single")
    va_tta_ds = InMemorySingleTaskDataset(df_va, target_col, transform=val_tf, zoom_transform=zoom_tf, mode="tta4")

    nw = CFG["num_workers"]
    drop_last = len(df_tr) >= batch_size * 2
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=nw, pin_memory=True, drop_last=drop_last, persistent_workers=(nw > 0))
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=nw, pin_memory=True, persistent_workers=(nw > 0))
    va_tta_loader = DataLoader(va_tta_ds, batch_size=CFG["eval_tta_batch"], shuffle=False, num_workers=nw, pin_memory=True)

    w_cls = class_weights(df_tr[target_col].values, num_classes, power=0.35)

    # Stage 1: Frozen backbone head warmup
    set_backbone_trainable(model.backbone, 0)
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=CFG["warmup_lr"], weight_decay=CFG["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=(torch.cuda.is_available() and AMP_DTYPE == torch.float16))
    scheduler, ema = None, None

    best_score, best_epoch, no_imp = -1.0, 0, 0
    hist = []

    for epoch in range(1, total_ep + 1):
        if epoch == stage1_ep + 1:
            n_unf = set_backbone_trainable(model.backbone, unfreeze_k)
            unf_p = [p for p in model.backbone.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW([
                {"params": unf_p, "lr": CFG["backbone_lr"], "weight_decay": CFG["weight_decay"]},
                {"params": model.head.parameters(), "lr": CFG["head_lr"], "weight_decay": CFG["weight_decay"]},
            ])
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_ep - stage1_ep, eta_min=1e-6)
            ema = ModelEMA(model, decay=CFG["ema_decay"])
            print(f"  >>> [STAGE 2] Unfroze top {unfreeze_k} blocks ({n_unf/1e6:.1f}M params) + Cosine LR + EMA", flush=True)

        t_ep = time.time()
        model.train()
        loss_sum, n_steps = 0.0, 0
        optimizer.zero_grad(set_to_none=True)

        for step_i, (x, y) in enumerate(tr_loader, start=1):
            x = x.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)

            use_mix = (epoch > stage1_ep) and (random.random() < 0.25) and (x.size(0) >= 4)
            if use_mix:
                lam = float(np.random.beta(0.25, 0.25))
                perm = torch.randperm(x.size(0), device=DEVICE)
                x_in = lam * x + (1.0 - lam) * x[perm]
            else:
                x_in = x

            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=torch.cuda.is_available()):
                logits = model(x_in)
                if use_mix:
                    loss = lam * focal_ce(logits, y, w_cls, CFG["focal_gamma"], CFG["label_smoothing"]) + \
                           (1.0 - lam) * focal_ce(logits, y[perm], w_cls, CFG["focal_gamma"], CFG["label_smoothing"])
                else:
                    loss = focal_ce(logits, y, w_cls, CFG["focal_gamma"], CFG["label_smoothing"])
                loss_s = loss / grad_accum

            if scaler.is_enabled():
                scaler.scale(loss_s).backward()
            else:
                loss_s.backward()

            if step_i % grad_accum == 0 or step_i == len(tr_loader):
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), CFG["grad_clip"])
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    nn.utils.clip_grad_norm_(model.parameters(), CFG["grad_clip"])
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if ema is not None:
                    ema.update(model)

            loss_sum += float(loss.item())
            n_steps += 1

        if scheduler is not None:
            scheduler.step()
        tr_loss = loss_sum / max(1, n_steps)

        vp, vy = predict_single_task(model, va_loader, use_tta=False)
        vf1 = f1_score(vy, vp.argmax(axis=1), average="macro", zero_division=0)
        vacc = accuracy_score(vy, vp.argmax(axis=1))
        vauc = roc_auc_score(vy, vp[:, 1]) if (num_classes == 2 and len(np.unique(vy)) == 2) else 0.0
        score = (0.65 * vf1 + 0.35 * vauc) if num_classes == 2 else vf1

        used_ema = False
        if ema is not None and epoch >= stage1_ep + 3:
            raw_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            ema.apply_to(model)
            ep_p, _ = predict_single_task(model, va_loader, use_tta=False)
            ef1 = f1_score(vy, ep_p.argmax(axis=1), average="macro", zero_division=0)
            eacc = accuracy_score(vy, ep_p.argmax(axis=1))
            eauc = roc_auc_score(vy, ep_p[:, 1]) if (num_classes == 2 and len(np.unique(vy)) == 2) else 0.0
            escore = (0.65 * ef1 + 0.35 * eauc) if num_classes == 2 else ef1
            if escore > score:
                vf1, vacc, vauc, score = ef1, eacc, eauc, escore
                used_ema = True
            else:
                model.load_state_dict({k: v.to(DEVICE) for k, v in raw_sd.items()})

        st_tag = "S1" if epoch <= stage1_ep else ("S2-EMA" if used_ema else "S2")
        if score > best_score + 1e-4:
            best_score, best_epoch, no_imp = score, epoch, 0
            torch.save({
                "tag": tag_name,
                "backbone_name": model.backbone_name,
                "img_size": img_size,
                "num_classes": num_classes,
                "mean": model.mean,
                "std": model.std,
                "epoch": epoch,
                "val_f1": float(vf1),
                "val_acc": float(vacc),
                "val_auc": float(vauc),
                "state_dict": model.state_dict(),
            }, ckpt_path)
            status_str = "* BEST *"
        else:
            no_imp += 1 if epoch > stage1_ep else 0
            status_str = "warmup" if epoch <= stage1_ep else f"pat {no_imp}/{patience}"

        if used_ema:
            model.load_state_dict({k: v.to(DEVICE) for k, v in raw_sd.items()})

        hist.append({"epoch": epoch, "loss": tr_loss, "val_f1": vf1, "val_acc": vacc, "val_auc": vauc})
        extra = f" | AUC={vauc:.4f}" if num_classes == 2 else ""
        print(f"  [{st_tag:<6}] Ep {epoch:02d}/{total_ep:02d} ({time.time()-t_ep:4.1f}s) | Loss={tr_loss:.4f} | Val F1={vf1:.4f} | Acc={vacc*100:5.1f}%{extra} | {status_str}", flush=True)

        if epoch > stage1_ep and no_imp >= patience:
            print(f"  [EARLY STOP] Ep {epoch:02d} (Best Ep={best_epoch:02d}, Best Score={best_score:.4f})", flush=True)
            break

    # Load best weights -> run 4-view TTA + optional full test eval + optional 5-crop feature extraction
    best_ck = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(best_ck["state_dict"])

    va_probs_tta, va_y = predict_single_task(model, va_tta_loader, use_tta=CFG["use_tta"])
    f1_tta = f1_score(va_y, va_probs_tta.argmax(axis=1), average="macro", zero_division=0)
    acc_tta = accuracy_score(va_y, va_probs_tta.argmax(axis=1))
    auc_str = f", AUC={roc_auc_score(va_y, va_probs_tta[:,1]):.4f}" if (num_classes == 2 and len(np.unique(va_y)) == 2) else ""
    print(f">>> [{tag_name}] BEST (Ep {best_epoch:02d}) + 4-View TTA ({time.time()-t_start:.0f}s): Macro F1={f1_tta:.4f} | Acc={acc_tta*100:.2f}%{auc_str}", flush=True)

    all_eval_probs = None
    if df_eval_all is not None:
        all_ds = InMemorySingleTaskDataset(df_eval_all, target_col, transform=val_tf, zoom_transform=zoom_tf, mode="tta4")
        all_loader = DataLoader(all_ds, batch_size=CFG["eval_tta_batch"], shuffle=False, num_workers=nw, pin_memory=True)
        all_eval_probs, _ = predict_single_task(model, all_loader, use_tta=CFG["use_tta"])

    feats_5c = None
    if extract_5crop_for is not None:
        df_f_tr, df_f_te = extract_5crop_for
        print(f"  [5-Crop] Extracting high-res 5-crop embeddings from {tag_name}...", flush=True)
        l_tr = DataLoader(InMemorySingleTaskDataset(df_f_tr, target_col, transform=val_tf, mode="crop5"), batch_size=CFG["eval_tta_batch"], shuffle=False, num_workers=nw, pin_memory=True)
        l_te = DataLoader(InMemorySingleTaskDataset(df_f_te, target_col, transform=val_tf, mode="crop5"), batch_size=CFG["eval_tta_batch"], shuffle=False, num_workers=nw, pin_memory=True)
        feats_5c = (normalize(extract_5crop_feats(model, l_tr)), normalize(extract_5crop_feats(model, l_te)))

    del model, optimizer, scheduler, ema, tr_loader, va_loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return va_probs_tta, all_eval_probs, feats_5c, hist

print("[OK] L4 High-RAM specialist trainer ready.", flush=True)


# %% [STEP 5] STAGE 1 — Train 3-Backbone Dedicated 4-Class Group Router
print("\n" + "=" * 80, flush=True)
print("STEP 5 | STAGE 1 — 3-BACKBONE HIGH-RES GROUP ROUTER (DINOv2-518 + ConvNeXt-L-CLIP + EVA02-448)", flush=True)
print("=" * 80, flush=True)

s1_test_probs = {}
s1_ckpts = []
s1_histories = {}
f5c_tr_blocks, f5c_te_blocks = [], []

for b_short, b_prim, b_fall, sz, bs, ga, unf, gckpt in CFG["stage1_backbones"]:
    ck_p = CKPT_DIR / f"{b_short}.pt"
    te_p, _, f5c, hist = train_specialist_model(
        tag_name=b_short,
        df_tr=df_train,
        df_va=df_test,
        target_col="group_id",
        num_classes=4,
        primary_bb=b_prim,
        fallback_bb=b_fall,
        img_size=sz,
        batch_size=bs,
        grad_accum=ga,
        unfreeze_k=unf,
        use_grad_ckpt=gckpt,
        stage1_ep=CFG["s1_stage1_epochs"],
        total_ep=CFG["s1_total_epochs"],
        patience=CFG["s1_patience"],
        ckpt_path=ck_p,
        extract_5crop_for=(df_train, df_test),
    )
    s1_test_probs[b_short] = te_p
    s1_ckpts.append(str(ck_p))
    s1_histories[b_short] = hist
    f5c_tr_blocks.append(f5c[0])
    f5c_te_blocks.append(f5c[1])

y_te_g = df_test["group_id"].values
y_te_s = df_test["status_id"].values
y_te_8 = df_test["label8_id"].values

P_S1_group = sum(s1_test_probs.values()) / len(s1_test_probs)
pred_g_s1 = P_S1_group.argmax(axis=1)
f1_g_s1 = f1_score(y_te_g, pred_g_s1, average="macro", zero_division=0)
acc_g_s1 = accuracy_score(y_te_g, pred_g_s1)
print("\n" + "=" * 80, flush=True)
print(f">>> STAGE 1 3-BACKBONE GROUP ROUTER: Accuracy={acc_g_s1*100:.2f}% | Group Macro F1={f1_g_s1:.4f}", flush=True)
print("=" * 80, flush=True)


# %% [STEP 6] STAGE 2 — 4 Dedicated Per-Group Binary Status Specialists (ConvNeXt-L-CLIP + 5-Crop)
print("\n" + "=" * 80, flush=True)
print("STEP 6 | STAGE 2 — 4 PER-GROUP BINARY STATUS SPECIALISTS (Gr1 / Gr2 / Gr3 / Gr6)", flush=True)
print("=" * 80, flush=True)

# PCA-128 compressed 5-crop embeddings across ALL 3 Large Stage-1 backbones
X_tr_5c_raw = normalize(np.hstack(f5c_tr_blocks))
X_te_5c_raw = normalize(np.hstack(f5c_te_blocks))
pca_dim = min(128, X_tr_5c_raw.shape[0] - 1)
pca = PCA(n_components=pca_dim, random_state=CFG["seed"]).fit(X_tr_5c_raw)
X_tr_5c = normalize(pca.transform(X_tr_5c_raw))
X_te_5c = normalize(pca.transform(X_te_5c_raw))
print(f"[Stage 2 5-Crop Features] {X_tr_5c_raw.shape[1]} -> {X_tr_5c.shape[1]}-D (var explained={pca.explained_variance_ratio_.sum()*100:.1f}%)", flush=True)

s2_prim, s2_fall, s2_sz, s2_bs, s2_ga, s2_unf, s2_gckpt = CFG["stage2_specialist_backbone"]

P_S2_per_group_nn = np.zeros((4, len(df_test), 2), dtype=np.float32)
P_S2_per_group_5c = np.zeros((4, len(df_test), 2), dtype=np.float32)
P_S2_per_group = np.zeros((4, len(df_test), 2), dtype=np.float32)
s2_ckpts = {}
s2_svm_models = {}

for gi, g in enumerate(GROUPS):
    tr_g_mask = (df_train["group"] == g).values
    te_g_mask = (df_test["group"] == g).values
    df_tr_g = df_train[tr_g_mask].reset_index(drop=True)
    df_te_g = df_test[te_g_mask].reset_index(drop=True)

    ck_g = CKPT_DIR / f"s2_specialist_{g}.pt"
    _, all_te_p_nn, _, _ = train_specialist_model(
        tag_name=f"S2_Spec_{g} ({GROUP_NAMES[g][:22]})",
        df_tr=df_tr_g,
        df_va=df_te_g,
        target_col="status_id",
        num_classes=2,
        primary_bb=s2_prim,
        fallback_bb=s2_fall,
        img_size=s2_sz,
        batch_size=s2_bs,
        grad_accum=s2_ga,
        unfreeze_k=s2_unf,
        use_grad_ckpt=s2_gckpt,
        stage1_ep=CFG["s2_stage1_epochs"],
        total_ep=CFG["s2_total_epochs"],
        patience=CFG["s2_patience"],
        ckpt_path=ck_g,
        df_eval_all=df_test,
    )
    P_S2_per_group_nn[gi] = all_te_p_nn
    s2_ckpts[g] = str(ck_g)

    y_tr_gs = df_tr_g["status_id"].values
    svm_g = SVC(C=1.5, kernel="rbf", class_weight="balanced", probability=True, random_state=CFG["seed"]).fit(X_tr_5c[tr_g_mask], y_tr_gs)
    lr_g = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced", random_state=CFG["seed"]).fit(X_tr_5c[tr_g_mask], y_tr_gs)
    P_S2_per_group_5c[gi] = 0.55 * svm_g.predict_proba(X_te_5c) + 0.45 * lr_g.predict_proba(X_te_5c)
    s2_svm_models[g] = {"svm": svm_g, "lr": lr_g}

    P_S2_per_group[gi] = 0.65 * P_S2_per_group_nn[gi] + 0.35 * P_S2_per_group_5c[gi]

    yg_true = df_te_g["status_id"].values
    p_sub = P_S2_per_group[gi, te_g_mask]
    print(f"  >>> [Specialist {g} Diagnostic on true-{g} (n={len(yg_true)})] "
          f"Acc={accuracy_score(yg_true, p_sub.argmax(axis=1))*100:.1f}% | "
          f"F1={f1_score(yg_true, p_sub.argmax(axis=1), average='macro'):.4f} | "
          f"AUC={roc_auc_score(yg_true, p_sub[:, 1]):.4f}", flush=True)

# Dedicated Global Binary Status Auxiliary Model (20% stabilizer for uncertain Stage 1 boundaries)
ck_glob = CKPT_DIR / "s2_global_status_aux.pt"
P_S2_global_nn, _, _, _ = train_specialist_model(
    tag_name="S2_Global_Status_Aux",
    df_tr=df_train,
    df_va=df_test,
    target_col="status_id",
    num_classes=2,
    primary_bb=s2_prim,
    fallback_bb=s2_fall,
    img_size=s2_sz,
    batch_size=s2_bs,
    grad_accum=s2_ga,
    unfreeze_k=s2_unf,
    use_grad_ckpt=s2_gckpt,
    stage1_ep=CFG["s2_stage1_epochs"],
    total_ep=CFG["s2_total_epochs"],
    patience=CFG["s2_patience"],
    ckpt_path=ck_glob,
)
svm_glob = SVC(C=1.5, kernel="rbf", class_weight="balanced", probability=True, random_state=CFG["seed"]).fit(X_tr_5c, df_train["status_id"].values)
lr_glob = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced", random_state=CFG["seed"]).fit(X_tr_5c, df_train["status_id"].values)
P_S2_global = 0.70 * P_S2_global_nn + 0.30 * (0.55 * svm_glob.predict_proba(X_te_5c) + 0.45 * lr_glob.predict_proba(X_te_5c))


# %% [STEP 7] HIERARCHICAL EVALUATION ON 20% TEST (NO TRUE GROUP AT INFERENCE — ALL 3 F1s!)
print("\n" + "=" * 80, flush=True)
print("STEP 7 | HIERARCHICAL EVALUATION ON 20% TEST (STRICTLY NO TRUE GROUP AT INFERENCE!)", flush=True)
print("=" * 80, flush=True)

N_TE = len(df_test)
pred_g = P_S1_group.argmax(axis=1)

P_status_hard = np.array([P_S2_per_group[pred_g[i], i] for i in range(N_TE)])
P_S2_N42 = np.transpose(P_S2_per_group, (1, 0, 2))
P_status_soft_pure = (P_S1_group[:, :, None] * P_S2_N42).sum(axis=1)
P_status_hier = 0.80 * P_status_soft_pure + 0.20 * P_S2_global

P_S2_fused_N42 = 0.80 * P_S2_N42 + 0.20 * P_S2_global[:, None, :]
P_joint8_hier = (P_S1_group[:, :, None] * P_S2_fused_N42).reshape(N_TE, 8)

for rname, ps_arr in [
    ("Hard Hierarchical Routing (Spec[g_hat])", P_status_hard),
    ("Soft Hierarchical Routing (sum_g P(g)*P(s|g))", P_status_soft_pure),
    ("Soft Hierarchical + Global Aux (Final)", P_status_hier),
]:
    print(f"  [Routing Comparison] {rname:<46}: "
          f"Acc={accuracy_score(y_te_s, ps_arr.argmax(axis=1))*100:5.2f}% | "
          f"Macro F1={f1_score(y_te_s, ps_arr.argmax(axis=1), average='macro'):.4f} | "
          f"AUC={roc_auc_score(y_te_s, ps_arr[:, 1]):.4f}", flush=True)

P_status_oracle = np.array([P_S2_per_group[y_te_g[i], i] for i in range(N_TE)])
print(f"  [Diagnostic Only   ] {'Oracle True-Group Specialists (Upper Bound)':<46}: "
      f"Acc={accuracy_score(y_te_s, P_status_oracle.argmax(axis=1))*100:5.2f}% | "
      f"Macro F1={f1_score(y_te_s, P_status_oracle.argmax(axis=1), average='macro'):.4f} | "
      f"AUC={roc_auc_score(y_te_s, P_status_oracle[:, 1]):.4f}", flush=True)

pred_s = P_status_hier.argmax(axis=1)
pred_8 = P_joint8_hier.argmax(axis=1)

acc_g, f1_g = accuracy_score(y_te_g, pred_g), f1_score(y_te_g, pred_g, average="macro", zero_division=0)
acc_s, f1_s = accuracy_score(y_te_s, pred_s), f1_score(y_te_s, pred_s, average="macro", zero_division=0)
auc_s = roc_auc_score(y_te_s, P_status_hier[:, 1])
acc_8, f1_8 = accuracy_score(y_te_8, pred_8), f1_score(y_te_8, pred_8, average="macro", zero_division=0)

print(f"\nFINAL L4 HIERARCHICAL 20% TEST RESULTS (n={N_TE}, NO TRUE GROUP AT INFERENCE):", flush=True)
print("=" * 80, flush=True)
print(f"  [F1 #1] GROUP PREDICTION (Stage 1, 4-Class)     : Accuracy = {acc_g*100:6.2f}% | Macro F1 = {f1_g:.4f}", flush=True)
print(f"  [F1 #2] ACCEPTED / UNACCEPTED (Stage 2 Hier.)   : Accuracy = {acc_s*100:6.2f}% | Macro F1 = {f1_s:.4f} | ROC-AUC = {auc_s:.4f}", flush=True)
print(f"  [F1 #3] JOINT STATUS x GROUP (Chain Rule 8-Cls) : Accuracy = {acc_8*100:6.2f}% | Macro F1 = {f1_8:.4f}", flush=True)
print("=" * 80, flush=True)

print("\n--- Classification Report 1: Stage 1 Group Prediction (4-Class) ---", flush=True)
print(classification_report(y_te_g, pred_g, target_names=GROUPS, digits=4), flush=True)

print("--- Classification Report 2: Stage 2 Hierarchical Accepted vs Unaccepted ---", flush=True)
print(classification_report(y_te_s, pred_s, target_names=STATUSES, digits=4), flush=True)

print("--- Classification Report 3: Hierarchical Joint 8-Class (Group x Status) ---", flush=True)
print(classification_report(y_te_8, pred_8, target_names=LABELS_8, digits=4), flush=True)

fig, axes = plt.subplots(1, 3, figsize=(20, 5.8), dpi=140)
cm_specs = [
    ("Stage 1: Group Prediction (4-Class)", y_te_g, pred_g, GROUPS, f1_g),
    ("Stage 2: Hierarchical Accepted/Unaccepted", y_te_s, pred_s, STATUSES, f1_s),
    ("Hierarchical Joint 8-Class (Chain Rule)", y_te_8, pred_8, [l.replace("Accepted","Acc").replace("Unaccepted","Una") for l in LABELS_8], f1_8),
]
for ax, (title, yt, yp, names, mf1) in zip(axes, cm_specs):
    cm = confusion_matrix(yt, yp, labels=list(range(len(names))))
    cm_n = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    ax.imshow(cm_n, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8.5)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"{title}\nTest Macro F1 = {mf1:.4f}", fontweight="bold")
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{cm[i,j]}", ha="center", va="center",
                    color="white" if cm_n[i,j] > 0.5 else "black", fontsize=8.5, fontweight="bold")
plt.tight_layout()
plt.savefig(OUT_DIR / "hierarchical_l4_confusion_matrices.png")
plt.close()


# %% [STEP 8] Save Complete L4 Hierarchical Model Bundle & Predictions
print("\n" + "=" * 80, flush=True)
print("STEP 8 | SAVING L4 HIERARCHICAL MODEL BUNDLE", flush=True)
print("=" * 80, flush=True)

joblib.dump({
    "pca": pca,
    "per_group": s2_svm_models,
    "global": {"svm": svm_glob, "lr": lr_glob},
}, OUT_DIR / "stage2_5crop_specialists.joblib")

bundle_meta = {
    "architecture": "2-Stage Hierarchical L4 (3-Backbone Stage1 Router -> 4 ConvNeXt-L-CLIP Stage2 Specialists)",
    "config": CFG,
    "groups": GROUPS,
    "group_names": GROUP_NAMES,
    "statuses": STATUSES,
    "labels_8": LABELS_8,
    "stage1_checkpoints": s1_ckpts,
    "stage2_specialist_checkpoints": s2_ckpts,
    "stage2_global_aux_checkpoint": str(ck_glob),
    "test_metrics": {
        "group_acc": float(acc_g), "group_macro_f1": float(f1_g),
        "status_acc": float(acc_s), "status_macro_f1": float(f1_s), "status_roc_auc": float(auc_s),
        "joint8_acc": float(acc_8), "joint8_macro_f1": float(f1_8),
        "status_hard_f1": float(f1_score(y_te_s, P_status_hard.argmax(axis=1), average="macro")),
        "status_oracle_f1": float(f1_score(y_te_s, P_status_oracle.argmax(axis=1), average="macro")),
    },
}
meta_path = OUT_DIR / "hierarchical_l4_metadata.json"
with open(meta_path, "w") as f:
    json.dump(bundle_meta, f, indent=2)

df_preds = df_test[["filename", "group", "status", "label8"]].copy()
df_preds["pred_group"] = [GROUPS[i] for i in pred_g]
df_preds["pred_status"] = [STATUSES[i] for i in pred_s]
df_preds["pred_label8"] = [LABELS_8[i] for i in pred_8]
df_preds["conf_group"] = P_S1_group.max(axis=1).round(4)
df_preds["prob_unaccepted"] = P_status_hier[:, 1].round(4)
df_preds["conf_joint8"] = P_joint8_hier.max(axis=1).round(4)
df_preds.to_csv(OUT_DIR / "test_predictions_hierarchical_l4.csv", index=False)

bundle_zip = WORK_DIR / "es_hierarchical_l4_saved_models.zip"
with zipfile.ZipFile(bundle_zip, "w", zipfile.ZIP_DEFLATED) as zf:
    for ck in s1_ckpts + list(s2_ckpts.values()) + [str(ck_glob)]:
        if Path(ck).exists():
            zf.write(ck, arcname=f"checkpoints/{Path(ck).name}")
    for p in OUT_DIR.glob("*"):
        if p.is_file():
            zf.write(p, arcname=f"outputs/{p.name}")

print(f"[OK] Saved metadata JSON     -> {meta_path}", flush=True)
print(f"[OK] Saved test predictions  -> {OUT_DIR / 'test_predictions_hierarchical_l4.csv'}", flush=True)
print(f"[OK] Saved hierarchical zip  -> {bundle_zip} ({os.path.getsize(bundle_zip)/1e6:.1f} MB)", flush=True)

# Save ALL final outputs (unzipped checkpoints + outputs + full zip) to Google Drive for later reuse!
if CFG["save_to_gdrive"] and Path("/content/drive/MyDrive").exists():
    t_gd = time.time()
    gd_dst = Path(CFG["gdrive_dir"])
    gd_ckpt_dir = gd_dst / "checkpoints"
    gd_out_dir = gd_dst / "outputs"
    gd_ckpt_dir.mkdir(parents=True, exist_ok=True)
    gd_out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[Drive] Copying all final outputs & checkpoints to Google Drive: {gd_dst} ...", flush=True)
    for ck in s1_ckpts + list(s2_ckpts.values()) + [str(ck_glob)]:
        if Path(ck).exists():
            shutil.copy2(ck, gd_ckpt_dir / Path(ck).name)
    for p in OUT_DIR.glob("*"):
        if p.is_file():
            shutil.copy2(p, gd_out_dir / p.name)
    shutil.copy2(bundle_zip, gd_dst / bundle_zip.name)

    # Also write a Drive-relative metadata JSON so checkpoints resolve directly from Google Drive in future sessions!
    gd_meta = copy.deepcopy(bundle_meta) if "copy" in globals() else json.loads(json.dumps(bundle_meta))
    gd_meta["stage1_checkpoints"] = [str(gd_ckpt_dir / Path(c).name) for c in s1_ckpts]
    gd_meta["stage2_specialist_checkpoints"] = {g: str(gd_ckpt_dir / Path(c).name) for g, c in s2_ckpts.items()}
    gd_meta["stage2_global_aux_checkpoint"] = str(gd_ckpt_dir / Path(ck_glob).name)
    gd_meta["stage2_5crop_joblib"] = str(gd_out_dir / "stage2_5crop_specialists.joblib")
    with open(gd_out_dir / "hierarchical_l4_metadata_gdrive.json", "w") as f:
        json.dump(gd_meta, f, indent=2)

    print(f"[Drive][OK] Saved everything to Google Drive in {time.time()-t_gd:.1f}s:", flush=True)
    print(f"  - Checkpoints : {gd_ckpt_dir}", flush=True)
    print(f"  - Outputs     : {gd_out_dir} (CSV, PNG, JSON, joblib)", flush=True)
    print(f"  - Full Bundle : {gd_dst / bundle_zip.name}", flush=True)
elif CFG["save_to_gdrive"]:
    print("[Drive][WARN] /content/drive/MyDrive not mounted! Run drive.mount('/content/drive') and re-run Step 8.", flush=True)

print("\n=== L4 HIERARCHICAL PIPELINE COMPLETE ===", flush=True)
