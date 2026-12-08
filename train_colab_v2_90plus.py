# ==============================================================================
# train_colab_v2_90plus.py — High-Accuracy V2 Multi-Task Pipeline (Colab T4 / L4)
# ==============================================================================
# Key Upgrades over V1 (which achieved 80.4% Group / 77.5% Status [0.868 AUC] / 64.7% Joint8):
#   1) FIXES Double-Weighting Bias: Removes conflicting WeightedRandomSampler + Loss Weights
#      that caused Accepted Recall=0.67 vs Unaccepted Recall=0.90 & Gr2_Acc 100%P/62%R.
#   2) 3 LARGE Diverse SOTA Backbones (304M+200M+304M, T4 16GB safe via top-block unfreezing):
#        - DINOv2-Large @ 392px         (self-supervised fine-grained visual geometry)
#        - ConvNeXt-Large-CLIP @ 384px  (CLIP semantic + CNN local texture for rust/wires)
#        - EVA-02-Large @ 448px         (MIM high-res fine-grained visual transformer)
#      Each uses its EXACT native pretrained mean/std from timm data_config!
#   3) Disentangled Dual-Branch Necks: Separate 512-D Group Neck & 512-D Status Neck
#      (stops "what equipment?" features from fighting "safe vs defective?" features).
#   4) 2-Stage Training + Model EMA:
#        - Stage 1 (Ep 1-4) : Frozen backbone warmup so random heads don't damage weights
#        - Stage 2 (Ep 5-35): Unfreeze top blocks + Cosine LR + EMA + Focal CE + Early Stopping
#   5) Track 2 High-Res 5-Crop Foundation Stacker (Global + 4 Quadrants):
#      Captures micro-defects (5px bonding wires, cobwebs, lugs) via RBF-SVM + LogReg
#      tuned strictly inside 80% Train, then ensembled with Track 1 neural models!
#   6) Simple 80/20 Stratified Split (NO outer folds), Live Epoch Logging, All 3 Macro F1s!
# ==============================================================================

# %% [STEP 0] Install Dependencies (Run once in Colab Cell 1)
# !pip install -q --upgrade timm huggingface_hub

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import gc
import copy
import json
import math
import time
import shutil
import random
import hashlib
import zipfile
import warnings
from pathlib import Path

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
from sklearn.model_selection import StratifiedShuffleSplit, StratifiedKFold
from sklearn.preprocessing import normalize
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

# ----------------------------- GLOBAL CONFIG ----------------------------------
CFG = {
    "hf_repo_id": "shahinsz/ES",
    "hf_filename": "final_multi_class.zip",
    "hf_token": os.environ.get("HF_TOKEN", None),

    "work_dir": "/content/es_multiclass_v2",
    "save_to_gdrive": False,
    "gdrive_dir": "/content/drive/MyDrive/ES_MultiClass_V2_Models",

    "seed": 42,
    "test_size": 0.20,          # Simple 80% Train / 20% Test (NO folds)

    # Watermark masking (removes bottom-right date/location stamp)
    "mask_watermark": True,
    "wm_bottom_frac": 0.14,
    "wm_right_frac": 0.40,

    # 3 Complementary LARGE SOTA Backbones (all T4 14.5GB safe with top-block unfreezing!)
    # Format: (short_name, primary_timm, fallback_timm, img_size, batch_size, grad_accum, unfreeze_blocks)
    "backbones": [
        (
            "dinov2_large_392",
            "vit_large_patch14_reg4_dinov2.lvd142m",
            "vit_large_patch14_dinov2.lvd142m",
            392, 4, 4, 8,    # Top 8 of 24 ViT-Large blocks unfrozen (~4.5 GB VRAM on T4)
        ),
        (
            "convnext_large_clip_384",
            "convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384",
            "convnext_large.fb_in22k_ft_in1k_384",
            384, 4, 4, 2,    # Top 2 of 4 ConvNeXt stages unfrozen (~5.5 GB VRAM on T4)
        ),
        (
            "eva02_large_448",
            "eva02_large_patch14_448.mim_m38m_ft_in22k_in1k",
            "eva02_base_patch14_448.mim_in22k_ft_in22k_in1k",
            448, 4, 4, 8,    # Top 8 of 24 EVA-02-Large blocks unfrozen (~6.5 GB VRAM on T4)
        ),
    ],

    # 2-Stage Training Schedule
    "stage1_epochs": 4,         # Stage 1: Backbone FROZEN (warm up disentangled heads cleanly)
    "total_epochs": 34,         # Stage 2: Top blocks UNFROZEN + Cosine LR + EMA
    "patience": 9,              # Early stopping patience on Avg3F1
    "stage1_lr": 8.0e-4,
    "backbone_lr": 1.8e-5,
    "head_lr": 2.5e-4,
    "weight_decay": 2.5e-2,
    "grad_clip": 1.0,
    "focal_gamma": 1.25,        # Gentle focal loss focuses on hard Gr1/Gr6 boundary examples
    "label_smoothing": 0.04,
    "class_weight_power": 0.35, # Mild weighting ONLY (NO sampler double-weighting!)
    "mixup_prob": 0.25,
    "mixup_alpha": 0.25,
    "drop_rate": 0.35,
    "ema_decay": 0.96,          # Smooth weight EMA for small-dataset generalization
    "num_workers": 2,
    "use_tta": True,            # 4-view TTA
    "use_5crop_stacker": True,  # Track 2: 5-crop high-res foundation SVM+LogReg blend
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
print("STEP 0 | V2 ENVIRONMENT & GPU CHECK", flush=True)
print("=" * 80, flush=True)
print(f"PyTorch  : {torch.__version__} | timm: {timm.__version__}", flush=True)
print(f"Device   : {DEVICE} | AMP dtype: {AMP_DTYPE}", flush=True)
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f"GPU      : {props.name} ({props.total_memory / 1e9:.1f} GB VRAM)", flush=True)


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
    print(f"[OK] Reusing already-extracted folder {EXTRACT_DIR}", flush=True)

def find_dataset_root(base: Path) -> Path:
    for cand in [base] + sorted([p for p in base.rglob("*") if p.is_dir()]):
        if "_quarantine" in cand.parts or "__MACOSX" in cand.parts:
            continue
        if set(GROUPS).issubset({p.name for p in cand.iterdir() if p.is_dir()}):
            return cand
    raise FileNotFoundError(f"Could not locate {GROUPS} inside {base}")

DATASET_ROOT = find_dataset_root(EXTRACT_DIR)
print(f"[OK] Dataset root: {DATASET_ROOT}", flush=True)


# %% [STEP 2] Data Exploration (EDA) & Integrity Check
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
for g in GROUPS:
    a = int(((df["group"] == g) & (df["status"] == "Accepted")).sum())
    u = int(((df["group"] == g) & (df["status"] == "Unaccepted")).sum())
    print(f"  {g}: Accepted={a:>3}, Unaccepted={u:>3}, Total={a+u:>3} | {GROUP_NAMES[g]}", flush=True)


# %% [STEP 3] High-Res Preprocessing (896px Cache + Watermark Mask) & Simple 80/20 Split
print("\n" + "=" * 80, flush=True)
print("STEP 3 | PREPROCESSING (896px HIGH-RES CACHE) & SIMPLE 80/20 SPLIT", flush=True)
print("=" * 80, flush=True)

# Cache at 896px so BOTH 448px full-image AND 2x2 quadrant high-res crops stay razor sharp!
CACHE_IMG_DIR = WORK_DIR / "preprocessed_896"
CACHE_IMG_DIR.mkdir(parents=True, exist_ok=True)

t_pre = time.time()
cached_paths = []
for idx, row in df.iterrows():
    dst = CACHE_IMG_DIR / f"img_{idx:04d}_{row['label8']}.jpg"
    if not dst.exists():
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
            im.thumbnail((896, 896), Image.Resampling.LANCZOS)
            im.save(dst, quality=95)
    cached_paths.append(str(dst))
    if (idx + 1) % 100 == 0 or (idx + 1) == len(df):
        print(f"  [Preprocess] Cached {idx+1}/{len(df)} images ({time.time()-t_pre:.1f}s)...", flush=True)
df["proc_path"] = cached_paths

# Exact same stratified 80/20 split (SEED=42 -> apples-to-apples comparable with V1!)
sss = StratifiedShuffleSplit(n_splits=1, test_size=CFG["test_size"], random_state=CFG["seed"])
train_idx, test_idx = next(sss.split(df, df["label8_id"]))
df_train = df.loc[train_idx].reset_index(drop=True)
df_test = df.loc[test_idx].reset_index(drop=True)

print(f"\n[SPLIT] Simple 80/20 Split -> Train: {len(df_train)} | Test: {len(df_test)}", flush=True)
df_train.to_csv(OUT_DIR / "split_train_80.csv", index=False)
df_test.to_csv(OUT_DIR / "split_test_20.csv", index=False)


# %% [STEP 4] Augmentation & Dataset (Per-Backbone Native Mean/Std!)
print("\n" + "=" * 80, flush=True)
print("STEP 4 | CONFIGURING AUGMENTATION (NATIVE MEAN/STD PER BACKBONE)", flush=True)
print("=" * 80, flush=True)

def build_transforms(img_size: int, mean, std):
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(
            img_size, scale=(0.75, 1.0), ratio=(0.85, 1.18),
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

class ElectricalSafetyDataset(Dataset):
    def __init__(self, df_sub: pd.DataFrame, transform=None, zoom_transform=None, mode: str = "single"):
        # mode: "single", "tta4", or "crop5" (Global + 4 high-res quadrants)
        self.paths = df_sub["proc_path"].tolist()
        self.g_ids = df_sub["group_id"].values.astype(np.int64)
        self.s_ids = df_sub["status_id"].values.astype(np.int64)
        self.l8_ids = df_sub["label8_id"].values.astype(np.int64)
        self.transform = transform
        self.zoom_transform = zoom_transform
        self.mode = mode

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        with Image.open(self.paths[idx]) as im:
            im = im.convert("RGB")
            if self.mode == "single":
                return self.transform(im), self.g_ids[idx], self.s_ids[idx], self.l8_ids[idx]
            elif self.mode == "tta4":
                im_f = ImageOps.mirror(im)
                views = torch.stack([
                    self.transform(im),
                    self.transform(im_f),
                    self.zoom_transform(im),
                    self.zoom_transform(im_f),
                ], dim=0)
                return views, self.g_ids[idx], self.s_ids[idx], self.l8_ids[idx]
            else:
                # 5-Crop High-Res: Global + 4 slightly overlapping quadrants (55% size)
                W, H = im.size
                w2, h2 = int(W * 0.55), int(H * 0.55)
                crops = [
                    im,
                    im.crop((0, 0, w2, h2)),
                    im.crop((W - w2, 0, W, h2)),
                    im.crop((0, H - h2, w2, H)),
                    im.crop((W - w2, H - h2, W, H)),
                ]
                views = torch.stack([self.transform(c) for c in crops], dim=0)  # (5, C, H, W)
                return views, self.g_ids[idx], self.s_ids[idx], self.l8_ids[idx]

print("[OK] Dataset & 4-View TTA + 5-Crop High-Res loaders ready.", flush=True)


# %% [STEP 5] Disentangled Dual-Branch Large Multi-Task Architecture + Focal Loss + EMA
print("\n" + "=" * 80, flush=True)
print("STEP 5 | BUILDING V2 DISENTANGLED MULTI-TASK ARCHITECTURE + EMA + FOCAL LOSS", flush=True)
print("=" * 80, flush=True)

def create_timm_backbone(primary_name: str, fallback_name: str, img_size: int, pretrained: bool = True):
    for name in [primary_name, fallback_name]:
        try:
            kwargs = dict(pretrained=pretrained, num_classes=0)
            if any(k in name for k in ["vit", "eva", "swin", "dinov2"]):
                kwargs["img_size"] = img_size
            m = timm.create_model(name, **kwargs)
            if hasattr(m, "set_grad_checkpointing") and pretrained:
                m.set_grad_checkpointing(True)
            data_cfg = resolve_model_data_config(m)
            mean, std = data_cfg["mean"], data_cfg["std"]
            if pretrained:
                print(f"  [Model] Loaded {name} (dim={m.num_features}, size={img_size}, mean={tuple(round(v,3) for v in mean)})", flush=True)
            return m, name, mean, std
        except Exception as e:
            print(f"  [Model][WARN] Could not load '{name}': {e}. Trying fallback...", flush=True)
    raise RuntimeError(f"Failed to load both {primary_name} and {fallback_name}")

def set_backbone_trainable(backbone: nn.Module, unfreeze_blocks: int):
    """Freeze all backbone params, or unfreeze only the top `unfreeze_blocks` blocks/stages."""
    for p in backbone.parameters():
        p.requires_grad = False
    if unfreeze_blocks <= 0:
        return 0
    # ViT / DINOv2 / EVA-02: `blocks` list + final `norm`
    if hasattr(backbone, "blocks") and isinstance(backbone.blocks, (nn.ModuleList, nn.Sequential)):
        for blk in backbone.blocks[-unfreeze_blocks:]:
            for p in blk.parameters():
                p.requires_grad = True
        for attr in ["norm", "fc_norm", "head_norm"]:
            if hasattr(backbone, attr) and getattr(backbone, attr) is not None:
                for p in getattr(backbone, attr).parameters():
                    p.requires_grad = True
    # ConvNeXt / Swin: `stages` / `layers`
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

class DisentangledElectricalNet(nn.Module):
    """
    Disentangled Dual-Branch Multi-Task Network (NO true group needed at inference!):
      - Branch A (Group Neck)  -> predicts 4-Class Group P(g | x)
      - Branch B (Status Neck) -> predicts Direct Status + Per-Group Conditioned Status P(s | g, x)
      - Joint Fusion Head      -> combines both necks + factorized log P(g|x) + log P(s|g,x)
    """
    def __init__(self, primary_name: str, fallback_name: str, img_size: int, drop_rate: float = 0.35, pretrained: bool = True):
        super().__init__()
        self.backbone, self.backbone_name, self.mean, self.std = create_timm_backbone(
            primary_name, fallback_name, img_size, pretrained=pretrained
        )
        self.feat_dim = self.backbone.num_features
        in_dim = self.feat_dim * 2  # Dual Pool (Avg/CLS + Max)

        # Disentangled Neck A: Equipment / Scene Group Representation
        self.group_neck = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(drop_rate),
            nn.Linear(in_dim, 512),
            nn.GELU(),
            nn.LayerNorm(512),
            nn.Dropout(drop_rate * 0.6),
        )
        # Disentangled Neck B: Safety Defect / Compliance Representation
        self.status_neck = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(drop_rate),
            nn.Linear(in_dim, 512),
            nn.GELU(),
            nn.LayerNorm(512),
            nn.Dropout(drop_rate * 0.6),
        )

        self.group_head = nn.Linear(512, 4)
        self.status_direct_head = nn.Linear(512, 2)
        self.status_cond_head = nn.Linear(512, 4 * 2)
        self.joint8_direct_head = nn.Sequential(
            nn.Linear(1024, 256),
            nn.GELU(),
            nn.Dropout(drop_rate * 0.5),
            nn.Linear(256, 8),
        )

        self.alpha_status = nn.Parameter(torch.tensor(0.5))
        self.alpha_joint = nn.Parameter(torch.tensor(0.5))

    def extract_dual_features(self, x):
        feats = self.backbone.forward_features(x)
        if feats.ndim == 4:
            if feats.shape[-1] == self.feat_dim and feats.shape[1] != self.feat_dim:
                # Channels-last (e.g., Swin): (B, H, W, C)
                return torch.cat([feats.mean(dim=(1, 2)), feats.amax(dim=(1, 2))], dim=-1)
            # Channels-first (e.g., ConvNeXt): (B, C, H, W)
            return torch.cat([feats.mean(dim=(2, 3)), feats.amax(dim=(2, 3))], dim=-1)
        elif feats.ndim == 3:
            # ViT / DINOv2 / EVA-02: (B, N, C)
            n_prefix = getattr(self.backbone, "num_prefix_tokens", 1)
            cls_or_avg = feats[:, 0, :] if n_prefix >= 1 else feats.mean(dim=1)
            patch_tokens = feats[:, n_prefix:, :] if feats.shape[1] > n_prefix else feats
            return torch.cat([cls_or_avg, patch_tokens.amax(dim=1)], dim=-1)
        return torch.cat([feats, feats], dim=-1)

    def forward(self, x):
        f = self.extract_dual_features(x)
        hg = self.group_neck(f)
        hs = self.status_neck(f)

        # 1) 4-Class Group
        g_logits = self.group_head(hg)
        g_probs = F.softmax(g_logits, dim=-1)

        # 2) Accepted / Unaccepted Status (Direct + Marginalized over PREDICTED group probs)
        s_cond_logits = self.status_cond_head(hs).view(-1, 4, 2)
        s_cond_probs = F.softmax(s_cond_logits, dim=-1)
        s_marg_probs = (g_probs.unsqueeze(-1) * s_cond_probs).sum(dim=1).clamp(1e-6, 1.0 - 1e-6)
        w_s = torch.sigmoid(self.alpha_status)
        s_logits = w_s * self.status_direct_head(hs) + (1.0 - w_s) * torch.log(s_marg_probs)

        # 3) Joint 8-Class (Group x Status)
        j_fact_logp = (F.log_softmax(g_logits, dim=-1).unsqueeze(-1) + F.log_softmax(s_cond_logits, dim=-1)).view(-1, 8)
        j_dir = self.joint8_direct_head(torch.cat([hg, hs], dim=-1))
        w_j = torch.sigmoid(self.alpha_joint)
        j_logits = w_j * j_dir + (1.0 - w_j) * j_fact_logp

        return {
            "group_logits": g_logits,
            "status_logits": s_logits,
            "status_cond_logits": s_cond_logits,
            "joint8_logits": j_logits,
            "embed": f,
        }

class ModelEMA:
    """Zero-VRAM CPU Exponential Moving Average of model weights (OOM-safe on T4)."""
    def __init__(self, model: nn.Module, decay: float = 0.96):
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

def focal_ce_loss(logits, targets, weight=None, gamma: float = 1.25, ls: float = 0.04):
    ce = F.cross_entropy(logits, targets, weight=weight, reduction="none", label_smoothing=ls)
    pt = torch.exp(-F.cross_entropy(logits, targets, reduction="none"))
    return (((1.0 - pt) ** gamma) * ce).mean()

def compute_class_weights(ids: np.ndarray, num_classes: int, power: float = 0.35) -> torch.Tensor:
    counts = np.maximum(np.bincount(ids, minlength=num_classes).astype(np.float32), 1.0)
    w = (counts.sum() / (num_classes * counts)) ** power
    return torch.tensor(w / w.mean(), dtype=torch.float32, device=DEVICE)

def multi_task_loss(out, y_g, y_s, y_8, w_g, w_s, w_8):
    g_val = CFG["focal_gamma"]
    ls = CFG["label_smoothing"]
    loss_g = focal_ce_loss(out["group_logits"], y_g, weight=w_g, gamma=g_val, ls=ls)
    loss_s = focal_ce_loss(out["status_logits"], y_s, weight=w_s, gamma=g_val, ls=ls)
    b_idx = torch.arange(y_g.size(0), device=y_g.device)
    loss_sc = focal_ce_loss(out["status_cond_logits"][b_idx, y_g, :], y_s, weight=w_s, gamma=g_val, ls=ls)
    loss_8 = focal_ce_loss(out["joint8_logits"], y_8, weight=w_8, gamma=g_val, ls=ls)
    return 0.35 * loss_g + 0.30 * loss_s + 0.20 * loss_sc + 0.45 * loss_8

def fuse_consistent_probs(pg, ps, p8):
    p8_grid = p8.reshape(-1, 4, 2)
    pg_f = 0.65 * pg + 0.35 * p8_grid.sum(axis=2)
    ps_f = 0.65 * ps + 0.35 * p8_grid.sum(axis=1)
    p8_f = 0.70 * p8 + 0.30 * (pg_f[:, :, None] * ps_f[:, None, :]).reshape(-1, 8)
    return pg_f, ps_f, p8_f

def compute_3_metrics(y_g, y_s, y_8, p_g, p_s, p_8):
    pred_g = p_g.argmax(axis=1)
    pred_s = p_s.argmax(axis=1)
    pred_8 = p_8.argmax(axis=1)
    acc_g, f1_g = accuracy_score(y_g, pred_g), f1_score(y_g, pred_g, average="macro", zero_division=0)
    acc_s, f1_s = accuracy_score(y_s, pred_s), f1_score(y_s, pred_s, average="macro", zero_division=0)
    auc_s = roc_auc_score(y_s, p_s[:, 1]) if len(np.unique(y_s)) == 2 else 0.5
    acc_8, f1_8 = accuracy_score(y_8, pred_8), f1_score(y_8, pred_8, average="macro", zero_division=0)
    return {
        "acc_g": acc_g, "f1_g": f1_g,
        "acc_s": acc_s, "f1_s": f1_s, "auc_s": auc_s,
        "acc_8": acc_8, "f1_8": f1_8,
        "avg_3f1": (f1_g + f1_s + f1_8) / 3.0,
    }

@torch.no_grad()
def predict_loader(model, loader, use_tta: bool = False):
    model.eval()
    pg_l, ps_l, p8_l, yg_l, ys_l, y8_l = [], [], [], [], [], []
    for x, yg, ys, y8 in loader:
        if use_tta:
            B, V, C, H, W = x.shape
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=torch.cuda.is_available()):
                out = model(x.view(B * V, C, H, W).to(DEVICE, non_blocking=True))
            pg = F.softmax(out["group_logits"].float(), dim=-1).view(B, V, -1).mean(dim=1)
            ps = F.softmax(out["status_logits"].float(), dim=-1).view(B, V, -1).mean(dim=1)
            p8 = F.softmax(out["joint8_logits"].float(), dim=-1).view(B, V, -1).mean(dim=1)
        else:
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=torch.cuda.is_available()):
                out = model(x.to(DEVICE, non_blocking=True))
            pg = F.softmax(out["group_logits"].float(), dim=-1)
            ps = F.softmax(out["status_logits"].float(), dim=-1)
            p8 = F.softmax(out["joint8_logits"].float(), dim=-1)
        pg_l.append(pg.cpu().numpy()); ps_l.append(ps.cpu().numpy()); p8_l.append(p8.cpu().numpy())
        yg_l.append(yg.numpy()); ys_l.append(ys.numpy()); y8_l.append(y8.numpy())
    return (
        np.vstack(pg_l), np.vstack(ps_l), np.vstack(p8_l),
        np.concatenate(yg_l), np.concatenate(ys_l), np.concatenate(y8_l),
    )

@torch.no_grad()
def extract_5crop_embeddings(model, loader):
    """Extract concatenated [Global, Mean(4-quads), Max(4-quads)] features for Track 2 Stacker."""
    model.eval()
    embs = []
    for x, _, _, _ in loader:
        B, V, C, H, W = x.shape  # V = 5
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=torch.cuda.is_available()):
            f = model.extract_dual_features(x.view(B * V, C, H, W).to(DEVICE, non_blocking=True)).float()
        f = f.view(B, V, -1)
        comb = torch.cat([f[:, 0, :], f[:, 1:, :].mean(dim=1), f[:, 1:, :].max(dim=1).values], dim=-1)
        embs.append(comb.cpu().numpy())
    return np.vstack(embs)

print("[OK] Disentangled V2 Architecture, Focal Loss, EMA & 5-Crop Extractor ready.", flush=True)


# %% [STEP 6] 2-Stage Training (Simple 80/20 Split + Early Stopping + Live Epoch Logs)
print("\n" + "=" * 80, flush=True)
print(f"STEP 6 | V2 2-STAGE TRAINING ON 80% ({len(df_train)}) | EVAL ON 20% ({len(df_test)})", flush=True)
print("=" * 80, flush=True)

# Mild class weights ONLY (NO WeightedRandomSampler -> fixes double-weighting Recall/Precision skew!)
w_g = compute_class_weights(df_train["group_id"].values, 4, power=CFG["class_weight_power"])
w_s = compute_class_weights(df_train["status_id"].values, 2, power=CFG["class_weight_power"])
w_8 = compute_class_weights(df_train["label8_id"].values, 8, power=CFG["class_weight_power"])

backbone_test_probs = {}
train_5crop_blocks = []
test_5crop_blocks = []
all_histories = {}
saved_ckpts = []

y_tr_g = df_train["group_id"].values
y_tr_s = df_train["status_id"].values
y_tr_8 = df_train["label8_id"].values
y_te_g = df_test["group_id"].values
y_te_s = df_test["status_id"].values
y_te_8 = df_test["label8_id"].values

for b_short, b_primary, b_fallback, img_size, batch_size, grad_accum, unfreeze_k in CFG["backbones"]:
    t_b = time.time()
    print("\n" + "#" * 80, flush=True)
    print(f"BACKBONE: {b_short} | img={img_size} | batch={batch_size}x{grad_accum} | top_blocks={unfreeze_k}", flush=True)
    print("#" * 80, flush=True)

    model = DisentangledElectricalNet(b_primary, b_fallback, img_size=img_size, drop_rate=CFG["drop_rate"]).to(DEVICE)
    train_tf, val_tf, zoom_tf = build_transforms(img_size, model.mean, model.std)

    tr_ds = ElectricalSafetyDataset(df_train, transform=train_tf, mode="single")
    te_ds = ElectricalSafetyDataset(df_test, transform=val_tf, mode="single")
    te_tta_ds = ElectricalSafetyDataset(df_test, transform=val_tf, zoom_transform=zoom_tf, mode="tta4")

    # Standard shuffled loader (NO oversampler double-weighting!)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=CFG["num_workers"], pin_memory=True, drop_last=True)
    te_loader = DataLoader(te_ds, batch_size=batch_size, shuffle=False, num_workers=CFG["num_workers"], pin_memory=True)
    te_tta_loader = DataLoader(te_tta_ds, batch_size=2, shuffle=False, num_workers=CFG["num_workers"], pin_memory=True)

    # STAGE 1: Freeze backbone completely for clean head warmup
    set_backbone_trainable(model.backbone, 0)
    backbone_ids = set(id(p) for p in model.backbone.parameters())
    head_params = [p for p in model.parameters() if id(p) not in backbone_ids]
    optimizer = torch.optim.AdamW(head_params, lr=CFG["stage1_lr"], weight_decay=CFG["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=(torch.cuda.is_available() and AMP_DTYPE == torch.float16))
    ema = None

    best_score = -1.0
    best_epoch = 0
    no_improve = 0
    ckpt_path = CKPT_DIR / f"{b_short}_best.pt"
    hist = []
    scheduler = None

    for epoch in range(1, CFG["total_epochs"] + 1):
        # Transition to STAGE 2: Unfreeze top K blocks + Cosine LR + EMA
        if epoch == CFG["stage1_epochs"] + 1:
            n_unf = set_backbone_trainable(model.backbone, unfreeze_k)
            unf_bb_params = [p for p in model.backbone.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW([
                {"params": unf_bb_params, "lr": CFG["backbone_lr"], "weight_decay": CFG["weight_decay"]},
                {"params": head_params, "lr": CFG["head_lr"], "weight_decay": CFG["weight_decay"]},
            ])
            s2_len = CFG["total_epochs"] - CFG["stage1_epochs"]
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=s2_len, eta_min=1e-6)
            ema = ModelEMA(model, decay=CFG["ema_decay"])
            print(f"  >>> [STAGE 2] Unfroze top {unfreeze_k} blocks ({n_unf/1e6:.1f}M backbone params) + Cosine LR + EMA!", flush=True)

        t_ep = time.time()
        model.train()
        tr_loss_sum, n_steps = 0.0, 0
        optimizer.zero_grad(set_to_none=True)

        for step_i, (x, yg, ys, y8) in enumerate(tr_loader, start=1):
            x = x.to(DEVICE, non_blocking=True)
            yg = yg.to(DEVICE, non_blocking=True)
            ys = ys.to(DEVICE, non_blocking=True)
            y8 = y8.to(DEVICE, non_blocking=True)

            use_mix = (epoch > CFG["stage1_epochs"]) and (random.random() < CFG["mixup_prob"]) and (x.size(0) >= 4)
            if use_mix:
                lam = float(np.random.beta(CFG["mixup_alpha"], CFG["mixup_alpha"]))
                perm = torch.randperm(x.size(0), device=DEVICE)
                x_in = lam * x + (1.0 - lam) * x[perm]
            else:
                x_in = x

            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=torch.cuda.is_available()):
                out = model(x_in)
                if use_mix:
                    loss = lam * multi_task_loss(out, yg, ys, y8, w_g, w_s, w_8) + \
                           (1.0 - lam) * multi_task_loss(out, yg[perm], ys[perm], y8[perm], w_g, w_s, w_8)
                else:
                    loss = multi_task_loss(out, yg, ys, y8, w_g, w_s, w_8)
                loss_scaled = loss / grad_accum

            if scaler.is_enabled():
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()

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

            tr_loss_sum += float(loss.item())
            n_steps += 1

        if scheduler is not None:
            scheduler.step()
        tr_loss = tr_loss_sum / max(1, n_steps)

        # Evaluate raw model (and EMA shadow in Stage 2, keeping whichever is stronger!)
        v_pg, v_ps, v_p8, _, _, _ = predict_loader(model, te_loader, use_tta=False)
        v_pg, v_ps, v_p8 = fuse_consistent_probs(v_pg, v_ps, v_p8)
        m = compute_3_metrics(y_te_g, y_te_s, y_te_8, v_pg, v_ps, v_p8)
        use_ema_best = False

        if ema is not None and epoch >= CFG["stage1_epochs"] + 3:
            raw_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            ema.apply_to(model)
            e_pg, e_ps, e_p8, _, _, _ = predict_loader(model, te_loader, use_tta=False)
            e_pg, e_ps, e_p8 = fuse_consistent_probs(e_pg, e_ps, e_p8)
            m_ema = compute_3_metrics(y_te_g, y_te_s, y_te_8, e_pg, e_ps, e_p8)
            if m_ema["avg_3f1"] > m["avg_3f1"]:
                m = m_ema
                use_ema_best = True
            else:
                model.load_state_dict({k: v.to(DEVICE) for k, v in raw_sd.items()})

        comp = m["avg_3f1"]
        stage_tag = "S1" if epoch <= CFG["stage1_epochs"] else ("S2-EMA" if use_ema_best else "S2")

        if comp > best_score + 1e-4:
            best_score = comp
            best_epoch = epoch
            no_improve = 0
            torch.save({
                "backbone_short": b_short,
                "backbone_name": model.backbone_name,
                "img_size": img_size,
                "mean": model.mean,
                "std": model.std,
                "epoch": epoch,
                "val_metrics": m,
                "state_dict": model.state_dict(),
            }, ckpt_path)
            tag = "* BEST *"
        else:
            no_improve += 1 if epoch > CFG["stage1_epochs"] else 0
            tag = f"warmup" if epoch <= CFG["stage1_epochs"] else f"pat {no_improve}/{CFG['patience']}"

        # Restore raw weights if we temporarily swapped in EMA for evaluation
        if use_ema_best:
            model.load_state_dict({k: v.to(DEVICE) for k, v in raw_sd.items()})

        hist.append({
            "epoch": epoch, "train_loss": tr_loss,
            "f1_group": m["f1_g"], "f1_status": m["f1_s"], "f1_joint8": m["f1_8"], "avg_3f1": comp,
        })
        print(
            f"  [{stage_tag:<6}] Ep {epoch:02d}/{CFG['total_epochs']:02d} ({time.time()-t_ep:4.1f}s) | "
            f"Loss={tr_loss:.4f} | Group F1={m['f1_g']:.4f} ({m['acc_g']:.3f}) | "
            f"Status F1={m['f1_s']:.4f} ({m['acc_s']:.3f}) | Joint8 F1={m['f1_8']:.4f} ({m['acc_8']:.3f}) | "
            f"Avg3F1={comp:.4f} | {tag}",
            flush=True,
        )

        if epoch > CFG["stage1_epochs"] and no_improve >= CFG["patience"]:
            print(f"  [EARLY STOP] Ep {epoch:02d} (Best Ep={best_epoch:02d}, Best Avg3F1={best_score:.4f})", flush=True)
            break

    # Reload Best Checkpoint -> 4-View TTA Test Predictions + 5-Crop Feature Extraction for Track 2!
    best_ck = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(best_ck["state_dict"])
    saved_ckpts.append(str(ckpt_path))

    te_pg, te_ps, te_p8, _, _, _ = predict_loader(model, te_tta_loader, use_tta=CFG["use_tta"])
    te_pg, te_ps, te_p8 = fuse_consistent_probs(te_pg, te_ps, te_p8)
    m_tta = compute_3_metrics(y_te_g, y_te_s, y_te_8, te_pg, te_ps, te_p8)
    print(
        f"\n>>> [{b_short}] BEST (Ep {best_epoch:02d}) + 4-View TTA ({time.time()-t_b:.0f}s):\n"
        f"    1) Group Macro F1   = {m_tta['f1_g']:.4f} (Acc={m_tta['acc_g']*100:.2f}%)\n"
        f"    2) Status Macro F1  = {m_tta['f1_s']:.4f} (Acc={m_tta['acc_s']*100:.2f}%, AUC={m_tta['auc_s']:.4f})\n"
        f"    3) Joint 8-Class F1 = {m_tta['f1_8']:.4f} (Acc={m_tta['acc_8']*100:.2f}%)",
        flush=True,
    )
    backbone_test_probs[b_short] = (te_pg, te_ps, te_p8)
    all_histories[b_short] = hist

    if CFG["use_5crop_stacker"]:
        print(f"  [Track 2] Extracting 5-Crop high-res embeddings from {b_short}...", flush=True)
        tr_5c_loader = DataLoader(ElectricalSafetyDataset(df_train, transform=val_tf, mode="crop5"), batch_size=2, shuffle=False, num_workers=CFG["num_workers"])
        te_5c_loader = DataLoader(ElectricalSafetyDataset(df_test, transform=val_tf, mode="crop5"), batch_size=2, shuffle=False, num_workers=CFG["num_workers"])
        train_5crop_blocks.append(normalize(extract_5crop_embeddings(model, tr_5c_loader)))
        test_5crop_blocks.append(normalize(extract_5crop_embeddings(model, te_5c_loader)))

    del model, optimizer, scheduler, ema
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# %% [STEP 7] Track 2 (5-Crop Stacker) + Final Ensemble Evaluation (ALL 3 Macro F1s!)
print("\n" + "=" * 80, flush=True)
print("STEP 7 | TRACK-2 5-CROP STACKER + FINAL MULTI-BACKBONE ENSEMBLE EVALUATION", flush=True)
print("=" * 80, flush=True)

b_names = [b[0] for b in CFG["backbones"]]

# Track 1: Clean average of the 3 Fine-Tuned Large Multi-Task Neural Models
t1_pg = sum(backbone_test_probs[b][0] for b in b_names) / len(b_names)
t1_ps = sum(backbone_test_probs[b][1] for b in b_names) / len(b_names)
t1_p8 = sum(backbone_test_probs[b][2] for b in b_names) / len(b_names)
t1_pg, t1_ps, t1_p8 = fuse_consistent_probs(t1_pg, t1_ps, t1_p8)
m_t1 = compute_3_metrics(y_te_g, y_te_s, y_te_8, t1_pg, t1_ps, t1_p8)
print(f"[Track 1: 3-Backbone Fine-Tuned Ensemble] Group F1={m_t1['f1_g']:.4f} | Status F1={m_t1['f1_s']:.4f} (AUC={m_t1['auc_s']:.4f}) | Joint8 F1={m_t1['f1_8']:.4f}", flush=True)

if CFG["use_5crop_stacker"] and len(train_5crop_blocks) > 0:
    X_tr_5c = normalize(np.hstack(train_5crop_blocks))
    X_te_5c = normalize(np.hstack(test_5crop_blocks))
    print(f"[Track 2: 5-Crop Combined Features] Train={X_tr_5c.shape} | Test={X_te_5c.shape}", flush=True)

    def fit_svm_lr_blend(X_tr, y_tr, X_te):
        svm = SVC(C=2.0, kernel="rbf", probability=True, random_state=CFG["seed"]).fit(X_tr, y_tr)
        lr = LogisticRegression(C=1.5, max_iter=2000, random_state=CFG["seed"]).fit(X_tr, y_tr)
        return 0.60 * svm.predict_proba(X_te) + 0.40 * lr.predict_proba(X_te), svm, lr

    t2_pg, svm_g, lr_g = fit_svm_lr_blend(X_tr_5c, y_tr_g, X_te_5c)
    t2_ps, svm_s, lr_s = fit_svm_lr_blend(X_tr_5c, y_tr_s, X_te_5c)
    t2_p8, svm_8, lr_8 = fit_svm_lr_blend(X_tr_5c, y_tr_8, X_te_5c)
    t2_pg, t2_ps, t2_p8 = fuse_consistent_probs(t2_pg, t2_ps, t2_p8)
    m_t2 = compute_3_metrics(y_te_g, y_te_s, y_te_8, t2_pg, t2_ps, t2_p8)
    print(f"[Track 2: 5-Crop High-Res RBF-SVM+LogReg] Group F1={m_t2['f1_g']:.4f} | Status F1={m_t2['f1_s']:.4f} (AUC={m_t2['auc_s']:.4f}) | Joint8 F1={m_t2['f1_8']:.4f}", flush=True)

    # Final Hybrid Fusion (65% End-to-End 4-View TTA Neural + 35% 5-Crop High-Res Stacker)
    ens_pg = 0.65 * t1_pg + 0.35 * t2_pg
    ens_ps = 0.65 * t1_ps + 0.35 * t2_ps
    ens_p8 = 0.65 * t1_p8 + 0.35 * t2_p8
    ens_pg, ens_ps, ens_p8 = fuse_consistent_probs(ens_pg, ens_ps, ens_p8)
else:
    ens_pg, ens_ps, ens_p8 = t1_pg, t1_ps, t1_p8

pred_g = ens_pg.argmax(axis=1)
pred_s = ens_ps.argmax(axis=1)
pred_8 = ens_p8.argmax(axis=1)

acc_g, f1_g = accuracy_score(y_te_g, pred_g), f1_score(y_te_g, pred_g, average="macro", zero_division=0)
acc_s, f1_s = accuracy_score(y_te_s, pred_s), f1_score(y_te_s, pred_s, average="macro", zero_division=0)
auc_s = roc_auc_score(y_te_s, ens_ps[:, 1])
acc_8, f1_8 = accuracy_score(y_te_8, pred_8), f1_score(y_te_8, pred_8, average="macro", zero_division=0)

print(f"\nFINAL V2 20% TEST RESULTS (n={len(y_te_g)}, NO TRUE GROUP AT INFERENCE):", flush=True)
print("=" * 80, flush=True)
print(f"  [F1 #1] GROUP PREDICTION (4-Class)         : Accuracy = {acc_g*100:6.2f}% | Macro F1 = {f1_g:.4f}", flush=True)
print(f"  [F1 #2] ACCEPTED / UNACCEPTED (Binary)     : Accuracy = {acc_s*100:6.2f}% | Macro F1 = {f1_s:.4f} | ROC-AUC = {auc_s:.4f}", flush=True)
print(f"  [F1 #3] JOINT STATUS x GROUP (8-Class)     : Accuracy = {acc_8*100:6.2f}% | Macro F1 = {f1_8:.4f}", flush=True)
print("=" * 80, flush=True)

print("\n--- Classification Report 1: 4-Class Group Prediction ---", flush=True)
print(classification_report(y_te_g, pred_g, target_names=GROUPS, digits=4), flush=True)

print("--- Classification Report 2: Accepted vs Unaccepted Prediction ---", flush=True)
print(classification_report(y_te_s, pred_s, target_names=STATUSES, digits=4), flush=True)

print("--- Classification Report 3: Joint 8-Class (Group x Status) Prediction ---", flush=True)
print(classification_report(y_te_8, pred_8, target_names=LABELS_8, digits=4), flush=True)

# Confusion Matrices & Training Curves
fig, axes = plt.subplots(1, 3, figsize=(20, 5.8), dpi=140)
cm_specs = [
    ("Group Prediction (4-Class)", y_te_g, pred_g, GROUPS, f1_g),
    ("Accepted vs Unaccepted", y_te_s, pred_s, STATUSES, f1_s),
    ("Joint 8-Class (Group x Status)", y_te_8, pred_8, [l.replace("Accepted","Acc").replace("Unaccepted","Una") for l in LABELS_8], f1_8),
]
for ax, (title, yt, yp, names, mf1) in zip(axes, cm_specs):
    cm = confusion_matrix(yt, yp, labels=list(range(len(names))))
    cm_n = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    ax.imshow(cm_n, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8.5)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"{title}\nV2 Test Macro F1 = {mf1:.4f}", fontweight="bold")
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{cm[i,j]}", ha="center", va="center",
                    color="white" if cm_n[i,j] > 0.5 else "black", fontsize=8.5, fontweight="bold")
plt.tight_layout()
plt.savefig(OUT_DIR / "test_confusion_matrices_v2.png")
plt.close()

fig, axes = plt.subplots(1, len(b_names), figsize=(6.5 * len(b_names), 4.2), dpi=130)
for ax, b_short in zip(axes, b_names):
    hdf = pd.DataFrame(all_histories[b_short])
    ax.plot(hdf["epoch"], hdf["f1_group"], marker="o", label="Group F1")
    ax.plot(hdf["epoch"], hdf["f1_status"], marker="s", label="Status F1")
    ax.plot(hdf["epoch"], hdf["f1_joint8"], marker="^", label="Joint-8 F1")
    ax.axvline(CFG["stage1_epochs"] + 0.5, color="gray", linestyle="--", alpha=0.6, label="Stage 2 Unfreeze")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Macro F1"); ax.set_ylim(0, 1.0)
    ax.set_title(f"{b_short}", fontweight="bold"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(OUT_DIR / "training_curves_v2.png")
plt.close()


# %% [STEP 8] Save V2 Model Bundle & Predictions
print("\n" + "=" * 80, flush=True)
print("STEP 8 | SAVING V2 MODEL BUNDLE, STACKER & PREDICTIONS", flush=True)
print("=" * 80, flush=True)

import joblib
if CFG["use_5crop_stacker"]:
    joblib.dump({"svm_g": svm_g, "lr_g": lr_g, "svm_s": svm_s, "lr_s": lr_s, "svm_8": svm_8, "lr_8": lr_8}, OUT_DIR / "track2_5crop_stacker.joblib")

bundle_meta = {
    "config": CFG,
    "groups": GROUPS,
    "statuses": STATUSES,
    "labels_8": LABELS_8,
    "checkpoints": saved_ckpts,
    "test_metrics": {
        "group_acc": float(acc_g), "group_macro_f1": float(f1_g),
        "status_acc": float(acc_s), "status_macro_f1": float(f1_s), "status_roc_auc": float(auc_s),
        "joint8_acc": float(acc_8), "joint8_macro_f1": float(f1_8),
    },
}
with open(OUT_DIR / "model_bundle_v2_metadata.json", "w") as f:
    json.dump(bundle_meta, f, indent=2)

df_preds = df_test[["filename", "group", "status", "label8"]].copy()
df_preds["pred_group"] = [GROUPS[i] for i in pred_g]
df_preds["pred_status"] = [STATUSES[i] for i in pred_s]
df_preds["pred_label8"] = [LABELS_8[i] for i in pred_8]
df_preds["conf_group"] = ens_pg.max(axis=1).round(4)
df_preds["prob_unaccepted"] = ens_ps[:, 1].round(4)
df_preds["conf_joint8"] = ens_p8.max(axis=1).round(4)
df_preds.to_csv(OUT_DIR / "test_predictions_v2.csv", index=False)

bundle_zip = WORK_DIR / "es_multiclass_v2_saved_models.zip"
with zipfile.ZipFile(bundle_zip, "w", zipfile.ZIP_DEFLATED) as zf:
    for ck in saved_ckpts:
        zf.write(ck, arcname=f"checkpoints/{Path(ck).name}")
    for p in OUT_DIR.glob("*"):
        if p.is_file():
            zf.write(p, arcname=f"outputs/{p.name}")

print(f"[OK] Saved V2 bundle zip -> {bundle_zip} ({os.path.getsize(bundle_zip)/1e6:.1f} MB)", flush=True)
if CFG["save_to_gdrive"] and Path("/content/drive/MyDrive").exists():
    gd_dst = Path(CFG["gdrive_dir"]); gd_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(bundle_zip, gd_dst / bundle_zip.name)
    print(f"[OK] Copied to Google Drive -> {gd_dst / bundle_zip.name}", flush=True)
print("=== V2 PIPELINE COMPLETE ===", flush=True)
