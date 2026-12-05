# %% [CELL 1] Imports, Reproducibility, 2x T4 GPU Setup, Clean Data Load & 80/20 Split
import os
import re
import time
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageOps, ImageFilter

import torch
import torch.nn as nn
from torch.utils.data import Dataset, TensorDataset, DataLoader
import timm
from timm.data import resolve_model_data_config, create_transform

from sklearn.model_selection import StratifiedShuffleSplit, StratifiedKFold
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    f1_score as sk_f1,
    accuracy_score as sk_acc,
    classification_report,
    confusion_matrix,
)

import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore")

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_GPUS = torch.cuda.device_count()
print(f"Device : {device} | GPUs: {NUM_GPUS}")
for i in range(NUM_GPUS):
    print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")

# Paths (Kaggle primary + local fallback)
KAGGLE_BASE = "/kaggle/working/ES_dataset/Priya Apu Final Dataset"
LOCAL_BASE  = r"F:\PRIYA APU FINAL\Priya Apu Final Dataset"
DATA_BASE   = KAGGLE_BASE if os.path.exists(KAGGLE_BASE) else LOCAL_BASE
EXCEL_DIR   = os.path.join(DATA_BASE, "Excels")
IMG_ROOT    = os.path.join(DATA_BASE, "Images")

WORK_DIR = "/kaggle/working/es_foundation_stack" if os.path.exists("/kaggle/working") else os.path.join(DATA_BASE, "es_foundation_stack")
OUT_DIR  = os.path.join(WORK_DIR, "outputs")
CKPT_DIR = os.path.join(WORK_DIR, "checkpoints")
for d in (WORK_DIR, OUT_DIR, CKPT_DIR):
    os.makedirs(d, exist_ok=True)

CLASS_NAMES  = ["Acceptable", "Unacceptable", "Onsite Verification"]
STATUS_TO_ID = {c: i for i, c in enumerate(CLASS_NAMES)}
PRIO_MAP     = {"Unacceptable": 0, "Onsite Verification": 1, "Acceptable": 2}

STATUS_MAP = {
    "acceptable": "Acceptable",
    "accepted": "Acceptable",
    "unacceptable": "Unacceptable",
    "unaccepted": "Unacceptable",
    "unccepted": "Unacceptable",
    "unacceptedb": "Unacceptable",
    "onsite verification required": "Onsite Verification",
    "onsite verification needed": "Onsite Verification",
    "need onsite verification": "Onsite Verification",
    "onsite verification": "Onsite Verification",
}

# Non-overlapping BD_P_01 ranges: 1..280 | 281..380 | 381..552
SOURCES = [
    ("BD_P_01_01_280.xlsx",   "BD_PHASE_01", "bd_p_01",  "Image Name",    "ES",            "Status", "BD_P1_1", (1, 280)),
    ("BD_P_01_280_380.xlsx",  "BD_PHASE_01", "bd_p_01",  "Image Name",    "ES",            "Status", "BD_P1_2", (281, 380)),
    ("BD_P_01_380_552.xlsx",  "BD_PHASE_01", "bd_p_01",  "Image Name",    "ES",            "Status", "BD_P1_3", (381, 552)),
    ("BD_P_02_01_200.xlsx",   "BD_PHAGE_02", "bd_p_02",  "Image Name",    "ES",            "Status", "BD_P2",   None),
    ("Unknown_Phase_01.xlsx", "UNK_P_01",    "unk_p_01", "Img Reference", "ES Reference",  "Status", "UNK_P1",  None),
    ("Unknown_Phase_02.xlsx", "UNK_P_02",    "unk_p_02", "Photo",         "ES Checkpoint", "Status", "UNK_P2",  None),
]

def normalize_es(val):
    if pd.isna(val):
        return None
    m = re.match(r"^ES[-\s]*0*(\d+)$", str(val).strip().upper())
    return f"ES{int(m.group(1))}" if m else None

def resolve_image(raw_name, prefix, disk_map):
    if pd.isna(raw_name):
        return None
    s = str(raw_name).strip().lower()
    if s in disk_map:
        return disk_map[s]
    m = re.match(r"^(\d+)(\.[a-z]+)?$", s)
    if m:
        num = int(m.group(1))
        for ext in (".jpg", ".jpeg", ".png"):
            cand = f"{prefix}_{num:03d}{ext}"
            if cand in disk_map:
                return disk_map[cand]
    return None

dfs = []
for xl_file, img_folder, prefix, img_col, es_col, st_col, tag, id_range in SOURCES:
    img_dir = os.path.join(IMG_ROOT, img_folder)
    disk_map = {f.strip().lower(): f for f in os.listdir(img_dir) if os.path.isfile(os.path.join(img_dir, f))}
    raw = pd.read_excel(os.path.join(EXCEL_DIR, xl_file))
    df = pd.DataFrame({
        "Image":  raw[img_col].apply(lambda x: resolve_image(x, prefix, disk_map)),
        "ES":     raw[es_col].apply(normalize_es),
        "Status": raw[st_col].astype(str).str.strip().str.lower().map(STATUS_MAP),
        "source": tag,
    }).dropna(subset=["Image", "ES", "Status"]).copy()
    if id_range is not None:
        lo, hi = id_range
        img_num = df["Image"].str.extract(r"(\d+)\.")[0].astype(int)
        df = df[(img_num >= lo) & (img_num <= hi)].copy()
    df["img_path"] = df["Image"].apply(lambda x: os.path.join(img_dir, x))
    dfs.append(df)

df_all = pd.concat(dfs, ignore_index=True)
assert int((df_all.groupby("Image")["source"].nunique() > 1).sum()) == 0, "Overlap across sources!"
df_all = (
    df_all.assign(_p=df_all["Status"].map(PRIO_MAP))
    .sort_values("_p")
    .drop_duplicates(subset=["Image", "ES"], keep="first")
    .sort_index()
    .drop(columns=["_p"])
    .reset_index(drop=True)
)

# Filter ES >= 20 unique images
MIN_ES_IMAGES = 20
es_cnt   = df_all.groupby("ES")["Image"].nunique()
valid_es = es_cnt[es_cnt >= MIN_ES_IMAGES].index
comb_df  = df_all[df_all["ES"].isin(valid_es)].copy().reset_index(drop=True)

ES_LIST  = sorted(comb_df["ES"].unique())
ES_TO_ID = {e: i for i, e in enumerate(ES_LIST)}
comb_df["status_id"] = comb_df["Status"].map(STATUS_TO_ID)
comb_df["es_id"]     = comb_df["ES"].map(ES_TO_ID)

es_ml = (
    pd.crosstab(comb_df["Image"], comb_df["ES"])
    .reindex(columns=ES_LIST, fill_value=0)
    .clip(upper=1)
    .reset_index()
)
img_ws = (
    comb_df.assign(_p=comb_df["Status"].map(PRIO_MAP))
    .sort_values("_p")
    .drop_duplicates("Image")[["Image", "Status"]]
    .rename(columns={"Status": "img_status"})
)
es_ml = es_ml.merge(img_ws, on="Image", how="left")
IMG_PATH_MAP = dict(comb_df[["Image", "img_path"]].drop_duplicates("Image").values)
es_ml["img_path"] = es_ml["Image"].map(IMG_PATH_MAP)

# Leak-free 80/20 image-grouped stratified split
tr_i, te_i = next(StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED).split(es_ml, es_ml["img_status"]))
tr_es = es_ml.iloc[tr_i].reset_index(drop=True)
te_es = es_ml.iloc[te_i].reset_index(drop=True)
tr_imgs, te_imgs = set(tr_es["Image"]), set(te_es["Image"])
assert len(tr_imgs & te_imgs) == 0, "Data leakage detected!"

tr_pr = comb_df[comb_df["Image"].isin(tr_imgs)].reset_index(drop=True)
te_pr = comb_df[comb_df["Image"].isin(te_imgs)].reset_index(drop=True)

# Assign 5-fold Stratified CV IDs to training images (shared across all Stage-1 & Stage-2 models!)
N_FOLDS = 5
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
tr_es["fold"] = -1
for f, (_, va_idx) in enumerate(skf.split(tr_es, tr_es["img_status"])):
    tr_es.loc[va_idx, "fold"] = f
IMG_FOLD_MAP = dict(zip(tr_es["Image"], tr_es["fold"]))
tr_pr["fold"] = tr_pr["Image"].map(IMG_FOLD_MAP)

print(f"\nClean Dataset (ES >= {MIN_ES_IMAGES}): {len(es_ml)} images | {len(comb_df)} pairs | {len(ES_LIST)} ES codes")
print(f"Train : {len(tr_es)} images ({len(tr_pr)} pairs) | Test : {len(te_es)} images ({len(te_pr)} pairs)")
print(f"5-Fold CV ready on Train | Status dist:\n{comb_df['Status'].value_counts().to_string()}")


# %% [CELL 2] Multi-Foundation Multi-Crop Feature Extraction (Cached to .npz, 2x T4 FP16)
# Extracts L2-normalized features across 3 views (Full + HFlip + 80% Center Zoom) from 4 diverse backbones
# + 10 handcrafted visual quality/color/sharpness features.

BACKBONE_SPECS = [
    ("dinov2_l",   ["vit_large_patch14_dinov2.lvd142m", "vit_base_patch14_dinov2.lvd142m"]),
    ("siglip_b",   ["vit_base_patch16_siglip_384.webli", "vit_so400m_patch14_siglip_384"]),
    ("eva02_b",    ["eva02_base_patch14_448.mim_in22k_ft_in22k_in1k"]),
    ("convnext_l", ["convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384", "convnext_small.in12k_ft_in1k_384"]),
]

def load_pil_rgb(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")

def extract_handcrafted_features(img_paths):
    feats = []
    for p in img_paths:
        im = load_pil_rgb(p)
        w, h = im.size
        aspect = w / max(h, 1)
        small = im.resize((256, 256), Image.Resampling.BILINEAR)
        arr = np.asarray(small, dtype=np.float32) / 255.0
        rgb_mean = arr.mean(axis=(0, 1))
        rgb_std  = arr.std(axis=(0, 1))
        gray = arr.mean(axis=2)
        lum_mean = float(gray.mean())
        lum_std  = float(gray.std())
        edges = np.asarray(small.convert("L").filter(ImageFilter.FIND_EDGES), dtype=np.float32) / 255.0
        edge_mean = float(edges.mean())
        edge_p90  = float(np.percentile(edges, 90))
        feats.append([aspect, *rgb_mean, *rgb_std, lum_mean, lum_std, edge_mean, edge_p90])
    return np.asarray(feats, dtype=np.float32)

class MultiViewExtractDataset(Dataset):
    def __init__(self, img_paths, tf):
        self.img_paths = img_paths
        self.tf = tf

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        im = load_pil_rgb(self.img_paths[idx])
        w, h = im.size
        # View 1: Full image | View 2: Horizontal flip | View 3: 80% center crop (zoom on defect)
        im_flip = ImageOps.mirror(im)
        mw, mh = int(w * 0.10), int(h * 0.10)
        im_crop = im.crop((mw, mh, w - mw, h - mh))
        return self.tf(im), self.tf(im_flip), self.tf(im_crop)

def extract_backbone_embeddings(tag, candidates, img_paths, batch_size=32):
    model, used_name = None, None
    for name in candidates:
        try:
            model = timm.create_model(name, pretrained=True, num_classes=0)
            used_name = name
            break
        except Exception as ex:
            print(f"  [{tag}] Skipping {name} ({ex})")
    assert model is not None, f"Could not load any candidate for {tag}"

    cfg = resolve_model_data_config(model)
    tf  = create_transform(**cfg, is_training=False)
    ds  = MultiViewExtractDataset(img_paths, tf)
    ld  = DataLoader(ds, batch_size=batch_size * max(1, NUM_GPUS), shuffle=False, num_workers=2, pin_memory=True)

    model = model.to(device).eval()
    if NUM_GPUS > 1:
        model = nn.DataParallel(model)

    t0 = time.time()
    all_global, all_crop = [], []
    with torch.no_grad():
        for v1, v2, v3 in ld:
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                f1 = model(v1.to(device, non_blocking=True)).float()
                f2 = model(v2.to(device, non_blocking=True)).float()
                f3 = model(v3.to(device, non_blocking=True)).float()
            # Average full+flip for global context, keep center-crop separately to capture fine local details
            fg = torch.nn.functional.normalize(0.5 * (f1 + f2), dim=1)
            fc = torch.nn.functional.normalize(f3, dim=1)
            all_global.append(fg.cpu().numpy())
            all_crop.append(fc.cpu().numpy())

    emb_g = np.vstack(all_global)
    emb_c = np.vstack(all_crop)
    # Concatenate global + local zoom and L2-normalize block
    emb = normalize(np.hstack([emb_g, 0.7 * emb_c]), norm="l2").astype(np.float32)
    print(f"  [{tag:10s}] {used_name} -> shape={emb.shape} | {time.time() - t0:.1f}s")
    del model
    torch.cuda.empty_cache()
    return emb

CACHE_PATH = os.path.join(WORK_DIR, "foundation_features_v1.npz")
all_img_list = tr_es["Image"].tolist() + te_es["Image"].tolist()
all_paths    = [IMG_PATH_MAP[fn] for fn in all_img_list]
N_TR         = len(tr_es)

if os.path.exists(CACHE_PATH):
    print(f"Loading cached foundation features from {CACHE_PATH} ...")
    cached = np.load(CACHE_PATH)
    feat_blocks = {k: cached[k] for k in cached.files if k != "handcrafted"}
    X_hc_all = cached["handcrafted"]
else:
    print("Extracting multi-crop embeddings from 4 foundation backbones on 2x T4 ...")
    feat_blocks = {}
    for tag, cands in BACKBONE_SPECS:
        feat_blocks[tag] = extract_backbone_embeddings(tag, cands, all_paths, batch_size=24)
    print("Extracting 10 handcrafted image quality/edge features ...")
    X_hc_all = extract_handcrafted_features(all_paths)
    np.savez_compressed(CACHE_PATH, **feat_blocks, handcrafted=X_hc_all)
    print(f"Cached all features -> {CACHE_PATH}")

for k, v in feat_blocks.items():
    print(f"  Block {k:10s}: {v.shape}")
print(f"  Handcrafted   : {X_hc_all.shape}")


# %% [CELL 3] Feature Engineering & Selection (PCA, L2-Scaled Full Block, OOF Cosine k-NN Features)
# Split each block into Train (N_TR) and Test (N_TE) — fit ALL scalers/PCA strictly on Train!
tr_blocks = {k: v[:N_TR] for k, v in feat_blocks.items()}
te_blocks = {k: v[N_TR:] for k, v in feat_blocks.items()}

hc_scaler = StandardScaler()
X_tr_hc = hc_scaler.fit_transform(X_hc_all[:N_TR]).astype(np.float32)
X_te_hc = hc_scaler.transform(X_hc_all[N_TR:]).astype(np.float32)

# Full concatenated normalized embeddings (for Linear / Logistic / MLP / Cosine k-NN)
X_tr_full = np.hstack([tr_blocks[k] for k in feat_blocks] + [0.15 * X_tr_hc]).astype(np.float32)
X_te_full = np.hstack([te_blocks[k] for k in feat_blocks] + [0.15 * X_te_hc]).astype(np.float32)
full_scaler = StandardScaler()
X_tr_full_sc = full_scaler.fit_transform(X_tr_full).astype(np.float32)
X_te_full_sc = full_scaler.transform(X_te_full).astype(np.float32)

# Per-backbone PCA compression (compact high-signal features for XGBoost / LightGBM / CatBoost)
PCA_DIM = 48
pca_models = {}
tr_pca_list, te_pca_list = [], []
for k in feat_blocks:
    n_comp = min(PCA_DIM, tr_blocks[k].shape[0] - 1, tr_blocks[k].shape[1])
    pca = PCA(n_components=n_comp, random_state=SEED)
    tr_pca_list.append(pca.fit_transform(tr_blocks[k]).astype(np.float32))
    te_pca_list.append(pca.transform(te_blocks[k]).astype(np.float32))
    pca_models[k] = pca
    print(f"  PCA[{k:10s}] -> {n_comp} dims (explained var = {pca.explained_variance_ratio_.sum()*100:.1f}%)")

X_tr_pca = np.hstack(tr_pca_list + [X_tr_hc]).astype(np.float32)
X_te_pca = np.hstack(te_pca_list + [X_te_hc]).astype(np.float32)

# Ground-truth arrays for Train and Test
Y_tr_es = tr_es[ES_LIST].values.astype(int)
Y_te_es = te_es[ES_LIST].values.astype(int)

def build_status_matrix(es_df, pairs_df):
    mat = (
        pairs_df.drop_duplicates(subset=["Image", "ES"], keep="first")
        .pivot(index="Image", columns="ES", values="status_id")
        .reindex(index=es_df["Image"], columns=ES_LIST)
        .fillna(-100)
        .values.astype(int)
    )
    return mat

Y_tr_st = build_status_matrix(tr_es, tr_pr)
Y_te_st = build_status_matrix(te_es, te_pr)
tr_folds = tr_es["fold"].values

# Feature Engineering: Leak-Free Out-of-Fold Cosine k-NN ES & Status Neighbor Votes
def compute_knn_features(X_tr_norm, X_te_norm, y_es, y_st, folds, ks=(7, 15, 30), temp=0.07):
    K = y_es.shape[1]
    oof_es_knn = np.zeros((len(X_tr_norm), K, len(ks)), dtype=np.float32)
    te_es_knn  = np.zeros((len(X_te_norm), K, len(ks)), dtype=np.float32)
    oof_st_knn = np.zeros((len(X_tr_norm), 3, len(ks)), dtype=np.float32)
    te_st_knn  = np.zeros((len(X_te_norm), 3, len(ks)), dtype=np.float32)

    # Image-level soft status distribution for neighbor voting
    img_st_dist = np.zeros((len(X_tr_norm), 3), dtype=np.float32)
    for i in range(len(X_tr_norm)):
        vals = y_st[i][y_st[i] != -100]
        if len(vals):
            img_st_dist[i] = np.bincount(vals, minlength=3) / len(vals)

    def vote_from_sim(sim_mat, ref_es, ref_st):
        out_es = np.zeros((sim_mat.shape[0], K, len(ks)), dtype=np.float32)
        out_st = np.zeros((sim_mat.shape[0], 3, len(ks)), dtype=np.float32)
        for ki, k in enumerate(ks):
            kk = min(k, sim_mat.shape[1])
            top_idx = np.argpartition(-sim_mat, kk - 1, axis=1)[:, :kk]
            top_sim = np.take_along_axis(sim_mat, top_idx, axis=1)
            w = np.exp((top_sim - top_sim.max(axis=1, keepdims=True)) / temp)
            w = w / (w.sum(axis=1, keepdims=True) + 1e-8)
            for i in range(sim_mat.shape[0]):
                out_es[i, :, ki] = w[i] @ ref_es[top_idx[i]]
                out_st[i, :, ki] = w[i] @ ref_st[top_idx[i]]
        return out_es, out_st

    for f in range(N_FOLDS):
        tr_m = folds != f
        va_m = folds == f
        sim_va = X_tr_norm[va_m] @ X_tr_norm[tr_m].T
        oof_es_knn[va_m], oof_st_knn[va_m] = vote_from_sim(sim_va, y_es[tr_m], img_st_dist[tr_m])

    sim_te = X_te_norm @ X_tr_norm.T
    te_es_knn, te_st_knn = vote_from_sim(sim_te, y_es, img_st_dist)
    return oof_es_knn.mean(axis=-1), te_es_knn.mean(axis=-1), oof_st_knn.mean(axis=-1), te_st_knn.mean(axis=-1)

X_tr_cos = normalize(np.hstack([tr_blocks[k] for k in feat_blocks]), norm="l2")
X_te_cos = normalize(np.hstack([te_blocks[k] for k in feat_blocks]), norm="l2")
oof_es_knn, te_es_knn, oof_st_knn, te_st_knn = compute_knn_features(X_tr_cos, X_te_cos, Y_tr_es, Y_tr_st, tr_folds)

# Supervised Feature Selection (SelectKBest ANOVA F-test on Train for image-level status)
img_status_tr = tr_es["img_status"].map(STATUS_TO_ID).values
selector_k = min(256, X_tr_full_sc.shape[1])
feat_selector = SelectKBest(score_func=f_classif, k=selector_k)
X_tr_sel = feat_selector.fit_transform(X_tr_full_sc, img_status_tr).astype(np.float32)
X_te_sel = feat_selector.transform(X_te_full_sc).astype(np.float32)

print(f"\nFeature matrices ready:")
print(f"  Full normalized embeddings : {X_tr_full_sc.shape}")
print(f"  PCA + Handcrafted (trees)  : {X_tr_pca.shape}")
print(f"  SelectKBest (top {selector_k})       : {X_tr_sel.shape}")
print(f"  OOF Cosine k-NN ES / St    : {oof_es_knn.shape} / {oof_st_knn.shape}")


# %% [CELL 4] Stage-1 Base Models (5-Fold OOF: Multi-C LogReg + Calibrated Linear + PyTorch Residual MLP)
K = len(ES_LIST)

# --- Stage 1A: Multi-C L2 Logistic Regression (on full scaled foundation embeddings) ---
print(">>> Stage 1A: Training 5-Fold Multi-C Logistic Regression (ES + Status) <<<")
oof_es_lr = np.zeros((N_TR, K), dtype=np.float32)
te_es_lr  = np.zeros((len(te_es), K), dtype=np.float32)
lr_es_models = []

for j in range(K):
    y_col = Y_tr_es[:, j]
    te_j_sum = np.zeros(len(te_es), dtype=np.float32)
    for f in range(N_FOLDS):
        tr_m, va_m = (tr_folds != f), (tr_folds == f)
        if y_col[tr_m].sum() < 2:
            oof_es_lr[va_m, j] = y_col[tr_m].mean()
            te_j_sum += y_col[tr_m].mean() / N_FOLDS
            continue
        p_va_blend, p_te_blend = 0.0, 0.0
        for C_val in (0.1, 0.5, 2.0):
            clf = LogisticRegression(C=C_val, class_weight="balanced", max_iter=1000, random_state=SEED)
            clf.fit(X_tr_full_sc[tr_m], y_col[tr_m])
            p_va_blend += clf.predict_proba(X_tr_full_sc[va_m])[:, 1] / 3.0
            p_te_blend += clf.predict_proba(X_te_full_sc)[:, 1] / 3.0
        oof_es_lr[va_m, j] = p_va_blend
        te_j_sum += p_te_blend / N_FOLDS
    te_es_lr[:, j] = te_j_sum
    # Fit final full-train model for saving
    clf_full = LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=SEED)
    clf_full.fit(X_tr_full_sc, y_col)
    lr_es_models.append(clf_full)

print(f"  Stage 1A LogReg OOF ES F1 (th=0.50): {sk_f1(Y_tr_es, (oof_es_lr >= 0.50).astype(int), average='micro'):.4f}")

# --- Stage 1B: PyTorch Multi-Task Residual MLP (Joint ES + ES-Conditioned Status, 5-Fold OOF on GPU) ---
print("\n>>> Stage 1B: Training 5-Fold PyTorch Multi-Task Residual MLP (on GPU) <<<")

class ResidualAuditMLP(nn.Module):
    def __init__(self, in_dim, num_es, num_status=3, hidden=512, emb_dim=64, drop=0.40):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(drop))
        self.res_block = nn.Sequential(
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(drop),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
        )
        self.act = nn.GELU()
        self.es_head = nn.Linear(hidden, num_es)
        self.es_cooc = nn.Sequential(nn.Linear(num_es, 128), nn.GELU(), nn.Dropout(0.25), nn.Linear(128, num_es))
        self.es_emb  = nn.Embedding(num_es, emb_dim)
        self.st_head = nn.Sequential(
            nn.Linear(hidden + emb_dim, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(drop),
            nn.Linear(256, num_status),
        )
        self.num_es = num_es

    def forward(self, x):
        h = self.in_proj(x)
        h = self.act(h + self.res_block(h))
        es_raw = self.es_head(h)
        es_logits = es_raw + 0.25 * self.es_cooc(torch.sigmoid(es_raw))
        es_ids = torch.arange(self.num_es, device=x.device)
        emb = self.es_emb(es_ids).unsqueeze(0).expand(x.size(0), -1, -1)
        st_logits = self.st_head(torch.cat([h.unsqueeze(1).expand(-1, self.num_es, -1), emb], dim=-1))
        return es_logits, st_logits

def asl_loss_f32(logits, y, gamma_neg=3.0, clip=0.05, eps=1e-6):
    p = torch.sigmoid(logits.float())
    p_m = (p - clip).clamp(min=0.0)
    lp = y * torch.log(p.clamp(min=eps))
    ln = (1.0 - y) * torch.log((1.0 - p_m).clamp(min=eps)) * p_m.pow(gamma_neg)
    return -(lp + ln).sum() / y.sum().clamp(min=1.0)

oof_es_mlp = np.zeros((N_TR, K), dtype=np.float32)
te_es_mlp  = np.zeros((len(te_es), K), dtype=np.float32)
oof_st_mlp = np.zeros((N_TR, K, 3), dtype=np.float32)
te_st_mlp  = np.zeros((len(te_es), K, 3), dtype=np.float32)

X_te_t = torch.tensor(X_te_full_sc, dtype=torch.float32, device=device)
valid_tr_st = Y_tr_st[Y_tr_st != -100]
st_cnt_all  = np.bincount(valid_tr_st, minlength=3)
stw_t       = torch.tensor(len(valid_tr_st) / (3.0 * st_cnt_all), dtype=torch.float32, device=device)
bce_mlp     = nn.BCEWithLogitsLoss(pos_weight=torch.full((K,), 1.8, device=device))
ce_mlp      = nn.CrossEntropyLoss(weight=stw_t, ignore_index=-100, label_smoothing=0.05)

mlp_states = []
MLP_EPOCHS = 50

for f in range(N_FOLDS):
    torch.manual_seed(SEED + f)
    tr_m, va_m = (tr_folds != f), (tr_folds == f)
    ds_f = TensorDataset(
        torch.tensor(X_tr_full_sc[tr_m], dtype=torch.float32),
        torch.tensor(Y_tr_es[tr_m], dtype=torch.float32),
        torch.tensor(Y_tr_st[tr_m], dtype=torch.long),
    )
    ld_f = DataLoader(ds_f, batch_size=32, shuffle=True)
    X_va_t = torch.tensor(X_tr_full_sc[va_m], dtype=torch.float32, device=device)

    mlp = ResidualAuditMLP(X_tr_full_sc.shape[1], K, hidden=512, drop=0.45).to(device)
    opt = torch.optim.AdamW(mlp.parameters(), lr=8e-4, weight_decay=2e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MLP_EPOCHS)

    best_f1, best_sd = -1.0, None
    for ep in range(1, MLP_EPOCHS + 1):
        mlp.train()
        for bx, by_es, by_st in ld_f:
            bx, by_es, by_st = bx.to(device), by_es.to(device), by_st.to(device)
            # Light Gaussian feature noise regularization on embeddings
            bx = bx + 0.05 * torch.randn_like(bx)
            opt.zero_grad()
            el, sl = mlp(bx)
            loss = 0.5 * asl_loss_f32(el, by_es) + 1.5 * bce_mlp(el, by_es) + ce_mlp(sl.reshape(-1, 3), by_st.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mlp.parameters(), 1.0)
            opt.step()
        sch.step()

        mlp.eval()
        with torch.no_grad():
            el_v, sl_v = mlp(X_va_t)
            ep_v = torch.sigmoid(el_v).cpu().numpy()
            sp_v = torch.softmax(sl_v, dim=-1).cpu().numpy().argmax(-1)
        f1_v = sk_f1(Y_tr_es[va_m], (ep_v >= 0.50).astype(int), average="micro", zero_division=0)
        v_mask = Y_tr_st[va_m] != -100
        acc_v = sk_acc(Y_tr_st[va_m][v_mask], sp_v[v_mask])
        comb_v = f1_v * acc_v
        if comb_v > best_f1:
            best_f1 = comb_v
            best_sd = {k: v.cpu().clone() for k, v in mlp.state_dict().items()}

    mlp.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    mlp.eval()
    with torch.no_grad():
        el_v, sl_v = mlp(X_va_t)
        oof_es_mlp[va_m] = torch.sigmoid(el_v).cpu().numpy()
        oof_st_mlp[va_m] = torch.softmax(sl_v, dim=-1).cpu().numpy()

        el_t, sl_t = mlp(X_te_t)
        te_es_mlp += torch.sigmoid(el_t).cpu().numpy() / N_FOLDS
        te_st_mlp += torch.softmax(sl_t, dim=-1).cpu().numpy() / N_FOLDS
    mlp_states.append(best_sd)
    print(f"  [Stage 1B MLP] Fold {f+1}/{N_FOLDS} done | best val ES*St={best_f1:.4f}")

vm = Y_tr_st != -100
print(
    f"  Stage 1B MLP OOF -> ES F1 (th=0.50): {sk_f1(Y_tr_es, (oof_es_mlp>=0.50).astype(int), average='micro'):.4f} | "
    f"Status Acc: {sk_acc(Y_tr_st[vm], oof_st_mlp.argmax(-1)[vm]):.4f}"
)


# %% [CELL 5] Stage-2 Tabular Stackers (XGBoost + LightGBM + CatBoost) for ES Co-Occurrence & Status
# ---------- PART A: Stage-2 ES Co-Occurrence Stackers ----------
# Meta-features per image: [OOF LR ES probs (K) + OOF MLP ES probs (K) + OOF kNN ES probs (K) + PCA (48*4+10)]
X_tr_meta_es = np.hstack([oof_es_lr, oof_es_mlp, oof_es_knn, X_tr_pca[:, :64]]).astype(np.float32)
X_te_meta_es = np.hstack([te_es_lr,  te_es_mlp,  te_es_knn,  X_te_pca[:, :64]]).astype(np.float32)
print(f"Stage-2 ES Meta-Features shape -> Train: {X_tr_meta_es.shape} | Test: {X_te_meta_es.shape}")

oof_es_xgb = np.zeros((N_TR, K), dtype=np.float32)
te_es_xgb  = np.zeros((len(te_es), K), dtype=np.float32)
oof_es_lgb = np.zeros((N_TR, K), dtype=np.float32)
te_es_lgb  = np.zeros((len(te_es), K), dtype=np.float32)
oof_es_cat = np.zeros((N_TR, K), dtype=np.float32)
te_es_cat  = np.zeros((len(te_es), K), dtype=np.float32)

print("\n>>> Stage 2A: Training XGBoost, LightGBM & CatBoost ES Co-Occurrence Stackers (33 targets x 5 folds) <<<")
t0 = time.time()
for j in range(K):
    y_col = Y_tr_es[:, j]
    for f in range(N_FOLDS):
        tr_m, va_m = (tr_folds != f), (tr_folds == f)
        pos_n = int(y_col[tr_m].sum())
        neg_n = int(tr_m.sum() - pos_n)
        if pos_n < 2:
            val_c = pos_n / max(tr_m.sum(), 1)
            oof_es_xgb[va_m, j] = oof_es_lgb[va_m, j] = oof_es_cat[va_m, j] = val_c
            te_es_xgb[:, j] += val_c / N_FOLDS
            te_es_lgb[:, j] += val_c / N_FOLDS
            te_es_cat[:, j] += val_c / N_FOLDS
            continue
        spw = min(np.sqrt(neg_n / max(pos_n, 1)), 4.0)

        # 1. XGBoost
        m_xgb = xgb.XGBClassifier(
            n_estimators=150, max_depth=3, learning_rate=0.04,
            subsample=0.8, colsample_bytree=0.7, reg_lambda=3.0, reg_alpha=0.5,
            scale_pos_weight=spw, eval_metric="logloss", random_state=SEED + f, n_jobs=-1, verbosity=0,
        )
        m_xgb.fit(X_tr_meta_es[tr_m], y_col[tr_m])
        oof_es_xgb[va_m, j] = m_xgb.predict_proba(X_tr_meta_es[va_m])[:, 1]
        te_es_xgb[:, j]    += m_xgb.predict_proba(X_te_meta_es)[:, 1] / N_FOLDS

        # 2. LightGBM
        m_lgb = lgb.LGBMClassifier(
            n_estimators=150, max_depth=3, num_leaves=7, learning_rate=0.04,
            subsample=0.8, colsample_bytree=0.7, reg_lambda=3.0, reg_alpha=0.5,
            scale_pos_weight=spw, random_state=SEED + f, n_jobs=-1, verbosity=-1,
        )
        m_lgb.fit(X_tr_meta_es[tr_m], y_col[tr_m])
        oof_es_lgb[va_m, j] = m_lgb.predict_proba(X_tr_meta_es[va_m])[:, 1]
        te_es_lgb[:, j]    += m_lgb.predict_proba(X_te_meta_es)[:, 1] / N_FOLDS

        # 3. CatBoost
        m_cat = CatBoostClassifier(
            iterations=180, depth=4, learning_rate=0.04, l2_leaf_reg=5.0,
            auto_class_weights="SqrtBalanced", random_seed=SEED + f, verbose=0, thread_count=-1,
        )
        m_cat.fit(X_tr_meta_es[tr_m], y_col[tr_m])
        oof_es_cat[va_m, j] = m_cat.predict_proba(X_tr_meta_es[va_m])[:, 1]
        te_es_cat[:, j]    += m_cat.predict_proba(X_te_meta_es)[:, 1] / N_FOLDS

    if (j + 1) % 11 == 0 or (j + 1) == K:
        print(f"  Finished {j + 1}/{K} ES targets ({time.time() - t0:.1f}s)")

# ---------- PART B: Stage-2 ES-Conditioned Status Stackers (Pair-Level, Image-Grouped 5-Fold CV) ----------
print("\n>>> Stage 2B: Training XGBoost, LightGBM & CatBoost ES-Conditioned Status Stackers <<<")

tr_img_to_idx = {fn: i for i, fn in enumerate(tr_es["Image"])}
te_img_to_idx = {fn: i for i, fn in enumerate(te_es["Image"])}

def build_status_pair_features(pairs_df, img_to_idx, X_pca_mat, X_sel_mat, es_p_lr, es_p_mlp, st_p_mlp, st_p_knn):
    idxs = np.array([img_to_idx[fn] for fn in pairs_df["Image"]], dtype=int)
    es_ids = pairs_df["es_id"].values.astype(int)
    es_oh  = np.eye(K, dtype=np.float32)[es_ids]
    mlp_st_for_es = st_p_mlp[idxs, es_ids]                     # (N_pairs, 3)
    mlp_st_mean   = st_p_mlp[idxs].mean(axis=1)                # (N_pairs, 3)
    X_pair = np.hstack([
        mlp_st_for_es,                                         # 3
        mlp_st_mean,                                           # 3
        st_p_knn[idxs],                                        # 3
        es_p_mlp[idxs],                                        # K
        es_p_lr[idxs],                                         # K
        es_oh,                                                 # K
        X_pca_mat[idxs, :96],                                  # 96
        X_sel_mat[idxs, :64],                                  # 64
    ]).astype(np.float32)
    return X_pair

X_tr_st_pair = build_status_pair_features(tr_pr, tr_img_to_idx, X_tr_pca, X_tr_sel, oof_es_lr, oof_es_mlp, oof_st_mlp, oof_st_knn)
y_tr_st_pair = tr_pr["status_id"].values.astype(int)
tr_pair_folds = tr_pr["fold"].values

# Also build full (N_img * K) grid features for Test & OOF so we can score ANY predicted ES!
def build_full_grid_status_features(n_imgs, X_pca_mat, X_sel_mat, es_p_lr, es_p_mlp, st_p_mlp, st_p_knn):
    rows = []
    for i in range(n_imgs):
        es_oh = np.eye(K, dtype=np.float32)
        block = np.hstack([
            st_p_mlp[i],                                       # (K, 3)
            np.repeat(st_p_mlp[i].mean(axis=0, keepdims=True), K, axis=0),
            np.repeat(st_p_knn[i:i+1], K, axis=0),
            np.repeat(es_p_mlp[i:i+1], K, axis=0),
            np.repeat(es_p_lr[i:i+1],  K, axis=0),
            es_oh,
            np.repeat(X_pca_mat[i:i+1, :96], K, axis=0),
            np.repeat(X_sel_mat[i:i+1, :64], K, axis=0),
        ]).astype(np.float32)
        rows.append(block)
    return np.vstack(rows)  # (n_imgs * K, D)

X_tr_st_grid = build_full_grid_status_features(N_TR, X_tr_pca, X_tr_sel, oof_es_lr, oof_es_mlp, oof_st_mlp, oof_st_knn)
X_te_st_grid = build_full_grid_status_features(len(te_es), X_te_pca, X_te_sel, te_es_lr, te_es_mlp, te_st_mlp, te_st_knn)

oof_st_xgb = np.zeros((N_TR, K, 3), dtype=np.float32)
te_st_xgb  = np.zeros((len(te_es), K, 3), dtype=np.float32)
oof_st_lgb = np.zeros((N_TR, K, 3), dtype=np.float32)
te_st_lgb  = np.zeros((len(te_es), K, 3), dtype=np.float32)
oof_st_cat = np.zeros((N_TR, K, 3), dtype=np.float32)
te_st_cat  = np.zeros((len(te_es), K, 3), dtype=np.float32)

# Sample weights for balanced 3-class Status
cls_w = len(y_tr_st_pair) / (3.0 * np.bincount(y_tr_st_pair, minlength=3))
sw_all = cls_w[y_tr_st_pair]

st_models_saved = {"xgb": [], "lgb": [], "cat": []}
for f in range(N_FOLDS):
    tr_pm = tr_pair_folds != f
    va_img_idx = np.where(tr_folds == f)[0]
    va_grid_rows = np.concatenate([np.arange(i * K, (i + 1) * K) for i in va_img_idx])

    m_xgb = xgb.XGBClassifier(
        n_estimators=250, max_depth=4, learning_rate=0.04, subsample=0.8, colsample_bytree=0.6,
        reg_lambda=3.0, objective="multi:softprob", num_class=3, random_state=SEED + f, n_jobs=-1, verbosity=0,
    )
    m_xgb.fit(X_tr_st_pair[tr_pm], y_tr_st_pair[tr_pm], sample_weight=sw_all[tr_pm])
    oof_st_xgb[va_img_idx] = m_xgb.predict_proba(X_tr_st_grid[va_grid_rows]).reshape(len(va_img_idx), K, 3)
    te_st_xgb += m_xgb.predict_proba(X_te_st_grid).reshape(len(te_es), K, 3) / N_FOLDS

    m_lgb = lgb.LGBMClassifier(
        n_estimators=250, max_depth=4, num_leaves=15, learning_rate=0.04, subsample=0.8, colsample_bytree=0.6,
        reg_lambda=3.0, class_weight="balanced", random_state=SEED + f, n_jobs=-1, verbosity=-1,
    )
    m_lgb.fit(X_tr_st_pair[tr_pm], y_tr_st_pair[tr_pm])
    oof_st_lgb[va_img_idx] = m_lgb.predict_proba(X_tr_st_grid[va_grid_rows]).reshape(len(va_img_idx), K, 3)
    te_st_lgb += m_lgb.predict_proba(X_te_st_grid).reshape(len(te_es), K, 3) / N_FOLDS

    m_cat = CatBoostClassifier(
        iterations=350, depth=5, learning_rate=0.04, l2_leaf_reg=5.0,
        auto_class_weights="Balanced", loss_function="MultiClass", random_seed=SEED + f, verbose=0, thread_count=-1,
    )
    m_cat.fit(X_tr_st_pair[tr_pm], y_tr_st_pair[tr_pm])
    oof_st_cat[va_img_idx] = m_cat.predict_proba(X_tr_st_grid[va_grid_rows]).reshape(len(va_img_idx), K, 3)
    te_st_cat += m_cat.predict_proba(X_te_st_grid).reshape(len(te_es), K, 3) / N_FOLDS

    st_models_saved["xgb"].append(m_xgb)
    st_models_saved["lgb"].append(m_lgb)
    st_models_saved["cat"].append(m_cat)
    print(f"  [Stage 2B Status] Completed Fold {f+1}/{N_FOLDS}")

print("All Stage-2 XGBoost, LightGBM & CatBoost stackers trained!")


# %% [CELL 6] Leak-Free OOF Threshold Calibration, Full Model Comparison, Plots & Checkpoint Save
def eval_probs(es_p, st_p, y_es, y_st, th):
    th_arr = np.asarray(th, dtype=np.float32)
    y_es_pred = (es_p >= th_arr).astype(int)
    for i in range(len(y_es_pred)):
        if y_es_pred[i].sum() == 0:
            y_es_pred[i, np.argmax(es_p[i])] = 1
    st_pred = st_p.argmax(axis=-1)

    es_f1 = sk_f1(y_es, y_es_pred, average="micro", zero_division=0)
    valid = y_st != -100
    yt, yp = y_st[valid], st_pred[valid]
    st_acc = sk_acc(yt, yp)
    st_f1  = sk_f1(yt, yp, average="macro", zero_division=0)

    tp = fp = fn = 0
    for i in range(len(y_es)):
        t_s = {(j, int(y_st[i, j])) for j in np.where(y_es[i] == 1)[0]}
        p_s = {(j, int(st_pred[i, j])) for j in np.where(y_es_pred[i] == 1)[0]}
        tp += len(t_s & p_s); fp += len(p_s - t_s); fn += len(t_s - p_s)

    return {
        "ES_F1": round(es_f1, 4),
        "Status_Acc": round(st_acc, 4),
        "Status_F1": round(st_f1, 4),
        "E2E_Acc": round(tp / (tp + fp + fn), 4) if (tp + fp + fn) else 0.0,
        "E2E_Prec": round(tp / (tp + fp), 4) if (tp + fp) else 0.0,
        "E2E_Rec": round(tp / (tp + fn), 4) if (tp + fn) else 0.0,
        "E2E_F1": round(2 * tp / (2 * tp + fp + fn), 4) if (2 * tp + fp + fn) else 0.0,
    }, yt, yp

def calibrate_oof_thresholds(oof_es, oof_st, y_es, y_st):
    # Global threshold strictly on 5-fold OOF
    best_g, best_f1 = 0.50, -1.0
    for th in np.arange(0.20, 0.85, 0.02):
        m, _, _ = eval_probs(oof_es, oof_st, y_es, y_st, float(th))
        if m["E2E_F1"] > best_f1:
            best_f1, best_g = m["E2E_F1"], float(th)

    # Regularized per-class threshold refinement (shrunk 50% toward global)
    pc_th = np.full(oof_es.shape[1], best_g, dtype=np.float32)
    for j in range(oof_es.shape[1]):
        bj_th = best_g
        bj_f1 = sk_f1(y_es[:, j], (oof_es[:, j] >= best_g).astype(int), zero_division=0)
        for th in np.arange(max(0.15, best_g - 0.20), min(0.85, best_g + 0.21), 0.02):
            sc = sk_f1(y_es[:, j], (oof_es[:, j] >= th).astype(int), zero_division=0)
            if sc > bj_f1 + 0.005:
                bj_f1, bj_th = sc, float(th)
        pc_th[j] = 0.5 * best_g + 0.5 * bj_th
    return best_g, pc_th

# Blend Stage-1 + Stage-2 probabilities into a Super-Stacker Ensemble
oof_es_blend = 0.25 * oof_es_lr + 0.25 * oof_es_mlp + 0.10 * oof_es_knn + 0.15 * oof_es_xgb + 0.10 * oof_es_lgb + 0.15 * oof_es_cat
te_es_blend  = 0.25 * te_es_lr  + 0.25 * te_es_mlp  + 0.10 * te_es_knn  + 0.15 * te_es_xgb  + 0.10 * te_es_lgb  + 0.15 * te_es_cat

oof_st_blend = 0.35 * oof_st_mlp + 0.20 * oof_st_xgb + 0.20 * oof_st_lgb + 0.25 * oof_st_cat
te_st_blend  = 0.35 * te_st_mlp  + 0.20 * te_st_xgb  + 0.20 * te_st_lgb  + 0.25 * te_st_cat

models_to_eval = [
    ("FE-1: Cosine k-NN (Foundation) + MLP Status",   oof_es_knn,   te_es_knn,   oof_st_mlp,   te_st_mlp),
    ("FE-2: Multi-C LogReg (Foundation) + MLP Status", oof_es_lr,    te_es_lr,    oof_st_mlp,   te_st_mlp),
    ("FE-3: PyTorch Residual MLP (Joint ES + Status)", oof_es_mlp,   te_es_mlp,   oof_st_mlp,   te_st_mlp),
    ("FE-4: Stage-2 XGBoost Stacker (ES + Status)",    oof_es_xgb,   te_es_xgb,   oof_st_xgb,   te_st_xgb),
    ("FE-5: Stage-2 LightGBM Stacker (ES + Status)",   oof_es_lgb,   te_es_lgb,   oof_st_lgb,   te_st_lgb),
    ("FE-6: Stage-2 CatBoost Stacker (ES + Status)",   oof_es_cat,   te_es_cat,   oof_st_cat,   te_st_cat),
    ("FE-7: Super-Stacker Blend (Global OOF Th)",      oof_es_blend, te_es_blend, oof_st_blend, te_st_blend),
]

rows = []
best_yt, best_yp, best_row = None, None, None
for name, o_es, t_es, o_st, t_st in models_to_eval:
    g_th, pc_th = calibrate_oof_thresholds(o_es, o_st, Y_tr_es, Y_tr_st)
    th_use = g_th if "Global" in name else pc_th
    m, yt, yp = eval_probs(t_es, t_st, Y_te_es, Y_te_st, th_use)
    row = {"Model": name, "OOF_Th": round(g_th, 2), **m}
    rows.append(row)
    if best_row is None or row["E2E_F1"] > best_row["E2E_F1"]:
        best_row, best_yt, best_yp = row, yt, yp

# Also evaluate Super-Stacker Blend with Per-Class OOF Thresholds
g_th_b, pc_th_b = calibrate_oof_thresholds(oof_es_blend, oof_st_blend, Y_tr_es, Y_tr_st)
m_pc, yt_pc, yp_pc = eval_probs(te_es_blend, te_st_blend, Y_te_es, Y_te_st, pc_th_b)
row_pc = {"Model": "FE-8: Super-Stacker Blend (Per-Class OOF Th)", "OOF_Th": round(g_th_b, 2), **m_pc}
rows.append(row_pc)
if row_pc["E2E_F1"] > best_row["E2E_F1"]:
    best_row, best_yt, best_yp = row_pc, yt_pc, yp_pc

res_df = pd.DataFrame(rows).sort_values("E2E_F1", ascending=False).reset_index(drop=True)
print("\n=== FOUNDATION FEATURE ENGINEERING + TABULAR STACKING LEADERBOARD (Untouched Test Set) ===")
print(res_df.to_string(index=False))
print(f"\n=== BEST MODEL CLASSIFICATION REPORT: {best_row['Model']} ===")
print(classification_report(best_yt, best_yp, target_names=CLASS_NAMES, zero_division=0))

# Save Excel, Confusion Matrix & Bundle
res_df.to_excel(os.path.join(OUT_DIR, "foundation_stacking_results.xlsx"), index=False)

cm = confusion_matrix(best_yt, best_yp, labels=[0, 1, 2])
plt.figure(figsize=(6, 5))
plt.imshow(cm, cmap="Blues")
plt.title(f"{best_row['Model']}\nStatus Acc: {best_row['Status_Acc']*100:.2f}% | E2E F1: {best_row['E2E_F1']*100:.2f}%", fontsize=10)
plt.xticks(range(3), CLASS_NAMES, rotation=20)
plt.yticks(range(3), CLASS_NAMES)
plt.xlabel("Predicted Status")
plt.ylabel("Ground Truth Status")
for r in range(3):
    for c in range(3):
        color = "white" if cm[r, c] > cm.max() / 2 else "black"
        plt.text(c, r, str(cm[r, c]), ha="center", va="center", fontsize=11, fontweight="bold", color=color)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "cm_foundation_super_stacker.png"), dpi=300)
plt.show()

bundle_path = os.path.join(CKPT_DIR, "foundation_stacker_bundle.joblib")
joblib.dump({
    "es_list": ES_LIST,
    "class_names": CLASS_NAMES,
    "global_th": g_th_b,
    "per_class_th": pc_th_b,
    "full_scaler": full_scaler,
    "hc_scaler": hc_scaler,
    "pca_models": pca_models,
    "feat_selector": feat_selector,
    "lr_es_models": lr_es_models,
    "mlp_states": mlp_states,
    "st_models": st_models_saved,
}, bundle_path)
print(f"\nSaved full pipeline bundle -> {bundle_path}")
