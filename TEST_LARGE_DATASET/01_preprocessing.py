# %% [CELL 4] Filter (ES >= 20), Preprocess Images (224x224 & 320x320) & Leak-Free 80/20 Split
import shutil
from PIL import Image, ImageOps, ImageEnhance
from sklearn.model_selection import StratifiedShuffleSplit
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

MIN_ES_IMAGES = 20   # Change to 5 or 10 if you want more ES codes

# Filter to ES codes with at least MIN_ES_IMAGES unique images
es_counts = df_all.groupby("ES")["Image"].nunique()
valid_es  = es_counts[es_counts >= MIN_ES_IMAGES].index
comb_df   = df_all[df_all["ES"].isin(valid_es)].copy().reset_index(drop=True)

ES_LIST  = sorted(comb_df["ES"].unique())
ES_TO_ID = {es: i for i, es in enumerate(ES_LIST)}
comb_df["status_id"] = comb_df["Status"].map(STATUS_TO_ID)
comb_df["es_id"]     = comb_df["ES"].map(ES_TO_ID)

print(f"Filtered (ES >= {MIN_ES_IMAGES}): {comb_df['Image'].nunique()} images | {len(comb_df)} pairs | {len(ES_LIST)} ES codes")
print(comb_df["Status"].value_counts().to_string())

# Preprocess all unique images once (EXIF fix, RGB, resize to 224x224 & 320x320)
WORK_DIR = "/kaggle/working/es_runs" if os.path.exists("/kaggle/working") else os.path.join(DATA_BASE, "es_runs")
IMG_224  = os.path.join(WORK_DIR, "comb_224")
IMG_320  = os.path.join(WORK_DIR, "comb_320")
OUT_DIR  = os.path.join(WORK_DIR, "outputs")
for d in [IMG_224, IMG_320, OUT_DIR]:
    os.makedirs(d, exist_ok=True)

unique_img_df = comb_df[["Image", "img_path"]].drop_duplicates("Image").reset_index(drop=True)
for idx, row in enumerate(unique_img_df.itertuples(index=False), 1):
    p2 = os.path.join(IMG_224, row.Image)
    p3 = os.path.join(IMG_320, row.Image)
    if not (os.path.exists(p2) and os.path.exists(p3)):
        with Image.open(row.img_path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.resize((224, 224), Image.Resampling.BILINEAR).save(p2, quality=95)
            im.resize((320, 320), Image.Resampling.BILINEAR).save(p3, quality=95)
    if idx % 200 == 0 or idx == len(unique_img_df):
        print(f"  Preprocessed {idx}/{len(unique_img_df)} images (224x224 & 320x320)")

# Build multi-label ES matrix (1 row per unique image) & worst-case status for stratification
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

# Leak-free 80/20 stratified split grouped strictly by unique image
splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
tr_idx, te_idx = next(splitter.split(es_ml, es_ml["img_status"]))
tr_imgs = set(es_ml.iloc[tr_idx]["Image"])
te_imgs = set(es_ml.iloc[te_idx]["Image"])
assert len(tr_imgs & te_imgs) == 0, "Data leakage detected!"

tr_es = es_ml[es_ml["Image"].isin(tr_imgs)].reset_index(drop=True)
te_es = es_ml[es_ml["Image"].isin(te_imgs)].reset_index(drop=True)
tr_pr = comb_df[comb_df["Image"].isin(tr_imgs)].reset_index(drop=True)
te_pr = comb_df[comb_df["Image"].isin(te_imgs)].reset_index(drop=True)

print(f"\nTrain : {len(tr_es)} images ({len(tr_pr)} pairs)")
print(f"Test  : {len(te_es)} images ({len(te_pr)} pairs)")
print(f"ES Coverage (Train / Test): {int((tr_es[ES_LIST].sum() > 0).sum())} / {int((te_es[ES_LIST].sum() > 0).sum())}")


# %% [CELL 5] Offline 3x Static Augmentation (Train Only — for Approach 01 & 02)
TRAIN_AUG_224 = os.path.join(WORK_DIR, "train_aug_224")
if os.path.exists(TRAIN_AUG_224):
    shutil.rmtree(TRAIN_AUG_224)
os.makedirs(TRAIN_AUG_224, exist_ok=True)

aug_es_rows, aug_pr_rows = [], []
for idx, row in tr_es.iterrows():
    fname = row["Image"]
    base, ext = os.path.splitext(fname)
    img_pairs = tr_pr[tr_pr["Image"] == fname]

    with Image.open(os.path.join(IMG_224, fname)) as im:
        # 1. Original
        im.save(os.path.join(TRAIN_AUG_224, fname), quality=95)
        # 2. Horizontal flip + mild brightness boost
        aug1_name = f"aug1_{base}{ext}"
        ImageEnhance.Brightness(ImageOps.mirror(im)).enhance(1.12).save(
            os.path.join(TRAIN_AUG_224, aug1_name), quality=95
        )
        # 3. Mild rotation (+/- 8 deg) + mild contrast boost
        aug2_name = f"aug2_{base}{ext}"
        angle = 8 if idx % 2 == 0 else -8
        ImageEnhance.Contrast(im.rotate(angle, resample=Image.Resampling.BILINEAR)).enhance(1.12).save(
            os.path.join(TRAIN_AUG_224, aug2_name), quality=95
        )

    for new_fname in (fname, aug1_name, aug2_name):
        r = row.copy()
        r["Image"] = new_fname
        aug_es_rows.append(r)

        p = img_pairs.copy()
        p["Image"] = new_fname
        aug_pr_rows.append(p)

tr_es_aug = pd.DataFrame(aug_es_rows).reset_index(drop=True)
tr_pr_aug = pd.concat(aug_pr_rows, ignore_index=True)

print(f"Static 3x Train Aug: {len(tr_es)} -> {len(tr_es_aug)} images ({len(tr_pr_aug)} pairs)")


# %% [CELL 6] AuditDataset, DataLoaders (224 Static, 224 On-the-Fly, 320 On-the-Fly) & Loss Weights
def make_transforms(sz):
    tr_tf = transforms.Compose([
        transforms.RandomResizedCrop(sz, scale=(0.80, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=12),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.12)),
    ])
    te_tf = transforms.Compose([
        transforms.Resize((sz, sz)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return tr_tf, te_tf

class AuditDataset(Dataset):
    def __init__(self, es_df, pairs_df, img_folder, transform):
        self.img_names  = es_df["Image"].tolist()
        self.img_folder = img_folder
        self.transform  = transform
        self.y_es = torch.tensor(es_df[ES_LIST].values, dtype=torch.float32)
        y_st = (
            pairs_df.drop_duplicates(subset=["Image", "ES"], keep="first")
            .pivot(index="Image", columns="ES", values="status_id")
            .reindex(index=es_df["Image"], columns=ES_LIST)
            .fillna(-100)
            .values
        )
        self.y_st = torch.tensor(y_st, dtype=torch.long)

    def __len__(self):
        return len(self.img_names)

    def __getitem__(self, idx):
        img = Image.open(os.path.join(self.img_folder, self.img_names[idx])).convert("RGB")
        return self.transform(img), self.y_es[idx], self.y_st[idx]

train_tf_224, test_tf_224 = make_transforms(224)
train_tf_320, test_tf_320 = make_transforms(320)

BATCH_SIZE  = 32 if NUM_GPUS >= 2 else 16
NUM_WORKERS = 2 if os.path.exists("/kaggle/working") else 0

# 224x224 Static 3x Aug (for Approach 01 & 02)
tr_ds2_static = AuditDataset(tr_es_aug, tr_pr_aug, TRAIN_AUG_224, test_tf_224)
tr_ld2_static = DataLoader(tr_ds2_static, batch_size=BATCH_SIZE, shuffle=True, drop_last=True, num_workers=NUM_WORKERS, pin_memory=True)

# 224x224 On-the-Fly Aug (for Approach 03, 04, 09a)
tr_ds2 = AuditDataset(tr_es, tr_pr, IMG_224, train_tf_224)
te_ds2 = AuditDataset(te_es, te_pr, IMG_224, test_tf_224)
tr_ld2 = DataLoader(tr_ds2, batch_size=BATCH_SIZE, shuffle=True, drop_last=True, num_workers=NUM_WORKERS, pin_memory=True)
te_ld2 = DataLoader(te_ds2, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

# 320x320 On-the-Fly Aug (for Approach 05, 06, 07, 08, 09b)
tr_ds3 = AuditDataset(tr_es, tr_pr, IMG_320, train_tf_320)
te_ds3 = AuditDataset(te_es, te_pr, IMG_320, test_tf_320)
tr_ld3 = DataLoader(tr_ds3, batch_size=BATCH_SIZE, shuffle=True, drop_last=True, num_workers=NUM_WORKERS, pin_memory=True)
te_ld3 = DataLoader(te_ds3, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

# Class-imbalance weights computed strictly on Train
pos_c    = tr_ds2.y_es.sum(0).clamp(min=1)
bce_comb = nn.BCEWithLogitsLoss(pos_weight=torch.sqrt((len(tr_ds2) - pos_c) / pos_c).to(device))

vst      = tr_ds2.y_st[tr_ds2.y_st != -100].numpy()
st_cnt   = np.bincount(vst, minlength=3)
stw_comb = torch.tensor(len(vst) / (3.0 * st_cnt), dtype=torch.float32).to(device)

print(f"Batch size          : {BATCH_SIZE} (NUM_GPUS={NUM_GPUS})")
print(f"Status class weights: {stw_comb.cpu().numpy().round(3)}")
print("DataLoaders ready   : tr_ld2_static | tr_ld2 / te_ld2 | tr_ld3 / te_ld3")
