# %% [CELL 1] Imports, Reproducibility Seed, 2x T4 GPU Setup & Kaggle Paths
import os
import re
import numpy as np
import pandas as pd
import torch

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_GPUS = torch.cuda.device_count()
print(f"Device   : {device} | GPUs available: {NUM_GPUS}")
for i in range(NUM_GPUS):
    print(f"  GPU {i}  : {torch.cuda.get_device_name(i)}")

# Primary Kaggle path with automatic local fallback
KAGGLE_BASE = "/kaggle/working/ES_dataset/Priya Apu Final Dataset"
LOCAL_BASE  = r"F:\PRIYA APU FINAL\Priya Apu Final Dataset"
DATA_BASE   = KAGGLE_BASE if os.path.exists(KAGGLE_BASE) else LOCAL_BASE

EXCEL_DIR = os.path.join(DATA_BASE, "Excels")
IMG_ROOT  = os.path.join(DATA_BASE, "Images")

print(f"\nUsing DATA_BASE : {DATA_BASE}")
print(f"Excel files     : {sorted(os.listdir(EXCEL_DIR))}")
print(f"Image folders   : {[d for d in sorted(os.listdir(IMG_ROOT)) if os.path.isdir(os.path.join(IMG_ROOT, d))]}")


# %% [CELL 2] Read, Clean, Normalize & Deduplicate All 6 Excel Sources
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

# (excel_file, image_folder, file_prefix, img_col, es_col, status_col, source_tag, id_range)
# id_range=(lo, hi) ensures zero overlap across the three BD_P_01 Excel files:
#   BD_P_01_01_280.xlsx  -> images 1..280
#   BD_P_01_280_380.xlsx -> images 281..380
#   BD_P_01_380_552.xlsx -> images 381..552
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

def load_all_data():
    dfs = []
    for xl_file, img_folder, prefix, img_col, es_col, st_col, tag, id_range in SOURCES:
        xl_path = os.path.join(EXCEL_DIR, xl_file)
        img_dir = os.path.join(IMG_ROOT, img_folder)
        disk_map = {
            f.strip().lower(): f
            for f in os.listdir(img_dir)
            if os.path.isfile(os.path.join(img_dir, f))
        }
        raw = pd.read_excel(xl_path)
        df = pd.DataFrame({
            "Image":   raw[img_col].apply(lambda x: resolve_image(x, prefix, disk_map)),
            "ES":      raw[es_col].apply(normalize_es),
            "Status":  raw[st_col].astype(str).str.strip().str.lower().map(STATUS_MAP),
            "src_dir": img_dir,
            "source":  tag,
        })
        n_raw = len(df)
        n_no_img = int(df["Image"].isna().sum())
        n_no_es  = int(df["ES"].isna().sum())
        n_no_st  = int(df["Status"].isna().sum())
        df = df.dropna(subset=["Image", "ES", "Status"]).copy()

        # Restrict BD_P_01 files to their non-overlapping image ID ranges
        if id_range is not None:
            lo, hi = id_range
            img_num = df["Image"].str.extract(r"(\d+)\.")[0].astype(int)
            df = df[(img_num >= lo) & (img_num <= hi)].copy()

        df["img_path"] = df["Image"].apply(lambda x: os.path.join(img_dir, x))
        print(
            f"{xl_file:24s} | raw={n_raw:4d} | valid={len(df):4d} | "
            f"uniq_img={df['Image'].nunique():3d} | "
            f"dropped(no_img={n_no_img}, no_es={n_no_es}, no_st={n_no_st})"
        )
        dfs.append(df)

    df_all = pd.concat(dfs, ignore_index=True)
    n_overlap = int((df_all.groupby("Image")["source"].nunique() > 1).sum())
    assert n_overlap == 0, f"Found {n_overlap} images overlapping across sources!"
    before_dedup = len(df_all)

    # Deduplicate overlapping (Image, ES) pairs by safety priority
    df_all = (
        df_all.assign(_p=df_all["Status"].map(PRIO_MAP))
        .sort_values("_p")
        .drop_duplicates(subset=["Image", "ES"], keep="first")
        .sort_index()
        .drop(columns=["_p"])
        .reset_index(drop=True)
    )

    print(f"\nCombined: {before_dedup} rows -> {len(df_all)} deduplicated pairs")
    print(f"Unique images : {df_all['Image'].nunique()}")
    print(f"Unique ES     : {df_all['ES'].nunique()}")
    return df_all

df_all = load_all_data()


# %% [CELL 3] Inspect Status Counts, ES Threshold Options & Sample Rows
print("=== Status Distribution ===")
print(df_all["Status"].value_counts().to_string())

print("\n=== ES Threshold Preview ===")
es_counts = df_all.groupby("ES")["Image"].nunique().sort_values(ascending=False)
for thr in [5, 10, 15, 20]:
    valid_es = es_counts[es_counts > thr].index
    sub = df_all[df_all["ES"].isin(valid_es)]
    print(f"ES > {thr:2d} images -> {len(valid_es):2d} ES codes | {sub['Image'].nunique():4d} images | {len(sub):4d} pairs")

print("\n=== First 10 Clean Rows ===")
print(df_all[["Image", "ES", "Status", "source"]].head(10).to_string(index=False))
