# %% [CELL 10] Split Verification, CSV Export & Augmentation Visual Preview
# Note: The leak-free 80/20 split, offline 3x static augmentation, and on-the-fly
# DataLoaders were already created in Cells 4-6 (01_preprocessing.py).
# This cell verifies zero leakage, saves split CSVs, and previews augmentations.

# 1. Leakage & Balance Verification
overlap = set(tr_es["Image"]) & set(te_es["Image"])
assert len(overlap) == 0, f"Leakage found: {len(overlap)} shared images!"

print("=== Split Verification ===")
print(f"Train unique images      : {len(tr_es)} ({len(tr_es) / len(es_ml) * 100:.1f}%) | {len(tr_pr)} pairs")
print(f"Test  unique images      : {len(te_es)} ({len(te_es) / len(es_ml) * 100:.1f}%) | {len(te_pr)} pairs")
print(f"Static 3x Aug Train imgs : {len(tr_es_aug)} | {len(tr_pr_aug)} pairs")
print(f"Shared images (leakage)  : {len(overlap)}")

tr_es_cov = int((tr_es[ES_LIST].sum() > 0).sum())
te_es_cov = int((te_es[ES_LIST].sum() > 0).sum())
print(f"ES Coverage (Train/Test) : {tr_es_cov}/{len(ES_LIST)} | {te_es_cov}/{len(ES_LIST)}")

split_summary = pd.DataFrame({
    "Train_Count": tr_pr["Status"].value_counts().reindex(CLASS_NAMES, fill_value=0),
    "Train_%":     (tr_pr["Status"].value_counts(normalize=True).reindex(CLASS_NAMES, fill_value=0) * 100).round(2),
    "Test_Count":  te_pr["Status"].value_counts().reindex(CLASS_NAMES, fill_value=0),
    "Test_%":      (te_pr["Status"].value_counts(normalize=True).reindex(CLASS_NAMES, fill_value=0) * 100).round(2),
})
print("\n=== Train vs Test Status Balance ===")
print(split_summary.to_string())

# 2. Save Split CSVs for reproducibility
tr_es.to_csv(os.path.join(OUT_DIR, "train_es_multilabel.csv"), index=False)
te_es.to_csv(os.path.join(OUT_DIR, "test_es_multilabel.csv"), index=False)
tr_pr.to_csv(os.path.join(OUT_DIR, "train_pairs.csv"), index=False)
te_pr.to_csv(os.path.join(OUT_DIR, "test_pairs.csv"), index=False)
print(f"\nSaved split CSVs to: {OUT_DIR}")

# 3. Visual Preview: Original vs Static 3x Aug vs On-the-Fly Random Aug
sample_name = tr_es["Image"].iloc[0]
base, ext   = os.path.splitext(sample_name)
orig_im     = Image.open(os.path.join(IMG_224, sample_name))
stat1_im    = Image.open(os.path.join(TRAIN_AUG_224, f"aug1_{base}{ext}"))
stat2_im    = Image.open(os.path.join(TRAIN_AUG_224, f"aug2_{base}{ext}"))

mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
def denorm(t):
    return (t * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()

fig, axes = plt.subplots(2, 3, figsize=(12, 8))
axes[0, 0].imshow(orig_im);  axes[0, 0].set_title(f"Original\n({sample_name})")
axes[0, 1].imshow(stat1_im); axes[0, 1].set_title("Static Aug 1\n(Flip + Brightness)")
axes[0, 2].imshow(stat2_im); axes[0, 2].set_title("Static Aug 2\n(Rotate +/-8 + Contrast)")

for k in range(3):
    aug_t = train_tf_224(orig_im)
    axes[1, k].imshow(denorm(aug_t))
    axes[1, k].set_title(f"On-the-Fly Aug #{k+1}\n(Crop/Flip/Rot/Jitter/Erase)")

for ax in axes.flat:
    ax.axis("off")

plt.suptitle("Augmentation Preview (Static 3x vs On-the-Fly)", fontsize=12, fontweight="bold")
plt.tight_layout()
aug_prev_path = os.path.join(OUT_DIR, "augmentation_preview.png")
plt.savefig(aug_prev_path, dpi=200)
plt.show()
print("Saved augmentation preview:", aug_prev_path)
