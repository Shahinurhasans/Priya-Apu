# %% [CELL 7] EDA 1 — Compliance Status Distribution & ES Checkpoint Counts
import matplotlib.pyplot as plt

full_pairs_df = pd.concat([tr_pr, te_pr], ignore_index=True)

fig, axes = plt.subplots(1, 2, figsize=(16, 5))

# Plot 1: 3-Class Compliance Status Balance (Full / Train / Test)
x = np.arange(len(CLASS_NAMES))
w = 0.25
full_st = full_pairs_df["Status"].value_counts().reindex(CLASS_NAMES, fill_value=0)
tr_st   = tr_pr["Status"].value_counts().reindex(CLASS_NAMES, fill_value=0)
te_st   = te_pr["Status"].value_counts().reindex(CLASS_NAMES, fill_value=0)

b1 = axes[0].bar(x - w, full_st.values, width=w, label="Full",  color="#1f77b4")
b2 = axes[0].bar(x,     tr_st.values,   width=w, label="Train", color="#2ca02c")
b3 = axes[0].bar(x + w, te_st.values,   width=w, label="Test",  color="#ff7f0e")
axes[0].set_xticks(x)
axes[0].set_xticklabels(CLASS_NAMES)
axes[0].set_title(f"Compliance Status Distribution (ES >= {MIN_ES_IMAGES})")
axes[0].set_ylabel("Number of (Image, ES) Pairs")
axes[0].legend()
for bars in (b1, b2, b3):
    for bar in bars:
        h = int(bar.get_height())
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 8, str(h), ha="center", va="bottom", fontsize=8, fontweight="bold")

# Plot 2: Image Counts per ES Checkpoint
es_counts_plot = full_pairs_df["ES"].value_counts()
axes[1].bar(es_counts_plot.index, es_counts_plot.values, color="#1f77b4")
axes[1].set_title(f"Sample Count per ES Checkpoint ({len(ES_LIST)} Checkpoints)")
axes[1].set_ylabel("Number of Images")
axes[1].tick_params(axis="x", rotation=70, labelsize=8)

plt.tight_layout()
eda_plot_path = os.path.join(OUT_DIR, "eda_summary.png")
plt.savefig(eda_plot_path, dpi=300)
plt.show()
print("Saved EDA figure:", eda_plot_path)


# %% [CELL 8] EDA 2 — Labels per Image, Source Breakdown & Status per ES Checkpoint
fig, axes = plt.subplots(1, 3, figsize=(20, 5))

# Plot 1: Multi-label cardinality (number of ES checkpoints per image)
labels_per_img = full_pairs_df.groupby("Image")["ES"].nunique().value_counts().sort_index()
axes[0].bar(labels_per_img.index.astype(str), labels_per_img.values, color="#9467bd")
axes[0].set_title("ES Checkpoints per Image (Multi-Label Cardinality)")
axes[0].set_xlabel("Number of ES Codes in One Image")
axes[0].set_ylabel("Number of Images")
for i, v in enumerate(labels_per_img.values):
    axes[0].text(i, v + 3, str(v), ha="center", fontsize=8, fontweight="bold")

# Plot 2: Pairs per Data Source
src_counts = full_pairs_df["source"].value_counts()
axes[1].bar(src_counts.index, src_counts.values, color="#17becf")
axes[1].set_title("Valid (Image, ES) Pairs by Source")
axes[1].set_ylabel("Number of Pairs")
axes[1].tick_params(axis="x", rotation=30)
for i, v in enumerate(src_counts.values):
    axes[1].text(i, v + 5, str(v), ha="center", fontsize=8, fontweight="bold")

# Plot 3: Stacked Status Breakdown across Top 15 ES Checkpoints
top15_es = es_counts_plot.head(15).index
ct = pd.crosstab(full_pairs_df["ES"], full_pairs_df["Status"]).reindex(index=top15_es, columns=CLASS_NAMES, fill_value=0)
bottom = np.zeros(len(top15_es))
colors = {"Acceptable": "#2ca02c", "Unacceptable": "#d62728", "Onsite Verification": "#ff7f0e"}
for cls in CLASS_NAMES:
    axes[2].bar(top15_es, ct[cls].values, bottom=bottom, label=cls, color=colors[cls])
    bottom += ct[cls].values
axes[2].set_title("Status Breakdown — Top 15 ES Checkpoints")
axes[2].set_ylabel("Number of Pairs")
axes[2].tick_params(axis="x", rotation=60, labelsize=8)
axes[2].legend(fontsize=8)

plt.tight_layout()
eda_detail_path = os.path.join(OUT_DIR, "eda_detailed.png")
plt.savefig(eda_detail_path, dpi=300)
plt.show()
print("Saved detailed EDA figure:", eda_detail_path)


# %% [CELL 9] EDA 3 — Visual Inspection of 8 Random Preprocessed Images
rng = np.random.default_rng(SEED)
sample_imgs = rng.choice(tr_es["Image"].values, size=min(8, len(tr_es)), replace=False)

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
for ax, fname in zip(axes.flat, sample_imgs):
    img = Image.open(os.path.join(IMG_224, fname))
    ax.imshow(img)
    pairs = tr_pr[tr_pr["Image"] == fname][["ES", "Status"]].values
    label_lines = [f"{es}: {st[:6]}" for es, st in pairs[:4]]
    if len(pairs) > 4:
        label_lines.append(f"+{len(pairs) - 4} more")
    ax.set_title(f"{fname}\n" + " | ".join(label_lines), fontsize=8)
    ax.axis("off")

plt.suptitle("Sample Preprocessed Training Images & Ground-Truth Labels", fontsize=12, fontweight="bold")
plt.tight_layout()
sample_grid_path = os.path.join(OUT_DIR, "eda_sample_images.png")
plt.savefig(sample_grid_path, dpi=200)
plt.show()
print("Saved sample grid:", sample_grid_path)
