# %% [CELL 22] Final Comparison Table, Excel Export & All-Models Metric Chart
results_df = pd.DataFrame(experiment_log).sort_values("E2E_F1", ascending=False).reset_index(drop=True)

print("=== FINAL ALL-MODELS COMPARISON (Sorted by E2E_F1) ===")
print(results_df.to_string(index=False))

xlsx_path = os.path.join(OUT_DIR, "all_models_comparison.xlsx")
csv_path  = os.path.join(OUT_DIR, "all_models_comparison.csv")
results_df.to_excel(xlsx_path, index=False)
results_df.to_csv(csv_path, index=False)
print(f"\nSaved comparison Excel -> {xlsx_path}")
print(f"Saved comparison CSV   -> {csv_path}")

# Grouped horizontal bar chart comparing key metrics across all runs
plot_df = results_df.iloc[::-1].reset_index(drop=True)
y = np.arange(len(plot_df))
h = 0.20

fig, ax = plt.subplots(figsize=(13, max(6, len(plot_df) * 0.65)))
ax.barh(y + 1.5 * h, plot_df["ES_F1"],      height=h, label="ES Micro-F1",     color="#1f77b4")
ax.barh(y + 0.5 * h, plot_df["Status_Acc"], height=h, label="Status Accuracy", color="#2ca02c")
ax.barh(y - 0.5 * h, plot_df["Status_F1"],  height=h, label="Status Macro-F1", color="#ff7f0e")
ax.barh(y - 1.5 * h, plot_df["E2E_F1"],     height=h, label="End-to-End F1",   color="#d62728")

ax.set_yticks(y)
ax.set_yticklabels(plot_df["Experiment"], fontsize=9)
ax.set_xlim(0, 1.05)
ax.set_xlabel("Score (0.0 – 1.0)")
ax.set_title("All Models Comparison on Large Combined Dataset", fontsize=12, fontweight="bold")
ax.legend(loc="lower right")
ax.grid(axis="x", alpha=0.3)

plt.tight_layout()
chart_path = os.path.join(OUT_DIR, "all_models_comparison.png")
plt.savefig(chart_path, dpi=300)
plt.show()
print(f"Saved comparison chart -> {chart_path}")


# %% [CELL 23] 5-Photo Unseen Test Visual Audit Demo (Using Saved Ensemble Checkpoint)
demo_net = m8_ensemble_320 if "m8_ensemble_320" in globals() else None
if demo_net is None:
    ckpt = torch.load(
        os.path.join(CKPT_DIR, "model08_ensemble_convnext_effnetv2_320.pth"),
        map_location=device,
    )
    _cn = UnifiedConvNeXt(len(ES_LIST), dropout=0.4)
    _ef = UnifiedEffNetV2(len(ES_LIST), dropout=0.3)
    _cn.load_state_dict(ckpt["convnext_state_dict"])
    _ef.load_state_dict(ckpt["effnetv2_state_dict"])
    demo_net = EnsembleAuditNet(_cn, _ef).to(device)
    print("Reloaded EnsembleAuditNet from checkpoint for visual demo.")

demo_net = unwrap_model(demo_net).to(device).eval()
DEMO_TH  = 0.45

rng = np.random.default_rng(SEED)
demo_indices = rng.choice(len(te_es), size=min(5, len(te_es)), replace=False)

fig, axes = plt.subplots(1, len(demo_indices), figsize=(4.4 * len(demo_indices), 6.2))
if len(demo_indices) == 1:
    axes = [axes]

with torch.no_grad():
    for ax, idx in zip(axes, demo_indices):
        fname = te_es.iloc[idx]["Image"]
        raw_im = Image.open(os.path.join(IMG_320, fname)).convert("RGB")
        x_t = test_tf_320(raw_im).unsqueeze(0).to(device)

        # Horizontal-Flip TTA
        e1, s1 = demo_net(x_t)
        e2, s2 = demo_net(torch.flip(x_t, dims=[3]))
        es_prob = ((torch.sigmoid(e1) + torch.sigmoid(e2)) / 2.0)[0].cpu().numpy()
        st_pred = ((torch.softmax(s1, -1) + torch.softmax(s2, -1)) / 2.0)[0].argmax(-1).cpu().numpy()

        pred_ids = np.where(es_prob >= DEMO_TH)[0]
        if len(pred_ids) == 0:
            pred_ids = np.array([int(np.argmax(es_prob))])

        gt_rows = te_pr[te_pr["Image"] == fname][["ES", "Status"]].values
        gt_txt  = "\n".join([f"  {es}: {st}" for es, st in gt_rows[:5]])
        if len(gt_rows) > 5:
            gt_txt += f"\n  (+{len(gt_rows) - 5} more)"

        pr_txt = "\n".join([f"  {ES_LIST[j]} ({es_prob[j]:.2f}): {CLASS_NAMES[st_pred[j]]}" for j in pred_ids[:5]])
        if len(pred_ids) > 5:
            pr_txt += f"\n  (+{len(pred_ids) - 5} more)"

        ax.imshow(raw_im)
        ax.set_title(fname, fontsize=9, fontweight="bold")
        ax.axis("off")
        ax.text(
            0.0, -0.05,
            f"Ground Truth:\n{gt_txt}\n\nPredicted (th={DEMO_TH}):\n{pr_txt}",
            transform=ax.transAxes,
            fontsize=7.8,
            va="top",
            ha="left",
            family="monospace",
        )

plt.suptitle("5-Photo Unseen Test Visual Audit Demo — Ensemble (ConvNeXt-Tiny + EfficientNetV2-S)", fontsize=12, fontweight="bold")
plt.tight_layout(rect=[0, 0.28, 1, 0.95])
demo_path = os.path.join(OUT_DIR, "visual_audit_demo_5photos.png")
plt.savefig(demo_path, dpi=300, bbox_inches="tight")
plt.show()
print(f"Saved 5-photo visual audit demo -> {demo_path}")
