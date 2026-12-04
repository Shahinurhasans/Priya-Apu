# %% [CELL 16] Model 05 — Unified Multi-Task ConvNeXt-Tiny (320x320 High Resolution)
m5_convnext_320, hist_m5 = run_train(
    UnifiedConvNeXt(len(ES_LIST), dropout=0.4),
    model_name="05: Unified ConvNeXt-Tiny (320)",
    loader=tr_ld3,
    save_filename="model05_convnext_tiny_320.pth",
    epochs=25,
    lr_bb=1e-4,
    lr_hd=8e-4,
)

plt.figure(figsize=(7, 4))
plt.plot(range(1, len(hist_m5) + 1), hist_m5, marker="o", linewidth=1.8)
plt.title("05: Unified ConvNeXt-Tiny (320) — Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "loss_05_convnext_tiny_320.png"), dpi=200)
plt.show()

evaluate_model(
    m5_convnext_320,
    exp_name="05: Unified ConvNeXt-Tiny (320)",
    loader=te_ld3,
    y_es_true=te_ds3.y_es,
    y_st_true=te_ds3.y_st,
    threshold=0.45,
    use_tta=True,
    cm_file="cm_05_convnext_tiny_320.png",
)
