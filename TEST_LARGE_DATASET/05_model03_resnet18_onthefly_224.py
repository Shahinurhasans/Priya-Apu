# %% [CELL 14] Model 03 — Unified Multi-Task ResNet-18 (224x224, On-the-Fly Augmentation)
m3_resnet_otf, hist_m3 = run_train(
    UnifiedAuditNet(len(ES_LIST)),
    model_name="03: Unified ResNet-18 OnTheFlyAug (224)",
    loader=tr_ld2,
    save_filename="model03_resnet18_onthefly_224.pth",
    epochs=25,
    lr_bb=1e-4,
    lr_hd=1e-3,
)

# Plot training loss curve
plt.figure(figsize=(7, 4))
plt.plot(range(1, len(hist_m3) + 1), hist_m3, marker="o", linewidth=1.8)
plt.title("03: Unified ResNet-18 OnTheFlyAug (224) — Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "loss_03_resnet18_onthefly_224.png"), dpi=200)
plt.show()

evaluate_model(
    m3_resnet_otf,
    exp_name="03: Unified ResNet-18 OnTheFlyAug (224)",
    loader=te_ld2,
    y_es_true=te_ds2.y_es,
    y_st_true=te_ds2.y_st,
    threshold=0.45,
    use_tta=True,
    cm_file="cm_03_resnet18_onthefly_224.png",
)
