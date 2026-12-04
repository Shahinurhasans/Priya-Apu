# %% [CELL 19] Model 08 — Heterogeneous Ensemble (ConvNeXt-Tiny 320 + EfficientNetV2-S 320)
class EnsembleAuditNet(nn.Module):
    def __init__(self, m1, m2):
        super().__init__()
        self.m1 = m1
        self.m2 = m2

    def forward(self, x):
        e1, s1 = self.m1(x)
        e2, s2 = self.m2(x)
        return (e1 + e2) / 2.0, (s1 + s2) / 2.0

# Reload from saved checkpoints automatically if not currently in memory
if "m5_convnext_320" not in globals():
    m5_convnext_320 = UnifiedConvNeXt(len(ES_LIST), dropout=0.4)
    ckpt5 = torch.load(os.path.join(CKPT_DIR, "model05_convnext_tiny_320.pth"), map_location=device)
    m5_convnext_320.load_state_dict(ckpt5["state_dict"])
    print("Reloaded m5_convnext_320 from checkpoint.")

if "m7_effnet_320" not in globals():
    m7_effnet_320 = UnifiedEffNetV2(len(ES_LIST), dropout=0.3)
    ckpt7 = torch.load(os.path.join(CKPT_DIR, "model07_effnetv2_s_320.pth"), map_location=device)
    m7_effnet_320.load_state_dict(ckpt7["state_dict"])
    print("Reloaded m7_effnet_320 from checkpoint.")

m8_ensemble_320 = EnsembleAuditNet(unwrap_model(m5_convnext_320), unwrap_model(m7_effnet_320)).to(device)

# Save combined ensemble bundle for later inference/demo
ens_ckpt_path = os.path.join(CKPT_DIR, "model08_ensemble_convnext_effnetv2_320.pth")
torch.save({
    "model_name": "08: Ensemble ConvNeXt-Tiny + EfficientNetV2-S (320)",
    "convnext_state_dict": unwrap_model(m5_convnext_320).state_dict(),
    "effnetv2_state_dict": unwrap_model(m7_effnet_320).state_dict(),
    "es_list": ES_LIST,
    "class_names": CLASS_NAMES,
}, ens_ckpt_path)
print(f"Saved Ensemble checkpoint -> {ens_ckpt_path}")

# Evaluate Ensemble at th=0.45 and th=0.40 with Horizontal-Flip TTA
evaluate_model(
    m8_ensemble_320,
    exp_name="08a: Ensemble ConvNeXt+EffNetV2 (320, th=0.45)",
    loader=te_ld3,
    y_es_true=te_ds3.y_es,
    y_st_true=te_ds3.y_st,
    threshold=0.45,
    use_tta=True,
    cm_file="cm_08_ensemble_convnext_effnetv2_320_th045.png",
)

evaluate_model(
    m8_ensemble_320,
    exp_name="08b: Ensemble ConvNeXt+EffNetV2 (320, th=0.40)",
    loader=te_ld3,
    y_es_true=te_ds3.y_es,
    y_st_true=te_ds3.y_st,
    threshold=0.40,
    use_tta=True,
    cm_file="cm_08_ensemble_convnext_effnetv2_320_th040.png",
)
