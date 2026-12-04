# %% [CELL 18] Model 07 — Unified EfficientNetV2-S with Dual Avg+Max Pooling (320x320)
class UnifiedEffNetV2(nn.Module):
    def __init__(self, num_es, num_status=3, emb_dim=64, dropout=0.3):
        super().__init__()
        base = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.DEFAULT)
        for name, param in base.named_parameters():
            if not any(name.startswith(f"features.{k}") for k in [5, 6, 7]):
                param.requires_grad = False
        self.features = base.features
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.maxpool = nn.AdaptiveMaxPool2d(1)
        self.proj = nn.Sequential(
            nn.Linear(2560, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.es_head = nn.Linear(512, num_es)
        self.es_emb = nn.Embedding(num_es, emb_dim)
        self.status_head = nn.Sequential(
            nn.Linear(512 + emb_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_status),
        )
        self.num_es = num_es

    def forward(self, x):
        fm = self.features(x)
        feat = self.proj(torch.cat([self.avgpool(fm).flatten(1), self.maxpool(fm).flatten(1)], dim=1))
        es_ids = torch.arange(self.num_es, device=x.device)
        emb = self.es_emb(es_ids).unsqueeze(0).expand(x.size(0), -1, -1)
        return self.es_head(feat), self.status_head(
            torch.cat([feat.unsqueeze(1).expand(-1, self.num_es, -1), emb], dim=-1)
        )

m7_effnet_320, hist_m7 = run_train(
    UnifiedEffNetV2(len(ES_LIST), dropout=0.3),
    model_name="07: Unified EfficientNetV2-S AvgMax (320)",
    loader=tr_ld3,
    save_filename="model07_effnetv2_s_320.pth",
    epochs=25,
    lr_bb=5e-5,
    lr_hd=5e-4,
    alpha_es=3.0,
    smooth=0.05,
)

plt.figure(figsize=(7, 4))
plt.plot(range(1, len(hist_m7) + 1), hist_m7, marker="o", linewidth=1.8)
plt.title("07: Unified EfficientNetV2-S AvgMax (320) — Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "loss_07_effnetv2_s_320.png"), dpi=200)
plt.show()

evaluate_model(
    m7_effnet_320,
    exp_name="07: Unified EfficientNetV2-S AvgMax (320)",
    loader=te_ld3,
    y_es_true=te_ds3.y_es,
    y_st_true=te_ds3.y_st,
    threshold=0.45,
    use_tta=True,
    cm_file="cm_07_effnetv2_s_320.png",
)
