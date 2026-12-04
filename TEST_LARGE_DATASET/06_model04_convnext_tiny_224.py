# %% [CELL 15] Model 04 — Unified Multi-Task ConvNeXt-Tiny (224x224, On-the-Fly Augmentation)
class UnifiedConvNeXt(nn.Module):
    def __init__(self, num_es, num_status=3, emb_dim=64, dropout=0.4):
        super().__init__()
        base = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT)
        for name, param in base.named_parameters():
            if not any(name.startswith(f"features.{k}") for k in [5, 6, 7]):
                param.requires_grad = False
        self.backbone = nn.Sequential(base.features, base.avgpool)
        self.es_head = nn.Sequential(
            nn.LayerNorm(768),
            nn.Dropout(dropout),
            nn.Linear(768, num_es),
        )
        self.es_emb = nn.Embedding(num_es, emb_dim)
        self.status_head = nn.Sequential(
            nn.Linear(768 + emb_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_status),
        )
        self.num_es = num_es

    def forward(self, x):
        feat = self.backbone(x).flatten(1)
        es_ids = torch.arange(self.num_es, device=x.device)
        emb = self.es_emb(es_ids).unsqueeze(0).expand(x.size(0), -1, -1)
        return self.es_head(feat), self.status_head(
            torch.cat([feat.unsqueeze(1).expand(-1, self.num_es, -1), emb], dim=-1)
        )

m4_convnext_224, hist_m4 = run_train(
    UnifiedConvNeXt(len(ES_LIST), dropout=0.4),
    model_name="04: Unified ConvNeXt-Tiny (224)",
    loader=tr_ld2,
    save_filename="model04_convnext_tiny_224.pth",
    epochs=25,
    lr_bb=1e-4,
    lr_hd=8e-4,
)

plt.figure(figsize=(7, 4))
plt.plot(range(1, len(hist_m4) + 1), hist_m4, marker="o", linewidth=1.8)
plt.title("04: Unified ConvNeXt-Tiny (224) — Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "loss_04_convnext_tiny_224.png"), dpi=200)
plt.show()

evaluate_model(
    m4_convnext_224,
    exp_name="04: Unified ConvNeXt-Tiny (224)",
    loader=te_ld2,
    y_es_true=te_ds2.y_es,
    y_st_true=te_ds2.y_st,
    threshold=0.45,
    use_tta=True,
    cm_file="cm_04_convnext_tiny_224.png",
)
