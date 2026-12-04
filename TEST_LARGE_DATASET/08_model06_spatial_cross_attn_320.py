# %% [CELL 17] Model 06 — Unified ConvNeXt-Tiny + Multi-Head Spatial Cross-Attention (320x320)
class UnifiedAttentionAuditNet(nn.Module):
    def __init__(self, num_es, num_status=3, d_model=256, n_heads=4, dropout=0.35):
        super().__init__()
        base = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT)
        for name, param in base.named_parameters():
            if not any(name.startswith(f"features.{k}") for k in [5, 6, 7]):
                param.requires_grad = False
        self.features = base.features
        self.spatial_proj = nn.Sequential(nn.Linear(768, d_model), nn.LayerNorm(d_model))
        self.es_queries = nn.Embedding(num_es, d_model)
        self.cross_attn = nn.MultiheadAttention(
            d_model, num_heads=n_heads, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        self.es_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )
        self.status_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_status),
        )
        self.num_es = num_es

    def forward(self, x):
        kv = self.spatial_proj(self.features(x).flatten(2).transpose(1, 2))
        es_ids = torch.arange(self.num_es, device=x.device)
        q = self.es_queries(es_ids).unsqueeze(0).expand(x.size(0), -1, -1)
        h = self.norm1(q + self.cross_attn(q, kv, kv)[0])
        h = self.norm2(h + self.ffn(h))
        return self.es_head(h).squeeze(-1), self.status_head(h)

m6_attn_320, hist_m6 = run_train(
    UnifiedAttentionAuditNet(len(ES_LIST), d_model=256, n_heads=4, dropout=0.35),
    model_name="06: Spatial Cross-Attn ConvNeXt (320)",
    loader=tr_ld3,
    save_filename="model06_spatial_cross_attn_320.pth",
    epochs=25,
    lr_bb=1e-4,
    lr_hd=8e-4,
    alpha_es=2.0,
    smooth=0.05,
)

plt.figure(figsize=(7, 4))
plt.plot(range(1, len(hist_m6) + 1), hist_m6, marker="o", linewidth=1.8)
plt.title("06: Spatial Cross-Attn ConvNeXt (320) — Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "loss_06_spatial_cross_attn_320.png"), dpi=200)
plt.show()

evaluate_model(
    m6_attn_320,
    exp_name="06: Spatial Cross-Attn ConvNeXt (320)",
    loader=te_ld3,
    y_es_true=te_ds3.y_es,
    y_st_true=te_ds3.y_st,
    threshold=0.45,
    use_tta=True,
    cm_file="cm_06_spatial_cross_attn_320.png",
)
