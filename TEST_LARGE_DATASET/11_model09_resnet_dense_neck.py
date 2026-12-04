# %% [CELL 20] Model 09a — Unified ResNet-18 + Multi-Layer Dense Neck (224x224)
class UnifiedResNetDense(nn.Module):
    def __init__(self, num_es, backbone_name="resnet50", num_status=3, emb_dim=64, dropout=0.35):
        super().__init__()
        if backbone_name == "resnet50":
            base = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
            in_dim = 2048
        else:
            base = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            in_dim = 512

        for name, param in base.named_parameters():
            if not (name.startswith("layer3") or name.startswith("layer4")):
                param.requires_grad = False
        self.backbone = nn.Sequential(*list(base.children())[:-1])

        self.dense_neck = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.es_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_es),
        )
        self.es_emb = nn.Embedding(num_es, emb_dim)
        self.status_head = nn.Sequential(
            nn.Linear(256 + emb_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_status),
        )
        self.num_es = num_es

    def forward(self, x):
        feat = self.dense_neck(self.backbone(x).flatten(1))
        es_logits = self.es_head(feat)
        es_ids = torch.arange(self.num_es, device=x.device)
        emb = self.es_emb(es_ids).unsqueeze(0).expand(x.size(0), -1, -1)
        feat_exp = feat.unsqueeze(1).expand(-1, self.num_es, -1)
        status_logits = self.status_head(torch.cat([feat_exp, emb], dim=-1))
        return es_logits, status_logits

m9a_rn18_dense, hist_m9a = run_train(
    UnifiedResNetDense(len(ES_LIST), backbone_name="resnet18", dropout=0.35),
    model_name="09a: ResNet-18 + Dense Neck (224)",
    loader=tr_ld2,
    save_filename="model09a_resnet18_dense_224.pth",
    epochs=25,
    lr_bb=1e-4,
    lr_hd=8e-4,
)

evaluate_model(
    m9a_rn18_dense,
    exp_name="09a: ResNet-18 + Dense Neck (224)",
    loader=te_ld2,
    y_es_true=te_ds2.y_es,
    y_st_true=te_ds2.y_st,
    threshold=0.45,
    use_tta=True,
    cm_file="cm_09a_resnet18_dense_224.png",
)


# %% [CELL 21] Model 09b — Unified ResNet-50 + Multi-Layer Dense Neck (320x320)
m9b_rn50_dense, hist_m9b = run_train(
    UnifiedResNetDense(len(ES_LIST), backbone_name="resnet50", dropout=0.35),
    model_name="09b: ResNet-50 + Dense Neck (320)",
    loader=tr_ld3,
    save_filename="model09b_resnet50_dense_320.pth",
    epochs=25,
    lr_bb=1e-4,
    lr_hd=8e-4,
)

plt.figure(figsize=(8, 4))
plt.plot(range(1, len(hist_m9a) + 1), hist_m9a, marker="o", linewidth=1.8, label="09a: ResNet-18 + Dense (224)")
plt.plot(range(1, len(hist_m9b) + 1), hist_m9b, marker="s", linewidth=1.8, label="09b: ResNet-50 + Dense (320)")
plt.title("09: Unified ResNet + Dense Neck — Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "loss_09_resnet_dense_neck.png"), dpi=200)
plt.show()

evaluate_model(
    m9b_rn50_dense,
    exp_name="09b: ResNet-50 + Dense Neck (320)",
    loader=te_ld3,
    y_es_true=te_ds3.y_es,
    y_st_true=te_ds3.y_st,
    threshold=0.45,
    use_tta=True,
    cm_file="cm_09b_resnet50_dense_320.png",
)
