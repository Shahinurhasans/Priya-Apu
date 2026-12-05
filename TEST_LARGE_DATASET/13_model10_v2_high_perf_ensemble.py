# %% [CELL 24] V2 High-Performance Architecture — Query-Transformer + ASL + EMA (2x T4)
import copy
import timm

# Map each unique image filename to its full-resolution original file path
IMG_PATH_MAP = dict(comb_df[["Image", "img_path"]].drop_duplicates("Image").values)

class HighResAuditDataset(Dataset):
    def __init__(self, es_df, pairs_df, transform):
        self.img_names = es_df["Image"].tolist()
        self.img_paths = [IMG_PATH_MAP[fn] for fn in self.img_names]
        self.transform = transform
        self.y_es = torch.tensor(es_df[ES_LIST].values, dtype=torch.float32)
        y_st = (
            pairs_df.drop_duplicates(subset=["Image", "ES"], keep="first")
            .pivot(index="Image", columns="ES", values="status_id")
            .reindex(index=es_df["Image"], columns=ES_LIST)
            .fillna(-100)
            .values
        )
        self.y_st = torch.tensor(y_st, dtype=torch.long)

    def __len__(self):
        return len(self.img_names)

    def __getitem__(self, idx):
        with Image.open(self.img_paths[idx]) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            return self.transform(im), self.y_es[idx], self.y_st[idx]

def make_v2_transforms(sz):
    tr_tf = transforms.Compose([
        transforms.RandomResizedCrop(sz, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(degrees=10, translate=(0.04, 0.04)),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    te_tf = transforms.Compose([
        transforms.Resize((sz, sz)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return tr_tf, te_tf

class QueryDecoderHead(nn.Module):
    """2-layer Transformer Decoder: ES queries attend to spatial tokens AND each other (co-occurrence)."""
    def __init__(self, in_dim, num_es, priors, d_model=256, n_layers=2, n_heads=8, drop=0.2):
        super().__init__()
        self.kv_proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, d_model), nn.Dropout(drop * 0.5))
        self.global_proj = nn.Linear(d_model, d_model)
        self.es_queries = nn.Parameter(torch.randn(num_es, d_model) * 0.02)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=drop, activation="gelu", batch_first=True, norm_first=True
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=n_layers)
        self.es_norm = nn.LayerNorm(d_model)
        self.es_fc   = nn.Linear(d_model, 1)
        pri = np.clip(np.asarray(priors, dtype=np.float64), 1e-3, 0.99)
        self.es_bias = nn.Parameter(torch.tensor(np.log(pri / (1.0 - pri)), dtype=torch.float32))
        self.st_norm = nn.LayerNorm(d_model)
        self.st_drop = nn.Dropout(drop)
        self.st_fc   = nn.Linear(d_model, 3)

    def forward(self, tok):
        kv = self.kv_proj(tok)                                             # (B, T, d)
        q  = self.es_queries.unsqueeze(0) + self.global_proj(kv.mean(1)).unsqueeze(1)
        h  = self.decoder(q, kv)                                           # (B, K, d)
        es_logits = self.es_fc(self.es_norm(h)).squeeze(-1) + self.es_bias
        st_logits = self.st_fc(self.st_drop(self.st_norm(h)))
        return es_logits, st_logits

class V2QueryAuditNet(nn.Module):
    def __init__(self, timm_name, num_es, priors, img_size=None, drop_path=0.2, grad_ckpt=True):
        super().__init__()
        kw = dict(pretrained=True, num_classes=0, global_pool="", drop_path_rate=drop_path)
        if img_size is not None:
            kw["img_size"] = img_size
        self.backbone = timm.create_model(timm_name, **kw)
        if grad_ckpt and hasattr(self.backbone, "set_grad_checkpointing"):
            self.backbone.set_grad_checkpointing(True)
        self.head = QueryDecoderHead(self.backbone.num_features, num_es, priors, d_model=256, n_layers=2, n_heads=8, drop=0.2)

    def forward(self, x):
        f = self.backbone.forward_features(x)
        if f.ndim == 4:
            f = f.flatten(2).transpose(1, 2)
        return self.head(f)

class ModelEMA:
    def __init__(self, model, decay=0.995):
        self.m = copy.deepcopy(unwrap_model(model)).eval()
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model, step):
        d = min(self.decay, (1 + step) / (10 + step))
        src = unwrap_model(model).state_dict()
        for k, v in self.m.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(src[k])

def asl_loss(logits, y, gamma_neg=4.0, gamma_pos=0.0, clip=0.05, eps=1e-8):
    """Asymmetric Loss (Ridnik et al.) for imbalanced multi-label ES detection."""
    p = torch.sigmoid(logits)
    p_m = (p - clip).clamp(min=0.0) if clip > 0 else p
    lp = y * torch.log(p.clamp(min=eps)) * (1.0 - p).pow(gamma_pos)
    ln = (1.0 - y) * torch.log((1.0 - p_m).clamp(min=eps)) * p_m.pow(gamma_neg)
    return -(lp + ln).sum() / y.sum().clamp(min=1.0)

# Internal leak-free Train/Val split strictly inside tr_es (85/15) for best-epoch & threshold tuning
val_splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
itr_i, iva_i = next(val_splitter.split(tr_es, tr_es["img_status"]))
itr_imgs = set(tr_es.iloc[itr_i]["Image"])
iva_imgs = set(tr_es.iloc[iva_i]["Image"])
assert len(itr_imgs & iva_imgs) == 0 and len(iva_imgs & set(te_es["Image"])) == 0

itr_es = tr_es[tr_es["Image"].isin(itr_imgs)].reset_index(drop=True)
iva_es = tr_es[tr_es["Image"].isin(iva_imgs)].reset_index(drop=True)
itr_pr = tr_pr[tr_pr["Image"].isin(itr_imgs)].reset_index(drop=True)
iva_pr = tr_pr[tr_pr["Image"].isin(iva_imgs)].reset_index(drop=True)

ES_PRIORS = itr_es[ES_LIST].values.mean(axis=0)
print(f"V2 Internal Split -> Sub-Train: {len(itr_es)} imgs | Val: {len(iva_es)} imgs | Untouched Test: {len(te_es)} imgs")


# %% [CELL 25] V2 Trainer (Warmup + Cosine + EMA + 4-View TTA + Leak-Free Threshold Calibration)
def predict_probs_tta(net, loader, tta_views=4):
    eval_net = wrap_multi_gpu(net).eval()
    es_list_p, st_list_p = [], []
    with torch.no_grad():
        for bx, _, _ in loader:
            bx = bx.to(device, non_blocking=True)
            views = [bx]
            if tta_views >= 2:
                views.append(torch.flip(bx, dims=[3]))
            if tta_views >= 4:
                # 92% center zoom + flipped 92% center zoom
                _, _, H, W = bx.shape
                mH, mW = int(H * 0.04), int(W * 0.04)
                crop = torch.nn.functional.interpolate(
                    bx[:, :, mH:H - mH, mW:W - mW], size=(H, W), mode="bilinear", align_corners=False
                )
                views.append(crop)
                views.append(torch.flip(crop, dims=[3]))

            ep_sum, sp_sum = 0.0, 0.0
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                for v in views:
                    el, sl = eval_net(v)
                    ep_sum = ep_sum + torch.sigmoid(el).float()
                    sp_sum = sp_sum + torch.softmax(sl, dim=-1).float()
            es_list_p.append((ep_sum / len(views)).cpu().numpy())
            st_list_p.append((sp_sum / len(views)).cpu().numpy())
    return np.vstack(es_list_p), np.vstack(st_list_p)

def score_predictions(es_probs, st_probs, y_es_np, y_st_np, thresholds):
    """Compute ES_F1, Status_Acc, Status_F1, and E2E metrics for scalar or per-class thresholds."""
    th = np.asarray(thresholds, dtype=np.float32)
    y_es_pred = (es_probs >= th).astype(int)
    for i in range(len(y_es_pred)):
        if y_es_pred[i].sum() == 0:
            y_es_pred[i, np.argmax(es_probs[i])] = 1
    st_pred = st_probs.argmax(axis=-1)

    es_f1 = sk_f1(y_es_np, y_es_pred, average="micro", zero_division=0)
    valid = y_st_np != -100
    y_true_st, y_pred_st = y_st_np[valid], st_pred[valid]
    st_acc = sk_acc(y_true_st, y_pred_st)
    st_f1  = sk_f1(y_true_st, y_pred_st, average="macro", zero_division=0)

    tp = fp = fn = 0
    for i in range(len(y_es_np)):
        t_s = {(j, int(y_st_np[i, j])) for j in np.where(y_es_np[i] == 1)[0]}
        p_s = {(j, int(st_pred[i, j])) for j in np.where(y_es_pred[i] == 1)[0]}
        tp += len(t_s & p_s); fp += len(p_s - t_s); fn += len(t_s - p_s)

    return {
        "ES_F1": round(es_f1, 4),
        "Status_Acc": round(st_acc, 4),
        "Status_F1": round(st_f1, 4),
        "E2E_Acc": round(tp / (tp + fp + fn), 4) if (tp + fp + fn) else 0.0,
        "E2E_Prec": round(tp / (tp + fp), 4) if (tp + fp) else 0.0,
        "E2E_Rec": round(tp / (tp + fn), 4) if (tp + fn) else 0.0,
        "E2E_F1": round(2 * tp / (2 * tp + fp + fn), 4) if (2 * tp + fp + fn) else 0.0,
    }, y_true_st, y_pred_st

def tune_thresholds_on_val(val_es_p, val_st_p, y_val_es, y_val_st):
    # 1. Global threshold grid search on Val
    best_g_th, best_g_f1 = 0.50, -1.0
    for th in np.arange(0.20, 0.85, 0.02):
        m, _, _ = score_predictions(val_es_p, val_st_p, y_val_es, y_val_st, float(th))
        if m["E2E_F1"] > best_g_f1:
            best_g_f1, best_g_th = m["E2E_F1"], float(th)

    # 2. Regularized per-class threshold refinement (shrunk 50% toward global to avoid overfitting)
    per_cls_th = np.full(val_es_p.shape[1], best_g_th, dtype=np.float32)
    for j in range(val_es_p.shape[1]):
        if y_val_es[:, j].sum() < 3:
            continue
        best_j_th, best_j_f1 = best_g_th, sk_f1(y_val_es[:, j], (val_es_p[:, j] >= best_g_th).astype(int), zero_division=0)
        for th in np.arange(max(0.15, best_g_th - 0.20), min(0.85, best_g_th + 0.21), 0.03):
            sc = sk_f1(y_val_es[:, j], (val_es_p[:, j] >= th).astype(int), zero_division=0)
            if sc > best_j_f1 + 0.01:
                best_j_f1, best_j_th = sc, float(th)
        per_cls_th[j] = 0.5 * best_g_th + 0.5 * best_j_th
    return best_g_th, per_cls_th

def train_v2_backbone(
    tag, timm_name, img_res, save_filename,
    epochs=35, bs=16, lr_bb=4e-5, lr_hd=4e-4, alpha_es=2.0,
    pass_img_size=False, grad_ckpt=True
):
    print(f"\n================ Training {tag} ({timm_name} @ {img_res}) ================")
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    tr_tf, te_tf = make_v2_transforms(img_res)
    ds_tr = HighResAuditDataset(itr_es, itr_pr, tr_tf)
    ds_va = HighResAuditDataset(iva_es, iva_pr, te_tf)
    ds_te = HighResAuditDataset(te_es,  te_pr,  te_tf)

    eff_bs = bs * max(1, NUM_GPUS)
    ld_tr = DataLoader(ds_tr, batch_size=eff_bs, shuffle=True, drop_last=True, num_workers=NUM_WORKERS, pin_memory=True)
    ld_va = DataLoader(ds_va, batch_size=eff_bs, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    ld_te = DataLoader(ds_te, batch_size=eff_bs, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    net = V2QueryAuditNet(
        timm_name, len(ES_LIST), ES_PRIORS,
        img_size=(img_res if pass_img_size else None),
        drop_path=0.2, grad_ckpt=grad_ckpt
    )
    bb_p = [p for p in net.backbone.parameters() if p.requires_grad]
    hd_p = [p for p in net.head.parameters() if p.requires_grad]

    net_gpu = wrap_multi_gpu(net)
    ema = ModelEMA(net_gpu, decay=0.992)
    ce_fn = nn.CrossEntropyLoss(weight=stw_comb, ignore_index=-100, label_smoothing=0.05)
    opt = torch.optim.AdamW([{"params": bb_p, "lr": lr_bb}, {"params": hd_p, "lr": lr_hd}], weight_decay=0.02)
    warmup_ep = 3
    def lr_lambda(ep):
        if ep < warmup_ep:
            return float(ep + 1) / float(warmup_ep)
        prog = (ep - warmup_ep) / max(1, epochs - warmup_ep)
        return 0.5 * (1.0 + np.cos(np.pi * prog))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    y_va_es, y_va_st = ds_va.y_es.numpy().astype(int), ds_va.y_st.numpy()
    best_val_f1, best_state, step = -1.0, None, 0

    for ep in range(1, epochs + 1):
        t0 = time.time()
        net_gpu.train()
        tot_loss, n_seen = 0.0, 0
        for bx, by_es, by_st in ld_tr:
            bx    = bx.to(device, non_blocking=True)
            by_es = by_es.to(device, non_blocking=True)
            by_st = by_st.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                el, sl = net_gpu(bx)
                loss = alpha_es * asl_loss(el, by_es) + ce_fn(sl.reshape(-1, 3), by_st.reshape(-1))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net_gpu.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            step += 1
            ema.update(net_gpu, step)
            bs_cur = bx.size(0)
            tot_loss += loss.item() * bs_cur
            n_seen   += bs_cur

        sch.step()
        ep_loss = tot_loss / max(n_seen, 1)

        # Evaluate EMA on Val every epoch
        va_es_p, va_st_p = predict_probs_tta(ema.m, ld_va, tta_views=1)
        vm, _, _ = score_predictions(va_es_p, va_st_p, y_va_es, y_va_st, 0.50)
        mark = ""
        if vm["E2E_F1"] > best_val_f1:
            best_val_f1 = vm["E2E_F1"]
            best_state = copy.deepcopy(ema.m.state_dict())
            mark = " *BEST*"
        print(
            f"  [{tag}] Ep {ep:2d}/{epochs} | Loss: {ep_loss:.4f} | "
            f"Val ES_F1: {vm['ES_F1']:.4f} | Val St_Acc: {vm['Status_Acc']:.4f} | "
            f"Val E2E_F1: {vm['E2E_F1']:.4f} | {time.time() - t0:.1f}s{mark}",
            flush=True,
        )

    # Restore best EMA weights & save checkpoint
    best_model = unwrap_model(net_gpu)
    best_model.load_state_dict(best_state)
    ckpt_path = os.path.join(CKPT_DIR, save_filename)
    torch.save({"tag": tag, "timm_name": timm_name, "img_res": img_res, "state_dict": best_state, "es_list": ES_LIST}, ckpt_path)
    print(f"  Saved best EMA checkpoint -> {ckpt_path} (Best Val E2E_F1={best_val_f1:.4f})")

    # 4-view TTA predictions on Val (for calibration) and Untouched Test
    va_es_p, va_st_p = predict_probs_tta(best_model, ld_va, tta_views=4)
    te_es_p, te_st_p = predict_probs_tta(best_model, ld_te, tta_views=4)

    g_th, pc_th = tune_thresholds_on_val(va_es_p, va_st_p, y_va_es, y_va_st)
    y_te_es, y_te_st = ds_te.y_es.numpy().astype(int), ds_te.y_st.numpy()
    te_m, y_t_st, y_p_st = score_predictions(te_es_p, te_st_p, y_te_es, y_te_st, pc_th)

    row = {"Experiment": tag, "Threshold": f"val({g_th:.2f})", **te_m}
    experiment_log.append(row)
    print(f"\n=== {tag} (Test 4-View TTA, Val-Calibrated Th) ===")
    print(pd.DataFrame([row]).to_string(index=False))
    print("\n" + classification_report(y_t_st, y_p_st, target_names=CLASS_NAMES, zero_division=0))

    # Free GPU memory before next backbone
    del net_gpu, ema, opt, sch
    torch.cuda.empty_cache()
    return va_es_p, va_st_p, te_es_p, te_st_p, y_va_es, y_va_st, y_te_es, y_te_st

print("V2 Trainer & 4-View TTA Calibration ready.")


# %% [CELL 26] Model 10a — V2 ConvNeXt-Small @ 384 (Full Fine-Tune + Query Decoder + ASL + EMA)
v2_va_es_a, v2_va_st_a, v2_te_es_a, v2_te_st_a, y_va_es, y_va_st, y_te_es, y_te_st = train_v2_backbone(
    tag="10a: V2 ConvNeXt-Small QueryDec (384)",
    timm_name="convnext_small.in12k_ft_in1k_384",
    img_res=384,
    save_filename="model10a_v2_convnext_s_384.pth",
    epochs=35,
    bs=12,
    lr_bb=5e-5,
    lr_hd=5e-4,
    alpha_es=2.0,
    pass_img_size=False,
    grad_ckpt=True,
)


# %% [CELL 27] Model 10b — V2 DINOv2 ViT-B/14 @ 448 (Full Fine-Tune + Query Decoder + ASL + EMA)
v2_va_es_b, v2_va_st_b, v2_te_es_b, v2_te_st_b, _, _, _, _ = train_v2_backbone(
    tag="10b: V2 DINOv2-ViT-B QueryDec (448)",
    timm_name="vit_base_patch14_dinov2.lvd142m",
    img_res=448,
    save_filename="model10b_v2_dinov2_b_448.pth",
    epochs=35,
    bs=8,
    lr_bb=3e-5,
    lr_hd=4e-4,
    alpha_es=2.0,
    pass_img_size=True,
    grad_ckpt=True,
)


# %% [CELL 28] Model 10c (EVA-02 Base @ 448) & Model 10d (3-Backbone Super-Ensemble)
v2_va_es_c, v2_va_st_c, v2_te_es_c, v2_te_st_c, _, _, _, _ = train_v2_backbone(
    tag="10c: V2 EVA02-Base QueryDec (448)",
    timm_name="eva02_base_patch14_448.mim_in22k_ft_in22k_in1k",
    img_res=448,
    save_filename="model10c_v2_eva02_b_448.pth",
    epochs=35,
    bs=6,
    lr_bb=3e-5,
    lr_hd=4e-4,
    alpha_es=2.0,
    pass_img_size=True,
    grad_ckpt=True,
)

# 3-Backbone Super-Ensemble (ConvNeXt-Small 384 + DINOv2-ViT-B 448 + EVA02-Base 448)
ens_va_es = (v2_va_es_a + v2_va_es_b + v2_va_es_c) / 3.0
ens_va_st = (v2_va_st_a + v2_va_st_b + v2_va_st_c) / 3.0
ens_te_es = (v2_te_es_a + v2_te_es_b + v2_te_es_c) / 3.0
ens_te_st = (v2_te_st_a + v2_te_st_b + v2_te_st_c) / 3.0

g_th_ens, pc_th_ens = tune_thresholds_on_val(ens_va_es, ens_va_st, y_va_es, y_va_st)
ens_m, y_t_ens, y_p_ens = score_predictions(ens_te_es, ens_te_st, y_te_es, y_te_st, pc_th_ens)
row_ens = {"Experiment": "10d: V2 Super-Ensemble (ConvNeXt-S + DINOv2-B + EVA02-B)", "Threshold": f"val({g_th_ens:.2f})", **ens_m}
experiment_log.append(row_ens)

print("\n=== 10d: V2 Super-Ensemble (ConvNeXt-S + DINOv2-B + EVA02-B) ===")
print(pd.DataFrame([row_ens]).to_string(index=False))
print("\n" + classification_report(y_t_ens, y_p_ens, target_names=CLASS_NAMES, zero_division=0))

plot_confusion_matrix(
    y_t_ens, y_p_ens,
    f"10d: V2 Super-Ensemble\nStatus Acc: {ens_m['Status_Acc']*100:.2f}% | Macro-F1: {ens_m['Status_F1']*100:.2f}% | E2E F1: {ens_m['E2E_F1']*100:.2f}%",
    "cm_10d_v2_super_ensemble.png",
)

# Save updated all-models comparison table
final_df = pd.DataFrame(experiment_log).sort_values("E2E_F1", ascending=False).reset_index(drop=True)
print("\n=== UPDATED FULL LEADERBOARD (Sorted by E2E_F1) ===")
print(final_df.to_string(index=False))
final_df.to_excel(os.path.join(OUT_DIR, "all_models_comparison_with_v2.xlsx"), index=False)
