# %% [CELL 24] V2 Fast High-Accuracy Setup — Pre-Resize 384x384, Dual-Pool Architecture & Hybrid ASL+BCE Loss
import copy
import timm
from torch.utils.data import ConcatDataset

# 1. Pre-resize all unique images ONCE to 384x384 (makes training ~8x faster than reading raw JPEGs)
IMG_384 = os.path.join(WORK_DIR, "comb_384")
os.makedirs(IMG_384, exist_ok=True)
unique_img_df_v2 = comb_df[["Image", "img_path"]].drop_duplicates("Image").reset_index(drop=True)
for idx, row in enumerate(unique_img_df_v2.itertuples(index=False), 1):
    p384 = os.path.join(IMG_384, row.Image)
    if not os.path.exists(p384):
        with Image.open(row.img_path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.resize((384, 384), Image.Resampling.BILINEAR).save(p384, quality=95)
print(f"Ready: {len(unique_img_df_v2)} pre-resized 384x384 images in {IMG_384}")

# 2. Internal leak-free 85/15 Train/Val split strictly inside tr_es (Test set untouched!)
val_splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
itr_i, iva_i = next(val_splitter.split(tr_es, tr_es["img_status"]))
itr_imgs = set(tr_es.iloc[itr_i]["Image"])
iva_imgs = set(tr_es.iloc[iva_i]["Image"])
assert len(itr_imgs & iva_imgs) == 0 and len(iva_imgs & set(te_es["Image"])) == 0

itr_es = tr_es[tr_es["Image"].isin(itr_imgs)].reset_index(drop=True)
iva_es = tr_es[tr_es["Image"].isin(iva_imgs)].reset_index(drop=True)
itr_pr = tr_pr[tr_pr["Image"].isin(itr_imgs)].reset_index(drop=True)
iva_pr = tr_pr[tr_pr["Image"].isin(iva_imgs)].reset_index(drop=True)

tr_tf_384 = transforms.Compose([
    transforms.RandomResizedCrop(384, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomAffine(degrees=10, translate=(0.04, 0.04)),
    transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    transforms.RandomErasing(p=0.15, scale=(0.02, 0.08)),
])
te_tf_384 = transforms.Compose([
    transforms.Resize((384, 384)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# 3x repeated on-the-fly train dataset -> ~3x more gradient updates per epoch with fresh augmentations
ds_tr_384 = AuditDataset(itr_es, itr_pr, IMG_384, tr_tf_384)
ds_tr_384_3x = ConcatDataset([ds_tr_384, ds_tr_384, ds_tr_384])
ds_va_384 = AuditDataset(iva_es, iva_pr, IMG_384, te_tf_384)
ds_te_384 = AuditDataset(te_es,  te_pr,  IMG_384, te_tf_384)

print(f"V2 Split -> Sub-Train: {len(itr_es)} (x3={len(ds_tr_384_3x)}) | Val: {len(iva_es)} | Untouched Test: {len(te_es)}")

# 3. Fast-converging Dual-Pool Multi-Task Architecture (works with any timm CNN or Swin/ViT)
class V2DualPoolAuditNet(nn.Module):
    def __init__(self, timm_name, num_es, num_status=3, emb_dim=64, dropout=0.35):
        super().__init__()
        self.backbone = timm.create_model(timm_name, pretrained=True, num_classes=0, global_pool="")
        feat_dim = self.backbone.num_features

        self.proj = nn.Sequential(
            nn.Linear(feat_dim * 2, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Branch 1: Multi-label ES detector (with residual ES co-occurrence refinement)
        self.es_head = nn.Linear(512, num_es)
        self.es_cooc = nn.Sequential(
            nn.Linear(num_es, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_es),
        )
        # Branch 2: ES-conditioned 3-class Status head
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
        f = self.backbone.forward_features(x)
        if f.ndim == 4:
            # Handle both NCHW (ConvNeXt/EffNet) and NHWC (Swin)
            if f.shape[-1] == self.backbone.num_features:
                f = f.permute(0, 3, 1, 2)
            avg_f = f.mean(dim=(2, 3))
            max_f = f.amax(dim=(2, 3))
        else:
            avg_f = f.mean(dim=1)
            max_f = f.amax(dim=1)

        feat = self.proj(torch.cat([avg_f, max_f], dim=1))
        es_raw = self.es_head(feat)
        es_logits = es_raw + 0.25 * self.es_cooc(torch.sigmoid(es_raw))

        es_ids = torch.arange(self.num_es, device=x.device)
        emb = self.es_emb(es_ids).unsqueeze(0).expand(x.size(0), -1, -1)
        st_logits = self.status_head(torch.cat([feat.unsqueeze(1).expand(-1, self.num_es, -1), emb], dim=-1))
        return es_logits, st_logits

def asl_loss(logits, y, gamma_neg=3.0, gamma_pos=0.0, clip=0.05, eps=1e-6):
    logits = logits.float()
    y = y.float()
    p = torch.sigmoid(logits)
    p_m = (p - clip).clamp(min=0.0) if clip > 0 else p
    lp = y * torch.log(p.clamp(min=eps)) * (1.0 - p).pow(gamma_pos)
    ln = (1.0 - y) * torch.log((1.0 - p_m).clamp(min=eps)) * p_m.pow(gamma_neg)
    return -(lp + ln).sum() / y.sum().clamp(min=1.0)

bce_light = nn.BCEWithLogitsLoss(pos_weight=torch.full((len(ES_LIST),), 2.0, device=device))
print("V2 Dual-Pool + ES Co-Occurrence architecture & Hybrid ASL+BCE loss ready.")


# %% [CELL 25] V2 Fast Trainer (Live Model, Best-Val Checkpoint, 4-View TTA & Val Threshold Calibration)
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
    best_g_th, best_g_f1 = 0.50, -1.0
    for th in np.arange(0.25, 0.80, 0.02):
        m, _, _ = score_predictions(val_es_p, val_st_p, y_val_es, y_val_st, float(th))
        if m["E2E_F1"] > best_g_f1:
            best_g_f1, best_g_th = m["E2E_F1"], float(th)

    per_cls_th = np.full(val_es_p.shape[1], best_g_th, dtype=np.float32)
    for j in range(val_es_p.shape[1]):
        if y_val_es[:, j].sum() < 3:
            continue
        best_j_th = best_g_th
        best_j_f1 = sk_f1(y_val_es[:, j], (val_es_p[:, j] >= best_g_th).astype(int), zero_division=0)
        for th in np.arange(max(0.20, best_g_th - 0.18), min(0.85, best_g_th + 0.19), 0.03):
            sc = sk_f1(y_val_es[:, j], (val_es_p[:, j] >= th).astype(int), zero_division=0)
            if sc > best_j_f1 + 0.01:
                best_j_f1, best_j_th = sc, float(th)
        per_cls_th[j] = 0.6 * best_g_th + 0.4 * best_j_th
    return best_g_th, per_cls_th

def train_v2_fast(tag, timm_name, save_filename, epochs=25, bs_per_gpu=12, lr_bb=1e-4, lr_hd=1e-3):
    print(f"\n================ Training {tag} ({timm_name} @ 384) ================")
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    eff_bs = bs_per_gpu * max(1, NUM_GPUS)
    ld_tr = DataLoader(ds_tr_384_3x, batch_size=eff_bs, shuffle=True, drop_last=True, num_workers=NUM_WORKERS, pin_memory=True)
    ld_va = DataLoader(ds_va_384,    batch_size=eff_bs, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    ld_te = DataLoader(ds_te_384,    batch_size=eff_bs, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    net = V2DualPoolAuditNet(timm_name, len(ES_LIST), dropout=0.35)
    bb_p = [p for p in net.backbone.parameters() if p.requires_grad]
    hd_p = [p for n, p in net.named_parameters() if not n.startswith("backbone.") and p.requires_grad]

    net_gpu = wrap_multi_gpu(net)
    ce_fn = nn.CrossEntropyLoss(weight=stw_comb, ignore_index=-100, label_smoothing=0.05)
    opt = torch.optim.AdamW([{"params": bb_p, "lr": lr_bb}, {"params": hd_p, "lr": lr_hd}], weight_decay=0.01)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    y_va_es, y_va_st = ds_va_384.y_es.numpy().astype(int), ds_va_384.y_st.numpy()
    best_val_f1, best_state = -1.0, None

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
            # Compute losses in FP32 to prevent FP16 log/eps underflow -> NaN
            el_f, sl_f = el.float(), sl.float()
            loss_es = 0.5 * asl_loss(el_f, by_es) + 1.5 * bce_light(el_f, by_es)
            loss_st = ce_fn(sl_f.reshape(-1, 3), by_st.reshape(-1))
            loss = loss_es + loss_st
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net_gpu.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            bs_cur = bx.size(0)
            tot_loss += loss.item() * bs_cur
            n_seen   += bs_cur

        sch.step()
        ep_loss = tot_loss / max(n_seen, 1)

        # Evaluate LIVE model on Val every epoch
        va_es_p, va_st_p = predict_probs_tta(net_gpu, ld_va, tta_views=1)
        vm, _, _ = score_predictions(va_es_p, va_st_p, y_va_es, y_va_st, 0.50)
        mark = ""
        if vm["E2E_F1"] > best_val_f1:
            best_val_f1 = vm["E2E_F1"]
            best_state = copy.deepcopy(unwrap_model(net_gpu).state_dict())
            mark = " *BEST*"
        print(
            f"  [{tag}] Ep {ep:2d}/{epochs} | Loss: {ep_loss:.4f} | "
            f"Val ES_F1: {vm['ES_F1']:.4f} | Val St_Acc: {vm['Status_Acc']:.4f} | "
            f"Val E2E_F1: {vm['E2E_F1']:.4f} | {time.time() - t0:.1f}s{mark}",
            flush=True,
        )

    best_model = unwrap_model(net_gpu)
    best_model.load_state_dict(best_state)
    ckpt_path = os.path.join(CKPT_DIR, save_filename)
    torch.save({"tag": tag, "timm_name": timm_name, "state_dict": best_state, "es_list": ES_LIST}, ckpt_path)
    print(f"  Saved best checkpoint -> {ckpt_path} (Best Val E2E_F1={best_val_f1:.4f})")

    va_es_p, va_st_p = predict_probs_tta(best_model, ld_va, tta_views=4)
    te_es_p, te_st_p = predict_probs_tta(best_model, ld_te, tta_views=4)

    g_th, pc_th = tune_thresholds_on_val(va_es_p, va_st_p, y_va_es, y_va_st)
    y_te_es, y_te_st = ds_te_384.y_es.numpy().astype(int), ds_te_384.y_st.numpy()
    te_m, y_t_st, y_p_st = score_predictions(te_es_p, te_st_p, y_te_es, y_te_st, pc_th)

    row = {"Experiment": tag, "Threshold": f"val({g_th:.2f})", **te_m}
    experiment_log.append(row)
    print(f"\n=== {tag} (Test 4-View TTA, Val-Calibrated Th) ===")
    print(pd.DataFrame([row]).to_string(index=False))
    print("\n" + classification_report(y_t_st, y_p_st, target_names=CLASS_NAMES, zero_division=0))

    del net_gpu, opt, sch
    torch.cuda.empty_cache()
    return va_es_p, va_st_p, te_es_p, te_st_p, y_va_es, y_va_st, y_te_es, y_te_st

print("V2 Fast Trainer ready.")


# %% [CELL 26] Model 10a — V2 ConvNeXt-Small Dual-Pool (384)
v2_va_es_a, v2_va_st_a, v2_te_es_a, v2_te_st_a, y_va_es, y_va_st, y_te_es, y_te_st = train_v2_fast(
    tag="10a: V2 ConvNeXt-Small DualPool (384)",
    timm_name="convnext_small.in12k_ft_in1k_384",
    save_filename="model10a_v2_convnext_s_384.pth",
    epochs=25,
    bs_per_gpu=12,
    lr_bb=8e-5,
    lr_hd=8e-4,
)


# %% [CELL 27] Model 10b — V2 Swin-Base Dual-Pool (384)
v2_va_es_b, v2_va_st_b, v2_te_es_b, v2_te_st_b, _, _, _, _ = train_v2_fast(
    tag="10b: V2 Swin-Base DualPool (384)",
    timm_name="swin_base_patch4_window12_384.ms_in22k_ft_in1k",
    save_filename="model10b_v2_swin_b_384.pth",
    epochs=25,
    bs_per_gpu=8,
    lr_bb=5e-5,
    lr_hd=8e-4,
)


# %% [CELL 28] Model 10c (EfficientNetV2-M @ 384) & Model 10d (3-Backbone Super-Ensemble)
v2_va_es_c, v2_va_st_c, v2_te_es_c, v2_te_st_c, _, _, _, _ = train_v2_fast(
    tag="10c: V2 EfficientNetV2-M DualPool (384)",
    timm_name="tf_efficientnetv2_m.in21k_ft_in1k",
    save_filename="model10c_v2_effnetv2_m_384.pth",
    epochs=25,
    bs_per_gpu=12,
    lr_bb=8e-5,
    lr_hd=8e-4,
)

# 3-Backbone Super-Ensemble (ConvNeXt-Small + Swin-Base + EfficientNetV2-M @ 384)
ens_va_es = (v2_va_es_a + v2_va_es_b + v2_va_es_c) / 3.0
ens_va_st = (v2_va_st_a + v2_va_st_b + v2_va_st_c) / 3.0
ens_te_es = (v2_te_es_a + v2_te_es_b + v2_te_es_c) / 3.0
ens_te_st = (v2_te_st_a + v2_te_st_b + v2_te_st_c) / 3.0

g_th_ens, pc_th_ens = tune_thresholds_on_val(ens_va_es, ens_va_st, y_va_es, y_va_st)
ens_m, y_t_ens, y_p_ens = score_predictions(ens_te_es, ens_te_st, y_te_es, y_te_st, pc_th_ens)
row_ens = {"Experiment": "10d: V2 Super-Ensemble (ConvNeXt-S + Swin-B + EffNetV2-M @ 384)", "Threshold": f"val({g_th_ens:.2f})", **ens_m}
experiment_log.append(row_ens)

print("\n=== 10d: V2 Super-Ensemble (ConvNeXt-S + Swin-B + EffNetV2-M @ 384) ===")
print(pd.DataFrame([row_ens]).to_string(index=False))
print("\n" + classification_report(y_t_ens, y_p_ens, target_names=CLASS_NAMES, zero_division=0))

plot_confusion_matrix(
    y_t_ens, y_p_ens,
    f"10d: V2 Super-Ensemble\nStatus Acc: {ens_m['Status_Acc']*100:.2f}% | Macro-F1: {ens_m['Status_F1']*100:.2f}% | E2E F1: {ens_m['E2E_F1']*100:.2f}%",
    "cm_10d_v2_super_ensemble.png",
)

final_df = pd.DataFrame(experiment_log).sort_values("E2E_F1", ascending=False).reset_index(drop=True)
print("\n=== UPDATED FULL LEADERBOARD (Sorted by E2E_F1) ===")
print(final_df.to_string(index=False))
final_df.to_excel(os.path.join(OUT_DIR, "all_models_comparison_with_v2.xlsx"), index=False)
