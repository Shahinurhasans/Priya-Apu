# %% [CELL 11] Shared 2x T4 Training Helper, TTA Evaluation & Confusion Matrix Plotter
import time
import joblib
from torchvision import models
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    f1_score as sk_f1,
    accuracy_score as sk_acc,
    precision_score as sk_prec,
    recall_score as sk_rec,
    classification_report,
    confusion_matrix,
)

CKPT_DIR = os.path.join(WORK_DIR, "checkpoints")
os.makedirs(CKPT_DIR, exist_ok=True)

experiment_log = []

def unwrap_model(net):
    return net.module if isinstance(net, nn.DataParallel) else net

def wrap_multi_gpu(net):
    net = net.to(device)
    if NUM_GPUS > 1 and not isinstance(net, nn.DataParallel):
        net = nn.DataParallel(net)
    return net

def run_train(
    net,
    model_name,
    loader,
    save_filename,
    epochs=25,
    lr_bb=1e-4,
    lr_hd=8e-4,
    alpha_es=1.0,
    smooth=0.0,
    use_amp=True,
):
    print(f"\n>>> Training {model_name} | Epochs={epochs} | GPUs={NUM_GPUS} | lr_bb={lr_bb}, lr_hd={lr_hd}, alpha_es={alpha_es} <<<")
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    base_net = unwrap_model(net)
    bb_p = [p for n, p in base_net.named_parameters() if n.startswith(("backbone.", "features.")) and p.requires_grad]
    hd_p = [p for n, p in base_net.named_parameters() if not n.startswith(("backbone.", "features.")) and p.requires_grad]

    net = wrap_multi_gpu(base_net)
    ce_fn = nn.CrossEntropyLoss(weight=stw_comb, ignore_index=-100, label_smoothing=smooth)
    opt = torch.optim.AdamW([{"params": bb_p, "lr": lr_bb}, {"params": hd_p, "lr": lr_hd}], weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=(use_amp and device.type == "cuda"))

    loss_history = []
    for ep in range(1, epochs + 1):
        t0 = time.time()
        net.train()
        tot_loss = 0.0
        n_seen = 0
        for bx, by_es, by_st in loader:
            bx    = bx.to(device, non_blocking=True)
            by_es = by_es.to(device, non_blocking=True)
            by_st = by_st.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=(use_amp and device.type == "cuda")):
                el, sl = net(bx)
                loss = alpha_es * bce_comb(el, by_es) + ce_fn(sl.reshape(-1, 3), by_st.reshape(-1))

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

            bs = bx.size(0)
            tot_loss += loss.item() * bs
            n_seen   += bs

        sch.step()
        ep_loss = tot_loss / max(n_seen, 1)
        loss_history.append(ep_loss)
        print(
            f"  [{model_name}] Epoch {ep:2d}/{epochs} | "
            f"Loss: {ep_loss:.4f} | LR: {sch.get_last_lr()[0]:.6f} | {time.time() - t0:.1f}s",
            flush=True,
        )

    # Save unwrapped state_dict so it can be reloaded on 1 GPU, 2 GPUs, or CPU
    ckpt_path = os.path.join(CKPT_DIR, save_filename)
    torch.save({
        "model_name": model_name,
        "state_dict": unwrap_model(net).state_dict(),
        "es_list": ES_LIST,
        "class_names": CLASS_NAMES,
        "loss_history": loss_history,
    }, ckpt_path)
    print(f"  Saved checkpoint -> {ckpt_path}")
    return unwrap_model(net), loss_history

def plot_confusion_matrix(y_true, y_pred, title, filename):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, cmap="Blues")
    plt.title(title, fontsize=11, pad=10)
    plt.xticks(range(3), CLASS_NAMES, rotation=20)
    plt.yticks(range(3), CLASS_NAMES)
    plt.xlabel("Predicted Status")
    plt.ylabel("Ground Truth Status")
    for r in range(3):
        for c in range(3):
            color = "white" if cm[r, c] > cm.max() / 2 else "black"
            plt.text(c, r, str(cm[r, c]), ha="center", va="center", fontsize=11, fontweight="bold", color=color)
    plt.tight_layout()
    out_p = os.path.join(OUT_DIR, filename)
    plt.savefig(out_p, dpi=300)
    plt.show()
    print(f"  Saved Confusion Matrix -> {out_p}")

def evaluate_model(net, exp_name, loader, y_es_true, y_st_true, threshold=0.45, use_tta=True, cm_file=None):
    eval_net = wrap_multi_gpu(net)
    eval_net.eval()
    es_p, st_p = [], []
    with torch.no_grad():
        for bx, _, _ in loader:
            bx = bx.to(device, non_blocking=True)
            e1, s1 = eval_net(bx)
            if use_tta:
                e2, s2 = eval_net(torch.flip(bx, dims=[3]))
                ep = (torch.sigmoid(e1) + torch.sigmoid(e2)) / 2.0
                sp = (torch.softmax(s1, -1) + torch.softmax(s2, -1)) / 2.0
            else:
                ep, sp = torch.sigmoid(e1), torch.softmax(s1, -1)
            es_p.append(ep.cpu().numpy())
            st_p.append(sp.argmax(-1).cpu().numpy())

    es_p, st_p = np.vstack(es_p), np.vstack(st_p)
    y_es_np, y_st_np = y_es_true.numpy().astype(int), y_st_true.numpy()

    y_es_pred = (es_p >= threshold).astype(int)
    for i in range(len(y_es_pred)):
        if y_es_pred[i].sum() == 0:
            y_es_pred[i, np.argmax(es_p[i])] = 1

    es_f1 = sk_f1(y_es_np, y_es_pred, average="micro", zero_division=0)
    valid = y_st_np != -100
    y_true_st, y_pred_st = y_st_np[valid], st_p[valid]
    st_acc = sk_acc(y_true_st, y_pred_st)
    st_f1  = sk_f1(y_true_st, y_pred_st, average="macro", zero_division=0)

    tp = fp = fn = 0
    for i in range(len(y_es_np)):
        t_s = {(j, int(y_st_np[i, j])) for j in np.where(y_es_np[i] == 1)[0]}
        p_s = {(j, int(st_p[i, j])) for j in np.where(y_es_pred[i] == 1)[0]}
        tp += len(t_s & p_s)
        fp += len(p_s - t_s)
        fn += len(t_s - p_s)

    row = {
        "Experiment": exp_name,
        "Threshold": threshold,
        "ES_F1": round(es_f1, 4),
        "Status_Acc": round(st_acc, 4),
        "Status_F1": round(st_f1, 4),
        "E2E_Acc": round(tp / (tp + fp + fn), 4) if (tp + fp + fn) else 0.0,
        "E2E_Prec": round(tp / (tp + fp), 4) if (tp + fp) else 0.0,
        "E2E_Rec": round(tp / (tp + fn), 4) if (tp + fn) else 0.0,
        "E2E_F1": round(2 * tp / (2 * tp + fp + fn), 4) if (2 * tp + fp + fn) else 0.0,
    }
    experiment_log.append(row)
    print(f"\n=== {exp_name} ===")
    print(pd.DataFrame([row]).to_string(index=False))
    print("\n" + classification_report(y_true_st, y_pred_st, target_names=CLASS_NAMES, zero_division=0))

    if cm_file:
        plot_confusion_matrix(
            y_true_st, y_pred_st,
            f"{exp_name}\nStatus Acc: {st_acc*100:.2f}% | Macro-F1: {st_f1*100:.2f}%",
            cm_file,
        )
    return row, y_true_st, y_pred_st

print("Shared 2x T4 training & evaluation helpers ready.")


# %% [CELL 12] Model 01 — Two-Stage Baseline (Frozen ResNet-18 + Logistic Regression)
# Note: This baseline uses frozen ResNet-18 features + scikit-learn Logistic Regression (no epochs).
print("\n>>> Model 01: Two-Stage Baseline (Frozen ResNet-18 + Logistic Regression) <<<")

resnet_frozen = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
feat_ext = wrap_multi_gpu(nn.Sequential(*list(resnet_frozen.children())[:-1])).eval()

def extract_loader_features(ds):
    ld = DataLoader(ds, batch_size=64, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    feats = []
    with torch.no_grad():
        for bx, _, _ in ld:
            out = feat_ext(bx.to(device, non_blocking=True)).flatten(1).cpu().numpy()
            feats.append(out)
    return np.vstack(feats)

X_tr_feat = extract_loader_features(tr_ds2_static)
X_te_feat = extract_loader_features(te_ds2)

scaler_m1 = StandardScaler()
X_tr_sc = scaler_m1.fit_transform(X_tr_feat)
X_te_sc = scaler_m1.transform(X_te_feat)
print(f"  Extracted features | Train: {X_tr_sc.shape} | Test: {X_te_sc.shape}")

Y_tr_es_np = tr_ds2_static.y_es.numpy().astype(int)
Y_te_es_np = te_ds2.y_es.numpy().astype(int)
Y_te_st_np = te_ds2.y_st.numpy()

# Leak-free 4-fold GroupKFold threshold tuning on Train
base_groups = tr_es_aug["Image"].str.replace(r"^aug[12]_", "", regex=True)
oof_probs = np.zeros_like(Y_tr_es_np, dtype=float)
for fold, (tr_i, val_i) in enumerate(GroupKFold(n_splits=4).split(X_tr_sc, Y_tr_es_np, groups=base_groups), 1):
    tmp = MultiOutputClassifier(LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=SEED))
    tmp.fit(X_tr_sc[tr_i], Y_tr_es_np[tr_i])
    oof_probs[val_i] = np.column_stack([
        p[:, 1] if p.shape[1] == 2 else np.zeros(len(p))
        for p in tmp.predict_proba(X_tr_sc[val_i])
    ])
    print(f"  [Model 01] Completed GroupKFold {fold}/4")

BEST_TH_M1, best_oof = 0.50, 0.0
for th in np.arange(0.30, 0.85, 0.05):
    sc = sk_f1(Y_tr_es_np, (oof_probs >= th).astype(int), average="micro", zero_division=0)
    if sc > best_oof:
        best_oof, BEST_TH_M1 = sc, float(th)

es_logreg = MultiOutputClassifier(LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=SEED))
es_logreg.fit(X_tr_sc, Y_tr_es_np)

tr_fmap = dict(zip(tr_es_aug["Image"], X_tr_sc))
te_fmap = dict(zip(te_es["Image"], X_te_sc))
def build_pair_X(pairs_df, fmap):
    img_v = np.vstack([fmap[f] for f in pairs_df["Image"]])
    es_oh = np.eye(len(ES_LIST))[pairs_df["es_id"].values] * 3.0
    return np.hstack([img_v, es_oh])

st_logreg = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=SEED)
st_logreg.fit(build_pair_X(tr_pr_aug, tr_fmap), tr_pr_aug["status_id"].values)

# Save Model 01 bundle for later reuse
m1_path = os.path.join(CKPT_DIR, "model01_twostage_baseline.joblib")
joblib.dump({
    "scaler": scaler_m1,
    "es_model": es_logreg,
    "status_model": st_logreg,
    "threshold": BEST_TH_M1,
    "es_list": ES_LIST,
    "class_names": CLASS_NAMES,
}, m1_path)
print(f"  Saved Model 01 -> {m1_path} (OOF Th={BEST_TH_M1:.2f}, OOF ES F1={best_oof:.4f})")

# Evaluate Model 01 on Test Set
te_es_probs_m1 = np.column_stack([
    p[:, 1] if p.shape[1] == 2 else np.zeros(len(p))
    for p in es_logreg.predict_proba(X_te_sc)
])
y_es_pred_m1 = (te_es_probs_m1 >= BEST_TH_M1).astype(int)
for i in range(len(y_es_pred_m1)):
    if y_es_pred_m1[i].sum() == 0:
        y_es_pred_m1[i, np.argmax(te_es_probs_m1[i])] = 1

es_f1_m1 = sk_f1(Y_te_es_np, y_es_pred_m1, average="micro", zero_division=0)
y_true_st_m1 = te_pr["status_id"].values
y_pred_st_m1 = st_logreg.predict(build_pair_X(te_pr, te_fmap))
st_acc_m1 = sk_acc(y_true_st_m1, y_pred_st_m1)
st_f1_m1  = sk_f1(y_true_st_m1, y_pred_st_m1, average="macro", zero_division=0)

tp = fp = fn = 0
for i, fname in enumerate(te_es["Image"]):
    t_s = {(j, int(Y_te_st_np[i, j])) for j in np.where(Y_te_es_np[i] == 1)[0]}
    pred_es_ids = np.where(y_es_pred_m1[i] == 1)[0]
    p_s = set()
    for j in pred_es_ids:
        es_oh = np.zeros(len(ES_LIST)); es_oh[j] = 3.0
        st_hat = int(st_logreg.predict(np.hstack([te_fmap[fname], es_oh])[None, :])[0])
        p_s.add((int(j), st_hat))
    tp += len(t_s & p_s); fp += len(p_s - t_s); fn += len(t_s - p_s)

row_m1 = {
    "Experiment": "01: Two-Stage Baseline (ResNet18 + LogReg)",
    "Threshold": round(BEST_TH_M1, 2),
    "ES_F1": round(es_f1_m1, 4),
    "Status_Acc": round(st_acc_m1, 4),
    "Status_F1": round(st_f1_m1, 4),
    "E2E_Acc": round(tp / (tp + fp + fn), 4) if (tp + fp + fn) else 0.0,
    "E2E_Prec": round(tp / (tp + fp), 4) if (tp + fp) else 0.0,
    "E2E_Rec": round(tp / (tp + fn), 4) if (tp + fn) else 0.0,
    "E2E_F1": round(2 * tp / (2 * tp + fp + fn), 4) if (2 * tp + fp + fn) else 0.0,
}
experiment_log.append(row_m1)
print("\n=== 01: Two-Stage Baseline (ResNet18 + LogReg) ===")
print(pd.DataFrame([row_m1]).to_string(index=False))
plot_confusion_matrix(
    y_true_st_m1, y_pred_st_m1,
    f"01: Two-Stage Baseline\nStatus Acc: {st_acc_m1*100:.2f}% | Macro-F1: {st_f1_m1*100:.2f}%",
    "cm_01_twostage_baseline.png",
)


# %% [CELL 13] Model 02 — Unified Multi-Task ResNet-18 (224x224, Static 3x Aug, Epoch-by-Epoch)
class UnifiedAuditNet(nn.Module):
    def __init__(self, num_es, num_status=3, emb_dim=64):
        super().__init__()
        base = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        for name, param in base.named_parameters():
            if not (name.startswith("layer3") or name.startswith("layer4")):
                param.requires_grad = False
        self.backbone = nn.Sequential(*list(base.children())[:-1])
        self.es_head = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, num_es))
        self.es_emb = nn.Embedding(num_es, emb_dim)
        self.status_head = nn.Sequential(
            nn.Linear(512 + emb_dim, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, num_status)
        )
        self.num_es = num_es

    def forward(self, x):
        feat = self.backbone(x).flatten(1)
        es_ids = torch.arange(self.num_es, device=x.device)
        emb = self.es_emb(es_ids).unsqueeze(0).expand(x.size(0), -1, -1)
        return self.es_head(feat), self.status_head(torch.cat([feat.unsqueeze(1).expand(-1, self.num_es, -1), emb], dim=-1))

m2_resnet_static, hist_m2 = run_train(
    UnifiedAuditNet(len(ES_LIST)),
    model_name="02: Unified ResNet-18 StaticAug (224)",
    loader=tr_ld2_static,
    save_filename="model02_resnet18_static_224.pth",
    epochs=25,
    lr_bb=1e-4,
    lr_hd=1e-3,
)

evaluate_model(
    m2_resnet_static,
    exp_name="02: Unified ResNet-18 StaticAug (224)",
    loader=te_ld2,
    y_es_true=te_ds2.y_es,
    y_st_true=te_ds2.y_st,
    threshold=0.45,
    use_tta=True,
    cm_file="cm_02_resnet18_static_224.png",
)
