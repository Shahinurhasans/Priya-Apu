# %% [CELL 7] FE-9 & FE-10: 5-Fold RBF-SVM (Cosine-RBF Kernel) & Calibrated LinearSVC on 8,203-D Embeddings
# Paste right after running 14_foundation_fe_stacking_pipeline.py (Cells 1-6) in the same Kaggle session!
from sklearn.svm import SVC, LinearSVC
from scipy.spatial.distance import cdist

t0 = time.time()
print(">>> FE-9: Training 5-Fold Multi-C RBF-SVM on L2-Normalized Foundation Embeddings (ES + Status) <<<")

# Precompute pairwise squared Euclidean distance on L2-normalized embeddings (fast Gram matrix!)
D_tr_tr = cdist(X_tr_cos, X_tr_cos, metric="sqeuclidean").astype(np.float32)
D_te_tr = cdist(X_te_cos, X_tr_cos, metric="sqeuclidean").astype(np.float32)
med_d   = float(np.median(D_tr_tr[D_tr_tr > 0]))
gamma_1 = 1.0 / med_d
gamma_2 = 1.5 / med_d

K_tr_1 = np.exp(-gamma_1 * D_tr_tr)
K_te_1 = np.exp(-gamma_1 * D_te_tr)
K_tr_2 = np.exp(-gamma_2 * D_tr_tr)
K_te_2 = np.exp(-gamma_2 * D_te_tr)

oof_es_svm = np.zeros((N_TR, K), dtype=np.float32)
te_es_svm  = np.zeros((len(te_es), K), dtype=np.float32)

for j in range(K):
    y_col = Y_tr_es[:, j]
    te_j_sum = np.zeros(len(te_es), dtype=np.float32)
    for f in range(N_FOLDS):
        tr_m, va_m = (tr_folds != f), (tr_folds == f)
        if y_col[tr_m].sum() < 2:
            val_c = y_col[tr_m].mean()
            oof_es_svm[va_m, j] = val_c
            te_j_sum += val_c / N_FOLDS
            continue

        p_va, p_te = 0.0, 0.0
        for K_tr_g, K_te_g, C_val in [(K_tr_1, K_te_1, 3.0), (K_tr_2, K_te_2, 6.0)]:
            clf = SVC(kernel="precomputed", C=C_val, class_weight="balanced", probability=True, random_state=SEED + f)
            clf.fit(K_tr_g[np.ix_(tr_m, tr_m)], y_col[tr_m])
            p_va += clf.predict_proba(K_tr_g[np.ix_(va_m, tr_m)])[:, 1] / 2.0
            p_te += clf.predict_proba(K_te_g[:, tr_m])[:, 1] / 2.0
        oof_es_svm[va_m, j] = p_va
        te_j_sum += p_te / N_FOLDS
    te_es_svm[:, j] = te_j_sum

print(f"  [RBF-SVM ES] Done in {time.time() - t0:.1f}s | OOF ES F1 (th=0.50): {sk_f1(Y_tr_es, (oof_es_svm >= 0.50).astype(int), average='micro'):.4f}")

# --- 5-Fold RBF-SVM for ES-Conditioned Status (Exact Precomputed Gram Matrix -> <100MB RAM, ~8s!) ---
t1 = time.time()
# Exact decomposed squared distance without ever allocating (N*K, 8258):
# ||[x_i, w_oh*oh_j, w_p*p_i] - [x_m, w_oh*oh_n, w_p*p_m]||^2
# = D_img[i, m] + 2*(w_oh^2)*(j != n) + (w_p^2)*D_prob[i, m]
w_oh, w_p = 0.55, 0.30
D_p_tr_tr = cdist(oof_es_mlp, oof_es_mlp, metric="sqeuclidean").astype(np.float32)
D_p_te_tr = cdist(te_es_mlp,  oof_es_mlp, metric="sqeuclidean").astype(np.float32)

tr_pair_img = np.array([tr_img_to_idx[fn] for fn in tr_pr["Image"]], dtype=int)
tr_pair_es  = tr_pr["es_id"].values.astype(int)

D_pair_tr = (
    D_tr_tr[np.ix_(tr_pair_img, tr_pair_img)]
    + (2.0 * w_oh * w_oh) * (tr_pair_es[:, None] != tr_pair_es[None, :]).astype(np.float32)
    + (w_p * w_p) * D_p_tr_tr[np.ix_(tr_pair_img, tr_pair_img)]
)
med_pair = float(np.median(D_pair_tr[D_pair_tr > 0]))
gamma_st = 1.0 / med_pair
K_pair_tr = np.exp(-gamma_st * D_pair_tr)

def compute_grid_kernel(img_idxs, D_img_mat, D_prob_mat, ref_img, ref_es):
    # Computes exact RBF kernel between (len(img_idxs) * K) grid rows and len(ref_img) training pairs
    n_q = len(img_idxs)
    g_img = np.repeat(img_idxs, K)
    g_es  = np.tile(np.arange(K), n_q)
    D_q = (
        D_img_mat[np.ix_(g_img, ref_img)]
        + (2.0 * w_oh * w_oh) * (g_es[:, None] != ref_es[None, :]).astype(np.float32)
        + (w_p * w_p) * D_prob_mat[np.ix_(g_img, ref_img)]
    )
    return np.exp(-gamma_st * D_q)

oof_st_svm = np.zeros((N_TR, K, 3), dtype=np.float32)
te_st_svm  = np.zeros((len(te_es), K, 3), dtype=np.float32)
svm_st_models = []
te_all_idxs = np.arange(len(te_es))

for f in range(N_FOLDS):
    tr_pm = tr_pair_folds != f
    va_img_idx = np.where(tr_folds == f)[0]
    ref_img = tr_pair_img[tr_pm]
    ref_es  = tr_pair_es[tr_pm]

    K_fit = K_pair_tr[np.ix_(tr_pm, tr_pm)]
    K_va  = compute_grid_kernel(va_img_idx, D_tr_tr, D_p_tr_tr, ref_img, ref_es)
    K_te  = compute_grid_kernel(te_all_idxs, D_te_tr, D_p_te_tr, ref_img, ref_es)

    p_va_st, p_te_st = 0.0, 0.0
    for C_val in (2.5, 6.0):
        clf_st = SVC(kernel="precomputed", C=C_val, class_weight="balanced", probability=True, random_state=SEED + f)
        clf_st.fit(K_fit, y_tr_st_pair[tr_pm])
        p_va_st += clf_st.predict_proba(K_va).reshape(len(va_img_idx), K, 3) / 2.0
        p_te_st += clf_st.predict_proba(K_te).reshape(len(te_es), K, 3) / 2.0
        if C_val == 6.0:
            svm_st_models.append(clf_st)
    oof_st_svm[va_img_idx] = p_va_st
    te_st_svm += p_te_st / N_FOLDS
    print(f"  [RBF-SVM Status] Fold {f+1}/{N_FOLDS} done ({time.time() - t1:.1f}s)", flush=True)

vm_tr = Y_tr_st != -100
print(f"  [RBF-SVM Status] Done in {time.time() - t1:.1f}s | OOF Status Acc: {sk_acc(Y_tr_st[vm_tr], oof_st_svm.argmax(-1)[vm_tr]):.4f}")

# --- FE-10: Fast Calibrated LinearSVC on Selected+PCA Features (459 dims -> ~8s total!) ---
t2 = time.time()
print("\n>>> FE-10: Training 5-Fold Calibrated LinearSVC (ES) <<<")
X_tr_compact = np.hstack([X_tr_pca, X_tr_sel]).astype(np.float32)
X_te_compact = np.hstack([X_te_pca, X_te_sel]).astype(np.float32)
comp_sc = StandardScaler()
X_tr_compact = comp_sc.fit_transform(X_tr_compact)
X_te_compact = comp_sc.transform(X_te_compact)

oof_es_lsvc = np.zeros((N_TR, K), dtype=np.float32)
te_es_lsvc  = np.zeros((len(te_es), K), dtype=np.float32)

for j in range(K):
    y_col = Y_tr_es[:, j]
    te_j_sum = np.zeros(len(te_es), dtype=np.float32)
    for f in range(N_FOLDS):
        tr_m, va_m = (tr_folds != f), (tr_folds == f)
        if y_col[tr_m].sum() < 3:
            val_c = y_col[tr_m].mean()
            oof_es_lsvc[va_m, j] = val_c
            te_j_sum += val_c / N_FOLDS
            continue
        base_svc = LinearSVC(C=0.05, class_weight="balanced", max_iter=1500, random_state=SEED + f)
        cal_svc  = CalibratedClassifierCV(base_svc, cv=2, method="sigmoid")
        cal_svc.fit(X_tr_compact[tr_m], y_col[tr_m])
        oof_es_lsvc[va_m, j] = cal_svc.predict_proba(X_tr_compact[va_m])[:, 1]
        te_j_sum += cal_svc.predict_proba(X_te_compact)[:, 1] / N_FOLDS
    te_es_lsvc[:, j] = te_j_sum

print(f"  [Calibrated LinearSVC ES] Done in {time.time() - t2:.1f}s | OOF ES F1 (th=0.50): {sk_f1(Y_tr_es, (oof_es_lsvc >= 0.50).astype(int), average='micro'):.4f}")


# %% [CELL 8] FE-11: 5-Fold Multi-Seed Embedding-Mixup Cosine-Head MLP (on GPU)
print("\n>>> FE-11: Training 5-Fold x 2-Seed Embedding-Mixup Cosine-MLP (Joint ES + Status) <<<")

class CosineMixupAuditMLP(nn.Module):
    def __init__(self, in_dim, num_es, num_status=3, hidden=512, emb_dim=96, drop=0.45):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(drop)
        )
        self.block1 = nn.Sequential(
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(drop),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
        )
        self.act = nn.GELU()
        # Cosine-normalized ES classifier (temperature-scaled)
        self.es_w = nn.Parameter(torch.randn(num_es, hidden) * 0.02)
        self.es_b = nn.Parameter(torch.zeros(num_es))
        self.es_scale = nn.Parameter(torch.tensor(12.0))
        self.es_cooc  = nn.Sequential(nn.Linear(num_es, 128), nn.GELU(), nn.Dropout(0.25), nn.Linear(128, num_es))

        # Status branch conditioned on ES embedding + predicted ES context
        self.es_emb = nn.Embedding(num_es, emb_dim)
        self.st_head = nn.Sequential(
            nn.Linear(hidden + emb_dim + num_es, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(drop),
            nn.Linear(256, num_status),
        )
        self.num_es = num_es

    def forward(self, x):
        h = self.stem(x)
        h = self.act(h + self.block1(h))
        h_n = torch.nn.functional.normalize(h, dim=-1)
        w_n = torch.nn.functional.normalize(self.es_w, dim=-1)
        es_raw = self.es_scale * (h_n @ w_n.T) + self.es_b
        es_prob = torch.sigmoid(es_raw)
        es_logits = es_raw + 0.25 * self.es_cooc(es_prob)

        es_ids = torch.arange(self.num_es, device=x.device)
        emb = self.es_emb(es_ids).unsqueeze(0).expand(x.size(0), -1, -1)
        h_exp = h.unsqueeze(1).expand(-1, self.num_es, -1)
        p_exp = es_prob.detach().unsqueeze(1).expand(-1, self.num_es, -1)
        st_logits = self.st_head(torch.cat([h_exp, emb, p_exp], dim=-1))
        return es_logits, st_logits

oof_es_mix = np.zeros((N_TR, K), dtype=np.float32)
te_es_mix  = np.zeros((len(te_es), K), dtype=np.float32)
oof_st_mix = np.zeros((N_TR, K, 3), dtype=np.float32)
te_st_mix  = np.zeros((len(te_es), K, 3), dtype=np.float32)

SEEDS_MIX  = [42, 1024]
MIX_EPOCHS = 55
bce_mix    = nn.BCEWithLogitsLoss(pos_weight=torch.full((K,), 1.5, device=device))
ce_mix     = nn.CrossEntropyLoss(weight=stw_t, ignore_index=-100, label_smoothing=0.05)

for seed_m in SEEDS_MIX:
    for f in range(N_FOLDS):
        torch.manual_seed(seed_m + f)
        np.random.seed(seed_m + f)
        tr_m, va_m = (tr_folds != f), (tr_folds == f)
        ds_f = TensorDataset(
            torch.tensor(X_tr_full_sc[tr_m], dtype=torch.float32),
            torch.tensor(Y_tr_es[tr_m], dtype=torch.float32),
            torch.tensor(Y_tr_st[tr_m], dtype=torch.long),
        )
        ld_f   = DataLoader(ds_f, batch_size=32, shuffle=True)
        X_va_t = torch.tensor(X_tr_full_sc[va_m], dtype=torch.float32, device=device)

        net_m = CosineMixupAuditMLP(X_tr_full_sc.shape[1], K, hidden=512, drop=0.45).to(device)
        opt   = torch.optim.AdamW(net_m.parameters(), lr=7e-4, weight_decay=2.5e-2)
        sch   = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MIX_EPOCHS)

        best_sc, best_sd = -1.0, None
        for ep in range(1, MIX_EPOCHS + 1):
            net_m.train()
            for bx, by_es, by_st in ld_f:
                bx, by_es, by_st = bx.to(device), by_es.to(device), by_st.to(device)
                bx = bx + 0.05 * torch.randn_like(bx)
                opt.zero_grad()

                # Apply Embedding-Space Mixup on 50% of batches for ES branch
                if np.random.rand() < 0.5 and bx.size(0) > 2:
                    lam = float(np.random.beta(0.4, 0.4))
                    perm = torch.randperm(bx.size(0), device=device)
                    bx_mix = lam * bx + (1.0 - lam) * bx[perm]
                    y_es_mix = lam * by_es + (1.0 - lam) * by_es[perm]
                    el_m, _ = net_m(bx_mix)
                    loss_es = 0.5 * asl_loss_f32(el_m, y_es_mix) + 1.5 * bce_mix(el_m, y_es_mix)
                    _, sl = net_m(bx)
                    loss_st = ce_mix(sl.reshape(-1, 3), by_st.reshape(-1))
                else:
                    el, sl = net_m(bx)
                    loss_es = 0.5 * asl_loss_f32(el, by_es) + 1.5 * bce_mix(el, by_es)
                    loss_st = ce_mix(sl.reshape(-1, 3), by_st.reshape(-1))

                loss = loss_es + loss_st
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net_m.parameters(), 1.0)
                opt.step()
            sch.step()

            net_m.eval()
            with torch.no_grad():
                el_v, sl_v = net_m(X_va_t)
                ep_v = torch.sigmoid(el_v).cpu().numpy()
                sp_v = torch.softmax(sl_v, dim=-1).cpu().numpy().argmax(-1)
            f1_v = sk_f1(Y_tr_es[va_m], (ep_v >= 0.50).astype(int), average="micro", zero_division=0)
            v_m  = Y_tr_st[va_m] != -100
            acc_v = sk_acc(Y_tr_st[va_m][v_m], sp_v[v_m])
            if f1_v * acc_v > best_sc:
                best_sc = f1_v * acc_v
                best_sd = {k: v.cpu().clone() for k, v in net_m.state_dict().items()}

        net_m.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
        net_m.eval()
        with torch.no_grad():
            el_v, sl_v = net_m(X_va_t)
            oof_es_mix[va_m] += torch.sigmoid(el_v).cpu().numpy() / len(SEEDS_MIX)
            oof_st_mix[va_m] += torch.softmax(sl_v, dim=-1).cpu().numpy() / len(SEEDS_MIX)
            el_t, sl_t = net_m(X_te_t)
            te_es_mix += torch.sigmoid(el_t).cpu().numpy() / (N_FOLDS * len(SEEDS_MIX))
            te_st_mix += torch.softmax(sl_t, dim=-1).cpu().numpy() / (N_FOLDS * len(SEEDS_MIX))

print(
    f"  [Mixup Cosine-MLP OOF] ES F1 (th=0.50): {sk_f1(Y_tr_es, (oof_es_mix >= 0.50).astype(int), average='micro'):.4f} | "
    f"Status Acc: {sk_acc(Y_tr_st[vm_tr], oof_st_mix.argmax(-1)[vm_tr]):.4f}"
)


# %% [CELL 9] Leak-Free OOF Meta-Optimization (Simplex Blend Weights + Status Class-Prior Calibration + Test Eval)
# 1. Optimize ES ensemble weights strictly on 5-fold OOF ES Micro-F1 (random Dirichlet + coordinate search)
es_oof_list = [oof_es_lr, oof_es_svm, oof_es_lsvc, oof_es_mlp, oof_es_mix, oof_es_xgb, oof_es_lgb, oof_es_cat, oof_es_knn]
es_te_list  = [te_es_lr,  te_es_svm,  te_es_lsvc,  te_es_mlp,  te_es_mix,  te_es_xgb,  te_es_lgb,  te_es_cat,  te_es_knn]
es_names    = ["LogReg", "RBF-SVM", "LinearSVC", "ResMLP", "MixupMLP", "XGB", "LGB", "CatBoost", "kNN"]

rng_opt = np.random.default_rng(SEED)
best_es_w, best_es_th, best_oof_es_f1 = None, 0.50, -1.0

# Start with equal weights + 400 Dirichlet draws strictly on OOF
cand_weights = [np.ones(len(es_oof_list)) / len(es_oof_list)]
cand_weights += [rng_opt.dirichlet(np.ones(len(es_oof_list)) * 1.2) for _ in range(400)]

for w in cand_weights:
    blend_o = sum(wi * arr for wi, arr in zip(w, es_oof_list))
    for th in (0.46, 0.50, 0.54, 0.58, 0.62, 0.66):
        pred_o = (blend_o >= th).astype(int)
        for i in range(len(pred_o)):
            if pred_o[i].sum() == 0:
                pred_o[i, np.argmax(blend_o[i])] = 1
        sc = sk_f1(Y_tr_es, pred_o, average="micro", zero_division=0)
        if sc > best_oof_es_f1:
            best_oof_es_f1, best_es_w, best_es_th = sc, w.copy(), th

print("=== OOF-Optimized ES Blend Weights ===")
for nm, wi in zip(es_names, best_es_w):
    print(f"  {nm:10s}: {wi:.3f}")
print(f"  Best OOF ES Micro-F1 = {best_oof_es_f1:.4f} (at th={best_es_th:.2f})")

oof_es_opt = sum(wi * arr for wi, arr in zip(best_es_w, es_oof_list))
te_es_opt  = sum(wi * arr for wi, arr in zip(best_es_w, es_te_list))

# 2. Optimize Status ensemble weights + 3-Class Prior Multipliers strictly on 5-fold OOF Status Acc & Macro-F1
st_oof_list = [oof_st_mlp, oof_st_mix, oof_st_svm, oof_st_xgb, oof_st_lgb, oof_st_cat]
st_te_list  = [te_st_mlp,  te_st_mix,  te_st_svm,  te_st_xgb,  te_st_lgb,  te_st_cat]
st_names    = ["ResMLP", "MixupMLP", "RBF-SVM", "XGB", "LGB", "CatBoost"]

best_st_w, best_oof_st_sc = None, -1.0
cand_st_w = [np.ones(len(st_oof_list)) / len(st_oof_list)]
cand_st_w += [rng_opt.dirichlet(np.ones(len(st_oof_list)) * 1.2) for _ in range(400)]
for w in cand_st_w:
    b_st = sum(wi * arr for wi, arr in zip(w, st_oof_list))
    pred_s = b_st.argmax(-1)[vm_tr]
    sc = 0.5 * sk_acc(Y_tr_st[vm_tr], pred_s) + 0.5 * sk_f1(Y_tr_st[vm_tr], pred_s, average="macro")
    if sc > best_oof_st_sc:
        best_oof_st_sc, best_st_w = sc, w.copy()

oof_st_opt_raw = sum(wi * arr for wi, arr in zip(best_st_w, st_oof_list))
te_st_opt_raw  = sum(wi * arr for wi, arr in zip(best_st_w, st_te_list))

# Tune 3-class Status multipliers (fixes Unacceptable recall without touching Test!)
best_mult, best_mult_sc = np.array([1.0, 1.0, 1.0], dtype=np.float32), -1.0
for m0 in np.arange(0.80, 1.25, 0.05):
    for m1 in np.arange(0.85, 1.35, 0.05):
        for m2 in np.arange(0.80, 1.25, 0.05):
            mult = np.array([m0, m1, m2], dtype=np.float32)
            p_s = (oof_st_opt_raw * mult).argmax(-1)[vm_tr]
            sc  = 0.5 * sk_acc(Y_tr_st[vm_tr], p_s) + 0.5 * sk_f1(Y_tr_st[vm_tr], p_s, average="macro")
            if sc > best_mult_sc:
                best_mult_sc, best_mult = sc, mult.copy()

oof_st_opt = oof_st_opt_raw * best_mult
te_st_opt  = te_st_opt_raw  * best_mult

print("\n=== OOF-Optimized Status Blend Weights ===")
for nm, wi in zip(st_names, best_st_w):
    print(f"  {nm:10s}: {wi:.3f}")
print(f"  OOF Status Class Multipliers (Acc, Unacc, Onsite): {np.round(best_mult, 2)}")
print(f"  OOF Calibrated Status Acc: {sk_acc(Y_tr_st[vm_tr], oof_st_opt.argmax(-1)[vm_tr]):.4f}")

# 3. Fine-tune final global ES threshold on OOF E2E F1
best_g_opt, best_e2e_oof = 0.50, -1.0
for th in np.arange(0.30, 0.80, 0.01):
    m_o, _, _ = eval_probs(oof_es_opt, oof_st_opt, Y_tr_es, Y_tr_st, float(th))
    if m_o["E2E_F1"] > best_e2e_oof:
        best_e2e_oof, best_g_opt = m_o["E2E_F1"], float(th)

# 4. Evaluate all new models + final OOF-Optimized Boosted Super-Ensemble on Untouched Test Set
boost_evals = [
    ("FE-9: RBF-SVM (Foundation ES + Status)",            oof_es_svm,  te_es_svm,  oof_st_svm,     te_st_svm,     None),
    ("FE-10: Calibrated LinearSVC ES + RBF-SVM Status",   oof_es_lsvc, te_es_lsvc, oof_st_svm,     te_st_svm,     None),
    ("FE-11: Mixup Cosine-MLP (Joint ES + Status)",       oof_es_mix,  te_es_mix,  oof_st_mix,     te_st_mix,     None),
    ("FE-12a: OOF-Opt Super-Ensemble (Raw Status)",       oof_es_opt,  te_es_opt,  oof_st_opt_raw, te_st_opt_raw, best_g_opt),
    ("FE-12b: OOF-Opt Super-Ensemble (Calibrated Status)",oof_es_opt,  te_es_opt,  oof_st_opt,     te_st_opt,     best_g_opt),
]

new_rows = []
top_row, top_yt, top_yp = None, None, None
for name, o_es, t_es, o_st, t_st, fixed_th in boost_evals:
    if fixed_th is None:
        g_th, _ = calibrate_oof_thresholds(o_es, o_st, Y_tr_es, Y_tr_st)
    else:
        g_th = fixed_th
    m, yt, yp = eval_probs(t_es, t_st, Y_te_es, Y_te_st, g_th)
    row = {"Model": name, "OOF_Th": round(g_th, 2), **m}
    new_rows.append(row)
    if top_row is None or row["E2E_F1"] > top_row["E2E_F1"]:
        top_row, top_yt, top_yp = row, yt, yp

all_fe_df = pd.concat([res_df, pd.DataFrame(new_rows)], ignore_index=True).sort_values("E2E_F1", ascending=False).reset_index(drop=True)
print("\n=== FULL BOOSTED FOUNDATION + TABULAR LEADERBOARD (Untouched Test Set) ===")
print(all_fe_df.to_string(index=False))

print(f"\n=== TOP BOOSTED MODEL CLASSIFICATION REPORT: {top_row['Model']} ===")
print(classification_report(top_yt, top_yp, target_names=CLASS_NAMES, zero_division=0))

all_fe_df.to_excel(os.path.join(OUT_DIR, "foundation_stacking_results_boosted.xlsx"), index=False)

cm = confusion_matrix(top_yt, top_yp, labels=[0, 1, 2])
plt.figure(figsize=(6, 5))
plt.imshow(cm, cmap="Blues")
plt.title(f"{top_row['Model']}\nStatus Acc: {top_row['Status_Acc']*100:.2f}% | Macro-F1: {top_row['Status_F1']*100:.2f}% | E2E F1: {top_row['E2E_F1']*100:.2f}%", fontsize=9.5)
plt.xticks(range(3), CLASS_NAMES, rotation=20)
plt.yticks(range(3), CLASS_NAMES)
plt.xlabel("Predicted Status")
plt.ylabel("Ground Truth Status")
for r in range(3):
    for c in range(3):
        color = "white" if cm[r, c] > cm.max() / 2 else "black"
        plt.text(c, r, str(cm[r, c]), ha="center", va="center", fontsize=11, fontweight="bold", color=color)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "cm_fe12_boosted_ensemble.png"), dpi=300)
plt.show()

boost_bundle = os.path.join(CKPT_DIR, "foundation_boosted_meta.joblib")
joblib.dump({
    "es_names": es_names, "es_weights": best_es_w, "best_es_th": best_g_opt,
    "st_names": st_names, "st_weights": best_st_w, "st_multipliers": best_mult,
    "svm_st_models": svm_st_models,
}, boost_bundle)
print(f"Saved boosted meta-calibration bundle -> {boost_bundle}")
