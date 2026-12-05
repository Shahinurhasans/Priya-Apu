# %% [CELL 7] Taxonomy Definitions & Cached Feature Reuse (Paste right after 14_foundation_fe_stacking_pipeline.py!)
# Reuses your already-extracted 8,203-D foundation embeddings (feat_blocks, X_hc_all)
# and exact same 80/20 Train/Test split (tr_imgs, te_imgs) + 5-fold CV (IMG_FOLD_MAP).
# Runs ALL 4 granularities (33 -> 18 -> 8 -> 6 classes) with ZERO feature re-extraction!

from sklearn.svm import SVC
from scipy.spatial.distance import cdist
from sklearn.metrics import average_precision_score as sk_ap

# Normalize ES-01 -> ES1 so it matches df_all["ES"] from Cell 1
def norm_es_key(code):
    m = re.match(r"^ES[-\s]*0*(\d+)$", str(code).strip().upper())
    return f"ES{int(m.group(1))}" if m else code

RAW_SCHEMES = {
    "SCHEME_A_18": {
        "M01_Cable_Routing_Support":     ["ES-01", "ES-27", "ES-14", "ES-21", "ES-40", "ES-72"],
        "M02_Panel_Cleanliness":         ["ES-15"],
        "M03_Cable_Terminations_Joints": ["ES-31", "ES-44", "ES-18", "ES-26"],
        "M04_Enclosure_Integrity":       ["ES-05", "ES-11", "ES-57"],
        "M05_Dead_Front_Cover":          ["ES-06"],
        "M06_Panel_Door":                ["ES-02"],
        "M07_LPS_System_Earthing":       ["ES-91", "ES-92", "ES-93", "ES-94"],
        "M08_Panel_ID_Capacity_Labels":  ["ES-23", "ES-24"],
        "M09_Outgoing_Cable_ID":         ["ES-10"],
        "M10_Breaker_MultiLooping":      ["ES-38"],
        "M11_Earthing_Grounding":        ["ES-03", "ES-04", "ES-08", "ES-53", "ES-85"],
        "M12_Clearance_Combustibles":    ["ES-16", "ES-19", "ES-20", "ES-22", "ES-48", "ES-52", "ES-77", "ES-86", "ES-87"],
        "M13_Meters_Monitoring":         ["ES-13"],
        "M14_Breaker_Hardware_Seps":     ["ES-39", "ES-17"],
        "M15_Safety_Room_Signage":       ["ES-41", "ES-29", "ES-43", "ES-73"],
        "M16_Panel_Door_Bonding":        ["ES-07"],
        "M17_Test_Inspection_Records":   ["ES-62", "ES-63", "ES-68", "ES-74", "ES-75", "ES-28", "ES-64", "ES-65"],
        "M18_SLD_Electrical_Drawings":   ["ES-32", "ES-36", "ES-58", "ES-59", "ES-60", "ES-67"],
    },
    "SCHEME_E_8_DOMAINS": {
        "D1_Panel_Enclosure_Door_Clean": ["ES-02","ES-05","ES-06","ES-07","ES-11","ES-15","ES-57"],
        "D2_Internal_Wiring_Breakers":   ["ES-10","ES-12","ES-17","ES-18","ES-25","ES-26","ES-31","ES-38","ES-39","ES-44"],
        "D3_Cable_Routing_Support":      ["ES-01","ES-14","ES-21","ES-27","ES-40","ES-72"],
        "D4_Earthing_Grounding_NonLPS":  ["ES-03","ES-04","ES-08","ES-53","ES-85"],
        "D5_Lightning_Protection_LPS":   ["ES-91","ES-92","ES-93","ES-94"],
        "D6_Labels_Meters_Signage":      ["ES-13","ES-23","ES-24","ES-29","ES-41","ES-43","ES-73"],
        "D7_Clearance_Room_Safety":      ["ES-09","ES-16","ES-19","ES-20","ES-22","ES-35","ES-45","ES-47","ES-48","ES-49","ES-50","ES-51","ES-52","ES-77","ES-86","ES-87","ES-88","ES-89","ES-90"],
        "D8_Documents_SLD_Records":      ["ES-28","ES-32","ES-36","ES-58","ES-59","ES-60","ES-62","ES-63","ES-64","ES-65","ES-67","ES-68","ES-74","ES-75"],
    },
    "SCHEME_D_6_DOMAINS": {
        "G1_Distribution_Panels_Wiring": ["ES-02","ES-05","ES-06","ES-07","ES-10","ES-11","ES-12","ES-15","ES-17","ES-18","ES-25","ES-26","ES-31","ES-38","ES-39","ES-44","ES-57"],
        "G2_Cable_Routing_Support":      ["ES-01","ES-14","ES-21","ES-27","ES-40","ES-72"],
        "G3_Earthing_and_LPS":           ["ES-03","ES-04","ES-08","ES-53","ES-85","ES-91","ES-92","ES-93","ES-94"],
        "G4_Labels_Meters_Signage":      ["ES-13","ES-23","ES-24","ES-29","ES-41","ES-43","ES-73"],
        "G5_Clearance_Room_Safety":      ["ES-09","ES-16","ES-19","ES-20","ES-22","ES-35","ES-45","ES-47","ES-48","ES-49","ES-50","ES-51","ES-52","ES-77","ES-86","ES-87","ES-88","ES-89","ES-90"],
        "G6_Documents_SLD_Records":      ["ES-28","ES-32","ES-36","ES-58","ES-59","ES-60","ES-62","ES-63","ES-64","ES-65","ES-67","ES-68","ES-74","ES-75"],
    },
}

# Build index lookup for the 789 cached images from Cell 2
IMG_TO_CACHE_IDX = {fn: i for i, fn in enumerate(all_img_list)}
X_all_full_raw = np.hstack([feat_blocks[k] for k in feat_blocks] + [0.15 * hc_scaler.transform(X_hc_all)]).astype(np.float32)
X_all_cos_raw  = normalize(np.hstack([feat_blocks[k] for k in feat_blocks]), norm="l2").astype(np.float32)
X_all_pca_raw  = np.hstack([pca_models[k].transform(feat_blocks[k]).astype(np.float32) for k in feat_blocks] + [hc_scaler.transform(X_hc_all).astype(np.float32)]).astype(np.float32)

print(f"Cached embeddings ready for all {len(all_img_list)} images -> Full={X_all_full_raw.shape}, Cos={X_all_cos_raw.shape}, PCA={X_all_pca_raw.shape}")


# %% [CELL 8] Unified Fast Boosted Stacker Engine (LogReg + Precomputed RBF-SVM + Mixup Cosine-MLP + kNN + XGB/LGB/Cat)
class CosineMixupGroupMLP(nn.Module):
    def __init__(self, in_dim, num_cls, num_status=3, hidden=512, emb_dim=64, drop=0.45):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(drop))
        self.res  = nn.Sequential(
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(drop),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
        )
        self.act = nn.GELU()
        self.es_w = nn.Parameter(torch.randn(num_cls, hidden) * 0.02)
        self.es_b = nn.Parameter(torch.zeros(num_cls))
        self.es_scale = nn.Parameter(torch.tensor(12.0))
        self.es_cooc  = nn.Sequential(nn.Linear(num_cls, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, num_cls))
        self.es_emb   = nn.Embedding(num_cls, emb_dim)
        self.st_head  = nn.Sequential(
            nn.Linear(hidden + emb_dim + num_cls, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(drop),
            nn.Linear(256, num_status),
        )
        self.num_cls = num_cls

    def forward(self, x):
        h = self.stem(x)
        h = self.act(h + self.res(h))
        h_n = torch.nn.functional.normalize(h, dim=-1)
        w_n = torch.nn.functional.normalize(self.es_w, dim=-1)
        es_raw  = self.es_scale * (h_n @ w_n.T) + self.es_b
        es_prob = torch.sigmoid(es_raw)
        es_logits = es_raw + 0.25 * self.es_cooc(es_prob)
        ids = torch.arange(self.num_cls, device=x.device)
        emb = self.es_emb(ids).unsqueeze(0).expand(x.size(0), -1, -1)
        st_logits = self.st_head(torch.cat([
            h.unsqueeze(1).expand(-1, self.num_cls, -1),
            emb,
            es_prob.detach().unsqueeze(1).expand(-1, self.num_cls, -1),
        ], dim=-1))
        return es_logits, st_logits

def run_scheme_pipeline(scheme_name):
    t_start = time.time()
    print(f"\n======================================================================")
    print(f"RUNNING TAXONOMY: {scheme_name}")
    print(f"======================================================================")

    # 1. Build clean grouped pairs restricted strictly to the cached 789 images (zero re-extraction!)
    sub_df = df_all[df_all["Image"].isin(IMG_TO_CACHE_IDX)].copy()
    if scheme_name == "RAW_GE20":
        cnt = sub_df.groupby("ES")["Image"].nunique()
        sub_df = sub_df[sub_df["ES"].isin(cnt[cnt >= 20].index)].copy()
        sub_df["Group"] = sub_df["ES"]
    else:
        es_to_grp = {}
        for grp, codes in RAW_SCHEMES[scheme_name].items():
            for c in codes:
                es_to_grp[norm_es_key(c)] = grp
        sub_df = sub_df[sub_df["ES"].isin(es_to_grp)].copy()
        sub_df["Group"] = sub_df["ES"].map(es_to_grp)

    # Safety-priority deduplication per (Image, Group): Unacceptable > Onsite Verification > Acceptable
    sub_df = (
        sub_df.assign(_p=sub_df["Status"].map(PRIO_MAP))
        .sort_values("_p")
        .drop_duplicates(subset=["Image", "Group"], keep="first")
        .sort_index()
        .drop(columns=["_p"])
        .reset_index(drop=True)
    )

    grp_list = sorted(sub_df["Group"].unique())
    grp_to_id = {g: i for i, g in enumerate(grp_list)}
    Kc = len(grp_list)
    sub_df["grp_id"]    = sub_df["Group"].map(grp_to_id)
    sub_df["status_id"] = sub_df["Status"].map(STATUS_TO_ID)

    # Preserve exact same Train/Test image split & 5-fold CV IDs (100% apples-to-apples, zero leakage!)
    tr_p = sub_df[sub_df["Image"].isin(tr_imgs)].reset_index(drop=True)
    te_p = sub_df[sub_df["Image"].isin(te_imgs)].reset_index(drop=True)
    tr_img_list = sorted(tr_p["Image"].unique())
    te_img_list = sorted(te_p["Image"].unique())
    n_tr_s, n_te_s = len(tr_img_list), len(te_img_list)

    tr_folds_s = np.array([IMG_FOLD_MAP[fn] for fn in tr_img_list], dtype=int)
    tr_p_folds = np.array([IMG_FOLD_MAP[fn] for fn in tr_p["Image"]], dtype=int)
    tr_i2idx   = {fn: i for i, fn in enumerate(tr_img_list)}

    def make_targets(img_list, pairs_df):
        y_ml = (
            pd.crosstab(pairs_df["Image"], pairs_df["Group"])
            .reindex(index=img_list, columns=grp_list, fill_value=0)
            .clip(upper=1).values.astype(int)
        )
        y_st = (
            pairs_df.pivot(index="Image", columns="Group", values="status_id")
            .reindex(index=img_list, columns=grp_list)
            .fillna(-100).values.astype(int)
        )
        return y_ml, y_st

    Y_tr_g, Y_tr_s = make_targets(tr_img_list, tr_p)
    Y_te_g, Y_te_s = make_targets(te_img_list, te_p)
    vm_tr_s = Y_tr_s != -100

    # Gather cached feature matrices (scaled strictly on Train)
    tr_cidx = [IMG_TO_CACHE_IDX[fn] for fn in tr_img_list]
    te_cidx = [IMG_TO_CACHE_IDX[fn] for fn in te_img_list]
    sc_s = StandardScaler()
    Xtr_sc  = sc_s.fit_transform(X_all_full_raw[tr_cidx]).astype(np.float32)
    Xte_sc  = sc_s.transform(X_all_full_raw[te_cidx]).astype(np.float32)
    Xtr_cos = X_all_cos_raw[tr_cidx]
    Xte_cos = X_all_cos_raw[te_cidx]
    Xtr_pca = X_all_pca_raw[tr_cidx]
    Xte_pca = X_all_pca_raw[te_cidx]

    print(f"  Classes: {Kc} | Train: {n_tr_s} imgs ({len(tr_p)} pairs) | Test: {n_te_s} imgs ({len(te_p)} pairs)")
    print(f"  Min/Max imgs per class: {int(Y_tr_g.sum(0).min() + Y_te_g.sum(0).min())} / {int(Y_tr_g.sum(0).max() + Y_te_g.sum(0).max())}")

    # 2. Cosine k-NN OOF
    o_g_knn, t_g_knn, o_s_knn, t_s_knn = compute_knn_features(Xtr_cos, Xte_cos, Y_tr_g, Y_tr_s, tr_folds_s)

    # 3. Stage 1A: Multi-C LogReg (5-fold OOF)
    o_g_lr = np.zeros((n_tr_s, Kc), dtype=np.float32)
    t_g_lr = np.zeros((n_te_s, Kc), dtype=np.float32)
    for j in range(Kc):
        yc = Y_tr_g[:, j]
        for f in range(N_FOLDS):
            tm, vm = (tr_folds_s != f), (tr_folds_s == f)
            if yc[tm].sum() < 2:
                o_g_lr[vm, j] = yc[tm].mean(); t_g_lr[:, j] += yc[tm].mean() / N_FOLDS; continue
            pv, pt = 0.0, 0.0
            for C_v in (0.1, 0.5, 2.0):
                clf = LogisticRegression(C=C_v, class_weight="balanced", max_iter=1000, random_state=SEED)
                clf.fit(Xtr_sc[tm], yc[tm])
                pv += clf.predict_proba(Xtr_sc[vm])[:, 1] / 3.0
                pt += clf.predict_proba(Xte_sc)[:, 1] / 3.0
            o_g_lr[vm, j] = pv; t_g_lr[:, j] += pt / N_FOLDS

    # 4. Stage 1B: Precomputed Cosine-RBF SVM (Group + Status — <80MB RAM, ~5s!)
    D_tt = cdist(Xtr_cos, Xtr_cos, metric="sqeuclidean").astype(np.float32)
    D_et = cdist(Xte_cos, Xtr_cos, metric="sqeuclidean").astype(np.float32)
    med  = float(np.median(D_tt[D_tt > 0]))
    K_tt1, K_et1 = np.exp(-(1.0 / med) * D_tt), np.exp(-(1.0 / med) * D_et)
    K_tt2, K_et2 = np.exp(-(1.5 / med) * D_tt), np.exp(-(1.5 / med) * D_et)

    o_g_svm = np.zeros((n_tr_s, Kc), dtype=np.float32)
    t_g_svm = np.zeros((n_te_s, Kc), dtype=np.float32)
    for j in range(Kc):
        yc = Y_tr_g[:, j]
        for f in range(N_FOLDS):
            tm, vm = (tr_folds_s != f), (tr_folds_s == f)
            if yc[tm].sum() < 2:
                o_g_svm[vm, j] = yc[tm].mean(); t_g_svm[:, j] += yc[tm].mean() / N_FOLDS; continue
            pv, pt = 0.0, 0.0
            for Ktr, Kte, C_v in [(K_tt1, K_et1, 3.0), (K_tt2, K_et2, 6.0)]:
                clf = SVC(kernel="precomputed", C=C_v, class_weight="balanced", probability=True, random_state=SEED + f)
                clf.fit(Ktr[np.ix_(tm, tm)], yc[tm])
                pv += clf.predict_proba(Ktr[np.ix_(vm, tm)])[:, 1] / 2.0
                pt += clf.predict_proba(Kte[:, tm])[:, 1] / 2.0
            o_g_svm[vm, j] = pv; t_g_svm[:, j] += pt / N_FOLDS

    # 5. Stage 1C: Multi-Seed Embedding-Mixup Cosine-MLP (5-fold x 2 seeds on GPU)
    o_g_mlp = np.zeros((n_tr_s, Kc), dtype=np.float32)
    t_g_mlp = np.zeros((n_te_s, Kc), dtype=np.float32)
    o_s_mlp = np.zeros((n_tr_s, Kc, 3), dtype=np.float32)
    t_s_mlp = np.zeros((n_te_s, Kc, 3), dtype=np.float32)

    Xte_t = torch.tensor(Xte_sc, dtype=torch.float32, device=device)
    st_cnt_s = np.bincount(Y_tr_s[vm_tr_s], minlength=3)
    stw_s = torch.tensor(vm_tr_s.sum() / (3.0 * st_cnt_s), dtype=torch.float32, device=device)
    bce_s = nn.BCEWithLogitsLoss(pos_weight=torch.full((Kc,), 1.4, device=device))
    ce_s  = nn.CrossEntropyLoss(weight=stw_s, ignore_index=-100, label_smoothing=0.05)

    for sd in (42, 1024):
        for f in range(N_FOLDS):
            torch.manual_seed(sd + f); np.random.seed(sd + f)
            tm, vm = (tr_folds_s != f), (tr_folds_s == f)
            ld_f = DataLoader(TensorDataset(
                torch.tensor(Xtr_sc[tm], dtype=torch.float32),
                torch.tensor(Y_tr_g[tm], dtype=torch.float32),
                torch.tensor(Y_tr_s[tm], dtype=torch.long),
            ), batch_size=32, shuffle=True)
            Xva_t = torch.tensor(Xtr_sc[vm], dtype=torch.float32, device=device)
            net = CosineMixupGroupMLP(Xtr_sc.shape[1], Kc, hidden=512, drop=0.45).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=7e-4, weight_decay=2.5e-2)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50)
            best_sc, best_sd = -1.0, None
            for ep in range(50):
                net.train()
                for bx, byg, bys in ld_f:
                    bx, byg, bys = bx.to(device), byg.to(device), bys.to(device)
                    bx = bx + 0.05 * torch.randn_like(bx)
                    opt.zero_grad()
                    if np.random.rand() < 0.5 and bx.size(0) > 2:
                        lam = float(np.random.beta(0.4, 0.4))
                        perm = torch.randperm(bx.size(0), device=device)
                        el_m, _ = net(lam * bx + (1.0 - lam) * bx[perm])
                        yg_m = lam * byg + (1.0 - lam) * byg[perm]
                        _, sl = net(bx)
                        loss = 0.5 * asl_loss_f32(el_m, yg_m) + 1.5 * bce_s(el_m, yg_m) + ce_s(sl.reshape(-1, 3), bys.reshape(-1))
                    else:
                        el, sl = net(bx)
                        loss = 0.5 * asl_loss_f32(el, byg) + 1.5 * bce_s(el, byg) + ce_s(sl.reshape(-1, 3), bys.reshape(-1))
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                sch.step()
                net.eval()
                with torch.no_grad():
                    ev, sv = net(Xva_t)
                    epv = torch.sigmoid(ev).cpu().numpy()
                    spv = torch.softmax(sv, -1).cpu().numpy().argmax(-1)
                f1v = sk_f1(Y_tr_g[vm], (epv >= 0.50).astype(int), average="micro", zero_division=0)
                v_m = Y_tr_s[vm] != -100
                accv = sk_acc(Y_tr_s[vm][v_m], spv[v_m]) if v_m.any() else 0.0
                if f1v * accv > best_sc:
                    best_sc = f1v * accv
                    best_sd = {k: v.cpu().clone() for k, v in net.state_dict().items()}
            net.load_state_dict({k: v.to(device) for k, v in best_sd.items()}); net.eval()
            with torch.no_grad():
                ev, sv = net(Xva_t)
                o_g_mlp[vm] += torch.sigmoid(ev).cpu().numpy() / 2.0
                o_s_mlp[vm] += torch.softmax(sv, -1).cpu().numpy() / 2.0
                et, st = net(Xte_t)
                t_g_mlp += torch.sigmoid(et).cpu().numpy() / (N_FOLDS * 2.0)
                t_s_mlp += torch.softmax(st, -1).cpu().numpy() / (N_FOLDS * 2.0)

    # 6. Precomputed RBF-SVM for Status (Exact Decomposed Gram Matrix -> <80MB RAM!)
    w_oh, w_p = 0.55, 0.30
    D_p_tt = cdist(o_g_mlp, o_g_mlp, metric="sqeuclidean").astype(np.float32)
    D_p_et = cdist(t_g_mlp, o_g_mlp, metric="sqeuclidean").astype(np.float32)
    tr_p_img = np.array([tr_i2idx[fn] for fn in tr_p["Image"]], dtype=int)
    tr_p_gid = tr_p["grp_id"].values.astype(int)
    y_tr_sp  = tr_p["status_id"].values.astype(int)

    D_pair = (
        D_tt[np.ix_(tr_p_img, tr_p_img)]
        + (2.0 * w_oh * w_oh) * (tr_p_gid[:, None] != tr_p_gid[None, :]).astype(np.float32)
        + (w_p * w_p) * D_p_tt[np.ix_(tr_p_img, tr_p_img)]
    )
    g_st = 1.0 / float(np.median(D_pair[D_pair > 0]))
    K_pair = np.exp(-g_st * D_pair)

    def grid_k(q_imgs, D_i, D_p, r_img, r_gid):
        gi = np.repeat(q_imgs, Kc); gg = np.tile(np.arange(Kc), len(q_imgs))
        return np.exp(-g_st * (
            D_i[np.ix_(gi, r_img)]
            + (2.0 * w_oh * w_oh) * (gg[:, None] != r_gid[None, :]).astype(np.float32)
            + (w_p * w_p) * D_p[np.ix_(gi, r_img)]
        ))

    o_s_svm = np.zeros((n_tr_s, Kc, 3), dtype=np.float32)
    t_s_svm = np.zeros((n_te_s, Kc, 3), dtype=np.float32)
    te_idxs_all = np.arange(n_te_s)
    for f in range(N_FOLDS):
        tpm = tr_p_folds != f
        va_i = np.where(tr_folds_s == f)[0]
        ri, rg = tr_p_img[tpm], tr_p_gid[tpm]
        K_fit = K_pair[np.ix_(tpm, tpm)]
        K_va  = grid_k(va_i, D_tt, D_p_tt, ri, rg)
        K_te  = grid_k(te_idxs_all, D_et, D_p_et, ri, rg)
        pv, pt = 0.0, 0.0
        for C_v in (2.5, 6.0):
            clf = SVC(kernel="precomputed", C=C_v, class_weight="balanced", probability=True, random_state=SEED + f)
            clf.fit(K_fit, y_tr_sp[tpm])
            pv += clf.predict_proba(K_va).reshape(len(va_i), Kc, 3) / 2.0
            pt += clf.predict_proba(K_te).reshape(n_te_s, Kc, 3) / 2.0
        o_s_svm[va_i] = pv; t_s_svm += pt / N_FOLDS

    # 7. Stage 2: XGBoost + LightGBM + CatBoost Co-Occurrence Group Stackers & Status Stackers
    Xtr_m = np.hstack([o_g_lr, o_g_svm, o_g_mlp, o_g_knn, Xtr_pca[:, :48]]).astype(np.float32)
    Xte_m = np.hstack([t_g_lr, t_g_svm, t_g_mlp, t_g_knn, Xte_pca[:, :48]]).astype(np.float32)

    o_g_xgb = np.zeros((n_tr_s, Kc), dtype=np.float32); t_g_xgb = np.zeros((n_te_s, Kc), dtype=np.float32)
    o_g_cat = np.zeros((n_tr_s, Kc), dtype=np.float32); t_g_cat = np.zeros((n_te_s, Kc), dtype=np.float32)
    for j in range(Kc):
        yc = Y_tr_g[:, j]
        for f in range(N_FOLDS):
            tm, vm = (tr_folds_s != f), (tr_folds_s == f)
            pos_n = int(yc[tm].sum()); neg_n = int(tm.sum() - pos_n)
            if pos_n < 2:
                vc = pos_n / max(tm.sum(), 1)
                o_g_xgb[vm, j] = o_g_cat[vm, j] = vc
                t_g_xgb[:, j] += vc / N_FOLDS; t_g_cat[:, j] += vc / N_FOLDS; continue
            spw = min(np.sqrt(neg_n / max(pos_n, 1)), 3.5)
            mx = xgb.XGBClassifier(n_estimators=140, max_depth=3, learning_rate=0.04, subsample=0.8, colsample_bytree=0.7,
                                   reg_lambda=3.0, scale_pos_weight=spw, eval_metric="logloss", random_state=SEED+f, n_jobs=-1, verbosity=0)
            mx.fit(Xtr_m[tm], yc[tm])
            o_g_xgb[vm, j] = mx.predict_proba(Xtr_m[vm])[:, 1]
            t_g_xgb[:, j] += mx.predict_proba(Xte_m)[:, 1] / N_FOLDS

            mc = CatBoostClassifier(iterations=160, depth=4, learning_rate=0.04, l2_leaf_reg=5.0,
                                    auto_class_weights="SqrtBalanced", random_seed=SEED+f, verbose=0, thread_count=-1)
            mc.fit(Xtr_m[tm], yc[tm])
            o_g_cat[vm, j] = mc.predict_proba(Xtr_m[vm])[:, 1]
            t_g_cat[:, j] += mc.predict_proba(Xte_m)[:, 1] / N_FOLDS

    # Stage 2 Status Stacker (CatBoost + LightGBM on [MLP_st, SVM_st, kNN_st, Group_probs, Group_OH, PCA])
    def st_pair_feats(idxs, gids, xp, ogm, ogl, osm, oss, osk):
        oh = np.eye(Kc, dtype=np.float32)[gids]
        return np.hstack([osm[idxs, gids], oss[idxs, gids], osk[idxs], ogm[idxs], ogl[idxs], oh, xp[idxs, :64]]).astype(np.float32)

    Xtr_stp = st_pair_feats(tr_p_img, tr_p_gid, Xtr_pca, o_g_mlp, o_g_lr, o_s_mlp, o_s_svm, o_s_knn)
    Xtr_stg = st_pair_feats(np.repeat(np.arange(n_tr_s), Kc), np.tile(np.arange(Kc), n_tr_s), Xtr_pca, o_g_mlp, o_g_lr, o_s_mlp, o_s_svm, o_s_knn)
    Xte_stg = st_pair_feats(np.repeat(np.arange(n_te_s), Kc), np.tile(np.arange(Kc), n_te_s), Xte_pca, t_g_mlp, t_g_lr, t_s_mlp, t_s_svm, t_s_knn)

    o_s_cat = np.zeros((n_tr_s, Kc, 3), dtype=np.float32); t_s_cat = np.zeros((n_te_s, Kc, 3), dtype=np.float32)
    o_s_lgb = np.zeros((n_tr_s, Kc, 3), dtype=np.float32); t_s_lgb = np.zeros((n_te_s, Kc, 3), dtype=np.float32)
    for f in range(N_FOLDS):
        tpm = tr_p_folds != f
        va_i = np.where(tr_folds_s == f)[0]
        va_rows = np.concatenate([np.arange(i * Kc, (i + 1) * Kc) for i in va_i])

        mc = CatBoostClassifier(iterations=300, depth=5, learning_rate=0.04, l2_leaf_reg=5.0,
                                auto_class_weights="Balanced", loss_function="MultiClass", random_seed=SEED+f, verbose=0, thread_count=-1)
        mc.fit(Xtr_stp[tpm], y_tr_sp[tpm])
        o_s_cat[va_i] = mc.predict_proba(Xtr_stg[va_rows]).reshape(len(va_i), Kc, 3)
        t_s_cat += mc.predict_proba(Xte_stg).reshape(n_te_s, Kc, 3) / N_FOLDS

        ml = lgb.LGBMClassifier(n_estimators=220, max_depth=4, num_leaves=15, learning_rate=0.04, subsample=0.8,
                                colsample_bytree=0.6, reg_lambda=3.0, class_weight="balanced", random_state=SEED+f, n_jobs=-1, verbosity=-1)
        ml.fit(Xtr_stp[tpm], y_tr_sp[tpm])
        o_s_lgb[va_i] = ml.predict_proba(Xtr_stg[va_rows]).reshape(len(va_i), Kc, 3)
        t_s_lgb += ml.predict_proba(Xte_stg).reshape(n_te_s, Kc, 3) / N_FOLDS

    # 8. Leak-Free OOF Meta-Optimization (Blend Weights + Status Multipliers + Global Threshold)
    rng_o = np.random.default_rng(SEED)
    g_oofs = [o_g_lr, o_g_svm, o_g_mlp, o_g_xgb, o_g_cat, o_g_knn]
    g_tes  = [t_g_lr, t_g_svm, t_g_mlp, t_g_xgb, t_g_cat, t_g_knn]
    best_gw, best_gth, best_gf1 = None, 0.50, -1.0
    for w in [np.ones(len(g_oofs))/len(g_oofs)] + [rng_o.dirichlet(np.ones(len(g_oofs))*1.2) for _ in range(300)]:
        bo = sum(wi * a for wi, a in zip(w, g_oofs))
        for th in (0.44, 0.48, 0.52, 0.56, 0.60):
            pr = (bo >= th).astype(int)
            for i in range(len(pr)):
                if pr[i].sum() == 0: pr[i, np.argmax(bo[i])] = 1
            sc = sk_f1(Y_tr_g, pr, average="micro", zero_division=0)
            if sc > best_gf1:
                best_gf1, best_gw, best_gth = sc, w.copy(), th

    o_g_opt = sum(wi * a for wi, a in zip(best_gw, g_oofs))
    t_g_opt = sum(wi * a for wi, a in zip(best_gw, g_tes))

    s_oofs = [o_s_mlp, o_s_svm, o_s_cat, o_s_lgb]
    s_tes  = [t_s_mlp, t_s_svm, t_s_cat, t_s_lgb]
    best_sw, best_ssc = None, -1.0
    for w in [np.ones(len(s_oofs))/len(s_oofs)] + [rng_o.dirichlet(np.ones(len(s_oofs))*1.2) for _ in range(300)]:
        bs = sum(wi * a for wi, a in zip(w, s_oofs))
        ps = bs.argmax(-1)[vm_tr_s]
        sc = 0.5 * sk_acc(Y_tr_s[vm_tr_s], ps) + 0.5 * sk_f1(Y_tr_s[vm_tr_s], ps, average="macro")
        if sc > best_ssc:
            best_ssc, best_sw = sc, w.copy()

    o_s_raw = sum(wi * a for wi, a in zip(best_sw, s_oofs))
    t_s_raw = sum(wi * a for wi, a in zip(best_sw, s_tes))

    # Calibrate 3-class Status multipliers strictly on OOF
    best_mult, best_msc = np.ones(3, dtype=np.float32), -1.0
    for m0 in np.arange(0.85, 1.21, 0.05):
        for m1 in np.arange(0.90, 1.31, 0.05):
            for m2 in np.arange(0.85, 1.21, 0.05):
                mult = np.array([m0, m1, m2], dtype=np.float32)
                ps = (o_s_raw * mult).argmax(-1)[vm_tr_s]
                sc = 0.5 * sk_acc(Y_tr_s[vm_tr_s], ps) + 0.5 * sk_f1(Y_tr_s[vm_tr_s], ps, average="macro")
                if sc > best_msc:
                    best_msc, best_mult = sc, mult.copy()

    o_s_opt = o_s_raw * best_mult
    t_s_opt = t_s_raw * best_mult

    # Fine-tune global ES threshold strictly on OOF E2E F1
    best_th, best_e2e_o = 0.50, -1.0
    for th in np.arange(0.30, 0.78, 0.01):
        mo, _, _ = eval_probs(o_g_opt, o_s_opt, Y_tr_g, Y_tr_s, float(th))
        if mo["E2E_F1"] > best_e2e_o:
            best_e2e_o, best_th = mo["E2E_F1"], float(th)

    # Final Untouched Test Set Evaluation (+ Macro-F1 and mAP!)
    m_te, yt_te, yp_te = eval_probs(t_g_opt, t_s_opt, Y_te_g, Y_te_s, best_th)
    y_g_pred = (t_g_opt >= best_th).astype(int)
    for i in range(len(y_g_pred)):
        if y_g_pred[i].sum() == 0: y_g_pred[i, np.argmax(t_g_opt[i])] = 1
    grp_macro_f1 = sk_f1(Y_te_g, y_g_pred, average="macro", zero_division=0)
    valid_cols = Y_te_g.sum(0) > 0
    grp_map    = float(np.mean([sk_ap(Y_te_g[:, j], t_g_opt[:, j]) for j in range(Kc) if valid_cols[j]]))

    summary = {
        "Taxonomy": scheme_name,
        "Classes": Kc,
        "Test_Imgs": n_te_s,
        "Test_Pairs": len(te_p),
        "OOF_Th": round(best_th, 2),
        "Group_MicroF1": m_te["ES_F1"],
        "Group_MacroF1": round(grp_macro_f1, 4),
        "Group_mAP": round(grp_map, 4),
        "Status_Acc": m_te["Status_Acc"],
        "Status_F1": m_te["Status_F1"],
        "E2E_Prec": m_te["E2E_Prec"],
        "E2E_Rec": m_te["E2E_Rec"],
        "E2E_F1": m_te["E2E_F1"],
    }
    print(f"\n  [{scheme_name}] Finished in {time.time() - t_start:.1f}s:")
    print(pd.DataFrame([summary]).to_string(index=False))
    return summary, yt_te, yp_te, grp_list, Y_te_g, y_g_pred

print("Fast Boosted Taxonomy Ablation Engine ready!")


# %% [CELL 9] Run All 4 Granularities (33 -> 18 -> 8 -> 6 Classes), Plot Progression & Export
SCHEMES_TO_RUN = ["RAW_GE20", "SCHEME_A_18", "SCHEME_E_8_DOMAINS", "SCHEME_D_6_DOMAINS"]

ablation_rows = []
scheme_artifacts = {}
for sch in SCHEMES_TO_RUN:
    row, yt, yp, glist, ytg, ypg = run_scheme_pipeline(sch)
    ablation_rows.append(row)
    scheme_artifacts[sch] = (row, yt, yp, glist, ytg, ypg)

ablation_df = pd.DataFrame(ablation_rows)
print("\n======================================================================")
print("MASTER TAXONOMY GRANULARITY ABLATION TABLE (Untouched 20% Test Set)")
print("======================================================================")
print(ablation_df.to_string(index=False))
ablation_df.to_excel(os.path.join(OUT_DIR, "taxonomy_ablation_results.xlsx"), index=False)

# Plot 1: Granularity Progression Chart (33 -> 18 -> 8 -> 6 Classes)
x = np.arange(len(ablation_df))
labels = [f"{r['Taxonomy']}\n({r['Classes']} cls)" for _, r in ablation_df.iterrows()]
fig, ax = plt.subplots(figsize=(10, 5.5))
ax.plot(x, ablation_df["Group_MicroF1"], marker="o", lw=2.2, label="ES / Group Micro-F1")
ax.plot(x, ablation_df["Group_MacroF1"], marker="s", lw=2.2, label="ES / Group Macro-F1")
ax.plot(x, ablation_df["Status_Acc"],    marker="^", lw=2.2, label="Status Accuracy")
ax.plot(x, ablation_df["E2E_F1"],        marker="D", lw=2.6, label="End-to-End Pair F1", color="#d62728")
for i, row in ablation_df.iterrows():
    ax.text(i, row["E2E_F1"] + 0.015, f"{row['E2E_F1']*100:.1f}%", ha="center", fontweight="bold", color="#d62728")
    ax.text(i, row["Status_Acc"] + 0.015, f"{row['Status_Acc']*100:.1f}%", ha="center", fontsize=8.5, color="#2ca02c")
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_ylim(0.45, 1.02)
ax.set_ylabel("Score")
ax.set_title("Effect of Audit Taxonomy Granularity on Foundation Stacking Performance", fontweight="bold")
ax.grid(alpha=0.3); ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "taxonomy_ablation_progression.png"), dpi=300)
plt.show()

# Plot 2: Detailed Classification Report & Confusion Matrix for Best Scheme
best_sch = ablation_df.sort_values("E2E_F1", ascending=False).iloc[0]["Taxonomy"]
b_row, b_yt, b_yp, b_glist, b_ytg, b_ypg = scheme_artifacts[best_sch]

print(f"\n=== BEST SCHEME ({best_sch} — {b_row['Classes']} Classes) PER-GROUP F1 ===")
for j, gname in enumerate(b_glist):
    f1_j = sk_f1(b_ytg[:, j], b_ypg[:, j], zero_division=0)
    print(f"  {gname:32s} | support={int(b_ytg[:, j].sum()):3d} | F1={f1_j:.4f}")

print(f"\n=== BEST SCHEME ({best_sch}) 3-CLASS STATUS REPORT ===")
print(classification_report(b_yt, b_yp, target_names=CLASS_NAMES, zero_division=0))

cm = confusion_matrix(b_yt, b_yp, labels=[0, 1, 2])
plt.figure(figsize=(6, 5))
plt.imshow(cm, cmap="Blues")
plt.title(f"{best_sch} ({b_row['Classes']} Classes)\nStatus Acc: {b_row['Status_Acc']*100:.2f}% | Group F1: {b_row['Group_MicroF1']*100:.2f}% | E2E F1: {b_row['E2E_F1']*100:.2f}%", fontsize=9.5)
plt.xticks(range(3), CLASS_NAMES, rotation=20)
plt.yticks(range(3), CLASS_NAMES)
plt.xlabel("Predicted Status"); plt.ylabel("Ground Truth Status")
for r in range(3):
    for c in range(3):
        plt.text(c, r, str(cm[r, c]), ha="center", va="center", fontsize=11, fontweight="bold",
                 color=("white" if cm[r, c] > cm.max() / 2 else "black"))
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, f"cm_best_{best_sch.lower()}.png"), dpi=300)
plt.show()
print(f"Saved Excel & 300-DPI figures to: {OUT_DIR}")
