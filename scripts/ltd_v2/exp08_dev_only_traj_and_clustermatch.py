#!/usr/bin/env python3
"""EXP-08 (100% HISTORICAL DATASET A ONLY — ZERO READS OF FUTURE-B!):
Compares Enfoque 1 (True 41-Day Sequential LTD-Traj) and Enfoque 2 (Global Cluster-to-Site
LTD-ClusterMatch: Iterative Prototype EM + Spectral Cluster Consensus + k-NN Diffusion)
strictly on Historical Dataset A (DEV_GAP_14D, DEV_FOLD_B, INTERNAL_09B + Imbalanced 09B).
"""

from __future__ import annotations

import json
import time
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import QuantileTransformer
from sklearn.metrics import f1_score

EPS = 1e-12


def geo_n(probs_list: list[np.ndarray], weights: list[float] | None = None) -> np.ndarray:
    if weights is None:
        weights = [1.0 / len(probs_list)] * len(probs_list)
    lp = np.zeros_like(probs_list[0], dtype=np.float64)
    for p, w in zip(probs_list, weights):
        lp += w * np.log(np.clip(p, EPS, 1.0))
    lp -= lp.max(axis=1, keepdims=True)
    e = np.exp(lp)
    return e / e.sum(axis=1, keepdims=True)


def metrics(p: np.ndarray, y: np.ndarray) -> dict:
    pred = p.argmax(1)
    top1 = float((pred == y).mean() * 100.0)
    mf1 = float(f1_score(y, pred, average="macro") * 100.0)
    order = np.argsort(-p, axis=1)
    ranks = np.argmax(order == y[:, None], axis=1) + 1
    top5 = float((ranks <= 5).mean() * 100.0)
    mrr = float((1.0 / ranks).mean() * 100.0)
    return {"top1": round(top1, 2), "macro_f1": round(mf1, 2), "top5": round(top5, 2), "mrr": round(mrr, 2)}


def unsup_day_qalign(X: np.ndarray, dates: np.ndarray) -> np.ndarray:
    Xc = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    Z = np.zeros_like(Xc, dtype=np.float32)
    for d in np.unique(dates):
        m = dates == d
        nq = min(300, max(20, int(m.sum()) // 2))
        qt = QuantileTransformer(n_quantiles=nq, output_distribution="normal", random_state=42)
        Z[m] = qt.fit_transform(Xc[m]).astype(np.float32)
    return Z


def soft_sinkhorn(Q: np.ndarray, damping: float = 0.5, n_iter: int = 10) -> np.ndarray:
    Q = np.clip(Q, EPS, 1.0).copy()
    for _ in range(n_iter):
        Q /= Q.sum(axis=1, keepdims=True) + EPS
        marg = Q.mean(axis=0, keepdims=True) * 65.0
        Q /= (np.clip(marg, 1e-3, 1e3) ** damping)
    Q /= Q.sum(axis=1, keepdims=True) + EPS
    return Q


# === ENFOQUE 1: TRUE 41-DAY LONGITUDINAL SEQUENTIAL TRAJECTORY MODELING (LTD-Traj) ===
def fit_and_predict_ltd_traj(Z_tr: np.ndarray, y_tr: np.ndarray, d_tr: np.ndarray, Z_te: np.ndarray, temp: float = 0.08):
    """Builds each site's chronological daily trajectory {mu_c(t)}_{t=1..T} on DEV:
      1. Multi-regime sub-prototypes (K=3 temporal regimes per site over daily centroids)
      2. Per-site stationary-invariant weighting (1 / (var_interday + 0.1))
      3. Linear trend extrapolation: mu_late + 0.3 * (mu_late - mu_early)
    """
    n_te, D = Z_te.shape
    Zn_te = Z_te / (np.linalg.norm(Z_te, axis=1, keepdims=True) + 1e-12)

    s_multi = np.zeros((n_te, 65), dtype=np.float64)
    s_stat = np.zeros((n_te, 65), dtype=np.float64)
    s_trend = np.zeros((n_te, 65), dtype=np.float64)

    for c in range(65):
        mc = y_tr == c
        Zc, dc = Z_tr[mc], d_tr[mc]
        uniq_d = sorted(set(dc))
        day_means = np.array([Zc[dc == dd].mean(axis=0) for dd in uniq_d], dtype=np.float64)  # (T_c, D)
        mu_c = day_means.mean(axis=0)
        var_inter = day_means.var(axis=0)

        # E1a: Multi-regime temporal prototypes (split chronological sequence into K=3 temporal regimes)
        T_c = len(day_means)
        if T_c >= 6:
            chunks = np.array_split(day_means, 3)
            regs = np.array([ch.mean(axis=0) for ch in chunks])
        else:
            regs = mu_c[None, :]
        regs_n = regs / (np.linalg.norm(regs, axis=1, keepdims=True) + 1e-12)
        s_multi[:, c] = (Zn_te @ regs_n.T).max(axis=1)

        # E1b: Per-site stationary-invariant weighted cosine
        w_stat = 1.0 / (var_inter + 0.25)
        w_stat /= np.mean(w_stat)
        mu_w = mu_c * np.sqrt(w_stat)
        mu_wn = mu_w / (np.linalg.norm(mu_w) + 1e-12)
        Zte_w = Z_te * np.sqrt(w_stat)[None, :]
        Zte_wn = Zte_w / (np.linalg.norm(Zte_w, axis=1, keepdims=True) + 1e-12)
        s_stat[:, c] = Zte_wn @ mu_wn

        # E1c: Linear trend extrapolation (early -> late velocity)
        if T_c >= 4:
            half = T_c // 2
            mu_e = day_means[:half].mean(axis=0)
            mu_l = day_means[half:].mean(axis=0)
            mu_ext = mu_l + 0.3 * (mu_l - mu_e)
        else:
            mu_ext = mu_c
        mu_ext_n = mu_ext / (np.linalg.norm(mu_ext) + 1e-12)
        s_trend[:, c] = Zn_te @ mu_ext_n

    def to_prob(S):
        L = S / temp
        L -= L.max(axis=1, keepdims=True)
        e = np.exp(L)
        return e / e.sum(axis=1, keepdims=True)

    return to_prob(s_multi), to_prob(s_stat), to_prob(s_trend)


# === ENFOQUE 2: GLOBAL CLUSTER-TO-SITE ALIGNMENT (LTD-ClusterMatch) ===
def ltd_knn_baseline(P: np.ndarray, Z: np.ndarray, dates: np.ndarray, damping: float = 0.5) -> np.ndarray:
    """Our EXP-06/07 LTD-Graph baseline (2-step k-NN + Soft-Sinkhorn)."""
    out = np.zeros_like(P, dtype=np.float64)
    for d in np.unique(dates):
        m = dates == d
        Pd = np.clip(P[m], EPS, 1.0)
        Zd = Z[m].astype(np.float64)
        n = len(Pd)
        Zn = Zd / (np.linalg.norm(Zd, axis=1, keepdims=True) + 1e-12)
        Pn = np.sqrt(Pd); Pn /= np.linalg.norm(Pn, axis=1, keepdims=True) + 1e-12
        S = 0.5 * (Zn @ Zn.T) + 0.5 * (Pn @ Pn.T)
        np.fill_diagonal(S, -1.0)
        kk = min(12, n - 1)
        idx = np.argpartition(-S, kk, axis=1)[:, :kk]
        W = np.zeros((n, n)); rows = np.arange(n)[:, None]
        W[rows, idx] = np.maximum(S[rows, idx], 0.0) ** 3.0
        W = 0.5 * (W + W.T)
        W /= W.sum(axis=1, keepdims=True) + EPS
        F_cur = Pd ** 1.5; F_cur /= F_cur.sum(axis=1, keepdims=True) + EPS
        F_0 = F_cur.copy()
        for _ in range(2):
            F_cur = 0.45 * F_0 + 0.55 * (W @ F_cur)
            F_cur /= F_cur.sum(axis=1, keepdims=True) + EPS
        out[m] = soft_sinkhorn(F_cur, damping=damping)
    return out


def ltd_iterative_prototype_em(
    P: np.ndarray,
    Z: np.ndarray,
    dates: np.ndarray,
    n_em: int = 4,
    tau_em: float = 0.12,
    w_prior: float = 0.50,
    damping: float = 0.5,
) -> np.ndarray:
    """E2a: Unsupervised Target-Day Iterative Prototype EM (ZERO labels!):
    Discovers each website's shifted target-day centroid in joint (QAlign + Hellinger) space
    via confidence-weighted responsibilities, re-scores all traces against the 65 shifted
    centroids, fuses with frozen prior P^(0), and applies Soft-Sinkhorn!"""
    out = np.zeros_like(P, dtype=np.float64)
    for d in np.unique(dates):
        m = dates == d
        P0 = np.clip(P[m], EPS, 1.0)
        Zd = Z[m].astype(np.float64)
        Zn = Zd / (np.linalg.norm(Zd, axis=1, keepdims=True) + 1e-12)
        Pn = np.sqrt(P0); Pn /= np.linalg.norm(Pn, axis=1, keepdims=True) + 1e-12
        # Joint unit-norm representation for target-day clustering
        U = np.hstack([0.70 * Zn, 0.70 * Pn])
        U /= np.linalg.norm(U, axis=1, keepdims=True) + 1e-12

        Q = soft_sinkhorn(P0, damping=damping)
        for _ in range(n_em):
            # M-step: confidence-weighted shifted target-day centroids (sharpened responsibilities)
            R = Q ** 2.0
            R /= R.sum(axis=0, keepdims=True) + 1e-9  # (n, 65)
            C = R.T @ U  # (65, D+65)
            C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-12
            # E-step: cosine similarity to all 65 shifted target-day centroids
            sim = (U @ C.T) / tau_em
            sim -= sim.max(axis=1, keepdims=True)
            P_em = np.exp(sim)
            P_em /= P_em.sum(axis=1, keepdims=True) + EPS
            # Geometric fusion with frozen prior P0 + Soft-Sinkhorn
            lp = w_prior * np.log(P0) + (1.0 - w_prior) * np.log(np.clip(P_em, EPS, 1.0))
            lp -= lp.max(axis=1, keepdims=True)
            Q = np.exp(lp)
            Q /= Q.sum(axis=1, keepdims=True) + EPS
            Q = soft_sinkhorn(Q, damping=damping)
        out[m] = Q
    return out


def ltd_em_plus_knn(P: np.ndarray, Z: np.ndarray, dates: np.ndarray, damping: float = 0.5) -> np.ndarray:
    """E2c: Combines local k-NN manifold diffusion + global shifted-centroid EM!"""
    p_knn = ltd_knn_baseline(P, Z, dates, damping=damping)
    p_em = ltd_iterative_prototype_em(p_knn, Z, dates, n_em=4, tau_em=0.12, w_prior=0.55, damping=damping)
    return p_em


def ltd_spectral_hungarian_consensus(P: np.ndarray, Z: np.ndarray, dates: np.ndarray, damping: float = 0.5) -> np.ndarray:
    """E2b: Unsupervised K=65 Spherical k-Means Cluster Discovery + Hungarian Global Consensus."""
    out = np.zeros_like(P, dtype=np.float64)
    for d in np.unique(dates):
        m = dates == d
        P0 = np.clip(P[m], EPS, 1.0)
        Zd = Z[m].astype(np.float64)
        Zn = Zd / (np.linalg.norm(Zd, axis=1, keepdims=True) + 1e-12)
        Pn = np.sqrt(P0); Pn /= np.linalg.norm(Pn, axis=1, keepdims=True) + 1e-12
        U = np.hstack([0.65 * Zn, 0.75 * Pn])
        U /= np.linalg.norm(U, axis=1, keepdims=True) + 1e-12

        km = MiniBatchKMeans(n_clusters=65, random_state=42, batch_size=512, n_init=5)
        cid = km.fit_predict(U)
        # Cluster-level mean log-probabilities
        C_prob = np.zeros((65, 65), dtype=np.float64)
        for k in range(65):
            mk = cid == k
            if mk.any():
                C_prob[k] = P0[mk].mean(axis=0)
        # Soft cluster consensus fused with individual trace probability
        P_cons = C_prob[cid]
        # Hungarian 1-to-1 cluster-to-site bonus
        row_ind, col_ind = linear_sum_assignment(-np.log(np.clip(C_prob, EPS, 1.0)))
        assign = np.zeros((65, 65), dtype=np.float64) + 1e-3
        assign[row_ind, col_ind] = 1.0
        assign /= assign.sum(axis=1, keepdims=True)
        P_hung = assign[cid]

        lp = 0.60 * np.log(P0) + 0.25 * np.log(np.clip(P_cons, EPS, 1.0)) + 0.15 * np.log(np.clip(P_hung, EPS, 1.0))
        lp -= lp.max(axis=1, keepdims=True)
        Q = np.exp(lp); Q /= Q.sum(axis=1, keepdims=True) + EPS
        out[m] = soft_sinkhorn(Q, damping=damping)
    return out


def main() -> None:
    t0 = time.perf_counter()
    base_fe = "/home/bsierra/ltd-storage/results/feature_engineering/MACRO-V2-HIST"
    splits = pd.read_csv(f"{base_fe}/01_temporal_split_assignments.csv")
    hist = pd.read_csv("/home/bsierra/ltd-storage/datasets/historical/CLEAN_final_features_sites.csv")
    with open(f"{base_fe}/01A_candidate_features_dev_eligible.txt") as f:
        all311 = [l.strip() for l in f if l.strip()]

    # STRICTLY HISTORICAL DATASET A ONLY — ZERO FUTURE-B!
    z08b = np.load("/home/bsierra/ltd-storage/results/micro/MICRO-TEMPORAL-V1/08B_scores_B_EARLY_MIDDLE_TO_LATE.npz", allow_pickle=True)
    z09 = np.load("/home/bsierra/ltd-storage/results/final/INTERNAL-TEST/09B_internal_scores.npz", allow_pickle=True)

    uid_to_sitelbl = dict(zip(splits["pcap_uid"].astype(str), splits["site_label"].astype(int)))
    date_col = "date" if "date" in splits.columns else [c for c in splits.columns if "date" in c.lower()][0]
    uid_to_date = dict(zip(splits["pcap_uid"].astype(str), splits[date_col].astype(str)))
    sitelbl_to_cls = {uid_to_sitelbl[u]: int(ycls) for u, ycls in zip(z09["pcap_uid"].astype(str), z09["y_true"].astype(int))}
    hist_idx = hist.assign(_u=hist["pcap_uid"].astype(str)).set_index("_u")

    def get_split(uids):
        X = np.nan_to_num(hist_idx.loc[uids, all311].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        y = np.array([sitelbl_to_cls[uid_to_sitelbl[u]] for u in uids], dtype=int)
        d = np.array([uid_to_date[u] for u in uids])
        return X, y, d

    X_early, y_early, d_early = get_split(splits[splits["temporal_split"] == "DEV_EARLY"]["pcap_uid"].astype(str).tolist())
    X_em, y_em, d_em = get_split(splits[splits["temporal_split"].isin(["DEV_EARLY", "DEV_MIDDLE"])]["pcap_uid"].astype(str).tolist())
    X_late, y_late, d_late = get_split(z08b["pcap_uid"].astype(str).tolist())
    X_dev, y_dev, d_dev = get_split(splits[splits["temporal_split"].str.startswith("DEV")]["pcap_uid"].astype(str).tolist())
    X_09, y_09, d_09 = get_split(z09["pcap_uid"].astype(str).tolist())

    p_micro_late = z08b[[k for k in z08b.files if "prob" in k.lower()][0]].astype(np.float64)
    p_micro_09 = z09["micro_probs"].astype(np.float64)

    out = {"future_b_loaded": False}

    # --- 1. DEV_GAP_14D (EARLY -> LATE, 14-day gap!) ---
    Z_e = unsup_day_qalign(X_early, d_early)
    Z_l = unsup_day_qalign(X_late, d_late)
    c_xgb_e = xgb.XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.06, subsample=0.8, colsample_bytree=0.3, reg_lambda=3.0, random_state=42, tree_method="hist", n_jobs=8, eval_metric="mlogloss")
    c_xgb_e.fit(Z_e, y_early)
    p_xgb_gap = c_xgb_e.predict_proba(Z_l).astype(np.float64)

    p_multi_g, p_stat_g, p_trend_g = fit_and_predict_ltd_traj(Z_e, y_early, d_early, Z_l)
    out["DEV_GAP_14D_EARLY_to_LATE"] = {
        "Baseline_XGB_QAlign": metrics(p_xgb_gap, y_late),
        "E1a_LTD_Traj_MultiRegime": metrics(p_multi_g, y_late),
        "E1b_LTD_Traj_Stationary": metrics(p_stat_g, y_late),
        "E1c_LTD_Traj_TrendExt": metrics(p_trend_g, y_late),
        "E1_XGB_plus_TrajMulti": metrics(geo_n([p_xgb_gap, p_multi_g], [0.75, 0.25]), y_late),
        "E1_XGB_plus_TrajStat": metrics(geo_n([p_xgb_gap, p_stat_g], [0.75, 0.25]), y_late),
        "E2_Baseline_kNN_Graph": metrics(ltd_knn_baseline(p_xgb_gap, Z_l, d_late), y_late),
        "E2a_Iterative_Proto_EM": metrics(ltd_iterative_prototype_em(p_xgb_gap, Z_l, d_late), y_late),
        "E2b_Spectral_Hungarian": metrics(ltd_spectral_hungarian_consensus(p_xgb_gap, Z_l, d_late), y_late),
        "E2c_EM_plus_kNN": metrics(ltd_em_plus_knn(p_xgb_gap, Z_l, d_late), y_late),
    }

    # --- 2. DEV_FOLD_B (EARLY+MIDDLE -> LATE, with Micro) ---
    Z_em = unsup_day_qalign(X_em, d_em)
    c_xgb_em = xgb.XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.06, subsample=0.8, colsample_bytree=0.3, reg_lambda=3.0, random_state=42, tree_method="hist", n_jobs=8, eval_metric="mlogloss")
    c_xgb_em.fit(Z_em, y_em)
    p_xgb_fb = c_xgb_em.predict_proba(Z_l).astype(np.float64)
    p_m_xgb_fb = geo_n([p_micro_late, p_xgb_fb])
    p_multi_fb, p_stat_fb, _ = fit_and_predict_ltd_traj(Z_em, y_em, d_em, Z_l)

    out["DEV_FOLD_B_with_Micro"] = {
        "Baseline_Micro_plus_XGB": metrics(p_m_xgb_fb, y_late),
        "E1_Micro_XGB_plus_TrajMulti": metrics(geo_n([p_micro_late, p_xgb_fb, p_multi_fb], [0.45, 0.45, 0.10]), y_late),
        "E2_Baseline_kNN_Graph": metrics(ltd_knn_baseline(p_m_xgb_fb, Z_l, d_late), y_late),
        "E2a_Iterative_Proto_EM": metrics(ltd_iterative_prototype_em(p_m_xgb_fb, Z_l, d_late), y_late),
        "E2b_Spectral_Hungarian": metrics(ltd_spectral_hungarian_consensus(p_m_xgb_fb, Z_l, d_late), y_late),
        "E2c_EM_plus_kNN": metrics(ltd_em_plus_knn(p_m_xgb_fb, Z_l, d_late), y_late),
    }

    # --- 3. INTERNAL_09B (Full DEV -> 09B, with Micro) ---
    Z_dev = unsup_day_qalign(X_dev, d_dev)
    Z_09 = unsup_day_qalign(X_09, d_09)
    c_xgb_d = xgb.XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.06, subsample=0.8, colsample_bytree=0.3, reg_lambda=3.0, random_state=42, tree_method="hist", n_jobs=8, eval_metric="mlogloss")
    c_xgb_d.fit(Z_dev, y_dev)
    p_xgb_09 = c_xgb_d.predict_proba(Z_09).astype(np.float64)
    p_m_xgb_09 = geo_n([p_micro_09, p_xgb_09])
    p_multi_09, _, _ = fit_and_predict_ltd_traj(Z_dev, y_dev, d_dev, Z_09)

    out["INTERNAL_09B_with_Micro"] = {
        "Baseline_Micro_plus_XGB": metrics(p_m_xgb_09, y_09),
        "E1_Micro_XGB_plus_TrajMulti": metrics(geo_n([p_micro_09, p_xgb_09, p_multi_09], [0.45, 0.45, 0.10]), y_09),
        "E2_Baseline_kNN_Graph": metrics(ltd_knn_baseline(p_m_xgb_09, Z_09, d_09), y_09),
        "E2a_Iterative_Proto_EM": metrics(ltd_iterative_prototype_em(p_m_xgb_09, Z_09, d_09), y_09),
        "E2b_Spectral_Hungarian": metrics(ltd_spectral_hungarian_consensus(p_m_xgb_09, Z_09, d_09), y_09),
        "E2c_EM_plus_kNN": metrics(ltd_em_plus_knn(p_m_xgb_09, Z_09, d_09), y_09),
    }

    out["elapsed_s"] = round(time.perf_counter() - t0, 2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
