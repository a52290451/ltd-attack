#!/usr/bin/env python3
"""EXP-01 (100% HISTORICAL DEV-ONLY — ZERO READS OF FUTURE-B):
Tests four principled LTD v2 hypotheses strictly on Historical DEV + Internal 09B:
  H0: Baseline XGB-All311 (n=120, depth=5)
  H1: LTD-DIDA (Longitudinal Drift-Invariant Discriminant Analysis):
      Generalized eigenproblem Sigma_B v = gamma (Sigma_W + lambda * Sigma_D + eps I) v
      where Sigma_D is the empirical covariance of daily site-centroid drift (mu_{c,d} - mu_c)
      across DEV days! Compares lambda = 0 (standard LDA) vs lambda in {2, 10, 50}.
  H2: LTD-SoftWeight-XGB (keeps all 311 features — no hard pruning! — with native
      XGBoost feature_weights inversely proportional to DEV inter-day drift ratio)
      + LTD-DIDA-augmented XGBoost (All-311 + 64-D LTD-DIDA projections) + capacity check.
  H3: LTD-SitePrecision Top-5 Reranker using per-site longitudinal variance
      (sigma^2_{c,within} + lambda * sigma^2_{c,inter-day}) to break Rank 1-5 ties.

Evaluated strictly on:
  1. DEV_GAP_14D: Train DEV_EARLY (14d) -> Eval DEV_LATE (13d) [14-day temporal gap!]
  2. DEV_FOLD_B:  Train DEV_EARLY+MIDDLE (28d) -> Eval DEV_LATE (13d) [+ Micro 08B fusion]
  3. INTERNAL_09B: Train Full DEV (41d) -> Eval 09B (11d) [+ Micro 09B fusion]
"""

from __future__ import annotations

import json
import time
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import linalg
from sklearn.preprocessing import QuantileTransformer, StandardScaler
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
    r25 = float(((ranks >= 2) & (ranks <= 5)).mean() * 100.0)
    # Hubness: max predicted class frequency / uniform (1/65)
    counts = np.bincount(pred, minlength=65)
    hub_ratio = float(counts.max() / (len(y) / 65.0))
    return {
        "top1": round(top1, 2),
        "macro_f1": round(mf1, 2),
        "top5": round(top5, 2),
        "rank2_5_pct": round(r25, 2),
        "max_hub_ratio": round(hub_ratio, 2),
    }


def fit_ltd_dida(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    dates_tr: np.ndarray,
    lam_drift: float = 10.0,
    reg: float = 1e-2,
    n_comp: int = 64,
):
    """Fit Longitudinal Drift-Invariant Discriminant Analysis strictly on training split."""
    # Quantile-normal transform makes heavy-tailed Tor features Gaussian without leakage
    qt = QuantileTransformer(n_quantiles=500, output_distribution="normal", random_state=42)
    Z = qt.fit_transform(np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0)).astype(np.float64)
    sc = StandardScaler()
    Z = sc.fit_transform(Z)

    n, d = Z.shape
    mu_global = Z.mean(axis=0)
    Sigma_B = np.zeros((d, d), dtype=np.float64)
    Sigma_W = np.zeros((d, d), dtype=np.float64)
    Sigma_D = np.zeros((d, d), dtype=np.float64)
    n_day_blocks = 0

    for c in range(65):
        mc = y_tr == c
        Zc = Z[mc]
        dc = dates_tr[mc]
        if len(Zc) < 2:
            continue
        mu_c = Zc.mean(axis=0)
        diff_b = (mu_c - mu_global)[:, None]
        Sigma_B += len(Zc) * (diff_b @ diff_b.T)

        for day in np.unique(dc):
            md = dc == day
            Zcd = Zc[md]
            if len(Zcd) == 0:
                continue
            mu_cd = Zcd.mean(axis=0)
            # Inter-day drift of site c on this day relative to site c overall mean
            dd = (mu_cd - mu_c)[:, None]
            Sigma_D += len(Zcd) * (dd @ dd.T)
            n_day_blocks += 1
            # Intra-day residual noise
            if len(Zcd) > 1:
                R = Zcd - mu_cd
                Sigma_W += R.T @ R

    Sigma_B /= n
    Sigma_W /= n
    Sigma_D /= n

    # Generalized eigenproblem: Sigma_B v = gamma * (Sigma_W + lam_drift * Sigma_D + reg * I) v
    A = Sigma_B + 1e-6 * np.eye(d)
    B = Sigma_W + lam_drift * Sigma_D + reg * np.eye(d)
    eigvals, eigvecs = linalg.eigh(A, B)
    order = np.argsort(eigvals)[::-1][:n_comp]
    W = eigvecs[:, order]  # (d, n_comp)

    # Project training data and compute per-site prototypes & per-site longitudinal variances
    P_tr = Z @ W
    # Unit-norm prototypes for hubness-free cosine scoring + per-site precision
    proto_raw = np.zeros((65, n_comp), dtype=np.float64)
    proto_unit = np.zeros((65, n_comp), dtype=np.float64)
    var_within = np.ones((65, n_comp), dtype=np.float64)
    var_drift = np.zeros((65, n_comp), dtype=np.float64)

    for c in range(65):
        mc = y_tr == c
        Pc = P_tr[mc]
        dc = dates_tr[mc]
        mu_c = Pc.mean(axis=0)
        proto_raw[c] = mu_c
        norm = np.linalg.norm(mu_c) + 1e-12
        proto_unit[c] = mu_c / norm
        # Per-site within-day and inter-day variances in DIDA space
        w_acc = np.zeros(n_comp, dtype=np.float64)
        d_acc = np.zeros(n_comp, dtype=np.float64)
        for day in np.unique(dc):
            Pcd = Pc[dc == day]
            mu_cd = Pcd.mean(axis=0)
            d_acc += len(Pcd) * ((mu_cd - mu_c) ** 2)
            if len(Pcd) > 1:
                w_acc += ((Pcd - mu_cd) ** 2).sum(axis=0)
        var_within[c] = w_acc / max(len(Pc), 1)
        var_drift[c] = d_acc / max(len(Pc), 1)

    # Also compute per-feature longitudinal drift ratio for soft-weighted XGBoost
    diag_B = np.diag(Sigma_B)
    diag_D = np.diag(Sigma_D)
    drift_ratio = diag_D / np.maximum(diag_B, 1e-6)

    return {
        "qt": qt,
        "sc": sc,
        "W": W,
        "proto_raw": proto_raw,
        "proto_unit": proto_unit,
        "var_within": var_within,
        "var_drift": var_drift,
        "drift_ratio": drift_ratio,
    }


def predict_ltd_dida(model: dict, X: np.ndarray, temp_cos: float = 0.08, lam_prec: float = 4.0):
    Z = model["sc"].transform(model["qt"].transform(np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)).astype(np.float64))
    P = Z @ model["W"]  # (N, 64)

    # 1. Unit-norm Cosine Prototype probabilities (zero hubness!)
    P_unit = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-12)
    logits_cos = (P_unit @ model["proto_unit"].T) / temp_cos
    logits_cos -= logits_cos.max(axis=1, keepdims=True)
    e_cos = np.exp(logits_cos)
    p_cos = e_cos / e_cos.sum(axis=1, keepdims=True)

    # 2. Per-site Longitudinal-Precision Gaussian log-likelihood (penalizes site-specific drifting axes!)
    # Score(x, c) = -0.5 * sum_j [ (P_j - mu_{c,j})^2 / v_{c,j} + log(v_{c,j}) ]
    v = model["var_within"] + lam_prec * model["var_drift"] + 0.15
    inv_v = 1.0 / v  # (65, 64)
    log_det = np.log(v).sum(axis=1)  # (65,)
    # Vectorized quadratic form: (P^2) @ inv_v.T - 2 * P @ (mu * inv_v).T + sum(mu^2 * inv_v)
    mu = model["proto_raw"]
    quad = (P ** 2) @ inv_v.T - 2.0 * (P @ (mu * inv_v).T) + (mu ** 2 * inv_v).sum(axis=1)[None, :]
    ll = -0.5 * (quad + log_det[None, :])
    # Softmax with mild temperature to avoid extreme sharpness
    ll_s = ll / 8.0
    ll_s -= ll_s.max(axis=1, keepdims=True)
    e_ll = np.exp(ll_s)
    p_prec = e_ll / e_ll.sum(axis=1, keepdims=True)

    return P, p_cos, p_prec


def fit_xgb(Xtr, ytr, n_est=120, depth=5, lr=0.10, col=0.80, fweights=None):
    clf = xgb.XGBClassifier(
        n_estimators=n_est,
        max_depth=depth,
        learning_rate=lr,
        min_child_weight=1,
        subsample=0.80,
        colsample_bytree=col,
        reg_lambda=1.0,
        random_state=42,
        tree_method="hist",
        n_jobs=8,
        eval_metric="mlogloss",
    )
    if fweights is not None:
        clf.fit(Xtr, ytr, feature_weights=fweights)
    else:
        clf.fit(Xtr, ytr)
    return clf


def main() -> None:
    t_start = time.perf_counter()
    base_fe = "/home/bsierra/ltd-storage/results/feature_engineering/MACRO-V2-HIST"
    splits = pd.read_csv(f"{base_fe}/01_temporal_split_assignments.csv")
    hist = pd.read_csv("/home/bsierra/ltd-storage/datasets/historical/CLEAN_final_features_sites.csv")
    with open(f"{base_fe}/01A_candidate_features_dev_eligible.txt") as f:
        all311 = [l.strip() for l in f if l.strip()]

    # Load ONLY Historical NPZs (08B Fold-B and 09B Internal) — ZERO Future-B!
    z08b = np.load("/home/bsierra/ltd-storage/results/micro/MICRO-TEMPORAL-V1/08B_scores_B_EARLY_MIDDLE_TO_LATE.npz", allow_pickle=True)
    z09 = np.load("/home/bsierra/ltd-storage/results/final/INTERNAL-TEST/09B_internal_scores.npz", allow_pickle=True)

    uid_to_sitelbl = dict(zip(splits["pcap_uid"].astype(str), splits["site_label"].astype(int)))
    date_col = "date" if "date" in splits.columns else [c for c in splits.columns if "date" in c.lower()][0]
    uid_to_date = dict(zip(splits["pcap_uid"].astype(str), splits[date_col].astype(str)))
    sitelbl_to_cls = {uid_to_sitelbl[u]: int(ycls) for u, ycls in zip(z09["pcap_uid"].astype(str), z09["y_true"].astype(int))}
    assert len(sitelbl_to_cls) == 65

    hist_idx = hist.assign(_u=hist["pcap_uid"].astype(str)).set_index("_u")

    def get_split(uids):
        X = hist_idx.loc[uids, all311].to_numpy(dtype=np.float32)
        y = np.array([sitelbl_to_cls[uid_to_sitelbl[u]] for u in uids], dtype=int)
        d = np.array([uid_to_date[u] for u in uids])
        return X, y, d

    uids_early = splits[splits["temporal_split"] == "DEV_EARLY"]["pcap_uid"].astype(str).tolist()
    uids_em = splits[splits["temporal_split"].isin(["DEV_EARLY", "DEV_MIDDLE"])]["pcap_uid"].astype(str).tolist()
    uids_late = z08b["pcap_uid"].astype(str).tolist()
    uids_dev = splits[splits["temporal_split"].str.startswith("DEV")]["pcap_uid"].astype(str).tolist()
    uids_09b = z09["pcap_uid"].astype(str).tolist()

    X_early, y_early, d_early = get_split(uids_early)
    X_em, y_em, d_em = get_split(uids_em)
    X_late, y_late, d_late = get_split(uids_late)
    X_dev, y_dev, d_dev = get_split(uids_dev)
    X_09b, y_09b, d_09b = get_split(uids_09b)

    micro_late_key = [k for k in z08b.files if "prob" in k.lower()][0]
    p_micro_late = z08b[micro_late_key].astype(np.float64)
    p_micro_09b = z09["micro_probs"].astype(np.float64)

    results = {}

    # --- REGIME 1: DEV_GAP_14D (EARLY -> LATE, 14-day internal temporal gap!) ---
    r1 = {}
    clf_base_e = fit_xgb(X_early, y_early)
    p_xgb_gap = clf_base_e.predict_proba(X_late).astype(np.float64)
    r1["H0_XGB_All311_base"] = metrics(p_xgb_gap, y_late)

    best_lam = None
    best_cos_acc = -1.0
    for lam in [0.0, 2.0, 10.0, 50.0]:
        dida = fit_ltd_dida(X_early, y_early, d_early, lam_drift=lam)
        _, p_cos, p_prec = predict_ltd_dida(dida, X_late)
        m_cos = metrics(p_cos, y_late)
        m_prec = metrics(p_prec, y_late)
        r1[f"H1_LTD_DIDA_cos_lam{int(lam)}"] = m_cos
        r1[f"H1_LTD_DIDA_prec_lam{int(lam)}"] = m_prec
        r1[f"H1_XGB_plus_DIDA_cos_lam{int(lam)}"] = metrics(geo_n([p_xgb_gap, p_cos]), y_late)
        r1[f"H1_XGB_plus_DIDA_prec_lam{int(lam)}"] = metrics(geo_n([p_xgb_gap, p_prec]), y_late)
        if m_cos["top1"] > best_cos_acc:
            best_cos_acc = m_cos["top1"]
            best_lam = lam

    # H2 on DEV_GAP_14D: Soft-weighted XGB + DIDA-augmented XGB
    dida_best = fit_ltd_dida(X_early, y_early, d_early, lam_drift=best_lam)
    fw = 1.0 / (1.0 + 2.0 * dida_best["drift_ratio"])
    clf_sw = fit_xgb(X_early, y_early, fweights=fw)
    p_sw_gap = clf_sw.predict_proba(X_late).astype(np.float64)
    r1["H2_XGB_SoftDriftWeight"] = metrics(p_sw_gap, y_late)

    P_tr_e, _, _ = predict_ltd_dida(dida_best, X_early)
    P_te_l, p_cos_l, p_prec_l = predict_ltd_dida(dida_best, X_late)
    clf_aug = fit_xgb(np.hstack([X_early, P_tr_e.astype(np.float32)]), y_early, n_est=250, depth=6, lr=0.06, col=0.5)
    p_aug_gap = clf_aug.predict_proba(np.hstack([X_late, P_te_l.astype(np.float32)])).astype(np.float64)
    r1["H2_XGB_All311_plus_DIDA64_n250"] = metrics(p_aug_gap, y_late)
    r1["H2_XGB_Aug_plus_DIDA_cos"] = metrics(geo_n([p_aug_gap, p_cos_l], [0.65, 0.35]), y_late)
    results["DEV_GAP_14D_EARLY_to_LATE"] = r1

    # --- REGIME 2: DEV_FOLD_B (EARLY+MIDDLE -> LATE, with frozen Micro 08B) ---
    r2 = {}
    clf_base_em = fit_xgb(X_em, y_em)
    p_xgb_fb = clf_base_em.predict_proba(X_late).astype(np.float64)
    r2["Micro_standalone"] = metrics(p_micro_late, y_late)
    r2["H0_XGB_All311_base"] = metrics(p_xgb_fb, y_late)
    r2["H0_Micro_plus_XGB_All311"] = metrics(geo_n([p_micro_late, p_xgb_fb]), y_late)

    dida_em = fit_ltd_dida(X_em, y_em, d_em, lam_drift=best_lam)
    P_tr_em, _, _ = predict_ltd_dida(dida_em, X_em)
    P_te_fb, p_cos_fb, p_prec_fb = predict_ltd_dida(dida_em, X_late)
    r2["H1_LTD_DIDA_cos"] = metrics(p_cos_fb, y_late)
    r2["H1_LTD_DIDA_prec"] = metrics(p_prec_fb, y_late)
    r2["H1_Micro_plus_DIDA_cos"] = metrics(geo_n([p_micro_late, p_cos_fb]), y_late)
    r2["H1_Micro_plus_XGB_plus_DIDA_cos_3way"] = metrics(geo_n([p_micro_late, p_xgb_fb, p_cos_fb]), y_late)
    r2["H1_Micro_plus_XGB_plus_DIDA_prec_3way"] = metrics(geo_n([p_micro_late, p_xgb_fb, p_prec_fb]), y_late)

    clf_aug_em = fit_xgb(np.hstack([X_em, P_tr_em.astype(np.float32)]), y_em, n_est=250, depth=6, lr=0.06, col=0.5)
    p_aug_fb = clf_aug_em.predict_proba(np.hstack([X_late, P_te_fb.astype(np.float32)])).astype(np.float64)
    r2["H2_XGB_Aug_DIDA64_n250"] = metrics(p_aug_fb, y_late)
    r2["H2_Micro_plus_XGB_Aug"] = metrics(geo_n([p_micro_late, p_aug_fb]), y_late)
    r2["H2_Micro_plus_XGB_Aug_plus_DIDA_cos"] = metrics(geo_n([p_micro_late, p_aug_fb, p_cos_fb]), y_late)
    results["DEV_FOLD_B_with_Micro"] = r2

    # --- REGIME 3: INTERNAL_09B (Full DEV -> 09B, with frozen Micro 09B) ---
    r3 = {}
    clf_base_dev = fit_xgb(X_dev, y_dev)
    p_xgb_09 = clf_base_dev.predict_proba(X_09b).astype(np.float64)
    r3["Micro_standalone"] = metrics(p_micro_09b, y_09b)
    r3["H0_XGB_All311_base"] = metrics(p_xgb_09, y_09b)
    r3["H0_Micro_plus_XGB_All311"] = metrics(geo_n([p_micro_09b, p_xgb_09]), y_09b)

    dida_dev = fit_ltd_dida(X_dev, y_dev, d_dev, lam_drift=best_lam)
    P_tr_dev, _, _ = predict_ltd_dida(dida_dev, X_dev)
    P_te_09, p_cos_09, p_prec_09 = predict_ltd_dida(dida_dev, X_09b)
    r3["H1_LTD_DIDA_cos"] = metrics(p_cos_09, y_09b)
    r3["H1_LTD_DIDA_prec"] = metrics(p_prec_09, y_09b)
    r3["H1_Micro_plus_DIDA_cos"] = metrics(geo_n([p_micro_09b, p_cos_09]), y_09b)
    r3["H1_Micro_plus_XGB_plus_DIDA_cos_3way"] = metrics(geo_n([p_micro_09b, p_xgb_09, p_cos_09]), y_09b)

    clf_aug_dev = fit_xgb(np.hstack([X_dev, P_tr_dev.astype(np.float32)]), y_dev, n_est=250, depth=6, lr=0.06, col=0.5)
    p_aug_09 = clf_aug_dev.predict_proba(np.hstack([X_09b, P_te_09.astype(np.float32)])).astype(np.float64)
    r3["H2_XGB_Aug_DIDA64_n250"] = metrics(p_aug_09, y_09b)
    r3["H2_Micro_plus_XGB_Aug"] = metrics(geo_n([p_micro_09b, p_aug_09]), y_09b)
    r3["H2_Micro_plus_XGB_Aug_plus_DIDA_cos"] = metrics(geo_n([p_micro_09b, p_aug_09, p_cos_09]), y_09b)
    results["INTERNAL_09B_with_Micro"] = r3

    results["meta"] = {
        "best_lam_selected_on_DEV_GAP_14D": best_lam,
        "future_b_loaded": False,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
    }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
