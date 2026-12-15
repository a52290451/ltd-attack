#!/usr/bin/env python3
"""Read-only comprehensive CPU experimental suite on Zeus (0 GPU, 0 disk writes):
1. Exact collinearity-deduplication & pruning curve (DEV Fold-B, 09B, Future-B):
   Top-32, Top-64, Top-96, BASE-128 (Stage 06B), Reps-148 (Stage 06A), All-311 (Stage 01A).
2. Collinearity decay quantification: mean |Pearson r| of the 163 discarded features
   with their 47 cluster representatives in DEV vs Future-B.
3. Full 28/28 3-way fusion (every 2-deep pair + XGB(All-311)) on 09B and Future-B,
   with exact daily sign-test p-value for peak 3-way (Micro + Var-CNN + All-311).
4. Full mechanistic & calibration audit for XGB(All-311): 15-bin ECE, error confidence,
   Yule's Q, disagreement %, rescue/harm counts, sites improved/harmed (out of 65).
5. Leave-One-Family-Out (LOFO) ablation across the 8 Tor traffic feature families on All-311.
6. Fusion weight alpha sensitivity sweep (0.0 .. 1.0) on 09B and Future-B.
"""

from __future__ import annotations

import itertools
import json
import math
import time
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import f1_score

EPS = 1e-12
SOTA_DIRS = {
    "VarCNN_dir": "authors_varcnn_seed42",
    "RoFiRe_10x": "authors_rofire_seed42",
    "DF": "authors_df_seed42",
    "NetCLR": "s9_netclr_author_original_v1",
    "Swallow_v2": "s11_swallow_authors_BNtrain_v2_seed42",
    "TikTok": "authors_tiktok_seed42",
    "WFCAT": "s12_wfcat_authors_iat_seed42",
}


def geo_weighted(p1: np.ndarray, p2: np.ndarray, w1: float = 0.5) -> np.ndarray:
    w2 = 1.0 - w1
    lp = w1 * np.log(np.clip(p1, EPS, 1.0)) + w2 * np.log(np.clip(p2, EPS, 1.0))
    lp -= lp.max(axis=1, keepdims=True)
    e = np.exp(lp)
    return e / e.sum(axis=1, keepdims=True)


def geo3(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> np.ndarray:
    lp = (
        np.log(np.clip(p1, EPS, 1.0))
        + np.log(np.clip(p2, EPS, 1.0))
        + np.log(np.clip(p3, EPS, 1.0))
    ) / 3.0
    lp -= lp.max(axis=1, keepdims=True)
    e = np.exp(lp)
    return e / e.sum(axis=1, keepdims=True)


def metrics_full(p: np.ndarray, y: np.ndarray) -> dict:
    pred = p.argmax(1)
    top1 = float((pred == y).mean() * 100.0)
    mf1 = float(f1_score(y, pred, average="macro") * 100.0)
    order = np.argsort(-p, axis=1)
    ranks = np.argmax(order == y[:, None], axis=1) + 1
    top5 = float((ranks <= 5).mean() * 100.0)
    mrr = float((1.0 / ranks).mean() * 100.0)
    return {
        "top1": round(top1, 2),
        "macro_f1": round(mf1, 2),
        "top5": round(top5, 2),
        "mrr": round(mrr, 2),
    }


def ece_15(p: np.ndarray, y: np.ndarray) -> dict:
    conf = p.max(axis=1)
    corr = (p.argmax(axis=1) == y).astype(np.float64)
    bins = np.linspace(0.0, 1.0, 16)
    ece = 0.0
    n = len(y)
    for i in range(15):
        lo, hi = bins[i], bins[i + 1]
        m = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            ece += (m.sum() / n) * abs(corr[m].mean() - conf[m].mean())
    err_mask = corr == 0
    return {
        "ece_pct": round(float(ece * 100.0), 2),
        "err_mean_conf_pct": round(float(conf[err_mask].mean() * 100.0), 2) if err_mask.any() else 0.0,
        "corr_mean_conf_pct": round(float(conf[~err_mask].mean() * 100.0), 2),
    }


def orthogonality(p_deep: np.ndarray, p_xgb: np.ndarray, p_fus: np.ndarray, y: np.ndarray) -> dict:
    cd = p_deep.argmax(1) == y
    cx = p_xgb.argmax(1) == y
    cf = p_fus.argmax(1) == y
    n11 = int((cd & cx).sum())
    n10 = int((cd & ~cx).sum())
    n01 = int((~cd & cx).sum())
    n00 = int((~cd & ~cx).sum())
    q = (n11 * n00 - n10 * n01) / max(n11 * n00 + n10 * n01, 1)
    disagree = float((p_deep.argmax(1) != p_xgb.argmax(1)).mean() * 100.0)
    rescued = int((~cd & cf).sum())
    harmed = int((cd & ~cf).sum())
    sites_imp = 0
    sites_harm = 0
    for c in range(65):
        m = y == c
        d_acc = cd[m].mean()
        f_acc = cf[m].mean()
        if f_acc > d_acc + 1e-12:
            sites_imp += 1
        elif f_acc < d_acc - 1e-12:
            sites_harm += 1
    return {
        "disagreement_pct": round(disagree, 2),
        "yules_q": round(float(q), 3),
        "rescued": rescued,
        "harmed": harmed,
        "net_gain": rescued - harmed,
        "rescue_harm_ratio": round(rescued / max(harmed, 1), 2),
        "sites_improved": sites_imp,
        "sites_harmed": sites_harm,
        "sites_tied": 65 - sites_imp - sites_harm,
    }


def classify_family(feat: str) -> str:
    f = feat.lower()
    if f.startswith("burst") or "_burst" in f or "burst_" in f:
        return "Burst"
    if "ngram" in f:
        return "Directional_Ngrams"
    if "cumul" in f:
        return "CUMUL"
    if "tam_" in f or f.startswith("tam"):
        return "TAM_2_5s"
    if "iat" in f or "time" in f or "dur" in f:
        return "IAT_Timing"
    if "size" in f or "pkt_len" in f or "bytes" in f or "len_" in f:
        return "Packet_Size_TCP_TLS"
    if "pps" in f or "win_" in f or "window" in f:
        return "PPS_Windows"
    return "Global_Volume_Concentration"


def fit_xgb(Xtr: np.ndarray, ytr: np.ndarray) -> tuple[xgb.XGBClassifier, float]:
    t0 = time.perf_counter()
    clf = xgb.XGBClassifier(
        n_estimators=120,
        max_depth=5,
        learning_rate=0.10,
        min_child_weight=1,
        subsample=0.80,
        colsample_bytree=0.80,
        reg_lambda=1.0,
        random_state=42,
        tree_method="hist",
        n_jobs=8,
        eval_metric="mlogloss",
    )
    clf.fit(Xtr, ytr)
    return clf, round(time.perf_counter() - t0, 2)


def exact_sign_test_p(pos: int, n: int) -> float:
    k = min(pos, n - pos)
    p_one = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * p_one)


def main() -> None:
    base_fe = "/home/bsierra/ltd-storage/results/feature_engineering/MACRO-V2-HIST"
    splits = pd.read_csv(f"{base_fe}/01_temporal_split_assignments.csv")
    hist = pd.read_csv("/home/bsierra/ltd-storage/datasets/historical/CLEAN_final_features_sites.csv")
    fut = pd.read_csv("/home/bsierra/ltd-storage/datasets/future/CLEAN_final_features_sites_concept_drift.csv")

    with open(f"{base_fe}/01A_candidate_features_dev_eligible.txt") as f:
        all311 = [l.strip() for l in f if l.strip()]
    with open("/home/bsierra/ltd-attack/configs/features/MACRO-V2-BASE-128.txt") as f:
        base128 = [l.strip() for l in f if l.strip()]

    reps_df = pd.read_csv(f"{base_fe}/06A_cluster_representatives.csv")
    # Exact 06B_R1 ordering
    sort_cols = [c for c in ["dtp_min", "dtp_geometric_mean", "dtp_arithmetic_mean", "dtp_balance_gap", "feature"] if c in reps_df.columns]
    asc = [False, False, False, True, True][: len(sort_cols)]
    reps_df = reps_df.sort_values(sort_cols, ascending=asc)
    reps148 = reps_df["feature"].tolist()
    assert len(all311) == 311, f"Expected 311, got {len(all311)}"
    assert len(reps148) == 148, f"Expected 148, got {len(reps148)}"
    assert set(base128) == set(reps148[:128]), "BASE-128 mismatch with top-128 of 06A"

    # Load 09B and Future-B NPZs
    z09 = np.load("/home/bsierra/ltd-storage/results/final/INTERNAL-TEST/09B_internal_scores.npz", allow_pickle=True)
    z10 = np.load("/home/bsierra/ltd-storage/results/final/FUTURE-B/10B_scores_DEV_FROZEN.npz", allow_pickle=True)

    uid_to_sitelbl = dict(zip(splits["pcap_uid"].astype(str), splits["site_label"].astype(int)))
    sitelbl_to_cls = {uid_to_sitelbl[u]: int(ycls) for u, ycls in zip(z09["pcap_uid"].astype(str), z09["y_true"].astype(int))}
    assert len(sitelbl_to_cls) == 65

    # Build aligned feature matrices
    hist_idx = hist.assign(_u=hist["pcap_uid"].astype(str)).set_index("_u")
    fut_idx = fut.assign(_u=fut["pcap_uid"].astype(str)).set_index("_u")

    dev_em_uids = splits[splits["temporal_split"].isin(["DEV_EARLY", "DEV_MIDDLE"])]["pcap_uid"].astype(str).tolist()
    dev_late_uids = splits[splits["temporal_split"] == "DEV_LATE"]["pcap_uid"].astype(str).tolist()
    dev_all_uids = splits[splits["temporal_split"].str.startswith("DEV")]["pcap_uid"].astype(str).tolist()

    y_em = np.array([sitelbl_to_cls[uid_to_sitelbl[u]] for u in dev_em_uids], dtype=int)
    y_late = np.array([sitelbl_to_cls[uid_to_sitelbl[u]] for u in dev_late_uids], dtype=int)
    y_dev = np.array([sitelbl_to_cls[uid_to_sitelbl[u]] for u in dev_all_uids], dtype=int)
    y09 = z09["y_true"].astype(int)
    y10 = z10["y_true"].astype(int)

    X_em_311 = hist_idx.loc[dev_em_uids, all311].to_numpy(dtype=np.float32)
    X_late_311 = hist_idx.loc[dev_late_uids, all311].to_numpy(dtype=np.float32)
    X_dev_311 = hist_idx.loc[dev_all_uids, all311].to_numpy(dtype=np.float32)
    X09_311 = hist_idx.loc[z09["pcap_uid"].astype(str), all311].to_numpy(dtype=np.float32)
    X10_311 = fut_idx.loc[z10["pcap_uid"].astype(str), all311].to_numpy(dtype=np.float32)

    # Load all 8 deep models for 09B and Future-B
    deep09 = {"Micro": z09["micro_probs"].astype(np.float64)}
    deep10 = {"Micro": z10["micro_probs"].astype(np.float64)}
    for sname, sdir in SOTA_DIRS.items():
        for cname, z, target in [("09B", z09, deep09), ("10B_DEV_FROZEN", z10, deep10)]:
            sz = np.load(f"/data/datasets_brayan/ltd-sota-2026/artifacts/sota/{sdir}/evaluation/{cname}/scores_sota_aligned.npz", allow_pickle=True)
            pkey = [k for k in sz.keys() if "prob" in k.lower()][0]
            ukey = [k for k in sz.keys() if "uid" in k.lower()][0]
            assert np.array_equal(z["pcap_uid"], sz[ukey])
            target[sname] = sz[pkey].astype(np.float64)

    # 1. Exact Pruning & Collinearity-Deduplication Curve
    subsets = [
        ("Top-32", reps148[:32]),
        ("Top-64", reps148[:64]),
        ("Top-96", reps148[:96]),
        ("BASE-128", base128),
        ("Reps-148", reps148),
        ("All-311", all311),
    ]
    pruning_curve = []
    p09_all311 = p10_all311 = None
    p09_base128 = p10_base128 = None
    for sname, cols in subsets:
        idx = [all311.index(c) for c in cols]
        # DEV Fold-B (train EARLY+MIDDLE, eval LATE)
        clf_fb, fit_fb = fit_xgb(X_em_311[:, idx], y_em)
        p_late = clf_fb.predict_proba(X_late_311[:, idx]).astype(np.float64)
        fb_m = metrics_full(p_late, y_late)

        # Full DEV -> 09B & Future-B
        clf_full, fit_full = fit_xgb(X_dev_311[:, idx], y_dev)
        p09 = clf_full.predict_proba(X09_311[:, idx]).astype(np.float64)
        p10 = clf_full.predict_proba(X10_311[:, idx]).astype(np.float64)
        if sname == "All-311":
            p09_all311, p10_all311 = p09, p10
        if sname == "BASE-128":
            p09_base128, p10_base128 = p09, p10

        pruning_curve.append({
            "subset": sname,
            "n_features": len(cols),
            "dev_fold_b_acc": fb_m["top1"],
            "dev_fold_b_f1": fb_m["macro_f1"],
            "fit_full_dev_s": fit_full,
            "standalone_09B": metrics_full(p09, y09),
            "standalone_FutureB": metrics_full(p10, y10),
            "micro_fused_09B_top1": round(float((geo_weighted(deep09["Micro"], p09).argmax(1) == y09).mean() * 100.0), 2),
            "micro_fused_FutureB_top1": round(float((geo_weighted(deep10["Micro"], p10).argmax(1) == y10).mean() * 100.0), 2),
            "varcnn_fused_09B_top1": round(float((geo_weighted(deep09["VarCNN_dir"], p09).argmax(1) == y09).mean() * 100.0), 2),
            "varcnn_fused_FutureB_top1": round(float((geo_weighted(deep10["VarCNN_dir"], p10).argmax(1) == y10).mean() * 100.0), 2),
        })

    # 2. Collinearity Decay Analysis (Stage 05 clusters: 163 discarded vs their cluster representative)
    clusters_df = pd.read_csv(f"{base_fe}/05_redundancy_clusters.csv")
    rep_map = dict(zip(reps_df["cluster_id"], reps_df["feature"])) if "cluster_id" in reps_df.columns else {}
    collinearity_decay = {"n_pairs": 0}
    if rep_map and "cluster_id" in clusters_df.columns and "feature" in clusters_df.columns:
        dev_rs, fut_rs = [], []
        for _, r in clusters_df.iterrows():
            f_mem = r["feature"]
            f_rep = rep_map.get(r["cluster_id"])
            if f_rep and f_mem != f_rep and f_mem in all311 and f_rep in all311:
                i1, i2 = all311.index(f_mem), all311.index(f_rep)
                # Pearson |r| in DEV vs Future-B
                v1_d, v2_d = X_dev_311[:, i1], X_dev_311[:, i2]
                v1_f, v2_f = X10_311[:, i1], X10_311[:, i2]
                if np.std(v1_d) > 1e-9 and np.std(v2_d) > 1e-9 and np.std(v1_f) > 1e-9 and np.std(v2_f) > 1e-9:
                    r_d = abs(float(np.corrcoef(v1_d, v2_d)[0, 1]))
                    r_f = abs(float(np.corrcoef(v1_f, v2_f)[0, 1]))
                    if not (math.isnan(r_d) or math.isnan(r_f)):
                        dev_rs.append(r_d)
                        fut_rs.append(r_f)
        if dev_rs:
            diffs = [d - f for d, f in zip(dev_rs, fut_rs)]
            collinearity_decay = {
                "n_pairs": len(dev_rs),
                "mean_abs_r_dev": round(float(np.mean(dev_rs)), 4),
                "mean_abs_r_futureB": round(float(np.mean(fut_rs)), 4),
                "mean_decay": round(float(np.mean(diffs)), 4),
                "pct_pairs_decayed": round(float(np.mean([x > 0 for x in diffs]) * 100.0), 1),
                "pct_pairs_drop_gt_0_10": round(float(np.mean([x > 0.10 for x in diffs]) * 100.0), 1),
                "max_decay": round(float(np.max(diffs)), 4),
            }

    # 3. Complete 28/28 3-way fusion with XGB(All-311) on 09B and Future-B + 2-way All-311
    deep_names = list(deep09.keys())
    two_way_all311 = {"09B": {}, "10B_DEV_FROZEN": {}}
    three_way_all311 = {"09B": [], "10B_DEV_FROZEN": []}
    for cname, dmap, px, y in [
        ("09B", deep09, p09_all311, y09),
        ("10B_DEV_FROZEN", deep10, p10_all311, y10),
    ]:
        for m in deep_names:
            two_way_all311[cname][m] = metrics_full(geo_weighted(dmap[m], px, 0.5), y)
        for m1, m2 in itertools.combinations(deep_names, 2):
            p2 = geo_weighted(dmap[m1], dmap[m2], 0.5)
            p3 = geo3(dmap[m1], dmap[m2], px)
            a2 = float((p2.argmax(1) == y).mean() * 100.0)
            m3 = metrics_full(p3, y)
            three_way_all311[cname].append({
                "pair": f"{m1}+{m2}",
                "deep2_top1": round(a2, 2),
                "threeway_all311": m3,
                "gain_pp": round(m3["top1"] - a2, 2),
            })

    # Daily sign test for Micro + VarCNN + All311 vs Micro + VarCNN on Future-B
    dates10 = z10["date"].astype(str) if "date" in z10.files else (z10["query_date"].astype(str) if "query_date" in z10.files else fut_idx.loc[z10["pcap_uid"].astype(str), "date"].astype(str).to_numpy())
    p2_mv = geo_weighted(deep10["Micro"], deep10["VarCNN_dir"], 0.5)
    p3_mv_311 = geo3(deep10["Micro"], deep10["VarCNN_dir"], p10_all311)
    c2_mv = (p2_mv.argmax(1) == y10).astype(float)
    c3_mv = (p3_mv_311.argmax(1) == y10).astype(float)
    uniq_days = sorted(set(dates10))
    pos_days = 0
    for d in uniq_days:
        m = dates10 == d
        if c3_mv[m].mean() > c2_mv[m].mean():
            pos_days += 1
    peak_3way_daily = {
        "n_days": len(uniq_days),
        "pos_days": pos_days,
        "exact_sign_p": round(exact_sign_test_p(pos_days, len(uniq_days)), 6),
        "micro_varcnn_top1": round(float(c2_mv.mean() * 100.0), 2),
        "micro_varcnn_all311_metrics": metrics_full(p3_mv_311, y10),
        "gain_pp": round(float((c3_mv.mean() - c2_mv.mean()) * 100.0), 2),
    }

    # 4. Mechanistic & Calibration Audit for All-311
    p10_m_311 = geo_weighted(deep10["Micro"], p10_all311, 0.5)
    p10_v_311 = geo_weighted(deep10["VarCNN_dir"], p10_all311, 0.5)
    mech_all311 = {
        "ece_FutureB": {
            "XGB_All311_standalone": ece_15(p10_all311, y10),
            "Micro_plus_All311": ece_15(p10_m_311, y10),
            "VarCNN_plus_All311": ece_15(p10_v_311, y10),
            "Micro_VarCNN_plus_All311": ece_15(p3_mv_311, y10),
        },
        "orthogonality_FutureB": {
            "Micro_vs_All311": orthogonality(deep10["Micro"], p10_all311, p10_m_311, y10),
            "VarCNN_vs_All311": orthogonality(deep10["VarCNN_dir"], p10_all311, p10_v_311, y10),
        },
    }

    # 5. Leave-One-Family-Out (LOFO) Feature-Family Ablation on All-311
    fam_map = {c: classify_family(c) for c in all311}
    fam_counts = {}
    for c, fm in fam_map.items():
        fam_counts[fm] = fam_counts.get(fm, 0) + 1
    base_all311_fut = float((p10_all311.argmax(1) == y10).mean() * 100.0)
    base_m311_fut = float((p10_m_311.argmax(1) == y10).mean() * 100.0)
    lofo_results = []
    for fm in sorted(fam_counts.keys()):
        keep_idx = [i for i, c in enumerate(all311) if fam_map[c] != fm]
        clf_l, _ = fit_xgb(X_dev_311[:, keep_idx], y_dev)
        p10_l = clf_l.predict_proba(X10_311[:, keep_idx]).astype(np.float64)
        sa = float((p10_l.argmax(1) == y10).mean() * 100.0)
        mf = float((geo_weighted(deep10["Micro"], p10_l, 0.5).argmax(1) == y10).mean() * 100.0)
        lofo_results.append({
            "dropped_family": fm,
            "n_dropped": fam_counts[fm],
            "standalone_FutureB_top1": round(sa, 2),
            "delta_standalone_pp": round(sa - base_all311_fut, 2),
            "micro_fused_FutureB_top1": round(mf, 2),
            "delta_fused_pp": round(mf - base_m311_fut, 2),
        })
    lofo_results.sort(key=lambda r: r["delta_standalone_pp"])

    # 6. Fusion Weight Alpha Sensitivity Sweep
    alphas = [round(a * 0.1, 1) for a in range(11)]
    alpha_sweep = []
    for a in alphas:
        alpha_sweep.append({
            "alpha_deep": a,
            "alpha_xgb": round(1.0 - a, 1),
            "Micro_BASE128_09B": round(float((geo_weighted(deep09["Micro"], p09_base128, a).argmax(1) == y09).mean() * 100.0), 2),
            "Micro_BASE128_FutureB": round(float((geo_weighted(deep10["Micro"], p10_base128, a).argmax(1) == y10).mean() * 100.0), 2),
            "Micro_All311_09B": round(float((geo_weighted(deep09["Micro"], p09_all311, a).argmax(1) == y09).mean() * 100.0), 2),
            "Micro_All311_FutureB": round(float((geo_weighted(deep10["Micro"], p10_all311, a).argmax(1) == y10).mean() * 100.0), 2),
            "VarCNN_All311_09B": round(float((geo_weighted(deep09["VarCNN_dir"], p09_all311, a).argmax(1) == y09).mean() * 100.0), 2),
            "VarCNN_All311_FutureB": round(float((geo_weighted(deep10["VarCNN_dir"], p10_all311, a).argmax(1) == y10).mean() * 100.0), 2),
        })

    summary = {
        "pruning_curve": pruning_curve,
        "collinearity_decay": collinearity_decay,
        "two_way_all311": two_way_all311,
        "three_way_all311_summary": {
            "09B_wins": sum(1 for r in three_way_all311["09B"] if r["gain_pp"] > 0),
            "09B_total": len(three_way_all311["09B"]),
            "09B_mean_gain_pp": round(float(np.mean([r["gain_pp"] for r in three_way_all311["09B"]])), 2),
            "09B_best": max(three_way_all311["09B"], key=lambda r: r["threeway_all311"]["top1"]),
            "FutureB_wins": sum(1 for r in three_way_all311["10B_DEV_FROZEN"] if r["gain_pp"] > 0),
            "FutureB_total": len(three_way_all311["10B_DEV_FROZEN"]),
            "FutureB_mean_gain_pp": round(float(np.mean([r["gain_pp"] for r in three_way_all311["10B_DEV_FROZEN"]])), 2),
            "FutureB_min_gain_pp": round(float(min(r["gain_pp"] for r in three_way_all311["10B_DEV_FROZEN"])), 2),
            "FutureB_max_gain_pp": round(float(max(r["gain_pp"] for r in three_way_all311["10B_DEV_FROZEN"])), 2),
            "FutureB_best": max(three_way_all311["10B_DEV_FROZEN"], key=lambda r: r["threeway_all311"]["top1"]),
        },
        "three_way_all311_FutureB_top5": sorted(three_way_all311["10B_DEV_FROZEN"], key=lambda r: -r["threeway_all311"]["top1"])[:8],
        "peak_3way_daily": peak_3way_daily,
        "mechanistic_all311": mech_all311,
        "lofo_feature_families_all311": lofo_results,
        "family_counts_all311": fam_counts,
        "alpha_sensitivity_sweep": alpha_sweep,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
