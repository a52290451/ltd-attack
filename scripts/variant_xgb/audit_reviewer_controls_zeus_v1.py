#!/usr/bin/env python3
"""Read-only CPU scientific hardening audit on Zeus (0 GPU, 0 writes on Zeus).
Computes all Reviewer #2 requested controls from frozen pcap_uid-aligned NPZ artifacts:
  1. Complete standalone XGB-BASE128 metrics (Acc, Macro-F1, Top-5, MRR) on 09B & Future-B
  2. Best configuration of ALL 5 fusion operators on DEV Fold A & Fold B
  3. Neural-only 2-model ensemble controls (50/50 geometric):
     Micro+VarCNN, VarCNN+RoFiRe, Micro+RoFiRe, Micro+DF, plus 3-model Micro+VarCNN+XGB
  4. Direct paired contrast: Micro+XGB (50/50) vs VarCNN+XGB (50/50) on Top-1 & Top-5
  5. Quantitative mechanistic evidence on Future-B:
     - Error disagreement rate & Yule's Q orthogonality (Micro vs XGB, VarCNN vs XGB)
     - Discordant Rescue vs Harm trace counts (Micro+XGB vs Micro; VarCNN+XGB vs VarCNN)
     - Calibration ECE (15 bins) & mean confidence on errors + DEV-fitted temperature scaling check
     - Per-day win rate (16/16 days) & per-site win count (X/65 sites)
     - Real CPU fusion latency benchmark (ms/trace)
"""

from __future__ import annotations

import json
import time
import numpy as np

EPS = 1e-12


def calc_metrics(probs: np.ndarray, y: np.ndarray) -> dict:
    pred = probs.argmax(1)
    acc = float((pred == y).mean() * 100.0)
    f1s = []
    for c in range(probs.shape[1]):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        d = 2 * tp + fp + fn
        f1s.append(2.0 * tp / d if d > 0 else 0.0)
    mf1 = float(np.mean(f1s) * 100.0)
    order = np.argsort(-probs, axis=1)
    ranks = np.where(order == y[:, None])[1] + 1
    top5 = float((ranks <= 5).mean() * 100.0)
    mrr = float((1.0 / ranks).mean() * 100.0)
    return {"acc": acc, "macro_f1": mf1, "top5": top5, "mrr": mrr}


def calc_ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> dict:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    corr = (pred == y).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(corr[mask].mean() - conf[mask].mean())
    err_mask = (pred != y)
    return {
        "ece_pct": float(ece * 100.0),
        "mean_conf_all": float(conf.mean() * 100.0),
        "mean_conf_errors": float(conf[err_mask].mean() * 100.0) if err_mask.any() else 0.0,
        "mean_conf_correct": float(conf[~err_mask].mean() * 100.0) if (~err_mask).any() else 0.0,
    }


def temp_scale(probs: np.ndarray, T: float) -> np.ndarray:
    lp = np.log(np.clip(probs, EPS, 1.0)) / T
    lp -= lp.max(axis=1, keepdims=True)
    e = np.exp(lp)
    return e / e.sum(axis=1, keepdims=True)


def fit_best_temp_nll(probs: np.ndarray, y: np.ndarray) -> float:
    best_t, best_nll = 1.0, 1e9
    lp_base = np.log(np.clip(probs, EPS, 1.0))
    rows = np.arange(len(y))
    for T in np.linspace(0.4, 3.0, 53):
        lp = lp_base / T
        lp -= lp.max(axis=1, keepdims=True)
        log_z = np.log(np.exp(lp).sum(axis=1))
        nll = float(-(lp[rows, y] - log_z).mean())
        if nll < best_nll:
            best_nll, best_t = nll, float(T)
    return round(best_t, 3)


def fuse(p1: np.ndarray, p2: np.ndarray, op: str = "geometric", w1: float = 0.5) -> np.ndarray:
    w2 = 1.0 - w1
    if op == "geometric":
        lp = w1 * np.log(np.clip(p1, EPS, 1.0)) + w2 * np.log(np.clip(p2, EPS, 1.0))
        lp -= lp.max(axis=1, keepdims=True)
        e = np.exp(lp)
        return e / e.sum(axis=1, keepdims=True)
    if op == "arithmetic":
        return w1 * p1 + w2 * p2
    if op == "power_sqrt":
        s = w1 * np.sqrt(np.clip(p1, 0.0, 1.0)) + w2 * np.sqrt(np.clip(p2, 0.0, 1.0))
        return s / np.clip(s.sum(axis=1, keepdims=True), EPS, None)
    if op == "harmonic":
        h = 1.0 / (w1 / np.clip(p1, EPS, 1.0) + w2 / np.clip(p2, EPS, 1.0))
        return h / np.clip(h.sum(axis=1, keepdims=True), EPS, None)
    if op == "rrf":
        k = 10.0
        r1 = np.argsort(np.argsort(-p1, axis=1), axis=1) + 1
        r2 = np.argsort(np.argsort(-p2, axis=1), axis=1) + 1
        s = w1 / (k + r1) + w2 / (k + r2)
        return s / s.sum(axis=1, keepdims=True)
    raise ValueError(op)


def fuse3_geo(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> np.ndarray:
    lp = (np.log(np.clip(p1, EPS, 1.0)) + np.log(np.clip(p2, EPS, 1.0)) + np.log(np.clip(p3, EPS, 1.0))) / 3.0
    lp -= lp.max(axis=1, keepdims=True)
    e = np.exp(lp)
    return e / e.sum(axis=1, keepdims=True)


def paired_day_stats(corr_a: np.ndarray, corr_b: np.ndarray, dates: np.ndarray, n_boot: int = 2500, seed: int = 42) -> dict:
    uniq_days = np.unique(dates)
    day_n, day_diff_sum = [], []
    for d in uniq_days:
        mask = (dates == d)
        day_n.append(int(mask.sum()))
        day_diff_sum.append(float((corr_a[mask] - corr_b[mask]).sum()))
    day_n = np.array(day_n, dtype=np.float64)
    day_diff_sum = np.array(day_diff_sum, dtype=np.float64)
    n_days = len(uniq_days)
    obs_delta = float(day_diff_sum.sum() / day_n.sum() * 100.0)
    days_pos = int((day_diff_sum > 0).sum())

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_days, size=(n_boot, n_days))
    boot_deltas = (day_diff_sum[idx].sum(axis=1) / day_n[idx].sum(axis=1)) * 100.0
    ci_lo, ci_hi = float(np.percentile(boot_deltas, 2.5)), float(np.percentile(boot_deltas, 97.5))

    total = 1 << n_days
    abs_obs = abs(obs_delta)
    extreme = 0
    total_n = day_n.sum()
    for start in range(0, total, 4096):
        end = min(total, start + 4096)
        ints = np.arange(start, end, dtype=np.uint32)[:, None]
        bits = ((ints >> np.arange(n_days, dtype=np.uint32)) & 1).astype(np.float64)
        signs = bits * 2.0 - 1.0
        deltas = np.abs((signs @ day_diff_sum) / total_n * 100.0)
        extreme += int((deltas >= abs_obs - 1e-12).sum())
    return {
        "delta_pp": obs_delta,
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
        "exact_p": float(extreme / total),
        "n_days": n_days,
        "days_positive": days_pos,
    }


def orthogonality_and_rescue(p_base: np.ndarray, p_xgb: np.ndarray, p_fused: np.ndarray, y: np.ndarray) -> dict:
    c_b = (p_base.argmax(1) == y)
    c_x = (p_xgb.argmax(1) == y)
    c_f = (p_fused.argmax(1) == y)
    n11 = int((c_b & c_x).sum())
    n10 = int((c_b & ~c_x).sum())
    n01 = int((~c_b & c_x).sum())
    n00 = int((~c_b & ~c_x).sum())
    denom = (n11 * n00 + n10 * n01)
    yule_q = float((n11 * n00 - n10 * n01) / denom) if denom > 0 else 0.0
    disagree_pct = float((p_base.argmax(1) != p_xgb.argmax(1)).mean() * 100.0)
    rescued = int((~c_b & c_f).sum())
    harmed = int((c_b & ~c_f).sum())
    oracle_acc = float(((c_b | c_x).mean()) * 100.0)
    # Per-site win count
    sites_improved, sites_tied, sites_harmed = 0, 0, 0
    for s in range(65):
        m = (y == s)
        ab = c_b[m].mean()
        af = c_f[m].mean()
        if af > ab + 1e-12:
            sites_improved += 1
        elif af < ab - 1e-12:
            sites_harmed += 1
        else:
            sites_tied += 1
    return {
        "n11_both_right": n11,
        "n10_deep_only": n10,
        "n01_xgb_only": n01,
        "n00_both_wrong": n00,
        "pred_disagreement_pct": disagree_pct,
        "yule_q": yule_q,
        "oracle_union_acc": oracle_acc,
        "rescued_traces": rescued,
        "harmed_traces": harmed,
        "net_rescued": rescued - harmed,
        "rescue_to_harm_ratio": float(rescued / max(1, harmed)),
        "sites_improved": sites_improved,
        "sites_tied": sites_tied,
        "sites_harmed": sites_harmed,
    }


def main() -> None:
    # 1. DEV Fold A/B: best of each of the 5 fusion operators + temperature scaling fit
    mA = np.load("/home/bsierra/ltd-storage/results/micro/MICRO-TEMPORAL-V1/08B_scores_A_EARLY_TO_MIDDLE.npz", allow_pickle=True)
    xA = np.load("/home/bsierra/ltd-storage/results/feature_engineering/MACRO-V2-HIST/07B_01_scores_A_EARLY_TO_MIDDLE.npz", allow_pickle=True)
    mB = np.load("/home/bsierra/ltd-storage/results/micro/MICRO-TEMPORAL-V1/08B_scores_B_EARLY_MIDDLE_TO_LATE.npz", allow_pickle=True)
    xB = np.load("/home/bsierra/ltd-storage/results/feature_engineering/MACRO-V2-HIST/07B_01_scores_B_EARLY_MIDDLE_TO_LATE.npz", allow_pickle=True)

    def align_pair(zm, zx):
        idx_x = {u: i for i, u in enumerate(zx["pcap_uid"])}
        ox = np.array([idx_x[u] for u in zm["pcap_uid"]])
        assert np.array_equal(zm["y_true"], zx["y_true"][ox])
        return zm["micro_probs"].astype(np.float64), zx["xgb_probs"][ox].astype(np.float64), zm["y_true"].astype(int)

    pmA, pxA, yA = align_pair(mA, xA)
    pmB, pxB, yB = align_pair(mB, xB)

    dev_best_per_op = []
    for op in ["geometric", "harmonic", "power_sqrt", "arithmetic", "rrf"]:
        cands = []
        for w1 in [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]:
            rA = calc_metrics(fuse(pmA, pxA, op, w1), yA)
            rB = calc_metrics(fuse(pmB, pxB, op, w1), yB)
            cands.append({"op": op, "w_deep": w1, "w_xgb": round(1.0 - w1, 2), "foldA": rA, "foldB": rB})
        best = max(cands, key=lambda r: (r["foldA"]["macro_f1"], r["foldA"]["acc"]))
        dev_best_per_op.append(best)

    # Fit temperature scaling strictly on DEV Fold A
    t_micro = fit_best_temp_nll(pmA, yA)
    t_xgb = fit_best_temp_nll(pxA, yA)

    # 2. Load 09B and Future-B frozen artifacts
    COHORTS = [
        ("09B", "/home/bsierra/ltd-storage/results/final/INTERNAL-TEST/09B_internal_scores.npz"),
        ("10B_DEV_FROZEN", "/home/bsierra/ltd-storage/results/final/FUTURE-B/10B_scores_DEV_FROZEN.npz"),
    ]
    SOTA_DIRS = {
        "VarCNN_dir": "authors_varcnn_seed42",
        "RoFiRe_10x": "authors_rofire_seed42",
        "DF": "authors_df_seed42",
    }

    xgb_standalone = {}
    neural_ensembles = {}
    micro_vs_varcnn_xgb = {}
    mechanistic_future = {}
    temp_scaled_check = {}
    latency_ms = {}

    for cname, ltd_path in COHORTS:
        z = np.load(ltd_path, allow_pickle=True)
        uids = z["pcap_uid"]
        dates = z["query_date"]
        y = z["y_true"].astype(int)
        pm = z["micro_probs"].astype(np.float64)
        px = z["macro_xgb_probs"].astype(np.float64)

        xgb_standalone[cname] = calc_metrics(px, y)

        sota_p = {}
        for sname, sdir in SOTA_DIRS.items():
            sp = f"/data/datasets_brayan/ltd-sota-2026/artifacts/sota/{sdir}/evaluation/{cname}/scores_sota_aligned.npz"
            sz = np.load(sp, allow_pickle=True)
            pkey = [k for k in sz.keys() if "prob" in k.lower()][0]
            ukey = [k for k in sz.keys() if "uid" in k.lower()][0]
            assert np.array_equal(uids, sz[ukey])
            sota_p[sname] = sz[pkey].astype(np.float64)

        p_mxgb = fuse(pm, px, "geometric", 0.50)
        p_vxgb = fuse(sota_p["VarCNN_dir"], px, "geometric", 0.50)

        # Neural-only 2-model ensembles (50/50 geometric) + 3-model heterogeneous check
        ens = {}
        for ename, pa, pb in [
            ("Micro+VarCNN (2-Deep)", pm, sota_p["VarCNN_dir"]),
            ("VarCNN+RoFiRe (2-Deep)", sota_p["VarCNN_dir"], sota_p["RoFiRe_10x"]),
            ("Micro+RoFiRe (2-Deep)", pm, sota_p["RoFiRe_10x"]),
            ("Micro+DF (2-Deep)", pm, sota_p["DF"]),
        ]:
            pe = fuse(pa, pb, "geometric", 0.50)
            st_vs_mxgb = paired_day_stats((p_mxgb.argmax(1) == y).astype(np.float64), (pe.argmax(1) == y).astype(np.float64), dates)
            ens[ename] = {"metrics": calc_metrics(pe, y), "micro_xgb_minus_ens": st_vs_mxgb}

        p_3way = fuse3_geo(pm, sota_p["VarCNN_dir"], px)
        ens["Micro+VarCNN+XGB (3-Way)"] = {
            "metrics": calc_metrics(p_3way, y),
            "gain_over_Micro+VarCNN": paired_day_stats(
                (p_3way.argmax(1) == y).astype(np.float64),
                (fuse(pm, sota_p["VarCNN_dir"], "geometric", 0.50).argmax(1) == y).astype(np.float64),
                dates,
            ),
        }
        neural_ensembles[cname] = ens

        # Head-to-head: Micro+XGB vs VarCNN+XGB (Top-1 and Top-5)
        ord_mx = np.argsort(-p_mxgb, axis=1)
        ord_vx = np.argsort(-p_vxgb, axis=1)
        t5_mx = (np.where(ord_mx == y[:, None])[1] < 5).astype(np.float64)
        t5_vx = (np.where(ord_vx == y[:, None])[1] < 5).astype(np.float64)
        micro_vs_varcnn_xgb[cname] = {
            "top1_diff": paired_day_stats((p_mxgb.argmax(1) == y).astype(np.float64), (p_vxgb.argmax(1) == y).astype(np.float64), dates),
            "top5_diff": paired_day_stats(t5_mx, t5_vx, dates),
        }

        # Temperature-scaled fusion check
        p_mxgb_ts = fuse(temp_scale(pm, t_micro), temp_scale(px, t_xgb), "geometric", 0.50)
        temp_scaled_check[cname] = {
            "T_micro_dev": t_micro,
            "T_xgb_dev": t_xgb,
            "raw_50_50": calc_metrics(p_mxgb, y),
            "temp_scaled_50_50": calc_metrics(p_mxgb_ts, y),
        }

        if cname == "10B_DEV_FROZEN":
            mechanistic_future = {
                "Micro_vs_XGB": orthogonality_and_rescue(pm, px, p_mxgb, y),
                "VarCNN_vs_XGB": orthogonality_and_rescue(sota_p["VarCNN_dir"], px, p_vxgb, y),
                "calibration_ECE": {
                    "Micro": calc_ece(pm, y),
                    "VarCNN_dir": calc_ece(sota_p["VarCNN_dir"], y),
                    "XGB_BASE128": calc_ece(px, y),
                    "Micro+XGB_50_50": calc_ece(p_mxgb, y),
                    "Micro+XGB_TempScaled": calc_ece(p_mxgb_ts, y),
                },
            }
            # CPU fusion latency benchmark (10 repeats over 18,543 traces)
            t0 = time.perf_counter()
            for _ in range(10):
                _ = fuse(pm, px, "geometric", 0.50)
            elapsed = (time.perf_counter() - t0) / 10.0
            latency_ms = {
                "n_traces": int(len(y)),
                "total_ms_per_cohort": round(elapsed * 1000.0, 3),
                "ms_per_trace": round((elapsed * 1000.0) / len(y), 6),
            }

    out = {
        "xgb_standalone_complete": xgb_standalone,
        "dev_best_per_operator_5": dev_best_per_op,
        "neural_ensemble_controls": neural_ensembles,
        "micro_xgb_vs_varcnn_xgb": micro_vs_varcnn_xgb,
        "temp_scaled_check": temp_scaled_check,
        "mechanistic_future_B": mechanistic_future,
        "fusion_cpu_latency": latency_ms,
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
