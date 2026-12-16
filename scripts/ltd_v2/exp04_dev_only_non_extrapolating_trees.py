#!/usr/bin/env python3
"""EXP-04 (100% HISTORICAL DEV-ONLY — ZERO READS OF FUTURE-B):
Motivated by EXP-03's critical discovery: linear/neural projections on QuantileNormal/StandardScaler
extrapolate into extreme tails under 74-day shift (hubness 12x-28x), whereas bounded,
non-extrapolating tree ensembles survive.

Tests strictly on DEV_GAP_14D (EARLY->LATE), DEV_FOLD_B (+Micro), and 09B (+Micro):
  T0: Baseline XGB-All311 (n=120, depth=5, col=0.80)
  T1: LTD-FeatureDropout-XGB (n=400, depth=5, lr=0.05, colsample_bytree=0.20, reg_lambda=5.0)
      -> forces trees to distribute splits across redundant backup features!
  T2: LTD-PerTraceRel-XGB (All-311 + per-trace L1-normalized scale-invariant shape ratios)
  T3: ExtraTrees(n=300, max_features='sqrt') on All-311 (pure random-threshold non-extrapolating!)
  T4: HistGradientBoosting(max_iter=200, max_depth=6, max_features=0.3) on All-311
  T5: Non-Extrapolating Multi-Tree Ensemble (T1 + T3 + T4) standalone & fused with Micro!
"""

from __future__ import annotations

import json
import time
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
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
    counts = np.bincount(pred, minlength=65)
    hub = float(counts.max() / (len(y) / 65.0))
    return {"top1": round(top1, 2), "macro_f1": round(mf1, 2), "top5": round(top5, 2), "max_hub_ratio": round(hub, 2)}


def add_per_trace_shape_features(X: np.ndarray, cols: list[str]) -> np.ndarray:
    """Strictly per-trace L1-normalized shape features (bounded in [0,1], zero cross-trace stats!)."""
    X_clean = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    groups = {
        "sizes_hist": [i for i, c in enumerate(cols) if "sizes_hist" in c.lower()],
        "burst_hist": [i for i, c in enumerate(cols) if "burst_hist" in c.lower()],
        "tam": [i for i, c in enumerate(cols) if c.lower().startswith("tam_")],
        "cumul": [i for i, c in enumerate(cols) if "cumul" in c.lower()],
    }
    extra = []
    for gname, idx in groups.items():
        if len(idx) >= 3:
            sub = np.abs(X_clean[:, idx])
            denom = sub.sum(axis=1, keepdims=True) + 1e-8
            extra.append((sub / denom).astype(np.float32))
    return np.hstack([X_clean] + extra) if extra else X_clean


def main() -> None:
    t0 = time.perf_counter()
    base_fe = "/home/bsierra/ltd-storage/results/feature_engineering/MACRO-V2-HIST"
    splits = pd.read_csv(f"{base_fe}/01_temporal_split_assignments.csv")
    hist = pd.read_csv("/home/bsierra/ltd-storage/datasets/historical/CLEAN_final_features_sites.csv")
    with open(f"{base_fe}/01A_candidate_features_dev_eligible.txt") as f:
        all311 = [l.strip() for l in f if l.strip()]

    z08b = np.load("/home/bsierra/ltd-storage/results/micro/MICRO-TEMPORAL-V1/08B_scores_B_EARLY_MIDDLE_TO_LATE.npz", allow_pickle=True)
    z09 = np.load("/home/bsierra/ltd-storage/results/final/INTERNAL-TEST/09B_internal_scores.npz", allow_pickle=True)

    uid_to_sitelbl = dict(zip(splits["pcap_uid"].astype(str), splits["site_label"].astype(int)))
    sitelbl_to_cls = {uid_to_sitelbl[u]: int(ycls) for u, ycls in zip(z09["pcap_uid"].astype(str), z09["y_true"].astype(int))}
    hist_idx = hist.assign(_u=hist["pcap_uid"].astype(str)).set_index("_u")

    def get_split(uids):
        X = hist_idx.loc[uids, all311].to_numpy(dtype=np.float32)
        y = np.array([sitelbl_to_cls[uid_to_sitelbl[u]] for u in uids], dtype=int)
        return X, y

    X_early, y_early = get_split(splits[splits["temporal_split"] == "DEV_EARLY"]["pcap_uid"].astype(str).tolist())
    X_em, y_em = get_split(splits[splits["temporal_split"].isin(["DEV_EARLY", "DEV_MIDDLE"])]["pcap_uid"].astype(str).tolist())
    X_late, y_late = get_split(z08b["pcap_uid"].astype(str).tolist())
    X_dev, y_dev = get_split(splits[splits["temporal_split"].str.startswith("DEV")]["pcap_uid"].astype(str).tolist())
    X_09b, y_09b = get_split(z09["pcap_uid"].astype(str).tolist())

    p_micro_late = z08b[[k for k in z08b.files if "prob" in k.lower()][0]].astype(np.float64)
    p_micro_09b = z09["micro_probs"].astype(np.float64)

    out = {"future_b_loaded": False}
    for rname, Xtr, ytr, Xte, yte, pmicro in [
        ("DEV_GAP_14D", X_early, y_early, X_late, y_late, None),
        ("DEV_FOLD_B", X_em, y_em, X_late, y_late, p_micro_late),
        ("INTERNAL_09B", X_dev, y_dev, X_09b, y_09b, p_micro_09b),
    ]:
        res = {}
        # T0: Baseline XGB-All311
        c0 = xgb.XGBClassifier(n_estimators=120, max_depth=5, learning_rate=0.10, subsample=0.80, colsample_bytree=0.80, reg_lambda=1.0, random_state=42, tree_method="hist", n_jobs=8, eval_metric="mlogloss")
        c0.fit(Xtr, ytr)
        p0 = c0.predict_proba(Xte).astype(np.float64)
        res["T0_XGB_All311_base"] = metrics(p0, yte)

        # T1: Heavy Feature-Dropout XGB (colsample_bytree=0.20, n=400, depth=5, lr=0.05, reg_lambda=5.0)
        c1 = xgb.XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.80, colsample_bytree=0.20, colsample_bylevel=0.60, reg_lambda=5.0, random_state=42, tree_method="hist", n_jobs=8, eval_metric="mlogloss")
        c1.fit(Xtr, ytr)
        p1 = c1.predict_proba(Xte).astype(np.float64)
        res["T1_LTD_FeatDropout_XGB"] = metrics(p1, yte)

        # T2: Per-Trace Normalized Shape Ratios + FeatDropout XGB
        Xtr_rel = add_per_trace_shape_features(Xtr, all311)
        Xte_rel = add_per_trace_shape_features(Xte, all311)
        c2 = xgb.XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.80, colsample_bytree=0.20, colsample_bylevel=0.60, reg_lambda=5.0, random_state=42, tree_method="hist", n_jobs=8, eval_metric="mlogloss")
        c2.fit(Xtr_rel, ytr)
        p2 = c2.predict_proba(Xte_rel).astype(np.float64)
        res["T2_LTD_PerTraceShape_XGB"] = metrics(p2, yte)

        # T3: ExtraTrees (random thresholds, zero extrapolation!)
        c3 = ExtraTreesClassifier(n_estimators=300, max_features="sqrt", min_samples_leaf=2, random_state=42, n_jobs=8)
        c3.fit(np.nan_to_num(Xtr, nan=0.0, posinf=0.0, neginf=0.0), ytr)
        p3 = c3.predict_proba(np.nan_to_num(Xte, nan=0.0, posinf=0.0, neginf=0.0)).astype(np.float64)
        res["T3_ExtraTrees_300"] = metrics(p3, yte)

        # T4: HistGradientBoosting (different GBDT binning/split algorithm)
        c4 = HistGradientBoostingClassifier(max_iter=200, max_depth=6, learning_rate=0.06, l2_regularization=5.0, max_features=0.30, random_state=42)
        c4.fit(np.nan_to_num(Xtr, nan=0.0, posinf=0.0, neginf=0.0), ytr)
        p4 = c4.predict_proba(np.nan_to_num(Xte, nan=0.0, posinf=0.0, neginf=0.0)).astype(np.float64)
        res["T4_HistGB_200"] = metrics(p4, yte)

        # T5: Multi-Tree Non-Extrapolating Macro Ensemble
        p_ens = geo_n([p2, p3, p4], [0.45, 0.25, 0.30])
        res["T5_MultiTree_Macro"] = metrics(p_ens, yte)

        if pmicro is not None:
            res["T0_Micro_plus_XGB_base"] = metrics(geo_n([pmicro, p0]), yte)
            res["T1_Micro_plus_FeatDropout_XGB"] = metrics(geo_n([pmicro, p1]), yte)
            res["T2_Micro_plus_PerTraceShape_XGB"] = metrics(geo_n([pmicro, p2]), yte)
            res["T5_Micro_plus_MultiTree_Macro"] = metrics(geo_n([pmicro, p_ens]), yte)

        out[rname] = res

    out["elapsed_s"] = round(time.perf_counter() - t0, 2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
