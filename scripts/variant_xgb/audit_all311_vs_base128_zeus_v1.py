#!/usr/bin/env python3
"""Read-only CPU ablation on Zeus (0 GPU, 0 disk writes):
Compares XGB(BASE-128) vs XGB(All-311) trained on the exact 57,916 DEV traces
with identical hyperparameters (n_estimators=120, max_depth=5, lr=0.10, subsample=0.80,
colsample_bytree=0.80, reg_lambda=1.0, random_state=42), evaluated frozen standalone
and fused 50/50 geometrically with Micro + all 7 SOTA baselines on 09B and Future-B."""

from __future__ import annotations

import json
import time
import numpy as np
import pandas as pd
import xgboost as xgb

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


def geo2(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    lp = 0.5 * np.log(np.clip(p1, EPS, 1.0)) + 0.5 * np.log(np.clip(p2, EPS, 1.0))
    lp -= lp.max(axis=1, keepdims=True)
    e = np.exp(lp)
    return e / e.sum(axis=1, keepdims=True)


def acc(p: np.ndarray, y: np.ndarray) -> float:
    return float((p.argmax(1) == y).mean() * 100.0)


def main() -> None:
    # Load split assignments and historical / future feature CSVs (read-only)
    splits = pd.read_csv("/home/bsierra/ltd-storage/results/feature_engineering/MACRO-V2-HIST/01_temporal_split_assignments.csv")
    hist = pd.read_csv("/home/bsierra/ltd-storage/datasets/historical/CLEAN_final_features_sites.csv")
    fut = pd.read_csv("/home/bsierra/ltd-storage/datasets/future/CLEAN_final_features_sites_concept_drift.csv")

    with open("/home/bsierra/ltd-attack/configs/features/MACRO-V2-BASE-128.txt") as f:
        base128 = [l.strip() for l in f if l.strip()]

    # Identify exact 311 non-constant numeric DEV features (matching Stage 01A)
    meta_cols = {"pcap_uid", "pcap_name", "site", "site_label", "label", "date", "date_id", "capture_date", "query_date", "split", "temporal_split", "filename", "pcap_path", "target"}
    dev_rows = splits[splits["temporal_split"].str.startswith("DEV")]
    dev_uids = set(dev_rows["pcap_uid"])
    uid_to_ydev = dict(zip(dev_rows["pcap_uid"], dev_rows["site_label"].astype(int)))
    hist_dev = hist[hist["pcap_uid"].isin(dev_uids)].copy()

    num_cols = [c for c in hist_dev.columns if c not in meta_cols and pd.api.types.is_numeric_dtype(hist_dev[c])]
    all311 = [c for c in num_cols if hist_dev[c].nunique(dropna=True) > 1 and c in fut.columns]

    z09 = np.load("/home/bsierra/ltd-storage/results/final/INTERNAL-TEST/09B_internal_scores.npz", allow_pickle=True)
    z10 = np.load("/home/bsierra/ltd-storage/results/final/FUTURE-B/10B_scores_DEV_FROZEN.npz", allow_pickle=True)

    # Exact canonical site_label -> 0..64 class index mapping verified on 09B overlap
    uid_to_sitelbl = dict(zip(splits["pcap_uid"].astype(str), splits["site_label"].astype(int)))
    sitelbl_to_cls = {}
    for u, ycls in zip(z09["pcap_uid"].astype(str), z09["y_true"].astype(int)):
        sitelbl_to_cls[uid_to_sitelbl[u]] = int(ycls)
    assert len(sitelbl_to_cls) == 65

    y_dev = hist_dev["pcap_uid"].astype(str).map(lambda u: sitelbl_to_cls[uid_to_sitelbl[u]]).astype(int).to_numpy()

    # Align 09B and Future-B feature matrices to exact NPZ pcap_uid order
    hist_idx = hist.assign(_u=hist["pcap_uid"].astype(str)).set_index("_u")
    fut_idx = fut.assign(_u=fut["pcap_uid"].astype(str)).set_index("_u")
    X09_all = hist_idx.loc[z09["pcap_uid"].astype(str), all311].to_numpy(dtype=np.float32)
    X10_all = fut_idx.loc[z10["pcap_uid"].astype(str), all311].to_numpy(dtype=np.float32)
    Xdev_all = hist_dev[all311].to_numpy(dtype=np.float32)

    idx128 = [all311.index(c) for c in base128]
    Xdev_128 = Xdev_all[:, idx128]
    X09_128 = X09_all[:, idx128]
    X10_128 = X10_all[:, idx128]

    def fit_and_predict(Xtr, ytr, X09, X10):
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
        fit_s = round(time.perf_counter() - t0, 2)
        t1 = time.perf_counter()
        p09 = clf.predict_proba(X09).astype(np.float64)
        p10 = clf.predict_proba(X10).astype(np.float64)
        inf_ms = round(((time.perf_counter() - t1) * 1000.0) / (len(X09) + len(X10)), 4)
        return p09, p10, fit_s, inf_ms

    p09_311, p10_311, fit311, inf311 = fit_and_predict(Xdev_all, y_dev, X09_all, X10_all)
    p09_128, p10_128, fit128, inf128 = fit_and_predict(Xdev_128, y_dev, X09_128, X10_128)

    out = {
        "n_dev_traces": int(len(y_dev)),
        "n_all311_features": int(len(all311)),
        "n_base128_features": int(len(base128)),
        "timing": {
            "all311_fit_s": fit311, "all311_inf_ms_per_trace": inf311,
            "base128_fit_s": fit128, "base128_inf_ms_per_trace": inf128,
        },
        "standalone": {
            "09B": {
                "all311_acc": round(acc(p09_311, z09["y_true"].astype(int)), 2),
                "base128_retrain_acc": round(acc(p09_128, z09["y_true"].astype(int)), 2),
                "base128_frozen_npz_acc": round(acc(z09["macro_xgb_probs"].astype(np.float64), z09["y_true"].astype(int)), 2),
            },
            "10B_DEV_FROZEN": {
                "all311_acc": round(acc(p10_311, z10["y_true"].astype(int)), 2),
                "base128_retrain_acc": round(acc(p10_128, z10["y_true"].astype(int)), 2),
                "base128_frozen_npz_acc": round(acc(z10["macro_xgb_probs"].astype(np.float64), z10["y_true"].astype(int)), 2),
            },
        },
        "fused_50_50_comparison": {},
    }

    for cname, z, px311, px128 in [
        ("09B", z09, p09_311, z09["macro_xgb_probs"].astype(np.float64)),
        ("10B_DEV_FROZEN", z10, p10_311, z10["macro_xgb_probs"].astype(np.float64)),
    ]:
        y = z["y_true"].astype(int)
        uids = z["pcap_uid"]
        rows = {}
        pm = z["micro_probs"].astype(np.float64)
        rows["Micro"] = {
            "with_all311": round(acc(geo2(pm, px311), y), 2),
            "with_base128": round(acc(geo2(pm, px128), y), 2),
            "diff_base128_minus_all311": round(acc(geo2(pm, px128), y) - acc(geo2(pm, px311), y), 2),
        }
        for sname, sdir in SOTA_DIRS.items():
            sp = f"/data/datasets_brayan/ltd-sota-2026/artifacts/sota/{sdir}/evaluation/{cname}/scores_sota_aligned.npz"
            sz = np.load(sp, allow_pickle=True)
            pkey = [k for k in sz.keys() if "prob" in k.lower()][0]
            ukey = [k for k in sz.keys() if "uid" in k.lower()][0]
            assert np.array_equal(uids, sz[ukey])
            ps = sz[pkey].astype(np.float64)
            a311 = acc(geo2(ps, px311), y)
            a128 = acc(geo2(ps, px128), y)
            rows[sname] = {
                "with_all311": round(a311, 2),
                "with_base128": round(a128, 2),
                "diff_base128_minus_all311": round(a128 - a311, 2),
            }
        out["fused_50_50_comparison"][cname] = rows

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
