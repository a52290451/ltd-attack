#!/usr/bin/env python3
"""Read-only CPU audit on Zeus: Complete 9x9 Pairwise Cross-Fusion Matrix
(8 deep models + XGB-BASE128) on 09B and Future-B, plus 28/28 3-way test
checking how many deep-deep pairs ALSO improve when adding frozen XGB-BASE128."""

from __future__ import annotations

import json
import numpy as np

EPS = 1e-12
MODELS = ["Micro", "VarCNN_dir", "RoFiRe_10x", "DF", "NetCLR", "Swallow_v2", "TikTok", "WFCAT", "XGB_BASE128"]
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


def geo3(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> np.ndarray:
    lp = (np.log(np.clip(p1, EPS, 1.0)) + np.log(np.clip(p2, EPS, 1.0)) + np.log(np.clip(p3, EPS, 1.0))) / 3.0
    lp -= lp.max(axis=1, keepdims=True)
    e = np.exp(lp)
    return e / e.sum(axis=1, keepdims=True)


def acc(p: np.ndarray, y: np.ndarray) -> float:
    return float((p.argmax(1) == y).mean() * 100.0)


def main() -> None:
    out = {}
    for cname, ltd_path in [
        ("09B", "/home/bsierra/ltd-storage/results/final/INTERNAL-TEST/09B_internal_scores.npz"),
        ("10B_DEV_FROZEN", "/home/bsierra/ltd-storage/results/final/FUTURE-B/10B_scores_DEV_FROZEN.npz"),
    ]:
        z = np.load(ltd_path, allow_pickle=True)
        uids = z["pcap_uid"]
        y = z["y_true"].astype(int)
        probs = {
            "Micro": z["micro_probs"].astype(np.float64),
            "XGB_BASE128": z["macro_xgb_probs"].astype(np.float64),
        }
        for sname, sdir in SOTA_DIRS.items():
            sp = f"/data/datasets_brayan/ltd-sota-2026/artifacts/sota/{sdir}/evaluation/{cname}/scores_sota_aligned.npz"
            sz = np.load(sp, allow_pickle=True)
            pkey = [k for k in sz.keys() if "prob" in k.lower()][0]
            ukey = [k for k in sz.keys() if "uid" in k.lower()][0]
            assert np.array_equal(uids, sz[ukey])
            probs[sname] = sz[pkey].astype(np.float64)

        # 9x9 pairwise accuracy matrix
        mat = {}
        for m1 in MODELS:
            mat[m1] = {}
            for m2 in MODELS:
                if m1 == m2:
                    mat[m1][m2] = round(acc(probs[m1], y), 2)
                else:
                    mat[m1][m2] = round(acc(geo2(probs[m1], probs[m2]), y), 2)

        # 28 deep-deep pairs: how many improve when adding +XGB_BASE128 (3-way)?
        deep_models = MODELS[:-1]
        improved_3way = 0
        deltas_3way = []
        best_2deep = (0.0, "")
        best_3way = (0.0, "")
        for i in range(len(deep_models)):
            for j in range(i + 1, len(deep_models)):
                m1, m2 = deep_models[i], deep_models[j]
                a2 = acc(geo2(probs[m1], probs[m2]), y)
                a3 = acc(geo3(probs[m1], probs[m2], probs["XGB_BASE128"]), y)
                if a2 > best_2deep[0]:
                    best_2deep = (round(a2, 2), f"{m1}+{m2}")
                if a3 > best_3way[0]:
                    best_3way = (round(a3, 2), f"{m1}+{m2}+XGB")
                d = round(a3 - a2, 2)
                deltas_3way.append({"pair": f"{m1}+{m2}", "acc_2deep": round(a2, 2), "acc_3way": round(a3, 2), "delta_pp": d})
                if a3 > a2:
                    improved_3way += 1

        out[cname] = {
            "matrix_9x9": mat,
            "pairs_28_improved_by_xgb": improved_3way,
            "pairs_28_total": len(deltas_3way),
            "mean_3way_delta_pp": round(float(np.mean([x["delta_pp"] for x in deltas_3way])), 2),
            "min_3way_delta_pp": round(float(min(x["delta_pp"] for x in deltas_3way)), 2),
            "max_3way_delta_pp": round(float(max(x["delta_pp"] for x in deltas_3way)), 2),
            "best_2deep": best_2deep,
            "best_3way": best_3way,
        }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
