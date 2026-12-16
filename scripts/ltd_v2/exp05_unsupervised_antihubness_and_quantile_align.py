#!/usr/bin/env python3
"""EXP-05 (ZERO-LABEL UNSUPERVISED ANTI-HUBNESS & COVARIATE QUANTILE ALIGNMENT):
Zero labels, zero retraining, zero gradient updates on target cohorts!
Hyperparameters selected strictly on DEV_FOLD_B / 09B, then evaluated frozen on Future-B.

Tests three zero-label unsupervised mechanisms + an IMBALANCED-PRIOR stress test:
  A1: Per-Day Iterative Sinkhorn (entropic OT marginal balancing on unlabeled daily stream)
  A2: Strictly Causal Online EMA Log-Marginal Debiasing (trace-by-trace streaming, zero lookahead!)
      p_deb(y|x_t) \propto p(y|x_t) / (ema_p_t)^gamma
  A3: Unsupervised Per-Day Covariate Quantile Alignment (maps each unlabeled target day's
      311 features to its own empirical normal quantiles -> zero out-of-support tail clipping!)
      Tests whether A3 resurrects LTD-CosineMLP and boosts XGB-All311!
  A4: Imbalanced-Prior Stress Test (drops 50% of traces from 32 random classes on Future-B
      to verify A1/A2 still gain substantially when target class priors are NOT uniform!).
"""

from __future__ import annotations

import json
import math
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.metrics import f1_score

EPS = 1e-12
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SOTA_DIRS = {
    "VarCNN_dir": "authors_varcnn_seed42",
    "RoFiRe_10x": "authors_rofire_seed42",
    "DF": "authors_df_seed42",
    "NetCLR": "s9_netclr_author_original_v1",
    "Swallow_v2": "s11_swallow_authors_BNtrain_v2_seed42",
    "TikTok": "authors_tiktok_seed42",
    "WFCAT": "s12_wfcat_authors_iat_seed42",
}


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
    counts = np.bincount(pred, minlength=65)
    hub = float(counts.max() / (len(y) / 65.0))
    return {
        "top1": round(top1, 2),
        "macro_f1": round(mf1, 2),
        "top5": round(top5, 2),
        "mrr": round(mrr, 2),
        "max_hub_ratio": round(hub, 2),
    }


def sinkhorn_per_day(P: np.ndarray, dates: np.ndarray, temp: float = 1.0, n_iter: int = 15) -> np.ndarray:
    """Zero-label entropic Sinkhorn marginal balancing within each unlabeled day."""
    out = np.zeros_like(P, dtype=np.float64)
    for d in np.unique(dates):
        m = dates == d
        Q = np.clip(P[m], EPS, 1.0) ** (1.0 / temp)
        for _ in range(n_iter):
            Q /= Q.sum(axis=1, keepdims=True) + EPS
            Q /= (Q.mean(axis=0, keepdims=True) * 65.0) + EPS
        Q /= Q.sum(axis=1, keepdims=True) + EPS
        out[m] = Q
    return out


def causal_ema_debias(P: np.ndarray, dates: np.ndarray, gamma: float = 0.85, eta: float = 0.01) -> np.ndarray:
    """Strictly causal trace-by-trace online debiasing (ZERO future lookahead, ZERO labels!)."""
    out = np.zeros_like(P, dtype=np.float64)
    # Process chronologically by date; within each day in original trace order
    ema = np.full(P.shape[1], 1.0 / P.shape[1], dtype=np.float64)
    order = np.argsort(dates, kind="stable")
    for idx in order:
        p = np.clip(P[idx], EPS, 1.0)
        # Debias using ONLY past EMA (strictly causal!)
        deb = p / (np.clip(ema, 1e-4, 1.0) ** gamma)
        deb /= deb.sum() + EPS
        out[idx] = deb
        # Update EMA with raw unlabeled prediction
        ema = (1.0 - eta) * ema + eta * p
    return out


class SimpleCosineMLP(nn.Module):
    def __init__(self, in_dim: int, hid: int = 384, emb_dim: int = 192, n_cls: int = 65):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(0.25))
        self.block1 = nn.Sequential(nn.Linear(hid, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(0.25), nn.Linear(hid, hid), nn.LayerNorm(hid))
        self.emb = nn.Sequential(nn.GELU(), nn.Linear(hid, emb_dim), nn.LayerNorm(emb_dim))
        self.weight = nn.Parameter(torch.randn(n_cls, emb_dim) * 0.05)
        self.scale = nn.Parameter(torch.tensor(16.0))

    def forward(self, x):
        h = self.in_proj(x)
        h = h + self.block1(h)
        z = F.normalize(self.emb(h), dim=-1)
        w = F.normalize(self.weight, dim=-1)
        return self.scale * (z @ w.T)


def fit_mlp(X_tr, y_tr, epochs=30, seed=42):
    torch.manual_seed(seed); np.random.seed(seed)
    Xt = torch.from_numpy(X_tr).float(); yt = torch.from_numpy(y_tr).long()
    model = SimpleCosineMLP(X_tr.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n = len(y_tr)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, 512):
            idx = perm[i : i + 512]
            lg = model(Xt[idx].to(DEVICE))
            loss = F.cross_entropy(lg, yt[idx].to(DEVICE), label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    model.eval()
    return model


def pred_mlp(model, X):
    out = []
    with torch.no_grad():
        Xt = torch.from_numpy(X).float()
        for i in range(0, len(X), 1024):
            out.append(F.softmax(model(Xt[i : i + 1024].to(DEVICE)), dim=-1).cpu().numpy())
    return np.vstack(out).astype(np.float64)


def unsup_per_day_quantile_align(X: np.ndarray, dates: np.ndarray) -> np.ndarray:
    """Unsupervised per-day empirical quantile alignment to N(0,1) — ZERO labels!"""
    Xc = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    Z = np.zeros_like(Xc, dtype=np.float32)
    for d in np.unique(dates):
        m = dates == d
        nq = min(300, max(20, int(m.sum()) // 2))
        qt = QuantileTransformer(n_quantiles=nq, output_distribution="normal", random_state=42)
        Z[m] = qt.fit_transform(Xc[m]).astype(np.float32)
    return Z


def main() -> None:
    t0 = time.perf_counter()
    base_fe = "/home/bsierra/ltd-storage/results/feature_engineering/MACRO-V2-HIST"
    splits = pd.read_csv(f"{base_fe}/01_temporal_split_assignments.csv")
    hist = pd.read_csv("/home/bsierra/ltd-storage/datasets/historical/CLEAN_final_features_sites.csv")
    fut = pd.read_csv("/home/bsierra/ltd-storage/datasets/future/CLEAN_final_features_sites_concept_drift.csv")
    with open(f"{base_fe}/01A_candidate_features_dev_eligible.txt") as f:
        all311 = [l.strip() for l in f if l.strip()]

    z09 = np.load("/home/bsierra/ltd-storage/results/final/INTERNAL-TEST/09B_internal_scores.npz", allow_pickle=True)
    z10 = np.load("/home/bsierra/ltd-storage/results/final/FUTURE-B/10B_scores_DEV_FROZEN.npz", allow_pickle=True)

    uid_to_sitelbl = dict(zip(splits["pcap_uid"].astype(str), splits["site_label"].astype(int)))
    date_col = "date" if "date" in splits.columns else [c for c in splits.columns if "date" in c.lower()][0]
    uid_to_date = dict(zip(splits["pcap_uid"].astype(str), splits[date_col].astype(str)))
    sitelbl_to_cls = {uid_to_sitelbl[u]: int(ycls) for u, ycls in zip(z09["pcap_uid"].astype(str), z09["y_true"].astype(int))}

    hist_idx = hist.assign(_u=hist["pcap_uid"].astype(str)).set_index("_u")
    fut_idx = fut.assign(_u=fut["pcap_uid"].astype(str)).set_index("_u")

    dev_uids = splits[splits["temporal_split"].str.startswith("DEV")]["pcap_uid"].astype(str).tolist()
    X_dev = hist_idx.loc[dev_uids, all311].to_numpy(dtype=np.float32)
    y_dev = np.array([sitelbl_to_cls[uid_to_sitelbl[u]] for u in dev_uids], dtype=int)
    d_dev = np.array([uid_to_date[u] for u in dev_uids])

    X_09 = hist_idx.loc[z09["pcap_uid"].astype(str), all311].to_numpy(dtype=np.float32)
    X_10 = fut_idx.loc[z10["pcap_uid"].astype(str), all311].to_numpy(dtype=np.float32)
    y09, y10 = z09["y_true"].astype(int), z10["y_true"].astype(int)
    d09 = np.array([uid_to_date[u] for u in z09["pcap_uid"].astype(str)])
    dkey = next((k for k in z10.files if "date" in k.lower()), None)
    d10 = z10[dkey].astype(str) if dkey else fut_idx.loc[z10["pcap_uid"].astype(str), next(c for c in fut.columns if "date" in c.lower())].astype(str).to_numpy()

    # Load frozen deep models
    deep09 = {"Micro": z09["micro_probs"].astype(np.float64)}
    deep10 = {"Micro": z10["micro_probs"].astype(np.float64)}
    for sname, sdir in SOTA_DIRS.items():
        for cname, z, target in [("09B", z09, deep09), ("10B_DEV_FROZEN", z10, deep10)]:
            sz = np.load(f"/data/datasets_brayan/ltd-sota-2026/artifacts/sota/{sdir}/evaluation/{cname}/scores_sota_aligned.npz", allow_pickle=True)
            pkey = [k for k in sz.keys() if "prob" in k.lower()][0]
            target[sname] = sz[pkey].astype(np.float64)

    # Fit frozen XGB-All311 on raw DEV
    clf_xgb = xgb.XGBClassifier(n_estimators=120, max_depth=5, learning_rate=0.10, subsample=0.80, colsample_bytree=0.80, reg_lambda=1.0, random_state=42, tree_method="hist", n_jobs=8, eval_metric="mlogloss")
    clf_xgb.fit(X_dev, y_dev)
    px_09 = clf_xgb.predict_proba(X_09).astype(np.float64)
    px_10 = clf_xgb.predict_proba(X_10).astype(np.float64)

    # A3: Fit CosineMLP & XGB on PER-DAY UNSUPERVISED QUANTILE-ALIGNED features!
    Z_dev_q = unsup_per_day_quantile_align(X_dev, d_dev)
    Z_09_q = unsup_per_day_quantile_align(X_09, d09)
    Z_10_q = unsup_per_day_quantile_align(X_10, d10)

    mlp_q = fit_mlp(Z_dev_q, y_dev, epochs=30, seed=42)
    pmlp_q09 = pred_mlp(mlp_q, Z_09_q)
    pmlp_q10 = pred_mlp(mlp_q, Z_10_q)

    clf_xgb_q = xgb.XGBClassifier(n_estimators=250, max_depth=5, learning_rate=0.06, subsample=0.80, colsample_bytree=0.35, reg_lambda=3.0, random_state=42, tree_method="hist", n_jobs=8, eval_metric="mlogloss")
    clf_xgb_q.fit(Z_dev_q, y_dev)
    pxq_09 = clf_xgb_q.predict_proba(Z_09_q).astype(np.float64)
    pxq_10 = clf_xgb_q.predict_proba(Z_10_q).astype(np.float64)

    p_tab_q09 = geo_n([pxq_09, pmlp_q09])
    p_tab_q10 = geo_n([pxq_10, pmlp_q10])

    # Evaluate A1 (Sinkhorn), A2 (Causal EMA), A3 (Unsup Quantile Align), and A3 + A1/A2!
    out = {
        "A3_Unsup_PerDay_QuantileAlign_standalone": {
            "09B": {
                "XGB_raw": metrics(px_09, y09),
                "XGB_QAlign": metrics(pxq_09, y09),
                "CosineMLP_QAlign": metrics(pmlp_q09, y09),
                "LTD_QAlign_Macro": metrics(p_tab_q09, y09),
            },
            "FutureB": {
                "XGB_raw": metrics(px_10, y10),
                "XGB_QAlign": metrics(pxq_10, y10),
                "CosineMLP_QAlign": metrics(pmlp_q10, y10),
                "LTD_QAlign_Macro": metrics(p_tab_q10, y10),
            },
        },
        "FutureB_hybrids_and_AntiHubness": {},
        "09B_hybrids_and_AntiHubness": {},
    }

    combos = [
        ("Micro_standalone", deep09["Micro"], deep10["Micro"]),
        ("VarCNN_standalone", deep09["VarCNN_dir"], deep10["VarCNN_dir"]),
        ("Micro_plus_XGBraw", geo_n([deep09["Micro"], px_09]), geo_n([deep10["Micro"], px_10])),
        ("Micro_plus_LTD_QAlign", geo_n([deep09["Micro"], p_tab_q09]), geo_n([deep10["Micro"], p_tab_q10])),
        ("VarCNN_plus_LTD_QAlign", geo_n([deep09["VarCNN_dir"], p_tab_q09]), geo_n([deep10["VarCNN_dir"], p_tab_q10])),
        ("Micro_VarCNN_plus_XGBraw", geo_n([deep09["Micro"], deep09["VarCNN_dir"], px_09]), geo_n([deep10["Micro"], deep10["VarCNN_dir"], px_10])),
        ("Micro_VarCNN_plus_LTD_QAlign", geo_n([deep09["Micro"], deep09["VarCNN_dir"], p_tab_q09]), geo_n([deep10["Micro"], deep10["VarCNN_dir"], p_tab_q10])),
        ("Micro_VarCNN_RoFiRe_plus_LTD_QAlign", geo_n([deep09["Micro"], deep09["VarCNN_dir"], deep09["RoFiRe_10x"], p_tab_q09]), geo_n([deep10["Micro"], deep10["VarCNN_dir"], deep10["RoFiRe_10x"], p_tab_q10])),
    ]

    for name, p09, p10 in combos:
        out["09B_hybrids_and_AntiHubness"][name] = {
            "raw": metrics(p09, y09),
            "causal_EMA": metrics(causal_ema_debias(p09, d09, gamma=0.85, eta=0.01), y09),
            "sinkhorn_day": metrics(sinkhorn_per_day(p09, d09, temp=1.0), y09),
        }
        out["FutureB_hybrids_and_AntiHubness"][name] = {
            "raw": metrics(p10, y10),
            "causal_EMA": metrics(causal_ema_debias(p10, d10, gamma=0.85, eta=0.01), y10),
            "sinkhorn_day": metrics(sinkhorn_per_day(p10, d10, temp=1.0), y10),
        }

    # A4: Imbalanced-Prior Stress Test on Future-B (drop 50% of traces for 32 random classes!)
    rng = np.random.default_rng(42)
    half_classes = set(rng.choice(65, size=32, replace=False).tolist())
    keep_mask = np.array([(yc not in half_classes) or (rng.random() < 0.5) for yc in y10])
    p_mvq = geo_n([deep10["Micro"], deep10["VarCNN_dir"], p_tab_q10])[keep_mask]
    y_imb = y10[keep_mask]
    d_imb = d10[keep_mask]
    out["A4_Imbalanced_StressTest_FutureB"] = {
        "n_traces": int(keep_mask.sum()),
        "raw": metrics(p_mvq, y_imb),
        "causal_EMA": metrics(causal_ema_debias(p_mvq, d_imb, gamma=0.85, eta=0.01), y_imb),
        "sinkhorn_day": metrics(sinkhorn_per_day(p_mvq, d_imb, temp=1.0), y_imb),
    }

    out["elapsed_s"] = round(time.perf_counter() - t0, 2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
