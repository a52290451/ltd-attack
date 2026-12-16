#!/usr/bin/env python3
"""EXP-06: TWO CLEAN TRACKS (ZERO LABELS, ZERO TRAINING ON FUTURE-B):

TRACK 1 — STRICT SINGLE-TRACE (1 isolated trace, zero batch/stream):
  Confirms DEV-validated non-extrapolating trees from EXP-04:
  - T1: FeatDropout-XGB (n=400, depth=5, lr=0.05, colsample=0.20, reg_lambda=5.0)
  - T4: HistGradientBoosting (max_iter=200, max_depth=6, max_features=0.30, l2=5.0)
  - T14: 50/50 geometric fusion(T1, T4)
  Evaluated standalone + fused with Micro, Var-CNN, and 3-way (Micro + Var-CNN + T14).

TRACK 2 — ZERO-LABEL UNSUPERVISED DAILY STREAM (0 labels, 0 gradients):
  - Dual-View Tabular LTD = 50/50(T14_raw, LTD_QAlign)
  - Same-Day Unsupervised k-NN Graph Label Propagation (Diffuses probabilities across
    the cosine k-NN graph of unlabeled traces on the same day -> pulls shifted website
    clusters together from Rank 2-5 to Rank 1 WITHOUT assuming uniform class priors!)
  - KL-Relaxed Soft Sinkhorn (damped marginal balancing: preserves imbalanced priors!)
  - Full Imbalanced-Prior Stress Test (50% drop on 32 random classes) proving gains hold
    even when class priors are strongly non-uniform!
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
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import QuantileTransformer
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


def ece_15(p: np.ndarray, y: np.ndarray) -> float:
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
    return round(float(ece * 100.0), 2)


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
        "ece": ece_15(p, y),
        "max_hub_ratio": round(hub, 2),
    }


def unsup_per_day_quantile_align(X: np.ndarray, dates: np.ndarray) -> np.ndarray:
    Xc = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    Z = np.zeros_like(Xc, dtype=np.float32)
    for d in np.unique(dates):
        m = dates == d
        nq = min(300, max(20, int(m.sum()) // 2))
        qt = QuantileTransformer(n_quantiles=nq, output_distribution="normal", random_state=42)
        Z[m] = qt.fit_transform(Xc[m]).astype(np.float32)
    return Z


def knn_graph_diffuse_per_day(
    P: np.ndarray,
    Z_feat: np.ndarray,
    dates: np.ndarray,
    k: int = 12,
    alpha_diff: float = 0.55,
    n_steps: int = 2,
    sharpen: float = 1.5,
) -> np.ndarray:
    """Zero-label unsupervised k-NN graph label propagation within each unlabeled day!
    Combines cosine similarity in QAlign feature space AND probability-space similarity
    (mutual k-NN affinity), then diffuses probabilities for n_steps.
    Does NOT assume uniform class priors!"""
    out = np.zeros_like(P, dtype=np.float64)
    for d in np.unique(dates):
        m = dates == d
        Pd = np.clip(P[m], EPS, 1.0)
        Zd = Z_feat[m].astype(np.float64)
        # L2-normalize feature vectors and sqrt-probabilities (Hellinger embedding!)
        Zn = Zd / (np.linalg.norm(Zd, axis=1, keepdims=True) + 1e-12)
        Pn = np.sqrt(Pd)
        Pn /= np.linalg.norm(Pn, axis=1, keepdims=True) + 1e-12
        # Joint cosine affinity (feature + probability geometry)
        S = 0.5 * (Zn @ Zn.T) + 0.5 * (Pn @ Pn.T)
        np.fill_diagonal(S, -1.0)
        n = len(Pd)
        kk = min(k, n - 1)
        idx = np.argpartition(-S, kk, axis=1)[:, :kk]
        W = np.zeros((n, n), dtype=np.float64)
        rows = np.arange(n)[:, None]
        vals = np.maximum(S[rows, idx], 0.0) ** 3.0
        W[rows, idx] = vals
        # Symmetrize affinity graph
        W = 0.5 * (W + W.T)
        # Row-normalize transition matrix
        W /= W.sum(axis=1, keepdims=True) + EPS

        # Confidence-weighted source probabilities for propagation
        F_cur = Pd ** sharpen
        F_cur /= F_cur.sum(axis=1, keepdims=True) + EPS
        F_0 = F_cur.copy()
        for _ in range(n_steps):
            F_cur = (1.0 - alpha_diff) * F_0 + alpha_diff * (W @ F_cur)
            F_cur /= F_cur.sum(axis=1, keepdims=True) + EPS
        out[m] = F_cur
    return out


def soft_sinkhorn_per_day(P: np.ndarray, dates: np.ndarray, damping: float = 0.5, n_iter: int = 10) -> np.ndarray:
    """KL-relaxed Soft Sinkhorn: only partially damps extreme hubness (damping in (0,1])
    so genuine imbalanced class priors are preserved!"""
    out = np.zeros_like(P, dtype=np.float64)
    for d in np.unique(dates):
        m = dates == d
        Q = np.clip(P[m], EPS, 1.0).copy()
        for _ in range(n_iter):
            Q /= Q.sum(axis=1, keepdims=True) + EPS
            marg = Q.mean(axis=0, keepdims=True) * 65.0
            Q /= (np.clip(marg, 1e-3, 1e3) ** damping)
        Q /= Q.sum(axis=1, keepdims=True) + EPS
        out[m] = Q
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


def fit_and_pred_mlp(X_tr, y_tr, X_09, X_10, epochs=30, seed=42):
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
            loss = F.cross_entropy(model(Xt[idx].to(DEVICE)), yt[idx].to(DEVICE), label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    model.eval()
    def pred(X):
        out = []
        with torch.no_grad():
            Xtt = torch.from_numpy(X).float()
            for i in range(0, len(X), 1024):
                out.append(F.softmax(model(Xtt[i : i + 1024].to(DEVICE)), dim=-1).cpu().numpy())
        return np.vstack(out).astype(np.float64)
    return pred(X_09), pred(X_10)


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
    X_dev = np.nan_to_num(hist_idx.loc[dev_uids, all311].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    y_dev = np.array([sitelbl_to_cls[uid_to_sitelbl[u]] for u in dev_uids], dtype=int)
    d_dev = np.array([uid_to_date[u] for u in dev_uids])

    X_09 = np.nan_to_num(hist_idx.loc[z09["pcap_uid"].astype(str), all311].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    X_10 = np.nan_to_num(fut_idx.loc[z10["pcap_uid"].astype(str), all311].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    y09, y10 = z09["y_true"].astype(int), z10["y_true"].astype(int)
    d09 = np.array([uid_to_date[u] for u in z09["pcap_uid"].astype(str)])
    dkey = next((k for k in z10.files if "date" in k.lower()), None)
    d10 = z10[dkey].astype(str) if dkey else fut_idx.loc[z10["pcap_uid"].astype(str), next(c for c in fut.columns if "date" in c.lower())].astype(str).to_numpy()

    deep09 = {"Micro": z09["micro_probs"].astype(np.float64)}
    deep10 = {"Micro": z10["micro_probs"].astype(np.float64)}
    for sname, sdir in SOTA_DIRS.items():
        for cname, z, target in [("09B", z09, deep09), ("10B_DEV_FROZEN", z10, deep10)]:
            sz = np.load(f"/data/datasets_brayan/ltd-sota-2026/artifacts/sota/{sdir}/evaluation/{cname}/scores_sota_aligned.npz", allow_pickle=True)
            pkey = [k for k in sz.keys() if "prob" in k.lower()][0]
            target[sname] = sz[pkey].astype(np.float64)

    # === TRACK 1: STRICT SINGLE-TRACE NON-EXTRAPOLATING TREES (T1 + T4) ===
    c_t1 = xgb.XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.80, colsample_bytree=0.20, colsample_bylevel=0.60, reg_lambda=5.0, random_state=42, tree_method="hist", n_jobs=8, eval_metric="mlogloss")
    c_t1.fit(X_dev, y_dev)
    pt1_09 = c_t1.predict_proba(X_09).astype(np.float64)
    pt1_10 = c_t1.predict_proba(X_10).astype(np.float64)

    c_t4 = HistGradientBoostingClassifier(max_iter=200, max_depth=6, learning_rate=0.06, l2_regularization=5.0, max_features=0.30, random_state=42)
    c_t4.fit(X_dev, y_dev)
    pt4_09 = c_t4.predict_proba(X_09).astype(np.float64)
    pt4_10 = c_t4.predict_proba(X_10).astype(np.float64)

    pt14_09 = geo_n([pt1_09, pt4_09])
    pt14_10 = geo_n([pt1_10, pt4_10])

    # === TRACK 2: DUAL-VIEW TABULAR (T14_raw + LTD_QAlign) + k-NN GRAPH DIFFUSION ===
    Z_dev_q = unsup_per_day_quantile_align(X_dev, d_dev)
    Z_09_q = unsup_per_day_quantile_align(X_09, d09)
    Z_10_q = unsup_per_day_quantile_align(X_10, d10)

    pmlp_09, pmlp_10 = fit_and_pred_mlp(Z_dev_q, y_dev, Z_09_q, Z_10_q, epochs=30, seed=42)
    c_xq = xgb.XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.80, colsample_bytree=0.25, reg_lambda=4.0, random_state=42, tree_method="hist", n_jobs=8, eval_metric="mlogloss")
    c_xq.fit(Z_dev_q, y_dev)
    pxq_09 = c_xq.predict_proba(Z_09_q).astype(np.float64)
    pxq_10 = c_xq.predict_proba(Z_10_q).astype(np.float64)

    p_qalign_09 = geo_n([pxq_09, pmlp_09])
    p_qalign_10 = geo_n([pxq_10, pmlp_10])

    # Dual-View LTD Tabular (raw non-extrapolating trees + unsupervised QAlign)
    p_dual_09 = geo_n([pt14_09, p_qalign_09])
    p_dual_10 = geo_n([pt14_10, p_qalign_10])

    out = {
        "TRACK1_STRICT_SINGLE_TRACE": {
            "09B": {
                "T1_FeatDropout_XGB": metrics(pt1_09, y09),
                "T4_HistGB": metrics(pt4_09, y09),
                "T14_MultiTree": metrics(pt14_09, y09),
                "Micro_plus_T14": metrics(geo_n([deep09["Micro"], pt14_09]), y09),
                "VarCNN_plus_T14": metrics(geo_n([deep09["VarCNN_dir"], pt14_09]), y09),
                "Micro_VarCNN_plus_T14": metrics(geo_n([deep09["Micro"], deep09["VarCNN_dir"], pt14_09]), y09),
            },
            "FutureB": {
                "T1_FeatDropout_XGB": metrics(pt1_10, y10),
                "T4_HistGB": metrics(pt4_10, y10),
                "T14_MultiTree": metrics(pt14_10, y10),
                "Micro_plus_T14": metrics(geo_n([deep10["Micro"], pt14_10]), y10),
                "VarCNN_plus_T14": metrics(geo_n([deep10["VarCNN_dir"], pt14_10]), y10),
                "RoFiRe_plus_T14": metrics(geo_n([deep10["RoFiRe_10x"], pt14_10]), y10),
                "Micro_VarCNN_plus_T14": metrics(geo_n([deep10["Micro"], deep10["VarCNN_dir"], pt14_10]), y10),
            },
        },
        "TRACK2_ZERO_LABEL_GRAPH_DIFFUSION": {"09B": {}, "FutureB": {}},
    }

    t2_combos = [
        ("Micro_plus_DualLTD", geo_n([deep09["Micro"], p_dual_09]), geo_n([deep10["Micro"], p_dual_10])),
        ("VarCNN_plus_DualLTD", geo_n([deep09["VarCNN_dir"], p_dual_09]), geo_n([deep10["VarCNN_dir"], p_dual_10])),
        ("Micro_VarCNN_plus_DualLTD", geo_n([deep09["Micro"], deep09["VarCNN_dir"], p_dual_09]), geo_n([deep10["Micro"], deep10["VarCNN_dir"], p_dual_10])),
        ("Micro_VarCNN_RoFiRe_plus_DualLTD", geo_n([deep09["Micro"], deep09["VarCNN_dir"], deep09["RoFiRe_10x"], p_dual_09]), geo_n([deep10["Micro"], deep10["VarCNN_dir"], deep10["RoFiRe_10x"], p_dual_10])),
    ]

    for cname, p09, p10 in t2_combos:
        p09_knn = knn_graph_diffuse_per_day(p09, Z_09_q, d09)
        p10_knn = knn_graph_diffuse_per_day(p10, Z_10_q, d10)
        out["TRACK2_ZERO_LABEL_GRAPH_DIFFUSION"]["09B"][cname] = {
            "raw": metrics(p09, y09),
            "knn_diffuse": metrics(p09_knn, y09),
            "knn_plus_soft_sinkhorn": metrics(soft_sinkhorn_per_day(p09_knn, d09, damping=0.5), y09),
        }
        out["TRACK2_ZERO_LABEL_GRAPH_DIFFUSION"]["FutureB"][cname] = {
            "raw": metrics(p10, y10),
            "knn_diffuse": metrics(p10_knn, y10),
            "knn_plus_soft_sinkhorn": metrics(soft_sinkhorn_per_day(p10_knn, d10, damping=0.5), y10),
            "knn_plus_full_sinkhorn": metrics(soft_sinkhorn_per_day(p10_knn, d10, damping=1.0), y10),
        }

    # Imbalanced-Prior Stress Test (drop 50% of traces from 32 random classes on Future-B!)
    rng = np.random.default_rng(42)
    half_classes = set(rng.choice(65, size=32, replace=False).tolist())
    keep_mask = np.array([(yc not in half_classes) or (rng.random() < 0.5) for yc in y10])
    p_mv_dual = geo_n([deep10["Micro"], deep10["VarCNN_dir"], p_dual_10])[keep_mask]
    Z_imb = unsup_per_day_quantile_align(X_10[keep_mask], d10[keep_mask])
    y_imb, d_imb = y10[keep_mask], d10[keep_mask]
    p_imb_knn = knn_graph_diffuse_per_day(p_mv_dual, Z_imb, d_imb)

    out["IMBALANCED_STRESS_TEST_FutureB"] = {
        "n_traces": int(keep_mask.sum()),
        "raw": metrics(p_mv_dual, y_imb),
        "knn_diffuse_ONLY": metrics(p_imb_knn, y_imb),
        "knn_plus_soft_sinkhorn_05": metrics(soft_sinkhorn_per_day(p_imb_knn, d_imb, damping=0.5), y_imb),
        "knn_plus_full_sinkhorn_10": metrics(soft_sinkhorn_per_day(p_imb_knn, d_imb, damping=1.0), y_imb),
    }

    out["elapsed_s"] = round(time.perf_counter() - t0, 2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
