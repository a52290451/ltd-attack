#!/usr/bin/env python3
"""EXP-09 (SINGLE FROZEN CONFIRMATORY EVALUATION OF ENFOQUE 2 — LTD-CLUSTERMATCH):
Zero labels, zero retraining, zero tuning on Future-B!
Freezes the exact DEV-validated Enfoque 2 configurations from EXP-08:
  - E2_Baseline: LTD-Graph (2-step k-NN + Soft-Sinkhorn 0.5)
  - E2a: Iterative Target-Day Prototype EM (4 iters, tau=0.12, w_prior=0.50, Soft-Sinkhorn 0.5)
  - E2b: Spectral k-Means (K=65) + Hungarian Global Consensus + Soft-Sinkhorn 0.5
  - E2c: Combined Local k-NN Diffusion + Global Iterative Prototype EM + Soft-Sinkhorn 0.5
  - Also evaluates the 4-model deep ensemble (Micro + Var-CNN + Swallow + DualLTD) + E2a/E2c!
  - Plus Imbalanced-Prior Stress Test (50% drop on 32 random classes) on Future-B!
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
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import MiniBatchKMeans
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
    return {"top1": round(top1, 2), "macro_f1": round(mf1, 2), "top5": round(top5, 2), "mrr": round(mrr, 2), "ece": ece_15(p, y)}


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


def ltd_knn(P: np.ndarray, Z: np.ndarray, dates: np.ndarray, damping: float = 0.5) -> np.ndarray:
    out = np.zeros_like(P, dtype=np.float64)
    for d in np.unique(dates):
        m = dates == d
        Pd = np.clip(P[m], EPS, 1.0); Zd = Z[m].astype(np.float64); n = len(Pd)
        Zn = Zd / (np.linalg.norm(Zd, axis=1, keepdims=True) + 1e-12)
        Pn = np.sqrt(Pd); Pn /= np.linalg.norm(Pn, axis=1, keepdims=True) + 1e-12
        S = 0.5 * (Zn @ Zn.T) + 0.5 * (Pn @ Pn.T)
        np.fill_diagonal(S, -1.0)
        kk = min(12, n - 1)
        idx = np.argpartition(-S, kk, axis=1)[:, :kk]
        W = np.zeros((n, n)); rows = np.arange(n)[:, None]
        W[rows, idx] = np.maximum(S[rows, idx], 0.0) ** 3.0
        W = 0.5 * (W + W.T); W /= W.sum(axis=1, keepdims=True) + EPS
        F_cur = Pd ** 1.5; F_cur /= F_cur.sum(axis=1, keepdims=True) + EPS
        F_0 = F_cur.copy()
        for _ in range(2):
            F_cur = 0.45 * F_0 + 0.55 * (W @ F_cur)
            F_cur /= F_cur.sum(axis=1, keepdims=True) + EPS
        out[m] = soft_sinkhorn(F_cur, damping=damping)
    return out


def ltd_proto_em(P: np.ndarray, Z: np.ndarray, dates: np.ndarray, n_em: int = 4, tau_em: float = 0.12, w_prior: float = 0.50, damping: float = 0.5) -> np.ndarray:
    out = np.zeros_like(P, dtype=np.float64)
    for d in np.unique(dates):
        m = dates == d
        P0 = np.clip(P[m], EPS, 1.0); Zd = Z[m].astype(np.float64)
        Zn = Zd / (np.linalg.norm(Zd, axis=1, keepdims=True) + 1e-12)
        Pn = np.sqrt(P0); Pn /= np.linalg.norm(Pn, axis=1, keepdims=True) + 1e-12
        U = np.hstack([0.70 * Zn, 0.70 * Pn])
        U /= np.linalg.norm(U, axis=1, keepdims=True) + 1e-12
        Q = soft_sinkhorn(P0, damping=damping)
        for _ in range(n_em):
            R = Q ** 2.0
            R /= R.sum(axis=0, keepdims=True) + 1e-9
            C = R.T @ U
            C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-12
            sim = (U @ C.T) / tau_em
            sim -= sim.max(axis=1, keepdims=True)
            P_em = np.exp(sim); P_em /= P_em.sum(axis=1, keepdims=True) + EPS
            lp = w_prior * np.log(P0) + (1.0 - w_prior) * np.log(np.clip(P_em, EPS, 1.0))
            lp -= lp.max(axis=1, keepdims=True)
            Q = np.exp(lp); Q /= Q.sum(axis=1, keepdims=True) + EPS
            Q = soft_sinkhorn(Q, damping=damping)
        out[m] = Q
    return out


def ltd_em_plus_knn(P: np.ndarray, Z: np.ndarray, dates: np.ndarray, damping: float = 0.5) -> np.ndarray:
    return ltd_proto_em(ltd_knn(P, Z, dates, damping=damping), Z, dates, n_em=4, tau_em=0.12, w_prior=0.55, damping=damping)


def ltd_hungarian(P: np.ndarray, Z: np.ndarray, dates: np.ndarray, damping: float = 0.5) -> np.ndarray:
    out = np.zeros_like(P, dtype=np.float64)
    for d in np.unique(dates):
        m = dates == d
        P0 = np.clip(P[m], EPS, 1.0); Zd = Z[m].astype(np.float64)
        Zn = Zd / (np.linalg.norm(Zd, axis=1, keepdims=True) + 1e-12)
        Pn = np.sqrt(P0); Pn /= np.linalg.norm(Pn, axis=1, keepdims=True) + 1e-12
        U = np.hstack([0.65 * Zn, 0.75 * Pn]); U /= np.linalg.norm(U, axis=1, keepdims=True) + 1e-12
        km = MiniBatchKMeans(n_clusters=65, random_state=42, batch_size=512, n_init=5)
        cid = km.fit_predict(U)
        C_prob = np.zeros((65, 65))
        for k in range(65):
            mk = cid == k
            if mk.any(): C_prob[k] = P0[mk].mean(axis=0)
        row_ind, col_ind = linear_sum_assignment(-np.log(np.clip(C_prob, EPS, 1.0)))
        assign = np.zeros((65, 65)) + 1e-3
        assign[row_ind, col_ind] = 1.0; assign /= assign.sum(axis=1, keepdims=True)
        lp = 0.60 * np.log(P0) + 0.25 * np.log(np.clip(C_prob[cid], EPS, 1.0)) + 0.15 * np.log(np.clip(assign[cid], EPS, 1.0))
        lp -= lp.max(axis=1, keepdims=True)
        Q = np.exp(lp); Q /= Q.sum(axis=1, keepdims=True) + EPS
        out[m] = soft_sinkhorn(Q, damping=damping)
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
        h = self.in_proj(x); h = h + self.block1(h)
        return self.scale * (F.normalize(self.emb(h), dim=-1) @ F.normalize(self.weight, dim=-1).T)


def fit_and_pred_mlp(X_tr, y_tr, X_10, epochs=30, seed=42):
    torch.manual_seed(seed); np.random.seed(seed)
    Xt = torch.from_numpy(X_tr).float(); yt = torch.from_numpy(y_tr).long()
    model = SimpleCosineMLP(X_tr.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n = len(y_tr); model.train()
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, 512):
            idx = perm[i : i + 512]
            loss = F.cross_entropy(model(Xt[idx].to(DEVICE)), yt[idx].to(DEVICE), label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    model.eval()
    out = []
    with torch.no_grad():
        Xtt = torch.from_numpy(X_10).float()
        for i in range(0, len(X_10), 1024):
            out.append(F.softmax(model(Xtt[i : i + 1024].to(DEVICE)), dim=-1).cpu().numpy())
    return np.vstack(out).astype(np.float64)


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

    X_10 = np.nan_to_num(fut_idx.loc[z10["pcap_uid"].astype(str), all311].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    y10 = z10["y_true"].astype(int)
    dkey = next((k for k in z10.files if "date" in k.lower()), None)
    d10 = z10[dkey].astype(str) if dkey else fut_idx.loc[z10["pcap_uid"].astype(str), next(c for c in fut.columns if "date" in c.lower())].astype(str).to_numpy()

    deep10 = {"Micro": z10["micro_probs"].astype(np.float64)}
    for sname, sdir in SOTA_DIRS.items():
        sz = np.load(f"/data/datasets_brayan/ltd-sota-2026/artifacts/sota/{sdir}/evaluation/10B_DEV_FROZEN/scores_sota_aligned.npz", allow_pickle=True)
        deep10[sname] = sz[[k for k in sz.keys() if "prob" in k.lower()][0]].astype(np.float64)

    # Fit frozen Dual-View LTD strictly on Historical DEV
    c_t1 = xgb.XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.80, colsample_bytree=0.20, colsample_bylevel=0.60, reg_lambda=5.0, random_state=42, tree_method="hist", n_jobs=8, eval_metric="mlogloss")
    c_t1.fit(X_dev, y_dev)
    c_t4 = HistGradientBoostingClassifier(max_iter=200, max_depth=6, learning_rate=0.06, l2_regularization=5.0, max_features=0.30, random_state=42)
    c_t4.fit(X_dev, y_dev)
    pt14_10 = geo_n([c_t1.predict_proba(X_10).astype(np.float64), c_t4.predict_proba(X_10).astype(np.float64)])

    Z_dev_q = unsup_day_qalign(X_dev, d_dev)
    Z_10_q = unsup_day_qalign(X_10, d10)
    pmlp_10 = fit_and_pred_mlp(Z_dev_q, y_dev, Z_10_q, epochs=30, seed=42)
    c_xq = xgb.XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.80, colsample_bytree=0.25, reg_lambda=4.0, random_state=42, tree_method="hist", n_jobs=8, eval_metric="mlogloss")
    c_xq.fit(Z_dev_q, y_dev)
    p_dual_10 = geo_n([pt14_10, geo_n([c_xq.predict_proba(Z_10_q).astype(np.float64), pmlp_10])])

    combos = {
        "Micro_plus_DualLTD": geo_n([deep10["Micro"], p_dual_10]),
        "Swallow_plus_DualLTD": geo_n([deep10["Swallow_v2"], p_dual_10]),
        "Micro_VarCNN_plus_DualLTD": geo_n([deep10["Micro"], deep10["VarCNN_dir"], p_dual_10]),
        "Micro_VarCNN_Swallow_plus_DualLTD": geo_n([deep10["Micro"], deep10["VarCNN_dir"], deep10["Swallow_v2"], p_dual_10]),
    }

    out = {"FutureB_Enfoque2_Confirmatory": {}}
    for cname, p10 in combos.items():
        out["FutureB_Enfoque2_Confirmatory"][cname] = {
            "raw": metrics(p10, y10),
            "E2_kNN_Graph": metrics(ltd_knn(p10, Z_10_q, d10, damping=0.5), y10),
            "E2a_Iterative_Proto_EM": metrics(ltd_proto_em(p10, Z_10_q, d10, damping=0.5), y10),
            "E2b_Spectral_Hungarian": metrics(ltd_hungarian(p10, Z_10_q, d10, damping=0.5), y10),
            "E2c_EM_plus_kNN": metrics(ltd_em_plus_knn(p10, Z_10_q, d10, damping=0.5), y10),
        }

    # Imbalanced-Prior Stress Test on strongest combo
    rng = np.random.default_rng(42)
    half_classes = set(rng.choice(65, size=32, replace=False).tolist())
    keep_mask = np.array([(yc not in half_classes) or (rng.random() < 0.5) for yc in y10])
    p_best_imb = combos["Micro_VarCNN_Swallow_plus_DualLTD"][keep_mask]
    Z_imb = unsup_day_qalign(X_10[keep_mask], d10[keep_mask])
    y_imb, d_imb = y10[keep_mask], d10[keep_mask]
    out["Imbalanced_StressTest_FutureB"] = {
        "raw": metrics(p_best_imb, y_imb),
        "E2_kNN_Graph": metrics(ltd_knn(p_best_imb, Z_imb, d_imb, damping=0.5), y_imb),
        "E2a_Iterative_Proto_EM": metrics(ltd_proto_em(p_best_imb, Z_imb, d_imb, damping=0.5), y_imb),
        "E2c_EM_plus_kNN": metrics(ltd_em_plus_knn(p_best_imb, Z_imb, d_imb, damping=0.5), y_imb),
    }

    out["elapsed_s"] = round(time.perf_counter() - t0, 2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
