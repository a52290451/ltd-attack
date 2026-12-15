#!/usr/bin/env python3
"""EXP-07 (UNIVERSAL PLUG-IN VALIDATION + WINDOW-SIZE SENSITIVITY FOR LTD-GRAPH):
Validates our breakthrough zero-label LTD-Graph module (DualLTD + Same-Day k-NN Graph
Diffusion + Soft-Sinkhorn damping=0.5) across:
  1. ALL 8 deep WF models (Micro + 7 SOTA) on 09B and Future-B with exact daily sign-test p-values!
  2. Window-size sensitivity on Future-B (random-order chunks of W in {100, 250, 500, full-day})
     proving operational viability even on small unlabeled traffic windows!
  3. Per-site Rank 2-5 conversion audit: how many of the Rank 2-5 errors were converted to Top-1!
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


def exact_sign_p(pos: int, n: int) -> float:
    k = min(pos, n - pos)
    return round(min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)), 6)


def unsup_group_quantile_align(X: np.ndarray, groups: np.ndarray) -> np.ndarray:
    Xc = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    Z = np.zeros_like(Xc, dtype=np.float32)
    for g in np.unique(groups):
        m = groups == g
        nq = min(300, max(20, int(m.sum()) // 2))
        qt = QuantileTransformer(n_quantiles=nq, output_distribution="normal", random_state=42)
        Z[m] = qt.fit_transform(Xc[m]).astype(np.float32)
    return Z


def ltd_graph_block(P: np.ndarray, Z_feat: np.ndarray, groups: np.ndarray, k: int = 12, alpha_diff: float = 0.55, n_steps: int = 2, sharpen: float = 1.5, damping: float = 0.5) -> np.ndarray:
    out = np.zeros_like(P, dtype=np.float64)
    for g in np.unique(groups):
        m = groups == g
        Pd = np.clip(P[m], EPS, 1.0)
        Zd = Z_feat[m].astype(np.float64)
        n = len(Pd)
        Zn = Zd / (np.linalg.norm(Zd, axis=1, keepdims=True) + 1e-12)
        Pn = np.sqrt(Pd)
        Pn /= np.linalg.norm(Pn, axis=1, keepdims=True) + 1e-12
        S = 0.5 * (Zn @ Zn.T) + 0.5 * (Pn @ Pn.T)
        np.fill_diagonal(S, -1.0)
        kk = min(k, max(1, n - 1))
        idx = np.argpartition(-S, kk, axis=1)[:, :kk]
        W = np.zeros((n, n), dtype=np.float64)
        rows = np.arange(n)[:, None]
        W[rows, idx] = np.maximum(S[rows, idx], 0.0) ** 3.0
        W = 0.5 * (W + W.T)
        W /= W.sum(axis=1, keepdims=True) + EPS

        F_cur = Pd ** sharpen
        F_cur /= F_cur.sum(axis=1, keepdims=True) + EPS
        F_0 = F_cur.copy()
        for _ in range(n_steps):
            F_cur = (1.0 - alpha_diff) * F_0 + alpha_diff * (W @ F_cur)
            F_cur /= F_cur.sum(axis=1, keepdims=True) + EPS

        # KL-relaxed Soft Sinkhorn
        if damping > 0.0:
            Q = np.clip(F_cur, EPS, 1.0)
            for _ in range(10):
                Q /= Q.sum(axis=1, keepdims=True) + EPS
                marg = Q.mean(axis=0, keepdims=True) * 65.0
                Q /= (np.clip(marg, 1e-3, 1e3) ** damping)
            Q /= Q.sum(axis=1, keepdims=True) + EPS
            F_cur = Q
        out[m] = F_cur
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

    # Fit frozen Dual-View LTD (T4_HistGB + T1_XGB raw + QAlign XGB + QAlign CosineMLP)
    c_t1 = xgb.XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.80, colsample_bytree=0.20, colsample_bylevel=0.60, reg_lambda=5.0, random_state=42, tree_method="hist", n_jobs=8, eval_metric="mlogloss")
    c_t1.fit(X_dev, y_dev)
    c_t4 = HistGradientBoostingClassifier(max_iter=200, max_depth=6, learning_rate=0.06, l2_regularization=5.0, max_features=0.30, random_state=42)
    c_t4.fit(X_dev, y_dev)
    pt14_09 = geo_n([c_t1.predict_proba(X_09).astype(np.float64), c_t4.predict_proba(X_09).astype(np.float64)])
    pt14_10 = geo_n([c_t1.predict_proba(X_10).astype(np.float64), c_t4.predict_proba(X_10).astype(np.float64)])

    Z_dev_q = unsup_group_quantile_align(X_dev, d_dev)
    Z_09_q = unsup_group_quantile_align(X_09, d09)
    Z_10_q = unsup_group_quantile_align(X_10, d10)

    pmlp_09, pmlp_10 = fit_and_pred_mlp(Z_dev_q, y_dev, Z_09_q, Z_10_q, epochs=30, seed=42)
    c_xq = xgb.XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.80, colsample_bytree=0.25, reg_lambda=4.0, random_state=42, tree_method="hist", n_jobs=8, eval_metric="mlogloss")
    c_xq.fit(Z_dev_q, y_dev)
    p_dual_09 = geo_n([pt14_09, geo_n([c_xq.predict_proba(Z_09_q).astype(np.float64), pmlp_09])])
    p_dual_10 = geo_n([pt14_10, geo_n([c_xq.predict_proba(Z_10_q).astype(np.float64), pmlp_10])])

    # 1. Universal All-8 Plug-In Validation (09B and Future-B) + exact daily sign test!
    univ_09, univ_10 = {}, {}
    uniq_d09, uniq_d10 = sorted(set(d09)), sorted(set(d10))
    for m in deep09:
        p09_raw = deep09[m]
        p09_lg = ltd_graph_block(geo_n([p09_raw, p_dual_09]), Z_09_q, d09, damping=0.5)
        pos09 = sum(1 for d in uniq_d09 if (p09_lg[d09 == d].argmax(1) == y09[d09 == d]).mean() > (p09_raw[d09 == d].argmax(1) == y09[d09 == d]).mean())
        m09_b, m09_lg = metrics(p09_raw, y09), metrics(p09_lg, y09)
        univ_09[m] = {"base": m09_b, "ltd_graph": m09_lg, "gain_pp": round(m09_lg["top1"] - m09_b["top1"], 2), "pos_days": pos09, "n_days": len(uniq_d09), "exact_p": exact_sign_p(pos09, len(uniq_d09))}

        p10_raw = deep10[m]
        p10_lg = ltd_graph_block(geo_n([p10_raw, p_dual_10]), Z_10_q, d10, damping=0.5)
        pos10 = sum(1 for d in uniq_d10 if (p10_lg[d10 == d].argmax(1) == y10[d10 == d]).mean() > (p10_raw[d10 == d].argmax(1) == y10[d10 == d]).mean())
        m10_b, m10_lg = metrics(p10_raw, y10), metrics(p10_lg, y10)
        univ_10[m] = {"base": m10_b, "ltd_graph": m10_lg, "gain_pp": round(m10_lg["top1"] - m10_b["top1"], 2), "pos_days": pos10, "n_days": len(uniq_d10), "exact_p": exact_sign_p(pos10, len(uniq_d10))}

    # 2. Rank 2-5 Conversion Audit on Future-B (Micro alone -> Micro+LTD-Graph, and Micro+VarCNN -> +LTD-Graph)
    def rank_conversion(p_before, p_after, y):
        ord_b = np.argsort(-p_before, axis=1)
        rb = np.argmax(ord_b == y[:, None], axis=1) + 1
        ca = p_after.argmax(1) == y
        cb = rb == 1
        r25 = (rb >= 2) & (rb <= 5)
        rgt5 = rb > 5
        return {
            "before_top1_n": int(cb.sum()),
            "after_top1_n": int(ca.sum()),
            "net_rescued_n": int(ca.sum() - cb.sum()),
            "rank2_5_total": int(r25.sum()),
            "rank2_5_promoted_to_top1": int((r25 & ca).sum()),
            "rank2_5_conversion_pct": round(float((r25 & ca).sum() / max(r25.sum(), 1) * 100.0), 2),
            "beyond_top5_promoted_to_top1": int((rgt5 & ca).sum()),
            "top1_harmed": int((cb & ~ca).sum()),
            "rescue_harm_ratio": round(float(((~cb) & ca).sum() / max((cb & ~ca).sum(), 1)), 2),
        }

    p_m_lg = ltd_graph_block(geo_n([deep10["Micro"], p_dual_10]), Z_10_q, d10, damping=0.5)
    p_mv_base = geo_n([deep10["Micro"], deep10["VarCNN_dir"]])
    p_mv_lg = ltd_graph_block(geo_n([deep10["Micro"], deep10["VarCNN_dir"], p_dual_10]), Z_10_q, d10, damping=0.5)

    # 3. Operational Window-Size Sensitivity (random within-day stream chunks of W=100, 250, 500, full-day)
    rng = np.random.default_rng(42)
    win_sens = {}
    p_mv_dual_raw = geo_n([deep10["Micro"], deep10["VarCNN_dir"], p_dual_10])
    for W in [100, 250, 500, 1200]:
        chunk_ids = np.zeros(len(y10), dtype=int)
        cid = 0
        for d in uniq_d10:
            idxs = np.where(d10 == d)[0]
            rng.shuffle(idxs)
            for start in range(0, len(idxs), W):
                chunk_ids[idxs[start : start + W]] = cid
                cid += 1
        p_w = ltd_graph_block(p_mv_dual_raw, Z_10_q, chunk_ids, damping=0.5)
        win_sens[f"W_{W}"] = metrics(p_w, y10)

    out = {
        "universal_8_models_09B": univ_09,
        "universal_8_models_FutureB": univ_10,
        "rank2_5_conversion_FutureB": {
            "Micro_to_Micro_LTDGraph": rank_conversion(deep10["Micro"], p_m_lg, y10),
            "MicroVarCNN_to_MicroVarCNN_LTDGraph": rank_conversion(p_mv_base, p_mv_lg, y10),
        },
        "window_size_sensitivity_FutureB_MicroVarCNN_LTDGraph": win_sens,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
