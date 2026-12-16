#!/usr/bin/env python3
"""EXP-03 (SINGLE FROZEN CONFIRMATORY EVALUATION — ZERO TUNING ON FUTURE-B):
Freezes the exact DEV-selected LTD v2 branch from EXP-01 & EXP-02:
  - LTD-DIDA(lam_drift=50.0, n_comp=64) fitted strictly on 57,916 Historical DEV traces
  - LTD-CosineMLP(beta_day=0.5, epochs=35, seed=42) on [QuantileNormal(All-311), DIDA-64]
  - LTD-XGB-DIDA(n_estimators=250, max_depth=6, lr=0.06, colsample=0.5) on [All-311, DIDA-64]
  - LTD-v2 Macro = 50/50 geometric fusion(LTD-XGB-DIDA, LTD-CosineMLP)

Evaluates ONCE frozen on 09B and Future-B:
  1. Standalone LTD-CosineMLP, LTD-XGB-DIDA, and LTD-v2 Macro vs XGB-All311 & XGB-BASE128
  2. Plug-in 50/50 fusion with ALL 8 deep models (Micro + 7 SOTA) vs previous champions
  3. 3-way fusion (Micro + Var-CNN + LTD-v2) + daily exact sign test + 15-bin ECE + hubness!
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
from scipy import linalg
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
    hub_ratio = float(counts.max() / (len(y) / 65.0))
    return {
        "top1": round(top1, 2),
        "macro_f1": round(mf1, 2),
        "top5": round(top5, 2),
        "mrr": round(mrr, 2),
        "ece": ece_15(p, y),
        "max_hub_ratio": round(hub_ratio, 2),
    }


def exact_sign_p(pos: int, n: int) -> float:
    k = min(pos, n - pos)
    return round(min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)), 6)


def fit_dida(X_tr: np.ndarray, y_tr: np.ndarray, dates_tr: np.ndarray, lam_drift: float = 50.0, reg: float = 1e-2, n_comp: int = 64):
    qt = QuantileTransformer(n_quantiles=500, output_distribution="normal", random_state=42)
    Z = qt.fit_transform(np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0)).astype(np.float64)
    sc = StandardScaler()
    Z = sc.fit_transform(Z)
    n, d = Z.shape
    mu_g = Z.mean(axis=0)
    SB = np.zeros((d, d)); SW = np.zeros((d, d)); SD = np.zeros((d, d))
    for c in range(65):
        mc = y_tr == c
        Zc, dc = Z[mc], dates_tr[mc]
        if len(Zc) < 2:
            continue
        mu_c = Zc.mean(axis=0)
        db = (mu_c - mu_g)[:, None]
        SB += len(Zc) * (db @ db.T)
        for day in np.unique(dc):
            Zcd = Zc[dc == day]
            if len(Zcd) == 0:
                continue
            mu_cd = Zcd.mean(axis=0)
            dd = (mu_cd - mu_c)[:, None]
            SD += len(Zcd) * (dd @ dd.T)
            if len(Zcd) > 1:
                R = Zcd - mu_cd
                SW += R.T @ R
    SB /= n; SW /= n; SD /= n
    eigvals, eigvecs = linalg.eigh(SB + 1e-6 * np.eye(d), SW + lam_drift * SD + reg * np.eye(d))
    W = eigvecs[:, np.argsort(eigvals)[::-1][:n_comp]]
    P_tr = Z @ W
    proto_unit = np.zeros((65, n_comp))
    for c in range(65):
        mu_c = P_tr[y_tr == c].mean(axis=0)
        proto_unit[c] = mu_c / (np.linalg.norm(mu_c) + 1e-12)
    return {"qt": qt, "sc": sc, "W": W, "proto_unit": proto_unit}


def transform_dida(m: dict, X: np.ndarray):
    Z = m["sc"].transform(m["qt"].transform(np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)).astype(np.float64))
    P = Z @ m["W"]
    P_u = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-12)
    lc = (P_u @ m["proto_unit"].T) / 0.08
    lc -= lc.max(axis=1, keepdims=True)
    ec = np.exp(lc)
    return Z.astype(np.float32), P.astype(np.float32), ec / ec.sum(axis=1, keepdims=True)


class LTDCosineMLP(nn.Module):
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
        return self.scale * (z @ w.T), z


def fit_and_predict_mlp(X_tr, y_tr, dates_tr, X_09, X_10, beta_day=0.5, epochs=35, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    uniq_days = {d: i for i, d in enumerate(sorted(set(dates_tr)))}
    d_t = torch.from_numpy(np.array([uniq_days[d] for d in dates_tr], dtype=np.int64))
    X_t = torch.from_numpy(X_tr).float()
    y_t = torch.from_numpy(y_tr).long()
    model = LTDCosineMLP(X_tr.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n = len(y_tr)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, 512):
            idx = perm[i : i + 512]
            xb, yb, db = X_t[idx].to(DEVICE), y_t[idx].to(DEVICE), d_t[idx].to(DEVICE)
            logits, z = model(xb)
            loss = F.cross_entropy(logits, yb, label_smoothing=0.05)
            if beta_day > 0.0:
                terms = []
                for c in torch.unique(yb):
                    mc = yb == c
                    if mc.sum() < 4:
                        continue
                    zc, dc = z[mc], db[mc]
                    ud = torch.unique(dc)
                    if len(ud) < 2:
                        continue
                    mu_c = zc.mean(dim=0, keepdim=True)
                    dmeans = torch.stack([zc[dc == dd].mean(dim=0) for dd in ud])
                    terms.append(((dmeans - mu_c) ** 2).sum(dim=-1).mean())
                if terms:
                    loss = loss + beta_day * torch.stack(terms).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    model.eval()
    def pred(X):
        out = []
        with torch.no_grad():
            Xt = torch.from_numpy(X).float()
            for i in range(0, len(X), 1024):
                lg, _ = model(Xt[i : i + 1024].to(DEVICE))
                out.append(F.softmax(lg, dim=-1).cpu().numpy())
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
    X_dev = hist_idx.loc[dev_uids, all311].to_numpy(dtype=np.float32)
    y_dev = np.array([sitelbl_to_cls[uid_to_sitelbl[u]] for u in dev_uids], dtype=int)
    d_dev = np.array([uid_to_date[u] for u in dev_uids])

    X_09 = hist_idx.loc[z09["pcap_uid"].astype(str), all311].to_numpy(dtype=np.float32)
    X_10 = fut_idx.loc[z10["pcap_uid"].astype(str), all311].to_numpy(dtype=np.float32)
    y09, y10 = z09["y_true"].astype(int), z10["y_true"].astype(int)

    # Fit frozen DEV-only LTD v2 components
    dida = fit_dida(X_dev, y_dev, d_dev, lam_drift=50.0)
    Z_dev, P_dev, _ = transform_dida(dida, X_dev)
    Z_09, P_09, p_cos_09 = transform_dida(dida, X_09)
    Z_10, P_10, p_cos_10 = transform_dida(dida, X_10)

    # 1. LTD-CosineMLP (beta=0.5)
    p_mlp_09, p_mlp_10 = fit_and_predict_mlp(
        np.hstack([Z_dev, P_dev]), y_dev, d_dev,
        np.hstack([Z_09, P_09]), np.hstack([Z_10, P_10]),
        beta_day=0.5, epochs=35, seed=42
    )

    # 2. LTD-XGB-DIDA (n=250, depth=6, col=0.5)
    clf_xgb = xgb.XGBClassifier(
        n_estimators=250, max_depth=6, learning_rate=0.06, min_child_weight=1,
        subsample=0.80, colsample_bytree=0.50, reg_lambda=1.0, random_state=42,
        tree_method="hist", n_jobs=8, eval_metric="mlogloss",
    )
    clf_xgb.fit(np.hstack([X_dev, P_dev]), y_dev)
    p_xgb_09 = clf_xgb.predict_proba(np.hstack([X_09, P_09])).astype(np.float64)
    p_xgb_10 = clf_xgb.predict_proba(np.hstack([X_10, P_10])).astype(np.float64)

    # 3. LTD-v2 Macro (50/50 geometric fusion of LTD-XGB-DIDA + LTD-CosineMLP)
    p_ltdv2_09 = geo_n([p_xgb_09, p_mlp_09])
    p_ltdv2_10 = geo_n([p_xgb_10, p_mlp_10])

    # Load all 8 deep models
    deep09 = {"Micro": z09["micro_probs"].astype(np.float64)}
    deep10 = {"Micro": z10["micro_probs"].astype(np.float64)}
    for sname, sdir in SOTA_DIRS.items():
        for cname, z, target in [("09B", z09, deep09), ("10B_DEV_FROZEN", z10, deep10)]:
            sz = np.load(f"/data/datasets_brayan/ltd-sota-2026/artifacts/sota/{sdir}/evaluation/{cname}/scores_sota_aligned.npz", allow_pickle=True)
            pkey = [k for k in sz.keys() if "prob" in k.lower()][0]
            ukey = [k for k in sz.keys() if "uid" in k.lower()][0]
            assert np.array_equal(z["pcap_uid"], sz[ukey])
            target[sname] = sz[pkey].astype(np.float64)

    out = {
        "device": str(DEVICE),
        "standalone": {
            "09B": {
                "LTD_DIDA_cos": metrics(p_cos_09, y09),
                "LTD_CosineMLP_beta05": metrics(p_mlp_09, y09),
                "LTD_XGB_DIDA50": metrics(p_xgb_09, y09),
                "LTD_v2_Macro": metrics(p_ltdv2_09, y09),
            },
            "FutureB": {
                "LTD_DIDA_cos": metrics(p_cos_10, y10),
                "LTD_CosineMLP_beta05": metrics(p_mlp_10, y10),
                "LTD_XGB_DIDA50": metrics(p_xgb_10, y10),
                "LTD_v2_Macro": metrics(p_ltdv2_10, y10),
            },
        },
        "plugin_all8_FutureB": {},
        "plugin_all8_09B": {},
    }

    for m in deep09:
        out["plugin_all8_09B"][m] = {
            "plus_LTD_CosineMLP": metrics(geo_n([deep09[m], p_mlp_09]), y09),
            "plus_LTD_v2_Macro": metrics(geo_n([deep09[m], p_ltdv2_09]), y09),
        }
        out["plugin_all8_FutureB"][m] = {
            "base": metrics(deep10[m], y10),
            "plus_LTD_CosineMLP": metrics(geo_n([deep10[m], p_mlp_10]), y10),
            "plus_LTD_XGB_DIDA50": metrics(geo_n([deep10[m], p_xgb_10]), y10),
            "plus_LTD_v2_Macro": metrics(geo_n([deep10[m], p_ltdv2_10]), y10),
        }

    # 3-way peak: Micro + Var-CNN + LTD-v2 (and + LTD-CosineMLP)
    p3_09 = geo_n([deep09["Micro"], deep09["VarCNN_dir"], p_ltdv2_09])
    p3_10 = geo_n([deep10["Micro"], deep10["VarCNN_dir"], p_ltdv2_10])
    p3_mlp_10 = geo_n([deep10["Micro"], deep10["VarCNN_dir"], p_mlp_10])
    p2_mv_10 = geo_n([deep10["Micro"], deep10["VarCNN_dir"]])

    dkey = next((k for k in z10.files if "date" in k.lower()), None)
    if dkey is not None:
        dates10 = z10[dkey].astype(str)
    else:
        fcol = next(c for c in fut.columns if "date" in c.lower())
        dates10 = fut_idx.loc[z10["pcap_uid"].astype(str), fcol].astype(str).to_numpy()
    uniq_days = sorted(set(dates10))
    c2 = (p2_mv_10.argmax(1) == y10).astype(float)
    c3 = (p3_10.argmax(1) == y10).astype(float)
    pos_days = sum(1 for d in uniq_days if c3[dates10 == d].mean() > c2[dates10 == d].mean())

    out["three_way_peak"] = {
        "09B_Micro_VarCNN_LTDv2": metrics(p3_09, y09),
        "FutureB_Micro_VarCNN_base": metrics(p2_mv_10, y10),
        "FutureB_Micro_VarCNN_LTD_CosineMLP": metrics(p3_mlp_10, y10),
        "FutureB_Micro_VarCNN_LTDv2": metrics(p3_10, y10),
        "gain_over_2deep_pp": round(float((c3.mean() - c2.mean()) * 100.0), 2),
        "pos_days": pos_days,
        "n_days": len(uniq_days),
        "exact_sign_p": exact_sign_p(pos_days, len(uniq_days)),
    }
    out["elapsed_s"] = round(time.perf_counter() - t0, 2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
