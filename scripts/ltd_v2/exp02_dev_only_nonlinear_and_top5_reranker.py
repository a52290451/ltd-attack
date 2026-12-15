#!/usr/bin/env python3
"""EXP-02 (100% HISTORICAL DEV-ONLY — ZERO READS OF FUTURE-B):
Tests three genuinely novel, principled LTD v2 mechanisms strictly on Historical DEV + 09B:
  M1: LTD-Cosine-MLP with Inter-Day Longitudinal Variance Penalty (LTD-DayReg):
      Smooth neural tabular model on Quantile-Normal(All-311) + DIDA-64(lam=50),
      unit-norm cosine classifier head (anti-hubness!), trained with CE + beta * Var_interday(z).
  M2: LTD-XGB-DIDA(lam=50) (n=250, depth=6, col=0.5) + LTD-ExtraTrees / HistGB diversity.
  M3: LTD-Pairwise-DIDA Top-5 Tournament Reranker (closed-form pairwise drift-invariant
      Fisher discriminant among ONLY the Top-5 finalists of Micro+XGB, using per-pair
      within-day + lam * inter-day drift variance!).

Evaluated strictly on:
  1. DEV_GAP_14D (EARLY -> LATE, 14-day temporal gap)
  2. DEV_FOLD_B (EARLY+MIDDLE -> LATE, paired with frozen Micro 08B)
  3. INTERNAL_09B (Full DEV -> 09B, paired with frozen Micro 09B)
"""

from __future__ import annotations

import json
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
    hub_ratio = float(counts.max() / (len(y) / 65.0))
    return {
        "top1": round(top1, 2),
        "macro_f1": round(mf1, 2),
        "top5": round(top5, 2),
        "max_hub_ratio": round(hub_ratio, 2),
    }


def fit_dida(X_tr: np.ndarray, y_tr: np.ndarray, dates_tr: np.ndarray, lam_drift: float = 50.0, reg: float = 1e-2, n_comp: int = 64):
    qt = QuantileTransformer(n_quantiles=500, output_distribution="normal", random_state=42)
    Z = qt.fit_transform(np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0)).astype(np.float64)
    sc = StandardScaler()
    Z = sc.fit_transform(Z)

    n, d = Z.shape
    mu_g = Z.mean(axis=0)
    SB = np.zeros((d, d), dtype=np.float64)
    SW = np.zeros((d, d), dtype=np.float64)
    SD = np.zeros((d, d), dtype=np.float64)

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

    # Per-site stats in DIDA space for pairwise tournament reranking
    mu_site = np.zeros((65, n_comp), dtype=np.float64)
    var_w_site = np.ones((65, n_comp), dtype=np.float64)
    var_d_site = np.zeros((65, n_comp), dtype=np.float64)
    proto_unit = np.zeros((65, n_comp), dtype=np.float64)

    for c in range(65):
        mc = y_tr == c
        Pc, dc = P_tr[mc], dates_tr[mc]
        mu_c = Pc.mean(axis=0)
        mu_site[c] = mu_c
        proto_unit[c] = mu_c / (np.linalg.norm(mu_c) + 1e-12)
        wa = np.zeros(n_comp); da = np.zeros(n_comp)
        for day in np.unique(dc):
            Pcd = Pc[dc == day]
            mu_cd = Pcd.mean(axis=0)
            da += len(Pcd) * ((mu_cd - mu_c) ** 2)
            if len(Pcd) > 1:
                wa += ((Pcd - mu_cd) ** 2).sum(axis=0)
        var_w_site[c] = wa / max(len(Pc), 1)
        var_d_site[c] = da / max(len(Pc), 1)

    return {
        "qt": qt, "sc": sc, "W": W,
        "mu_site": mu_site, "proto_unit": proto_unit,
        "var_w_site": var_w_site, "var_d_site": var_d_site,
    }


def transform_dida(m: dict, X: np.ndarray):
    Z = m["sc"].transform(m["qt"].transform(np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)).astype(np.float64))
    P = Z @ m["W"]
    P_u = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-12)
    lc = (P_u @ m["proto_unit"].T) / 0.08
    lc -= lc.max(axis=1, keepdims=True)
    ec = np.exp(lc)
    p_cos = ec / ec.sum(axis=1, keepdims=True)
    return Z.astype(np.float32), P.astype(np.float32), p_cos


class LTDCosineMLP(nn.Module):
    """Smooth residual MLP with unit-norm cosine classifier head (zero hubness)."""
    def __init__(self, in_dim: int, hid: int = 384, emb_dim: int = 192, n_cls: int = 65):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hid),
            nn.LayerNorm(hid),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.block1 = nn.Sequential(
            nn.Linear(hid, hid),
            nn.LayerNorm(hid),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(hid, hid),
            nn.LayerNorm(hid),
        )
        self.emb = nn.Sequential(
            nn.GELU(),
            nn.Linear(hid, emb_dim),
            nn.LayerNorm(emb_dim),
        )
        self.weight = nn.Parameter(torch.randn(n_cls, emb_dim) * 0.05)
        self.scale = nn.Parameter(torch.tensor(16.0))

    def forward(self, x):
        h = self.in_proj(x)
        h = h + self.block1(h)
        z = F.normalize(self.emb(h), dim=-1)
        w = F.normalize(self.weight, dim=-1)
        logits = self.scale * (z @ w.T)
        return logits, z


def fit_ltd_cosine_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    dates_tr: np.ndarray,
    X_te: np.ndarray,
    beta_day: float = 0.5,
    epochs: int = 35,
    batch_size: int = 512,
    seed: int = 42,
) -> np.ndarray:
    torch.manual_seed(seed)
    np.random.seed(seed)
    uniq_days = {d: i for i, d in enumerate(sorted(set(dates_tr)))}
    d_idx = np.array([uniq_days[d] for d in dates_tr], dtype=np.int64)

    X_t = torch.from_numpy(X_tr).float()
    y_t = torch.from_numpy(y_tr).long()
    d_t = torch.from_numpy(d_idx).long()

    model = LTDCosineMLP(X_tr.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    n = len(y_tr)
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            xb = X_t[idx].to(DEVICE)
            yb = y_t[idx].to(DEVICE)
            db = d_t[idx].to(DEVICE)
            logits, z = model(xb)
            loss_ce = F.cross_entropy(logits, yb, label_smoothing=0.05)

            # Inter-Day Longitudinal Invariance Penalty (LTD-DayReg):
            # Penalize distance between each sample's embedding and its class mean across OTHER days!
            loss_day = torch.tensor(0.0, device=DEVICE)
            if beta_day > 0.0:
                # Compute per-class mean in batch and per-(class,day) mean; penalize inter-day scatter
                day_terms = []
                for c in torch.unique(yb):
                    mc = yb == c
                    if mc.sum() < 4:
                        continue
                    zc = z[mc]
                    dc = db[mc]
                    ud = torch.unique(dc)
                    if len(ud) < 2:
                        continue
                    mu_c = zc.mean(dim=0, keepdim=True)
                    day_means = torch.stack([zc[dc == dd].mean(dim=0) for dd in ud])
                    day_terms.append(((day_means - mu_c) ** 2).sum(dim=-1).mean())
                if day_terms:
                    loss_day = torch.stack(day_terms).mean()

            loss = loss_ce + beta_day * loss_day
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    probs = []
    with torch.no_grad():
        X_te_t = torch.from_numpy(X_te).float()
        for i in range(0, len(X_te), 1024):
            logits, _ = model(X_te_t[i : i + 1024].to(DEVICE))
            probs.append(F.softmax(logits, dim=-1).cpu().numpy())
    return np.vstack(probs).astype(np.float64)


def top5_pairwise_dida_rerank(
    p_base: np.ndarray,
    P_te: np.ndarray,
    dida_m: dict,
    lam_pair: float = 10.0,
    gamma: float = 0.25,
) -> np.ndarray:
    """Closed-form pairwise drift-invariant Fisher tournament ONLY among Top-5 candidates!
    For each query i with Top-5 finalists C = {c1..c5}:
      For every pair (a, b) in C, compute the 1-D drift-invariant Fisher margin between a and b
      using diagonal per-pair variance v_{ab} = 0.5*(vw_a + vw_b) + lam_pair * 0.5*(vd_a + vd_b) + 0.15.
      Sum pairwise win probabilities to get a tournament score for each finalist, then combine
      in log-space with p_base ONLY within the Top-5! (Preserves Top-5 recall 100%!)
    """
    mu = dida_m["mu_site"]       # (65, 64)
    vw = dida_m["var_w_site"]    # (65, 64)
    vd = dida_m["var_d_site"]    # (65, 64)
    N = len(p_base)
    p_out = p_base.copy()
    top5_idx = np.argsort(-p_base, axis=1)[:, :5]  # (N, 5)

    for i in range(N):
        cand = top5_idx[i]  # 5 class indices
        x = P_te[i]         # (64,)
        t_scores = np.zeros(5, dtype=np.float64)
        for a_i in range(5):
            ca = cand[a_i]
            for b_i in range(a_i + 1, 5):
                cb = cand[b_i]
                diff = mu[ca] - mu[cb]
                mid = 0.5 * (mu[ca] + mu[cb])
                v_ab = 0.5 * (vw[ca] + vw[cb]) + lam_pair * 0.5 * (vd[ca] + vd[cb]) + 0.15
                w_ab = diff / v_ab
                denom = np.sqrt(np.dot(diff, w_ab)) + 1e-9
                margin = np.dot(x - mid, w_ab) / denom  # standardized signed Fisher margin!
                # Sigmoid win probability for a over b
                win_ab = 1.0 / (1.0 + np.exp(-np.clip(margin, -8.0, 8.0)))
                t_scores[a_i] += win_ab
                t_scores[b_i] += (1.0 - win_ab)
        # Convert tournament scores (0..4) to log-bonus centered at 0
        t_scores -= t_scores.mean()
        lp = np.log(np.clip(p_base[i, cand], EPS, 1.0)) + gamma * t_scores
        lp -= lp.max()
        ep = np.exp(lp)
        ep /= ep.sum()
        # Rescale to preserve exact mass of Top-5
        mass = p_base[i, cand].sum()
        p_out[i, cand] = ep * mass
    return p_out


def fit_xgb(Xtr, ytr, n_est=250, depth=6, lr=0.06, col=0.5):
    clf = xgb.XGBClassifier(
        n_estimators=n_est, max_depth=depth, learning_rate=lr,
        min_child_weight=1, subsample=0.80, colsample_bytree=col,
        reg_lambda=1.0, random_state=42, tree_method="hist",
        n_jobs=8, eval_metric="mlogloss",
    )
    clf.fit(Xtr, ytr)
    return clf


def main() -> None:
    t0 = time.perf_counter()
    base_fe = "/home/bsierra/ltd-storage/results/feature_engineering/MACRO-V2-HIST"
    splits = pd.read_csv(f"{base_fe}/01_temporal_split_assignments.csv")
    hist = pd.read_csv("/home/bsierra/ltd-storage/datasets/historical/CLEAN_final_features_sites.csv")
    with open(f"{base_fe}/01A_candidate_features_dev_eligible.txt") as f:
        all311 = [l.strip() for l in f if l.strip()]

    # STRICTLY HISTORICAL ONLY — ZERO FUTURE-B!
    z08b = np.load("/home/bsierra/ltd-storage/results/micro/MICRO-TEMPORAL-V1/08B_scores_B_EARLY_MIDDLE_TO_LATE.npz", allow_pickle=True)
    z09 = np.load("/home/bsierra/ltd-storage/results/final/INTERNAL-TEST/09B_internal_scores.npz", allow_pickle=True)

    uid_to_sitelbl = dict(zip(splits["pcap_uid"].astype(str), splits["site_label"].astype(int)))
    date_col = "date" if "date" in splits.columns else [c for c in splits.columns if "date" in c.lower()][0]
    uid_to_date = dict(zip(splits["pcap_uid"].astype(str), splits[date_col].astype(str)))
    sitelbl_to_cls = {uid_to_sitelbl[u]: int(ycls) for u, ycls in zip(z09["pcap_uid"].astype(str), z09["y_true"].astype(int))}
    hist_idx = hist.assign(_u=hist["pcap_uid"].astype(str)).set_index("_u")

    def get_split(uids):
        X = hist_idx.loc[uids, all311].to_numpy(dtype=np.float32)
        y = np.array([sitelbl_to_cls[uid_to_sitelbl[u]] for u in uids], dtype=int)
        d = np.array([uid_to_date[u] for u in uids])
        return X, y, d

    uids_early = splits[splits["temporal_split"] == "DEV_EARLY"]["pcap_uid"].astype(str).tolist()
    uids_em = splits[splits["temporal_split"].isin(["DEV_EARLY", "DEV_MIDDLE"])]["pcap_uid"].astype(str).tolist()
    uids_late = z08b["pcap_uid"].astype(str).tolist()
    uids_dev = splits[splits["temporal_split"].str.startswith("DEV")]["pcap_uid"].astype(str).tolist()
    uids_09b = z09["pcap_uid"].astype(str).tolist()

    X_early, y_early, d_early = get_split(uids_early)
    X_em, y_em, d_em = get_split(uids_em)
    X_late, y_late, d_late = get_split(uids_late)
    X_dev, y_dev, d_dev = get_split(uids_dev)
    X_09b, y_09b, d_09b = get_split(uids_09b)

    micro_late_key = [k for k in z08b.files if "prob" in k.lower()][0]
    p_micro_late = z08b[micro_late_key].astype(np.float64)
    p_micro_09b = z09["micro_probs"].astype(np.float64)

    out = {"device": str(DEVICE), "future_b_loaded": False}

    for rname, Xtr, ytr, dtr, Xte, yte, pmicro in [
        ("DEV_GAP_14D", X_early, y_early, d_early, X_late, y_late, None),
        ("DEV_FOLD_B", X_em, y_em, d_em, X_late, y_late, p_micro_late),
        ("INTERNAL_09B", X_dev, y_dev, d_dev, X_09b, y_09b, p_micro_09b),
    ]:
        res = {}
        dida = fit_dida(Xtr, ytr, dtr, lam_drift=50.0)
        Ztr, Ptr, _ = transform_dida(dida, Xtr)
        Zte, Pte, p_cos = transform_dida(dida, Xte)

        # Baseline XGB-All311 (n=120, depth=5)
        clf0 = fit_xgb(Xtr, ytr, n_est=120, depth=5, lr=0.10, col=0.80)
        p_xgb0 = clf0.predict_proba(Xte).astype(np.float64)
        res["H0_XGB_All311_base"] = metrics(p_xgb0, yte)

        # M1: LTD-Cosine-MLP (beta=0 vs beta=0.5 inter-day penalty) on [Z_311, P_DIDA64]
        Xtr_nn = np.hstack([Ztr, Ptr])
        Xte_nn = np.hstack([Zte, Pte])
        p_mlp0 = fit_ltd_cosine_mlp(Xtr_nn, ytr, dtr, Xte_nn, beta_day=0.0, epochs=35)
        p_mlp_ltd = fit_ltd_cosine_mlp(Xtr_nn, ytr, dtr, Xte_nn, beta_day=0.5, epochs=35)
        res["M1_CosineMLP_beta0"] = metrics(p_mlp0, yte)
        res["M1_LTD_CosineMLP_beta05"] = metrics(p_mlp_ltd, yte)

        # M2: XGB-DIDA50-n250
        clf_aug = fit_xgb(np.hstack([Xtr, Ptr]), ytr, n_est=250, depth=6, lr=0.06, col=0.50)
        p_xgb_aug = clf_aug.predict_proba(np.hstack([Xte, Pte])).astype(np.float64)
        res["M2_XGB_All311_DIDA50_n250"] = metrics(p_xgb_aug, yte)

        # Tabular-only fusion: XGB_aug + LTD-CosineMLP
        p_tab_ens = geo_n([p_xgb_aug, p_mlp_ltd], [0.5, 0.5])
        res["M12_Tabular_XGB_plus_LTDMLP"] = metrics(p_tab_ens, yte)
        res["M12_Tabular_XGB_plus_LTDMLP_plus_DIDAcos"] = metrics(geo_n([p_xgb_aug, p_mlp_ltd, p_cos], [0.45, 0.45, 0.10]), yte)

        # M3: Top-5 Pairwise DIDA Tournament Reranker on standalone tabular
        res["M3_Tabular_plus_Top5PairwiseDIDA"] = metrics(top5_pairwise_dida_rerank(p_tab_ens, Pte, dida, lam_pair=10.0, gamma=0.25), yte)

        if pmicro is not None:
            p_m_xgb0 = geo_n([pmicro, p_xgb0])
            p_m_mlp = geo_n([pmicro, p_mlp_ltd])
            p_m_tab = geo_n([pmicro, p_xgb_aug, p_mlp_ltd], [0.40, 0.30, 0.30])
            res["H0_Micro_plus_XGB_All311"] = metrics(p_m_xgb0, yte)
            res["M1_Micro_plus_LTD_CosineMLP"] = metrics(p_m_mlp, yte)
            res["M12_Micro_plus_XGB_plus_LTDMLP"] = metrics(p_m_tab, yte)
            res["M12_Micro_plus_XGB_plus_LTDMLP_plus_DIDAcos"] = metrics(geo_n([pmicro, p_xgb_aug, p_mlp_ltd, p_cos], [0.38, 0.27, 0.27, 0.08]), yte)
            res["M3_Micro_XGB_LTDMLP_plus_Top5PairwiseDIDA"] = metrics(top5_pairwise_dida_rerank(p_m_tab, Pte, dida, lam_pair=10.0, gamma=0.25), yte)

        out[rname] = res

    out["elapsed_s"] = round(time.perf_counter() - t0, 2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
