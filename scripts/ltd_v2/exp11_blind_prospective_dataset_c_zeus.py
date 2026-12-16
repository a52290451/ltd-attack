#!/usr/bin/env python3
"""EXP-11 (BLIND PROSPECTIVE EVALUATION ON DATASET C — ~300 DAYS AFTER HISTORICAL DEV!):
ZERO labels, ZERO training, ZERO tuning on Dataset C (3,132 verified OK traces across
48 frozen-65 sites captured 2026-11-02..2026-11-08 on Perseo).
All models trained strictly on Historical DEV (57,916 traces, Nov 2025 - Dec 2025):
  - XGB-BASE128 (compact)
  - XGB-All311 (full DEV-eligible)
  - T4 HistGradientBoosting
  - LTD-SeqNet (Day-Invariant Multi-Scale ResNet + MixStyle + Cosine Head on RTX 5090)
  - LTD-SeqNet + DualLTD (raw)
  - LTD-SeqNet + DualLTD + k-NN Diffusion (damping=0.0, zero prior assumption!)
  - LTD-SeqNet + DualLTD + E2c_EM_plus_kNN (damping=0.5)
Reports BOTH full 65-class prediction accuracy AND restricted 48-accessible-class accuracy!
"""

from __future__ import annotations

import csv
import json
import sys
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

csv.field_size_limit(sys.maxsize)
EPS = 1e-12
SEQ_LEN = 3000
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


def eval_both(p65: np.ndarray, y: np.ndarray, active_cls: list[int]) -> dict:
    # 1. Full 65-class evaluation (unrestricted)
    pred65 = p65.argmax(1)
    ord65 = np.argsort(-p65, axis=1)
    r65 = np.argmax(ord65 == y[:, None], axis=1) + 1
    # 2. Restricted to the 48 accessible classes (renormalized)
    mask48 = np.zeros(65, dtype=bool)
    mask48[active_cls] = True
    p48 = p65.copy()
    p48[:, ~mask48] = 0.0
    p48 /= p48.sum(axis=1, keepdims=True) + EPS
    pred48 = p48.argmax(1)
    ord48 = np.argsort(-p48, axis=1)
    r48 = np.argmax(ord48 == y[:, None], axis=1) + 1
    return {
        "full_65cls": {
            "top1": round(float((pred65 == y).mean() * 100.0), 2),
            "macro_f1": round(float(f1_score(y, pred65, labels=active_cls, average="macro", zero_division=0) * 100.0), 2),
            "top5": round(float((r65 <= 5).mean() * 100.0), 2),
            "mrr": round(float((1.0 / r65).mean() * 100.0), 2),
            "ece": ece_15(p65, y),
        },
        "accessible_48cls": {
            "top1": round(float((pred48 == y).mean() * 100.0), 2),
            "macro_f1": round(float(f1_score(y, pred48, labels=active_cls, average="macro", zero_division=0) * 100.0), 2),
            "top5": round(float((r48 <= 5).mean() * 100.0), 2),
            "mrr": round(float((1.0 / r48).mean() * 100.0), 2),
        },
    }


def parse_vec_fast(s: str, max_len: int = SEQ_LEN) -> np.ndarray:
    arr = np.fromstring(s.strip("[] "), sep=",", dtype=np.float32, count=max_len)
    if len(arr) < max_len:
        out = np.zeros(max_len, dtype=np.float32)
        out[: len(arr)] = arr
        return out
    return arr


def load_dev_vectors(csv_path: str, target_uids: list[str]) -> np.ndarray:
    uid_to_pos = {u: i for i, u in enumerate(target_uids)}
    out = np.zeros((len(target_uids), 2, SEQ_LEN), dtype=np.float32)
    found = 0
    with open(csv_path, "r", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            pos = uid_to_pos.get(str(row["pcap_uid"]))
            if pos is not None:
                d_v = np.clip(np.nan_to_num(parse_vec_fast(row["direction_vector"], SEQ_LEN), nan=0.0, posinf=0.0, neginf=0.0), -1.0, 1.0)
                raw_s = np.clip(np.nan_to_num(parse_vec_fast(row["size_vector"], SEQ_LEN), nan=0.0, posinf=0.0, neginf=0.0), 0.0, 65535.0)
                out[pos, 0] = d_v
                out[pos, 1] = np.log1p(raw_s) / 8.0
                found += 1
                if found == len(target_uids):
                    break
    assert found == len(target_uids)
    return out


class MixStyle1D(nn.Module):
    def __init__(self, p: float = 0.5, alpha: float = 0.1, eps: float = 1e-6):
        super().__init__()
        self.p = p; self.alpha = alpha; self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (not self.training) or (torch.rand(1).item() > self.p):
            return x
        B = x.size(0)
        mu = x.mean(dim=-1, keepdim=True)
        sig = (x.var(dim=-1, keepdim=True, unbiased=False) + self.eps).sqrt()
        lam = torch.distributions.Beta(self.alpha, self.alpha).sample((B, 1, 1)).to(x.device, x.dtype)
        perm = torch.randperm(B, device=x.device)
        return ((x - mu) / sig) * (lam * sig + (1.0 - lam) * sig[perm]) + (lam * mu + (1.0 - lam) * mu[perm])


class DilatedResBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, dilation: int = 1, stride: int = 2, drop: float = 0.15):
        super().__init__()
        self.conv1 = nn.Conv1d(c_in, c_out, 5, stride=stride, padding=2 * dilation, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm1d(c_out)
        self.conv2 = nn.Conv1d(c_out, c_out, 5, stride=1, padding=2 * dilation, dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm1d(c_out)
        self.drop = nn.Dropout(drop)
        self.short = nn.Sequential(nn.Conv1d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm1d(c_out)) if (c_in != c_out or stride != 1) else nn.Identity()

    def forward(self, x):
        h = self.drop(F.gelu(self.bn1(self.conv1(x))))
        return F.gelu(self.bn2(self.conv2(h)) + self.short(x))


class LTDSeqNet(nn.Module):
    def __init__(self, n_cls: int = 65):
        super().__init__()
        self.stem3 = nn.Conv1d(3, 48, 3, stride=2, padding=1, bias=False)
        self.stem7 = nn.Conv1d(3, 48, 7, stride=2, padding=3, bias=False)
        self.stem15 = nn.Conv1d(3, 32, 15, stride=2, padding=7, bias=False)
        self.stem_bn = nn.BatchNorm1d(128)
        self.mix1 = MixStyle1D(); self.b1 = DilatedResBlock(128, 192, 1, 2)
        self.mix2 = MixStyle1D(); self.b2 = DilatedResBlock(192, 256, 2, 2)
        self.b3 = DilatedResBlock(256, 384, 4, 2)
        self.b4 = DilatedResBlock(384, 384, 8, 2)
        self.emb = nn.Sequential(nn.Linear(768, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.25), nn.Linear(256, 256))
        self.weight = nn.Parameter(torch.randn(n_cls, 256) * 0.05)
        self.scale = nn.Parameter(torch.tensor(16.0))

    def forward(self, x2):
        x3 = torch.cat([x2, x2[:, 0:1] * x2[:, 1:2]], dim=1)
        h = F.gelu(self.stem_bn(torch.cat([self.stem3(x3), self.stem7(x3), self.stem15(x3)], dim=1)))
        h = self.b4(self.b3(self.b2(self.mix2(self.b1(self.mix1(h))))))
        pooled = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)
        return self.scale * (F.normalize(self.emb(pooled), dim=-1) @ F.normalize(self.weight, dim=-1).T)


def unsup_qalign(X: np.ndarray, dates: np.ndarray) -> np.ndarray:
    Xc = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    Z = np.zeros_like(Xc, dtype=np.float32)
    for d in np.unique(dates):
        m = dates == d
        nq = min(300, max(20, int(m.sum()) // 2))
        Z[m] = QuantileTransformer(n_quantiles=nq, output_distribution="normal", random_state=42).fit_transform(Xc[m]).astype(np.float32)
    return Z


def soft_sinkhorn(Q: np.ndarray, damping: float = 0.5, n_iter: int = 10) -> np.ndarray:
    if damping <= 0.0:
        return Q
    Q = np.clip(Q, EPS, 1.0).copy()
    for _ in range(n_iter):
        Q /= Q.sum(axis=1, keepdims=True) + EPS
        marg = Q.mean(axis=0, keepdims=True) * 65.0
        Q /= (np.clip(marg, 1e-3, 1e3) ** damping)
    Q /= Q.sum(axis=1, keepdims=True) + EPS
    return Q


def ltd_graph_em(P: np.ndarray, Z: np.ndarray, dates: np.ndarray, damping: float = 0.5, do_em: bool = True) -> np.ndarray:
    out = np.zeros_like(P, dtype=np.float64)
    for d in np.unique(dates):
        m = dates == d
        Pd = np.clip(P[m], EPS, 1.0); Zd = Z[m].astype(np.float64); n = len(Pd)
        Zn = Zd / (np.linalg.norm(Zd, axis=1, keepdims=True) + 1e-12)
        Pn = np.sqrt(Pd); Pn /= np.linalg.norm(Pn, axis=1, keepdims=True) + 1e-12
        S = 0.5 * (Zn @ Zn.T) + 0.5 * (Pn @ Pn.T)
        np.fill_diagonal(S, -1.0)
        kk = min(12, max(1, n - 1))
        idx = np.argpartition(-S, kk, axis=1)[:, :kk]
        W = np.zeros((n, n)); rows = np.arange(n)[:, None]
        W[rows, idx] = np.maximum(S[rows, idx], 0.0) ** 3.0
        W = 0.5 * (W + W.T); W /= W.sum(axis=1, keepdims=True) + EPS
        F_cur = Pd ** 1.5; F_cur /= F_cur.sum(axis=1, keepdims=True) + EPS
        F_0 = F_cur.copy()
        for _ in range(2):
            F_cur = 0.45 * F_0 + 0.55 * (W @ F_cur)
            F_cur /= F_cur.sum(axis=1, keepdims=True) + EPS
        P0 = soft_sinkhorn(F_cur, damping=damping)
        if not do_em:
            out[m] = P0
            continue
        Pn2 = np.sqrt(P0); Pn2 /= np.linalg.norm(Pn2, axis=1, keepdims=True) + 1e-12
        U = np.hstack([0.70 * Zn, 0.70 * Pn2]); U /= np.linalg.norm(U, axis=1, keepdims=True) + 1e-12
        Q = P0.copy()
        for _ in range(4):
            R = Q ** 2.0; R /= R.sum(axis=0, keepdims=True) + 1e-9
            C = R.T @ U; C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-12
            sim = (U @ C.T) / 0.12; sim -= sim.max(axis=1, keepdims=True)
            P_em = np.exp(sim); P_em /= P_em.sum(axis=1, keepdims=True) + EPS
            lp = 0.55 * np.log(np.clip(P0, EPS, 1.0)) + 0.45 * np.log(np.clip(P_em, EPS, 1.0))
            lp -= lp.max(axis=1, keepdims=True)
            Q = np.exp(lp); Q /= Q.sum(axis=1, keepdims=True) + EPS
            Q = soft_sinkhorn(Q, damping=damping)
        out[m] = Q
    return out


def main() -> None:
    t0 = time.perf_counter()
    # Load Dataset C (extracted from Perseo OK PCAPs)
    zc = np.load("/tmp/dataset_c_48sites_extracted.npz", allow_pickle=True)
    Vc = zc["vectors"].astype(np.float32)
    Xc = np.nan_to_num(zc["features_311"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    yc = zc["y_true"].astype(int)
    dc = zc["dates"].astype(str)
    active_cls = sorted(set(yc.tolist()))

    # Load Historical DEV ONLY (57,916 traces)
    base_fe = "/home/bsierra/ltd-storage/results/feature_engineering/MACRO-V2-HIST"
    splits = pd.read_csv(f"{base_fe}/01_temporal_split_assignments.csv")
    hist_f = pd.read_csv("/home/bsierra/ltd-storage/datasets/historical/CLEAN_final_features_sites.csv")
    with open(f"{base_fe}/01A_candidate_features_dev_eligible.txt") as f:
        all311 = [l.strip() for l in f if l.strip()]
    with open("/home/bsierra/ltd-attack/configs/features/MACRO-V2-BASE-128.txt") as f:
        base128 = [l.strip() for l in f if l.strip()]
    idx128 = [all311.index(c) for c in base128]

    z09 = np.load("/home/bsierra/ltd-storage/results/final/INTERNAL-TEST/09B_internal_scores.npz", allow_pickle=True)
    uid_to_sitelbl = dict(zip(splits["pcap_uid"].astype(str), splits["site_label"].astype(int)))
    date_col = "date" if "date" in splits.columns else [c for c in splits.columns if "date" in c.lower()][0]
    uid_to_date = dict(zip(splits["pcap_uid"].astype(str), splits[date_col].astype(str)))
    sitelbl_to_cls = {uid_to_sitelbl[u]: int(ycls) for u, ycls in zip(z09["pcap_uid"].astype(str), z09["y_true"].astype(int))}

    dev_uids = splits[splits["temporal_split"].str.startswith("DEV")]["pcap_uid"].astype(str).tolist()
    hist_idx = hist_f.assign(_u=hist_f["pcap_uid"].astype(str)).set_index("_u")
    X_dev = np.nan_to_num(hist_idx.loc[dev_uids, all311].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    y_dev = np.array([sitelbl_to_cls[uid_to_sitelbl[u]] for u in dev_uids], dtype=int)
    d_dev = np.array([uid_to_date[u] for u in dev_uids])

    # 1. Tabular frozen models trained strictly on DEV
    c128 = xgb.XGBClassifier(n_estimators=120, max_depth=5, learning_rate=0.10, subsample=0.80, colsample_bytree=0.80, reg_lambda=1.0, random_state=42, tree_method="hist", n_jobs=8, eval_metric="mlogloss")
    c128.fit(X_dev[:, idx128], y_dev)
    p_128 = c128.predict_proba(Xc[:, idx128]).astype(np.float64)

    c311 = xgb.XGBClassifier(n_estimators=120, max_depth=5, learning_rate=0.10, subsample=0.80, colsample_bytree=0.80, reg_lambda=1.0, random_state=42, tree_method="hist", n_jobs=8, eval_metric="mlogloss")
    c311.fit(X_dev, y_dev)
    p_311 = c311.predict_proba(Xc).astype(np.float64)

    c_t4 = HistGradientBoostingClassifier(max_iter=200, max_depth=6, learning_rate=0.06, l2_regularization=5.0, max_features=0.30, random_state=42)
    c_t4.fit(X_dev, y_dev)
    p_t4 = c_t4.predict_proba(Xc).astype(np.float64)

    Z_dev_q = unsup_qalign(X_dev, d_dev)
    Zc_q = unsup_qalign(Xc, dc)
    c_xq = xgb.XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.80, colsample_bytree=0.25, reg_lambda=4.0, random_state=42, tree_method="hist", n_jobs=8, eval_metric="mlogloss")
    c_xq.fit(Z_dev_q, y_dev)
    p_xq = c_xq.predict_proba(Zc_q).astype(np.float64)
    p_tab_dual = geo_n([p_t4, p_xq])

    # 2. LTD-SeqNet trained strictly on Historical DEV (RTX 5090)
    V_dev = load_dev_vectors("/home/bsierra/ltd-storage/datasets/historical/CLEAN_final_vectors_sites.csv", dev_uids)
    torch.manual_seed(42); np.random.seed(42)
    model = LTDSeqNet(n_cls=65).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=25)
    y_dev_t = torch.from_numpy(y_dev).long()
    model.train()
    for _ in range(25):
        perm = np.random.permutation(len(y_dev))
        for i in range(0, len(y_dev), 256):
            idx = perm[i : i + 256]
            xb = torch.from_numpy(V_dev[idx]).to(DEVICE, dtype=torch.float32)
            yb = y_dev_t[idx].to(DEVICE)
            if torch.rand(1).item() < 0.5:
                sh = int(torch.randint(1, 16, (1,)).item())
                xb = torch.roll(xb, shifts=-sh, dims=-1); xb[:, :, -sh:] = 0.0
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model(xb), yb, label_smoothing=0.10)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        sched.step()
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(Vc), 512):
            xb = torch.from_numpy(Vc[i : i + 512]).to(DEVICE, dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                probs.append(F.softmax(model(xb).float(), dim=-1).cpu().numpy())
    p_seq = np.vstack(probs).astype(np.float64)

    p_hyb_raw = geo_n([p_seq, p_tab_dual])
    p_hyb_knn0 = ltd_graph_em(p_hyb_raw, Zc_q, dc, damping=0.0, do_em=False)
    p_hyb_e2c0 = ltd_graph_em(p_hyb_raw, Zc_q, dc, damping=0.0, do_em=True)
    p_hyb_e2c05 = ltd_graph_em(p_hyb_raw, Zc_q, dc, damping=0.5, do_em=True)

    out = {
        "dataset_c_meta": {
            "n_traces": int(len(yc)),
            "n_accessible_sites": len(active_cls),
            "dates": sorted(set(dc.tolist())),
            "approx_gap_days_from_DEV": "~300 days (Dec 2025 -> Nov 2026)",
        },
        "DatasetC_Blind_Prospective_Results": {
            "XGB_BASE128_standalone": eval_both(p_128, yc, active_cls),
            "XGB_All311_standalone": eval_both(p_311, yc, active_cls),
            "T4_HistGB_standalone": eval_both(p_t4, yc, active_cls),
            "XGB_QAlign_standalone": eval_both(p_xq, yc, active_cls),
            "LTD_SeqNet_standalone": eval_both(p_seq, yc, active_cls),
            "LTD_SeqNet_plus_DualTab_raw": eval_both(p_hyb_raw, yc, active_cls),
            "LTD_SeqNet_plus_DualTab_kNN_noSinkhorn": eval_both(p_hyb_knn0, yc, active_cls),
            "LTD_SeqNet_plus_DualTab_E2c_noSinkhorn": eval_both(p_hyb_e2c0, yc, active_cls),
            "LTD_SeqNet_plus_DualTab_E2c_SoftSinkhorn05": eval_both(p_hyb_e2c05, yc, active_cls),
        },
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
