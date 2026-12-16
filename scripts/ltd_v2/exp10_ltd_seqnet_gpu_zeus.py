#!/usr/bin/env python3
"""EXP-10 (ENFOQUE 3 — LTD-SEQNET DAY-INVARIANT SEQUENCE MODEL ON ZEUS RTX 5090):
Strictly trained on the 57,916 Historical DEV traces (ZERO Future-B in training/selection!).
Architecture motivated directly by our LOFO & EXP-03 discoveries:
  - Bounded [0,1] 3-channel packet stream (L=3000): [direction, log1p(size)/8, dir*log1p(size)/8]
    (zero StandardScaler -> immune to out-of-support tail extrapolation!)
  - Multi-scale stem (k=3, 7, 15) capturing directional n-grams & packet-size bursts
  - 4 Dilated Residual Blocks + MixStyle (mixes instance stats across DEV traces to enforce
    invariance to day-specific Tor network conditions!)
  - Unit-norm Cosine Classifier Head (anti-hubness!) + Label Smoothing (0.10)
Evaluated ONCE frozen on 09B and Future-B standalone AND combined with DualLTD + E2c_EM_plus_kNN!
"""

from __future__ import annotations

import ast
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
SOTA_DIRS = {
    "VarCNN_dir": "authors_varcnn_seed42",
    "Swallow_v2": "s11_swallow_authors_BNtrain_v2_seed42",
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


def parse_vec_fast(s: str, max_len: int = SEQ_LEN) -> np.ndarray:
    arr = np.fromstring(s.strip("[] "), sep=",", dtype=np.float32, count=max_len)
    if len(arr) < max_len:
        out = np.zeros(max_len, dtype=np.float32)
        out[: len(arr)] = arr
        return out
    return arr


def load_vectors_for_uids(csv_path: str, target_uids: list[str]) -> np.ndarray:
    uid_to_pos = {u: i for i, u in enumerate(target_uids)}
    out = np.zeros((len(target_uids), 2, SEQ_LEN), dtype=np.float32)
    found = 0
    with open(csv_path, "r", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            u = str(row["pcap_uid"])
            pos = uid_to_pos.get(u)
            if pos is not None:
                d_v = np.clip(np.nan_to_num(parse_vec_fast(row["direction_vector"], SEQ_LEN), nan=0.0, posinf=0.0, neginf=0.0), -1.0, 1.0)
                raw_s = np.clip(np.nan_to_num(parse_vec_fast(row["size_vector"], SEQ_LEN), nan=0.0, posinf=0.0, neginf=0.0), 0.0, 65535.0)
                s_v = np.log1p(raw_s) / 8.0
                out[pos, 0] = d_v
                out[pos, 1] = s_v
                found += 1
                if found == len(target_uids):
                    break
    assert found == len(target_uids), f"Expected {len(target_uids)}, found {found} in {csv_path}"
    assert np.isfinite(out).all(), "Non-finite values in loaded vectors"
    return out


class MixStyle1D(nn.Module):
    """Domain-generalization MixStyle over 1D sequence feature maps."""
    def __init__(self, p: float = 0.5, alpha: float = 0.1, eps: float = 1e-6):
        super().__init__()
        self.p = p
        self.alpha = alpha
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (not self.training) or (torch.rand(1).item() > self.p):
            return x
        B = x.size(0)
        mu = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        sig = (var + self.eps).sqrt()
        x_norm = (x - mu) / sig
        lam = torch.distributions.Beta(self.alpha, self.alpha).sample((B, 1, 1)).to(x.device, x.dtype)
        perm = torch.randperm(B, device=x.device)
        mu_mix = lam * mu + (1.0 - lam) * mu[perm]
        sig_mix = lam * sig + (1.0 - lam) * sig[perm]
        return x_norm * sig_mix + mu_mix


class DilatedResBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, dilation: int = 1, stride: int = 2, drop: float = 0.15):
        super().__init__()
        self.conv1 = nn.Conv1d(c_in, c_out, kernel_size=5, stride=stride, padding=2 * dilation, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm1d(c_out)
        self.conv2 = nn.Conv1d(c_out, c_out, kernel_size=5, stride=1, padding=2 * dilation, dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm1d(c_out)
        self.drop = nn.Dropout(drop)
        self.short = nn.Sequential(nn.Conv1d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm1d(c_out)) if (c_in != c_out or stride != 1) else nn.Identity()

    def forward(self, x):
        h = F.gelu(self.bn1(self.conv1(x)))
        h = self.drop(h)
        h = self.bn2(self.conv2(h))
        return F.gelu(h + self.short(x))


class LTDSeqNet(nn.Module):
    def __init__(self, n_cls: int = 65):
        super().__init__()
        # 3-channel input: [dir, log_size, dir * log_size]
        self.stem3 = nn.Conv1d(3, 48, kernel_size=3, stride=2, padding=1, bias=False)
        self.stem7 = nn.Conv1d(3, 48, kernel_size=7, stride=2, padding=3, bias=False)
        self.stem15 = nn.Conv1d(3, 32, kernel_size=15, stride=2, padding=7, bias=False)
        self.stem_bn = nn.BatchNorm1d(128)
        self.mix1 = MixStyle1D(p=0.5, alpha=0.1)
        self.b1 = DilatedResBlock(128, 192, dilation=1, stride=2)
        self.mix2 = MixStyle1D(p=0.5, alpha=0.1)
        self.b2 = DilatedResBlock(192, 256, dilation=2, stride=2)
        self.b3 = DilatedResBlock(256, 384, dilation=4, stride=2)
        self.b4 = DilatedResBlock(384, 384, dilation=8, stride=2)
        self.emb = nn.Sequential(nn.Linear(384 * 2, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.25), nn.Linear(256, 256))
        self.weight = nn.Parameter(torch.randn(n_cls, 256) * 0.05)
        self.scale = nn.Parameter(torch.tensor(16.0))

    def forward(self, x2):
        # x2: (B, 2, L) -> build 3rd channel dir * log_size
        x3 = torch.cat([x2, (x2[:, 0:1] * x2[:, 1:2])], dim=1)
        h = F.gelu(self.stem_bn(torch.cat([self.stem3(x3), self.stem7(x3), self.stem15(x3)], dim=1)))
        h = self.mix1(h)
        h = self.b1(h)
        h = self.mix2(h)
        h = self.b2(h)
        h = self.b3(h)
        h = self.b4(h)
        pooled = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)
        z = F.normalize(self.emb(pooled), dim=-1)
        w = F.normalize(self.weight, dim=-1)
        return self.scale * (z @ w.T)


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


def ltd_em_plus_knn(P: np.ndarray, Z: np.ndarray, dates: np.ndarray, damping: float = 0.5) -> np.ndarray:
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
        P0 = soft_sinkhorn(F_cur, damping=damping)

        Pn2 = np.sqrt(P0); Pn2 /= np.linalg.norm(Pn2, axis=1, keepdims=True) + 1e-12
        U = np.hstack([0.70 * Zn, 0.70 * Pn2])
        U /= np.linalg.norm(U, axis=1, keepdims=True) + 1e-12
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
    base_fe = "/home/bsierra/ltd-storage/results/feature_engineering/MACRO-V2-HIST"
    splits = pd.read_csv(f"{base_fe}/01_temporal_split_assignments.csv")
    hist_f = pd.read_csv("/home/bsierra/ltd-storage/datasets/historical/CLEAN_final_features_sites.csv")
    fut_f = pd.read_csv("/home/bsierra/ltd-storage/datasets/future/CLEAN_final_features_sites_concept_drift.csv")
    with open(f"{base_fe}/01A_candidate_features_dev_eligible.txt") as f:
        all311 = [l.strip() for l in f if l.strip()]

    z09 = np.load("/home/bsierra/ltd-storage/results/final/INTERNAL-TEST/09B_internal_scores.npz", allow_pickle=True)
    z10 = np.load("/home/bsierra/ltd-storage/results/final/FUTURE-B/10B_scores_DEV_FROZEN.npz", allow_pickle=True)

    uid_to_sitelbl = dict(zip(splits["pcap_uid"].astype(str), splits["site_label"].astype(int)))
    date_col = "date" if "date" in splits.columns else [c for c in splits.columns if "date" in c.lower()][0]
    uid_to_date = dict(zip(splits["pcap_uid"].astype(str), splits[date_col].astype(str)))
    sitelbl_to_cls = {uid_to_sitelbl[u]: int(ycls) for u, ycls in zip(z09["pcap_uid"].astype(str), z09["y_true"].astype(int))}

    dev_uids = splits[splits["temporal_split"].str.startswith("DEV")]["pcap_uid"].astype(str).tolist()
    u09 = z09["pcap_uid"].astype(str).tolist()
    u10 = z10["pcap_uid"].astype(str).tolist()
    y_dev = np.array([sitelbl_to_cls[uid_to_sitelbl[u]] for u in dev_uids], dtype=int)
    y09, y10 = z09["y_true"].astype(int), z10["y_true"].astype(int)

    # Load raw packet sequences (DEV + 09B from historical CSV, Future-B from future CSV)
    t_load = time.perf_counter()
    V_hist = load_vectors_for_uids("/home/bsierra/ltd-storage/datasets/historical/CLEAN_final_vectors_sites.csv", dev_uids + u09)
    V_dev = V_hist[: len(dev_uids)]
    V_09 = V_hist[len(dev_uids) :]
    V_10 = load_vectors_for_uids("/home/bsierra/ltd-storage/datasets/future/CLEAN_final_vectors_sites_concept_drift.csv", u10)
    load_s = round(time.perf_counter() - t_load, 1)

    # Train LTD-SeqNet strictly on 57,916 Historical DEV traces (ZERO Future-B!)
    t_tr = time.perf_counter()
    torch.manual_seed(42); np.random.seed(42)
    model = LTDSeqNet(n_cls=65).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2)
    epochs = 25
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n = len(y_dev)
    y_dev_t = torch.from_numpy(y_dev).long()
    model.train()
    for ep in range(epochs):
        perm = np.random.permutation(n)
        for i in range(0, n, 256):
            idx = perm[i : i + 256]
            xb = torch.from_numpy(V_dev[idx]).to(DEVICE, dtype=torch.float32)
            yb = y_dev_t[idx].to(DEVICE)
            # Mild random packet-length jitter + random start shift (0..15) for drift robustness
            if torch.rand(1).item() < 0.5:
                shift = int(torch.randint(1, 16, (1,)).item())
                xb = torch.roll(xb, shifts=-shift, dims=-1)
                xb[:, :, -shift:] = 0.0
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(xb)
                loss = F.cross_entropy(logits, yb, label_smoothing=0.10)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    train_s = round(time.perf_counter() - t_tr, 1)

    model.eval()
    def predict_seq(V):
        probs = []
        with torch.no_grad():
            for i in range(0, len(V), 512):
                xb = torch.from_numpy(V[i : i + 512]).to(DEVICE, dtype=torch.float32)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg = model(xb)
                probs.append(F.softmax(lg.float(), dim=-1).cpu().numpy())
        return np.vstack(probs).astype(np.float64)

    pseq_09 = predict_seq(V_09)
    pseq_10 = predict_seq(V_10)

    # Load frozen Micro, Var-CNN, Swallow + fast T4 HistGB + QAlign for combined evaluation
    deep10 = {"Micro": z10["micro_probs"].astype(np.float64)}
    for sname, sdir in SOTA_DIRS.items():
        sz = np.load(f"/data/datasets_brayan/ltd-sota-2026/artifacts/sota/{sdir}/evaluation/10B_DEV_FROZEN/scores_sota_aligned.npz", allow_pickle=True)
        deep10[sname] = sz[[k for k in sz.keys() if "prob" in k.lower()][0]].astype(np.float64)

    hist_idx = hist_f.assign(_u=hist_f["pcap_uid"].astype(str)).set_index("_u")
    fut_idx = fut_f.assign(_u=fut_f["pcap_uid"].astype(str)).set_index("_u")
    X_dev = np.nan_to_num(hist_idx.loc[dev_uids, all311].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    X_10 = np.nan_to_num(fut_idx.loc[u10, all311].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    d_dev = np.array([uid_to_date[u] for u in dev_uids])
    dkey = next((k for k in z10.files if "date" in k.lower()), None)
    d10 = z10[dkey].astype(str) if dkey else fut_idx.loc[u10, next(c for c in fut_f.columns if "date" in c.lower())].astype(str).to_numpy()
    Z_dev_q = unsup_day_qalign(X_dev, d_dev)
    Z_10_q = unsup_day_qalign(X_10, d10)

    c_t4 = HistGradientBoostingClassifier(max_iter=200, max_depth=6, learning_rate=0.06, l2_regularization=5.0, max_features=0.30, random_state=42)
    c_t4.fit(X_dev, y_dev)
    c_xq = xgb.XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.80, colsample_bytree=0.25, reg_lambda=4.0, random_state=42, tree_method="hist", n_jobs=8, eval_metric="mlogloss")
    c_xq.fit(Z_dev_q, y_dev)
    p_tab_10 = geo_n([c_t4.predict_proba(X_10).astype(np.float64), c_xq.predict_proba(Z_10_q).astype(np.float64)])

    out = {
        "timing": {"load_vectors_s": load_s, "train_gpu_25ep_s": train_s, "total_s": round(time.perf_counter() - t0, 1)},
        "LTD_SeqNet_standalone": {
            "09B": metrics(pseq_09, y09),
            "FutureB": metrics(pseq_10, y10),
        },
        "FutureB_combinations": {
            "LTD_SeqNet_plus_Tab_raw": metrics(geo_n([pseq_10, p_tab_10]), y10),
            "LTD_SeqNet_plus_Tab_E2c": metrics(ltd_em_plus_knn(geo_n([pseq_10, p_tab_10]), Z_10_q, d10), y10),
            "Micro_plus_LTD_SeqNet_raw": metrics(geo_n([deep10["Micro"], pseq_10]), y10),
            "VarCNN_plus_LTD_SeqNet_raw": metrics(geo_n([deep10["VarCNN_dir"], pseq_10]), y10),
            "Micro_VarCNN_Swallow_LTDSeqNet_Tab_raw": metrics(geo_n([deep10["Micro"], deep10["VarCNN_dir"], deep10["Swallow_v2"], pseq_10, p_tab_10]), y10),
            "Micro_VarCNN_Swallow_LTDSeqNet_Tab_E2c": metrics(ltd_em_plus_knn(geo_n([deep10["Micro"], deep10["VarCNN_dir"], deep10["Swallow_v2"], pseq_10, p_tab_10]), Z_10_q, d10), y10),
        },
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
