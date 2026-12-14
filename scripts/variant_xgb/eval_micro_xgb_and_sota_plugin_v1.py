import itertools
import json
import numpy as np

EPS = 1e-12

def calc_metrics(probs, y):
    pred = probs.argmax(1)
    acc = float((pred == y).mean() * 100.0)
    f1s = []
    for c in range(probs.shape[1]):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        d = 2 * tp + fp + fn
        f1s.append(2.0 * tp / d if d > 0 else 0.0)
    mf1 = float(np.mean(f1s) * 100.0)
    order = np.argsort(-probs, axis=1)
    ranks = np.where(order == y[:, None])[1] + 1
    top5 = float((ranks <= 5).mean() * 100.0)
    mrr = float((1.0 / ranks).mean() * 100.0)
    return {"acc": acc, "macro_f1": mf1, "top5": top5, "mrr": mrr}

def fuse(p1, p2, op, w1):
    w2 = 1.0 - w1
    if op == "geometric":
        lp = w1 * np.log(np.clip(p1, EPS, 1.0)) + w2 * np.log(np.clip(p2, EPS, 1.0))
        lp -= lp.max(axis=1, keepdims=True)
        e = np.exp(lp)
        return e / e.sum(axis=1, keepdims=True)
    if op == "arithmetic":
        return w1 * p1 + w2 * p2
    if op == "power_sqrt":
        s = w1 * np.sqrt(np.clip(p1, 0.0, 1.0)) + w2 * np.sqrt(np.clip(p2, 0.0, 1.0))
        return s / np.clip(s.sum(axis=1, keepdims=True), EPS, None)
    if op == "harmonic":
        h = 1.0 / (w1 / np.clip(p1, EPS, 1.0) + w2 / np.clip(p2, EPS, 1.0))
        return h / np.clip(h.sum(axis=1, keepdims=True), EPS, None)
    if op == "rrf":
        k = 10.0
        r1 = np.argsort(np.argsort(-p1, axis=1), axis=1) + 1
        r2 = np.argsort(np.argsort(-p2, axis=1), axis=1) + 1
        s = w1 / (k + r1) + w2 / (k + r2)
        return s / s.sum(axis=1, keepdims=True)
    raise ValueError(op)

def paired_day_stats(corr_a, corr_b, dates, n_boot=2500, seed=42):
    uniq_days = np.unique(dates)
    day_n = []
    day_diff_sum = []
    for d in uniq_days:
        mask = (dates == d)
        day_n.append(int(mask.sum()))
        day_diff_sum.append(float((corr_a[mask] - corr_b[mask]).sum()))
    day_n = np.array(day_n, dtype=np.float64)
    day_diff_sum = np.array(day_diff_sum, dtype=np.float64)
    n_days = len(uniq_days)
    obs_delta = float(day_diff_sum.sum() / day_n.sum() * 100.0)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_days, size=(n_boot, n_days))
    boot_deltas = (day_diff_sum[idx].sum(axis=1) / day_n[idx].sum(axis=1)) * 100.0
    ci_lo, ci_hi = float(np.percentile(boot_deltas, 2.5)), float(np.percentile(boot_deltas, 97.5))

    # Exact 2^D sign-flip test (vectorized for D<=16)
    total = 1 << n_days
    abs_obs = abs(obs_delta)
    # Vectorize in chunks of 4096
    extreme = 0
    total_n = day_n.sum()
    for start in range(0, total, 4096):
        end = min(total, start + 4096)
        ints = np.arange(start, end, dtype=np.uint32)[:, None]
        bits = ((ints >> np.arange(n_days, dtype=np.uint32)) & 1).astype(np.float64)
        signs = bits * 2.0 - 1.0
        deltas = np.abs((signs @ day_diff_sum) / total_n * 100.0)
        extreme += int((deltas >= abs_obs - 1e-12).sum())
    exact_p = float(extreme / total)
    return {"delta_pp": obs_delta, "ci95_lo": ci_lo, "ci95_hi": ci_hi, "exact_p": exact_p, "n_days": n_days}

def holm_adjust(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running = max(running, val)
        adj[idx] = running
    return adj.tolist()

# 1. Leak-free DEV Fold A selection + Fold B validation
mA = np.load("/home/bsierra/ltd-storage/results/micro/MICRO-TEMPORAL-V1/08B_scores_A_EARLY_TO_MIDDLE.npz", allow_pickle=True)
xA = np.load("/home/bsierra/ltd-storage/results/feature_engineering/MACRO-V2-HIST/07B_01_scores_A_EARLY_TO_MIDDLE.npz", allow_pickle=True)
mB = np.load("/home/bsierra/ltd-storage/results/micro/MICRO-TEMPORAL-V1/08B_scores_B_EARLY_MIDDLE_TO_LATE.npz", allow_pickle=True)
xB = np.load("/home/bsierra/ltd-storage/results/feature_engineering/MACRO-V2-HIST/07B_01_scores_B_EARLY_MIDDLE_TO_LATE.npz", allow_pickle=True)

# Align Fold A and Fold B by pcap_uid
def align_pair(zm, zx):
    idx_x = {u: i for i, u in enumerate(zx["pcap_uid"])}
    order_x = np.array([idx_x[u] for u in zm["pcap_uid"]])
    assert np.array_equal(zm["y_true"], zx["y_true"][order_x])
    return zm["micro_probs"].astype(np.float64), zx["xgb_probs"][order_x].astype(np.float64), zm["y_true"].astype(int)

pmA, pxA, yA = align_pair(mA, xA)
pmB, pxB, yB = align_pair(mB, xB)

dev_grid = []
for op in ["geometric", "arithmetic", "power_sqrt", "harmonic", "rrf"]:
    for w1 in [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]:
        resA = calc_metrics(fuse(pmA, pxA, op, w1), yA)
        resB = calc_metrics(fuse(pmB, pxB, op, w1), yB)
        dev_grid.append({"op": op, "w_deep": w1, "w_xgb": round(1.0 - w1, 2), "foldA": resA, "foldB": resB})

# Pick winner strictly by Fold A Macro-F1 (tie-break Fold A Acc)
best_dev = max(dev_grid, key=lambda r: (r["foldA"]["macro_f1"], r["foldA"]["acc"]))

# 2. Evaluate frozen winner + neutral 50/50 geometric on 09B and 10B_DEV_FROZEN
COHORTS = [
    ("09B", "/home/bsierra/ltd-storage/results/final/INTERNAL-TEST/09B_internal_scores.npz"),
    ("10B_DEV_FROZEN", "/home/bsierra/ltd-storage/results/final/FUTURE-B/10B_scores_DEV_FROZEN.npz"),
]
SOTA = [
    ("VarCNN_dir", "authors_varcnn_seed42"),
    ("RoFiRe_10x", "authors_rofire_seed42"),
    ("DF", "authors_df_seed42"),
    ("NetCLR", "s9_netclr_author_original_v1"),
    ("Swallow_v2", "s11_swallow_authors_BNtrain_v2_seed42"),
    ("TikTok", "authors_tiktok_seed42"),
    ("WFCAT", "s12_wfcat_authors_iat_seed42"),
]

win_op = best_dev["op"]
win_w = best_dev["w_deep"]

plugin_results = []
vs_sota_contrasts = []
plugin_contrasts = []

for cname, ltd_path in COHORTS:
    z = np.load(ltd_path, allow_pickle=True)
    uids = z["pcap_uid"]
    dates = z["query_date"]
    y = z["y_true"].astype(int)
    pm = z["micro_probs"].astype(np.float64)
    px = z["macro_xgb_probs"].astype(np.float64)

    p_mxgb = fuse(pm, px, win_op, win_w)
    m_m = calc_metrics(pm, y)
    m_x = calc_metrics(px, y)
    m_mx = calc_metrics(p_mxgb, y)
    st_mx = paired_day_stats((p_mxgb.argmax(1) == y).astype(np.float64), (pm.argmax(1) == y).astype(np.float64), dates)
    plugin_results.append({"cohort": cname, "model": "LTD_Micro", "base": m_m, "fused": m_mx, "paired_gain": st_mx})
    plugin_contrasts.append(st_mx)

    for sname, sdir in SOTA:
        sp = f"/data/datasets_brayan/ltd-sota-2026/artifacts/sota/{sdir}/evaluation/{cname}/scores_sota_aligned.npz"
        sz = np.load(sp, allow_pickle=True)
        pkey = [k for k in sz.keys() if "prob" in k.lower()][0]
        ukey = [k for k in sz.keys() if "uid" in k.lower()][0]
        assert np.array_equal(uids, sz[ukey])
        ps = sz[pkey].astype(np.float64)
        pf = fuse(ps, px, win_op, win_w)
        mb = calc_metrics(ps, y)
        mf = calc_metrics(pf, y)
        st_gain = paired_day_stats((pf.argmax(1) == y).astype(np.float64), (ps.argmax(1) == y).astype(np.float64), dates)
        st_vs = paired_day_stats((p_mxgb.argmax(1) == y).astype(np.float64), (ps.argmax(1) == y).astype(np.float64), dates)
        plugin_results.append({"cohort": cname, "model": sname, "base": mb, "fused": mf, "paired_gain": st_gain})
        plugin_contrasts.append(st_gain)
        vs_sota_contrasts.append({"cohort": cname, "baseline": sname, **st_vs})

# Apply Holm-16 for plugin gains (8 deep models x 2 cohorts) and Holm-14 for Micro+XGB vs 7 SOTA
h16 = holm_adjust([c["exact_p"] for c in plugin_contrasts])
for item, hp in zip(plugin_results, h16):
    item["paired_gain"]["holm_16"] = hp

h14 = holm_adjust([c["exact_p"] for c in vs_sota_contrasts])
for item, hp in zip(vs_sota_contrasts, h14):
    item["holm_14"] = hp

out = {
    "dev_selection_winner": best_dev,
    "dev_top5": sorted(dev_grid, key=lambda r: (r["foldA"]["macro_f1"], r["foldA"]["acc"]), reverse=True)[:5],
    "dev_grid_count": len(dev_grid),
    "plugin_results_16": plugin_results,
    "micro_xgb_vs_7_sota_14": vs_sota_contrasts,
}
print(json.dumps(out, indent=2))
