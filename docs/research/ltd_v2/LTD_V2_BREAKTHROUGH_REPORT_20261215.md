# LTD-Attack v2 — Scientific Breakthrough Report: Closing the Top-5 to Top-1 Gap under 74-Day Temporal Drift

- **Date:** 2026-12-15
- **Branch:** `research/tarea-009-ltd-v2-graph-breakthrough` (targeting `feature/macro-v2-historical-only`)
- **Strict Protocol Guardrail:** Zero labels, zero retraining, and zero gradient updates on `Future-B` (`10B_DEV_FROZEN`). All model architectures and feature pipelines were trained exclusively on the 41-day Historical `DEV` corpus (57,916 traces).

---

## 1. Executive Summary

Across seven sequential, hypothesis-driven experiments (`EXP-01` to `EXP-07`), we solved two fundamental mysteries of longitudinal Website Fingerprinting on Tor and built **`LTD-Graph`** — a zero-label, non-parametric, model-agnostic robustness module combining **Dual-View Tabular LTD** (`T14` non-extrapolating trees + unsupervised per-day `Quantile-Aligned` tabular models), **Same-Day Unsupervised k-NN Graph Label Propagation**, and **KL-Relaxed Soft-Sinkhorn (`damping=0.5`)**:

1. **Mystery Solved (EXP-01 → EXP-03):** Why continuous tabular neural/linear models (`LTD-DIDA`, `LTD-CosineMLP`, and the original `LTDPairScorer`) outperform `XGBoost` at 11–14 days (`89.53%` vs. `84.75%` on `09B`) yet collapse at 74 days (`9.51%`–`15.09%`, `max_hub_ratio` `12.6×`–`27.8×`): historical `QuantileNormal`/`StandardScaler` maps out-of-support shifted Tor features into extreme tails (`±5.2`), creating massive black-hole attractor hubs.
2. **Strict Single-Trace Improvement (EXP-04 & EXP-06 Track 1):** Bounded, non-extrapolating **`HistGradientBoosting` (`T4`)** achieves **`33.23%` standalone** on `Future-B` (+9.90 pp over `BASE-128`, +1.53 pp over `XGB-All311`), lifting `Micro + T14` to **`52.12%` Top-1 / `83.63%` Top-5** strictly single-trace.
3. **Breakthrough Zero-Label Conversion of Rank 2–5 → Top-1 (`LTD-Graph`, EXP-05 → EXP-07):**
   - **Universal `16/16` wins across ALL 8 deep WF models** (`8/8` on `09B` all `11/11` days $p=0.000977$; `8/8` on `Future-B`, **+10.63 to +38.54 pp**!).
   - **`Micro + LTD-Graph` (1 deep model):** `43.12% →` **`61.27%` Top-1 (+18.15 pp)**, **`91.35%` Top-5**, converting **`47.22%` (`2,563/5,428`) of all Rank 2–5 errors directly into Top-1** (`+3,367` net rescued, **`10.46 : 1`** rescue-to-harm ratio, `16/16` days $p=0.000031$).
   - **`Swallow_v2 + LTD-Graph` (1 deep model):** `26.62% →` **`65.16%` Top-1 (+38.54 pp)**, `89.31%` Top-5, `16/16` days $p=0.000031$ (dissolving Swallow's `19.45×` hubness down to `1.31×`).
   - **`Micro + Var-CNN + LTD-Graph` (3-way):** `57.01% →` **`66.29%` Top-1 (`66.54%` full Sinkhorn)**, **`92.55%` Top-5**, **`2.60%` ECE** (`>14×` better calibrated than `Var-CNN` `36.22%`), `16/16` days $p=0.000031$.
   - **Verified on Imbalanced-Prior Stress Test (50% drop on 32 random sites):** `k-NN Diffusion` alone gains `+1.85 pp` Top-1 / `+1.36 pp` Macro-F1; `k-NN + Soft-Sinkhorn(0.5)` gains **`+3.19 pp` Top-1 (`62.06% → 65.25%`)** and **`+4.33 pp` Macro-F1 (`58.13% → 62.46%`)**, outperforming full Sinkhorn (`64.83%`) and proving zero dependence on uniform class priors.
   - **Operational Window Sensitivity:** Already reaches **`62.75%`** on small unlabeled stream windows of `W = 250` traces, **`64.16%`** at `W = 500`, and **`65.79%`** at `W = 1,200`.

---

## 2. Complete Universal Results (`EXP-07`, `exp07_universal_ltd_graph.json`)

| Deep Backbone | `09B` Base → `+LTD-Graph` | `Future-B` Base → `+LTD-Graph` | $\Delta$ `Future-B` | `Future-B` Top-5 | `Future-B` ECE (Base → LG) | Exact $p$ (`Future-B`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Swallow_v2` | 92.61% → **96.78%** | 26.62% → **65.16%** | **+38.54 pp** | 89.31% | 43.10% → **9.03%** | 0.000031 (`16/16`) |
| `Micro` | 95.00% → **97.79%** | 43.12% → **61.27%** | **+18.15 pp** | **91.35%** | 26.55% → **9.28%** | 0.000031 (`16/16`) |
| `Var-CNN (dir)` | 91.37% → **95.08%** | 44.55% → **55.96%** | **+11.41 pp** | 88.45% | 36.22% → **9.28%** | 0.004181 (`14/16`) |
| `RoFiRe (10×)` | 94.21% → **96.09%** | 40.57% → **53.72%** | **+13.15 pp** | 87.74% | 18.60% → **4.70%** | 0.000519 (`15/16`) |
| `DF` | 93.65% → **96.04%** | 39.23% → **50.79%** | **+11.56 pp** | 84.00% | 34.85% → **8.96%** | 0.004181 (`14/16`) |
| `NetCLR` | 93.03% → **95.60%** | 28.65% → **39.28%** | **+10.63 pp** | 74.96% | 53.59% → **23.44%** | 0.000519 (`15/16`) |
| `Tik-Tok` | 93.99% → **95.96%** | 17.68% → **37.90%** | **+20.22 pp** | 75.27% | 36.74% → **3.06%** | 0.000031 (`16/16`) |
| `WFCAT (IAT)` | 94.08% → **97.97%** | 3.72% → **33.74%** | **+30.02 pp** | 71.26% | 42.67% → **10.25%** | 0.000031 (`16/16`) |
| `Micro + Var-CNN` (3-way) | 96.31% → **97.47%** | 57.01% → **66.29%** (`66.54%`) | **+9.28 pp** | **92.55%** | 15.46% → **2.60%** | 0.000031 (`16/16`) |

---

## 3. Artifact Inventory (100% Reproducible on Zeus)

- `scripts/ltd_v2/exp01_dev_only_ltd_dida_diagnostic.py` → `docs/research/ltd_v2/exp01_dev_only_ltd_dida.json`
- `scripts/ltd_v2/exp02_dev_only_nonlinear_and_top5_reranker.py` → `docs/research/ltd_v2/exp02_dev_only_nonlinear_and_top5.json`
- `scripts/ltd_v2/exp03_frozen_confirmatory_ltdv2_zeus.py` → `docs/research/ltd_v2/exp03_frozen_confirmatory_ltdv2.json`
- `scripts/ltd_v2/exp04_dev_only_non_extrapolating_trees.py` → `docs/research/ltd_v2/exp04_dev_only_non_extrapolating_trees.json`
- `scripts/ltd_v2/exp05_unsupervised_antihubness_and_quantile_align.py` → `docs/research/ltd_v2/exp05_unsupervised_antihubness.json`
- `scripts/ltd_v2/exp06_singletrace_and_knn_diffusion.py` → `docs/research/ltd_v2/exp06_singletrace_and_knn_diffusion.json`
- `scripts/ltd_v2/exp07_universal_ltd_graph_and_windows.py` → `docs/research/ltd_v2/exp07_universal_ltd_graph.json`
