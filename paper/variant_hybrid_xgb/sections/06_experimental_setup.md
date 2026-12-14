<!-- VARIANT MANUSCRIPT | Section 6 | DRAFT 2026-12-14 -->

# 6. Experimental Setup and Evaluation Protocol

## 6.1 Source-Adapted SOTA Baselines
We compare against seven identifiable source-adapted implementations of published WF methods executed under the shared 65-class chronological DEV protocol:
- **DF (Sirinam et al., 2018):** author DFNet convolutional architecture adapted to 65 classes (5,000 directional cells).
- **Var-CNN (Bhat et al., 2019):** author directional ResNet18 branch (`direction-only` variant, 5,000 positions; timing/metadata branches not evaluated).
- **Tik-Tok (Rahman et al., 2020):** author ConvNet with 5,000-position directional-timing input.
- **NetCLR (Bahramali et al., 2023):** author DFsimCLR + NetAugment pretrained strictly on Historical DEV (100 epochs, batch 64, outgoing burst CDF indexing corrected).
- **Swallow BNtrain v2 (Shen et al., 2025):** author CIF (`2×1,000`), ResNet18, and BYOL with original target BN training mode restored (100 pretraining epochs, batch 32; collapsed v1 excluded).
- **RoFiRe (Jeon et al., 2026):** author DFVarNet with RMSNorm and DyWin augmentation (`10×` multiplier vs. `200×` upstream default, 5 source traces/class).
- **WFCAT (Gong et al., 2026):** author channel-wise attention network over `18×1,800` IAT histograms (30 max epochs, batch 16; collector timestamp-unit provenance remains an explicit caveat).

One training realization (seed 42) is evaluated per adapted baseline; results represent source-adapted comparisons rather than paper-exact reproductions.

## 6.2 Metrics and Paired Statistical Inference
We report four metrics: **Top-1 Accuracy**, **Macro-F1**, **Top-5 Accuracy**, and **Mean Reciprocal Rank (MRR × 100)**. Because traces collected on the same day share network and content conditions, all paired model contrasts account for capture-day clustering:
- **Uncertainty intervals:** pointwise 95% percentile confidence intervals from **2,500 paired capture-day bootstrap resamples** (11 days in `09B`, 16 days in `Future-B`).
- **Exact hypothesis tests:** two-sided **exact date-block sign-flip tests** enumerating all $2^{11}=2{,}048$ (`09B`) and $2^{16}=65{,}536$ (`Future-B`) day-level sign assignments, eliminating Monte Carlo approximation error.
- **Multiplicity control:** we apply Holm–Bonferroni adjustment separately to each pre-defined contrast family: **Holm-14** for `Micro + XGB (50/50)` vs. the 7 standalone SOTA baselines across 2 cohorts, and **Holm-16** for the plugin gain `Deep + XGB (50/50)` vs. `Deep` alone across all 8 deep models × 2 cohorts.
