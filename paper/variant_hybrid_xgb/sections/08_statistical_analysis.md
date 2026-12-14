<!-- VARIANT MANUSCRIPT | Section 8 | DRAFT 2026-12-14 -->

# 8. Statistical Analysis

All paired accuracy contrasts are evaluated at the capture-day cluster level using 2,500 paired bootstrap resamples (95% percentile CIs) and exact two-sided date-block sign-flip enumeration ($2^{11}=2{,}048$ on `09B`; $2^{16}=65{,}536$ on `Future-B`).

## 8.1 Plugin Robustness Family (16 Contrasts, Exact Holm-16)
Across all **16** `Deep + XGB (50/50)` vs. `Deep` contrasts (Table 2):
- **16/16** paired 95% day-block bootstrap confidence intervals are strictly positive (excluding zero).
- **8/8** internal (`09B`) contrasts achieve the minimum possible exact two-sided $p$-value of $2/2048 = 0.000977$, remaining statistically significant after Holm-16 adjustment ($p_{\text{Holm-16}} = 0.007812 < 0.01$).
- **8/8** future (`Future-B`) contrasts achieve the minimum possible exact two-sided $p$-value of $2/65536 = 0.000031$—meaning `Deep + XGB (50/50)` outperformed the standalone deep model on **every single one of the 16 future capture days** for all eight architectures—yielding $p_{\text{Holm-16}} = 0.000488 < 0.001$.

## 8.2 Comparative Benchmark Family (14 Contrasts, Exact Holm-14)
Comparing `Micro + XGB (50/50)` against each of the seven standalone adapted SOTA baselines (Table 3):
- **14/14** paired 95% bootstrap CIs are strictly positive.
- **7/7** internal (`09B`) contrasts yield exact $p = 0.000977$ and $p_{\text{Holm-14}} = 0.006836$ (strongest competitor `RoFiRe`: $+2.89$ pp, CI $[+2.55, +3.19]$).
- **7/7** future (`Future-B`) contrasts yield $p_{\text{Holm-14}} \le 0.000488$: against `Var-CNN` ($+5.28$ pp, CI $[+4.05, +6.40]$, exact $p = 0.000061$, $p_{\text{Holm-14}} = 0.000488$), and against the remaining six baselines ($+9.26$ to $+46.11$ pp, exact $p = 0.000031$, $p_{\text{Holm-14}} = 0.000427$).

Cross-cohort accuracy declines (`09B → Future-B`) are reported descriptively; no cross-cohort hypothesis test is claimed because `09B` and `Future-B` consist of disjoint capture populations.
