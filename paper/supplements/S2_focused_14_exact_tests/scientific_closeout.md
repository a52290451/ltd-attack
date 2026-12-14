# LTD-ATTACK: scientific closeout of seven source-adapted SOTA baselines

## Experimental scope
Two retrospective frozen cohorts contain 65 monitored classes each: Historical 09B (n=14,687; 11 capture dates) and Future-B (n=18,543; 16 capture dates). Historical-only B selected each model's epoch on DEV_LATE; C refit used the historical development population. Future-B was not used for model fitting or selection. These are source-adapted variants, NOT full numerically identical published original implementations.

## 09B (14687 captures, 11 days)

| Method | Accuracy (%) | Macro-F1 (%) | Top-5 (%) | MRR (x100) |
|---|---:|---:|---:|---:|
| LTD-Micro | 95.00 | 94.82 | 99.02 | 96.85 |
| LTD-Macro | 84.07 | 83.95 | 98.52 | 90.39 |
| LTD-Hybrid | 97.44 | 97.38 | 99.82 | 98.53 |
| DF (adapted) | 93.65 | 93.62 | 99.09 | 96.07 |
| VarCNN direction only | 91.37 | 91.31 | 98.75 | 94.62 |
| Tik-Tok (adapted) | 93.99 | 93.95 | 99.17 | 96.27 |
| NetCLR (adapted) | 93.03 | 92.97 | 99.16 | 95.72 |
| RoFiRe DyWin 10x | 94.21 | 94.14 | 99.28 | 96.45 |
| WFCAT IAT | 94.08 | 93.58 | 98.75 | 96.15 |
| Swallow BNtrain v2 | 92.61 | 92.46 | 98.48 | 95.18 |

## 10B_DEV_FROZEN (18543 captures, 16 days)

| Method | Accuracy (%) | Macro-F1 (%) | Top-5 (%) | MRR (x100) |
|---|---:|---:|---:|---:|
| LTD-Micro | 43.12 | 44.13 | 72.40 | 56.15 |
| LTD-Macro | 22.30 | 18.33 | 57.99 | 38.65 |
| LTD-Hybrid | 49.45 | 49.26 | 80.56 | 63.06 |
| DF (adapted) | 39.23 | 38.01 | 74.85 | 54.85 |
| VarCNN direction only | 44.55 | 42.99 | 80.98 | 60.21 |
| Tik-Tok (adapted) | 17.68 | 16.07 | 50.71 | 33.18 |
| NetCLR (adapted) | 28.65 | 26.62 | 65.73 | 45.43 |
| RoFiRe DyWin 10x | 40.57 | 38.59 | 74.21 | 55.40 |
| WFCAT IAT | 3.72 | 2.82 | 14.21 | 10.96 |
| Swallow BNtrain v2 | 26.62 | 26.14 | 57.34 | 41.08 |

## Date-paired inference on Hybrid accuracy

The 14 accuracy contrasts constitute a focused posthoc family. The table reports the previously frozen 95% percentile date-cluster bootstrap CIs and newly enumerated exact two-sided date-block sign-flip p-values with Holm adjustment for this 14-test family. These procedures are not test/CI inversions.

| Cohort | Adapted SOTA | Hybrid minus SOTA (pp) | 95% CI (pp) | Exact two-sided p | Exact Holm-14 p |
|---|---|---:|---|---:|---:|
| 09B | DF (adapted) | +3.79 | [3.40, 4.15] | 0.000977 | 0.006836 |
| 09B | VarCNN direction only | +6.07 | [5.52, 6.58] | 0.000977 | 0.006836 |
| 09B | Tik-Tok (adapted) | +3.45 | [3.08, 3.90] | 0.000977 | 0.006836 |
| 09B | NetCLR (adapted) | +4.41 | [3.93, 4.96] | 0.000977 | 0.006836 |
| 09B | RoFiRe DyWin 10x | +3.23 | [2.83, 3.57] | 0.000977 | 0.006836 |
| 09B | WFCAT IAT | +3.36 | [2.92, 3.81] | 0.000977 | 0.006836 |
| 09B | Swallow BNtrain v2 | +4.83 | [4.17, 5.52] | 0.000977 | 0.006836 |
| 10B_DEV_FROZEN | DF (adapted) | +10.22 | [8.75, 11.47] | 0.000031 | 0.000427 |
| 10B_DEV_FROZEN | VarCNN direction only | +4.90 | [3.47, 6.24] | 0.000214 | 0.001709 |
| 10B_DEV_FROZEN | Tik-Tok (adapted) | +31.77 | [30.35, 32.89] | 0.000031 | 0.000427 |
| 10B_DEV_FROZEN | NetCLR (adapted) | +20.80 | [19.50, 21.91] | 0.000031 | 0.000427 |
| 10B_DEV_FROZEN | RoFiRe DyWin 10x | +8.89 | [7.77, 9.91] | 0.000031 | 0.000427 |
| 10B_DEV_FROZEN | WFCAT IAT | +45.73 | [44.47, 46.90] | 0.000031 | 0.000427 |
| 10B_DEV_FROZEN | Swallow BNtrain v2 | +22.83 | [21.46, 24.24] | 0.000031 | 0.000427 |

## Descriptive temporal change (percentage points)

| Method | Accuracy historical | Accuracy future | Future minus historical |
|---|---:|---:|---:|
| LTD-Micro | 95.00 | 43.12 | -51.89 |
| LTD-Macro | 84.07 | 22.30 | -61.76 |
| LTD-Hybrid | 97.44 | 49.45 | -47.99 |
| DF (adapted) | 93.65 | 39.23 | -54.42 |
| VarCNN direction only | 91.37 | 44.55 | -46.82 |
| Tik-Tok (adapted) | 93.99 | 17.68 | -76.31 |
| NetCLR (adapted) | 93.03 | 28.65 | -64.38 |
| RoFiRe DyWin 10x | 94.21 | 40.57 | -53.64 |
| WFCAT IAT | 94.08 | 3.72 | -90.36 |
| Swallow BNtrain v2 | 92.61 | 26.62 | -65.99 |

## Interpretation
LTD-Hybrid achieved the highest accuracy among the evaluated adapted variants in both cohorts. Historical Hybrid accuracy was 97.44%; Future-B was 49.45%. The next highest SOTA accuracy was RoFiRe in 09B (94.21%) and VarCNN's direction-only branch in Future-B (44.55%).
These findings are bounded by the model implementations, site selection, frozen cohorts, and single-seed setup. In Future-B, VarCNN direction Top-5 slightly exceeded Hybrid's (80.98% vs 80.56%); avoid claiming universal dominance across metrics.
Observed temporal degradation is DESCRIPTIVE; its statistical significance was not tested as a cross-cohort contrast.

## Statistical interpretation and multiplicity
The 168 originally computed Monte Carlo date-swap p-values and their Holm-168 adjustments are retained in the supplemental CSV. The focused 14-test Holm family was specified after inspection of project results, so its significance cannot be presented as prospectively confirmatory. Exact sign-flip results are supplied as a more precise sensitivity for the focused accuracy comparisons. Only 11/16 dates and the exchangeability assumption constrain these tests.

## Threats to validity
1. Author-source adapters differ from full published methods; most notably direction-only VarCNN, reduced DyWin RoFiRe, modified NetCLR pretraining and Swallow BNtrain v2.
2. Frozen 65-site Future-B population is retrospective and may be conditional on future collection availability.
3. Training uses single seeds; bootstrap over days is not a substitute for seed variability.
4. WFCAT timestamp-unit provenance is not fully closed; do not explain its future deterioration mechanistically.
5. Date-block label-swap tests are conditional/exchangeability inference, not prospectively randomized tests.
6. Swallow v1 collapsed and was excluded; v2 is a separately versioned adapted BNtrain run, not paper exact.

## Publication decision
The retrospective benchmark is reproducible and ready for reporting AS AN ADAPTED-SOTA COMPARISON. A claim of superiority over exact original papers or unseen future datasets is not supported.

