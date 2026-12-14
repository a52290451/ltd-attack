<!-- VARIANT MANUSCRIPT | Section 7 | DRAFT 2026-12-14 -->

# 7. Experimental Results

## 7.1 Leak-Free Fusion Selection on Historical DEV
Across all **45 fusion configurations** evaluated strictly on DEV Fold A (`EARLY → MIDDLE`, $N=20{,}160$), **Geometric probability fusion** consistently outperformed Arithmetic, Power-Sqrt, Harmonic, and Reciprocal Rank Fusion (Table 1). Symmetric **Geometric `0.50 / 0.50`** achieved the highest DEV Fold A Macro-F1 (**87.73%**, Accuracy **88.23%**, Top-5 **97.22%**, MRR **92.28**) and transferred strongly to DEV Fold B (**91.01%** Macro-F1, **91.44%** Accuracy, **99.00%** Top-5, **94.74** MRR). Accordingly, `Geometric 50/50` was frozen as the single universal fusion rule for all subsequent evaluations—requiring zero weight tuning on `09B`, `Future-B`, or any SOTA baseline.

## 7.2 Main Comparative Results: `Micro + XGB (50/50)` vs. Seven SOTA Baselines
On **Internal Evaluation (`09B`, $N=14{,}687$, 11 days)**, `Micro + XGB (50/50)` reaches **97.10%** Top-1 accuracy (**97.02%** Macro-F1, **99.69%** Top-5, **98.31** MRR), improving over standalone `Micro` (95.00%) by **+2.10 pp** and over the strongest standalone SOTA baseline (`RoFiRe DyWin 10×`, 94.21%) by **+2.89 pp**.

On **Future Evaluation (`Future-B`, $N=18{,}543$, 16 days, 74-day gap)**, temporal distribution shift causes severe degradation across all standalone models: `Var-CNN (direction-only)` leads the standalone SOTA at **44.55%** Top-1 (80.98% Top-5), followed by `Micro` (43.12%), `RoFiRe` (40.57%), `DF` (39.23%), `NetCLR` (28.65%), `Swallow v2` (26.62%), `Tik-Tok` (17.68%), and `WFCAT` (3.72%). Standalone `XGB-BASE128` attains **23.33%** Top-1 (60.57% Top-5). Yet fusing `Micro + XGB (50/50)` reaches **49.83%** Top-1 accuracy (**49.16%** Macro-F1, **81.04%** Top-5, **63.60** MRR), outperforming `Micro` by **+6.71 pp** and `Var-CNN` by **+5.28 pp** in Top-1 while also surpassing `Var-CNN` in Top-5 accuracy (81.04% vs. 80.98%).

## 7.3 Model-Agnostic Plugin Effect Across All Eight Deep Models (16/16 Gains)
To test whether the robustness gain is specific to our CNN–Transformer or reflects a general complementarity between historical-only tabular engineering and deep WF classifiers, we apply the exact same frozen `XGB-BASE128` branch with the exact same `Geometric 50/50` rule to all seven adapted SOTA baselines (Table 2).

Every single model–cohort combination improves—**16 out of 16 positive gains**:
- **Internal (`09B`):** gains range from **+1.41 pp** (`Tik-Tok`: 93.99% → 95.40%) to **+3.42 pp** (`WFCAT`: 94.08% → **97.51%**), with `Swallow v2` gaining +3.27 pp (92.61% → 95.88%) and `Var-CNN` gaining +3.02 pp (91.37% → 94.40%).
- **Future (`10B_DEV_FROZEN`):** gains are even larger under 74-day temporal shift, ranging from **+3.90 pp** (`Var-CNN`: 44.55% → **48.45%**) and **+4.62 pp** (`RoFiRe`: 40.57% → **45.18%**) to **+4.88 pp** (`DF`: 39.23% → **44.11%**), **+5.06 pp** (`NetCLR`: 28.65% → **33.71%**), **+6.71 pp** (`Micro`: 43.12% → **49.83%**), **+7.95 pp** (`Tik-Tok`: 17.68% → **25.64%**), **+12.73 pp** (`Swallow v2`: 26.62% → **39.35%**), and **+13.95 pp** (`WFCAT`: 3.72% → **17.67%**).

Notably, **even the strongest shifted baseline (`Var-CNN`) gains +3.90 pp Top-1** when paired with `XGB-BASE128`, despite standalone `XGB-BASE128` scoring 21.22 pp lower than `Var-CNN` (23.33% vs. 44.55%).
