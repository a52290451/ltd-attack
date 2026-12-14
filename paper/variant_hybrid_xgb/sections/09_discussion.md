<!-- VARIANT MANUSCRIPT | Section 9 | DRAFT 2026-12-14 -->

# 9. Discussion and Mechanistic Insights

## 9.1 Why a 23.33% Standalone Tabular Model Boosts Every Deep Classifier
A striking result of our study is that `XGB-BASE128`, despite achieving only 23.33% standalone Top-1 accuracy on `Future-B`, boosts *every* deep model by **+3.90 pp to +13.95 pp**—including `Var-CNN` (+3.90 pp) and `Micro` (+6.71 pp). Two properties explain this phenomenon:
1. **High ranking recall despite Top-1 shift:** `XGB-BASE128` retains **60.57% Top-5 accuracy** on `Future-B`, indicating that its probability distribution continues to concentrate substantial mass on the true website class even when the single Top-1 argmax shifts under drift.
2. **Structural error orthogonality:** Deep neural models rely heavily on local packet-sequence motifs, burst positions, and timing patterns that are sensitive to browser updates and resource-reordering changes. In contrast, `BASE-128` captures global, non-redundant descriptors—cumulative volume distributions, size-histogram structure, directional n-gram sparsity, and spectral energy—selected specifically for balanced discriminability, temporal stability, and site persistence (`min(D, T, P)`). Under **geometric probability fusion**, a class receives high joint support only when both views assign non-negligible probability, suppressing overconfident single-modality misclassifications.

## 9.2 Why Geometric Fusion Beats Arithmetic and Rank Aggregators
In DEV Fold A selection across 45 variants, Geometric fusion (`87.73%` F1) outperformed Arithmetic, Power-Sqrt, Harmonic, and RRF. Because deep WF softmax outputs are frequently sharp (high confidence even on shifted errors), arithmetic averaging allows an overconfident erroneous deep prediction to dominate the sum. Geometric fusion operates in log-probability space, acting as a soft logical AND that penalizes hypotheses strongly rejected by either branch.

## 9.3 Practical Advantage: Standard Single-Trace Deployment
Unlike adaptive WF methods or longitudinal memory frameworks that require labeled target-period updates or an operational reference bank, `XGB-BASE128` adds negligible CPU inference overhead and zero external state. Any existing deep WF classifier can be upgraded into a more drift-resilient hybrid simply by pairing its frozen softmax output with `XGB-BASE128` via symmetric `0.50 / 0.50` geometric fusion.
