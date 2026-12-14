<!-- VARIANT MANUSCRIPT | Section 2 | DRAFT 2026-12-14 -->

# 2. Related Work

## 2.1 Classical Feature-Engineered Website Fingerprinting
Early WF studies established that encrypted network traffic leaks website identity through packet direction, length, volume, burst structure, and timing metadata (Hintz, 2003; Herrmann et al., 2009). Classical attacks relied on manually engineered feature sets paired with distance-based or tree-based classifiers, including k-NN (Wang et al., 2014), cumulative traffic descriptors in CUMUL (Panchenko et al., 2016), and random-forest-based k-fingerprinting (Hayes and Danezis, 2016). While interpretable and computationally lightweight, standalone tabular classifiers were largely eclipsed in in-distribution accuracy by deep neural networks.

## 2.2 Deep Sequential and Representation-Learning Attacks
Deep learning shifted WF toward end-to-end classification of packet sequences. Rimmer et al. (2018) evaluated automated neural feature extraction, and Deep Fingerprinting (DF) demonstrated strong convolutional accuracy on 5,000-cell directional sequences (Sirinam et al., 2018). Var-CNN introduced dilated residual networks for data-efficient learning (Bhat et al., 2019), while Tik-Tok (Rahman et al., 2020) and WFCAT (Gong et al., 2026) incorporated packet timing and inter-arrival time (IAT) attention. WF-Transformer applied self-attention to capture intra-visit temporal dependencies (Zhou et al., 2024).

To improve generalization across changing acquisition conditions, recent methods emphasize augmentation and representation transfer: Triplet Fingerprinting (Sirinam et al., 2019), NetCLR with trace augmentation and contrastive pretraining (Bahramali et al., 2023), Swallow via consistent feature learning (Shen et al., 2025), and RoFiRe via improved normalization and DyWin augmentation (Jeon et al., 2026).

## 2.3 Temporal Distribution Shift and Concept Drift in WF
Critical evaluations highlighted how realistic browsing, acquisition conditions, and time elapsed between training and testing substantially reduce WF effectiveness (Juarez et al., 2014; Wang and Goldberg, 2016; Cherubin et al., 2022; Jansen et al., 2024). Shusterman et al. (2026) quantified temporal degradation and studied periodic retraining and adaptation; Yi et al. (2026) proposed adaptive self-training (Aion); and Yuan et al. (2026) examined feature resilience under drift in hidden-service fingerprinting.

## 2.4 Positioning of This Work
Unlike adaptive methods that require unlabeled or labeled target-period traffic to update model parameters, we evaluate strictly **frozen** classifiers under a standard single-trace threat model. Rather than competing solely through deeper neural backbones, we demonstrate that a **leak-free, multi-objective historical-only tabular branch (`XGB-BASE128`)** is systematically complementary to *all* major families of deep WF models—convolutional, residual, contrastive, transformer, and timing-attention—delivering consistent robustness gains across both near-term and 74-day-shifted evaluation cohorts.
