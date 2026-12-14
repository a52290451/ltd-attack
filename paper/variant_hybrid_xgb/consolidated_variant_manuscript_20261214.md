<!-- VARIANT MANUSCRIPT (MICRO+XGB / BENCHMARK PLUGIN) | DRAFT 2026-12-14 | Isolated from locked LTD-Attack manuscript -->

# Historical-Only Feature Engineering as a Complementary Robustness Layer for Deep Website Fingerprinting on Tor under Temporal Distribution Shift

**Abstract**

Website fingerprinting (WF) poses a persistent threat to the privacy guarantees of anonymous communication networks such as Tor, yet deep neural classifiers trained on packet-level sequences suffer severe accuracy degradation as website content, browser behavior, and network conditions evolve over time. While recent research pursues specialized neural architectures, self-supervised pretraining, or test-time adaptation, the role of leak-free tabular feature engineering as a complementary robustness layer for frozen deep classifiers remains underexplored.

In this work, we present a strictly historical-only, multi-objective feature selection methodology that jointly optimizes inter-site discriminability, temporal stability, site-level persistence, and dual-space redundancy reduction, producing a compact 128-feature tabular representation (`BASE-128`) paired with a frozen gradient-boosted decision tree classifier (`XGBoost`). Using a retrospective closed-world benchmark of 91,146 Tor traffic traces across 65 monitored websites and 68 capture days, we evaluate probability-level geometric fusion (`0.50 / 0.50`, selected strictly on chronological historical development folds from 45 candidate fusion rules) without adaptation to either the internal (11-day) or future (16-day, 74-day gap) evaluation cohorts.

Our empirical evaluation establishes two main findings. First, fusing our sequential CNN–Transformer classifier with `XGB-BASE128` achieves top-1 accuracies of **97.10%** and **49.83%** (**81.04%** top-5) on the internal and future cohorts, outperforming all seven source-adapted WF baselines in **14/14** paired accuracy contrasts (exact Holm-14 $p \le 0.0068$), including gains of **+2.89 pp** over RoFiRe (internal) and **+5.28 pp** over Var-CNN (future). Second, fusing the same frozen `XGB-BASE128` branch with *every* evaluated deep baseline produces statistically significant accuracy improvements in **16/16** model–cohort combinations (exact Holm-16 $p \le 0.0078$), raising future accuracy by **+3.90 pp to +13.95 pp** across convolutional, residual, self-supervised, and timing-attention architectures. These results demonstrate that leak-free tabular feature engineering serves as a lightweight, model-agnostic, single-trace robustness layer that systematically mitigates temporal distribution shift without requiring test-time adaptation.

**Keywords:** Website fingerprinting; Tor; temporal distribution shift; feature engineering; hybrid classification; gradient boosting; temporal generalization.

---

<!-- VARIANT MANUSCRIPT | Section 1 | DRAFT 2026-12-14 -->

# 1. Introduction

Website fingerprinting (WF) is a passive traffic analysis technique that infers the websites visited by users of anonymity networks such as Tor solely from observable metadata in encrypted packet streams, including packet direction, size, volume, and timing (Hintz, 2003; Herrmann et al., 2009; Wang et al., 2014). Over the past decade, deep learning architectures—spanning convolutional neural networks (Sirinam et al., 2018), dilated residual networks (Bhat et al., 2019), timing-aware models (Rahman et al., 2020; Gong et al., 2026), transformers (Zhou et al., 2024), and self-supervised or augmentation-based representation learners (Bahramali et al., 2023; Shen et al., 2025; Jeon et al., 2026)—have achieved high classification accuracy under temporally bounded evaluation conditions.

However, sustaining classification performance over time remains a fundamental open challenge. Websites continuously modify their page structure, third-party assets, and resource-loading patterns, while browser versions and Tor network conditions evolve concurrently. Consequently, models trained on historical traffic experience pronounced performance deterioration on subsequently collected traces (Juarez et al., 2014; Shusterman et al., 2026). Following Gama et al. (2014), we use the term *temporal distribution shift* to describe changes in the joint distribution of traffic observations and labels over time without assuming a single isolated causal mechanism of concept drift.

A central question in WF under temporal distribution shift is whether classical engineered traffic descriptors have become obsolete in the era of deep sequence models, or whether carefully selected tabular descriptors capture complementary structural signals that deep packet-sequence classifiers overlook when traffic evolves. Prior attempts to combine engineered features with deep networks often suffered from either high feature redundancy or *future-informed* feature selection—selecting "invariant" features by comparing historical and future distributions directly, which leaks target-period information and invalidates unseen-future claims.

In this paper, we investigate whether a strictly **historical-only, multi-objective tabular feature engineering pipeline** paired with a frozen gradient-boosted tree classifier (`XGBoost` on `BASE-128`) can act as a **general, model-agnostic robustness layer** for deep WF models under temporal distribution shift. Crucially, our framework operates under the standard **single-trace passive adversary** threat model: at inference time, every model remains completely frozen, requires no test-time adaptation, and requires no auxiliary reference database of recent visits.

We evaluate this hypothesis on a retrospective closed-world benchmark of **91,146 Tor traffic traces** across **65 monitored websites** spanning **68 capture days**, partitioned chronologically into a 41-day development corpus (`57,916` traces), an 11-day internal evaluation cohort (`14,687` traces), and a 16-day future evaluation cohort (`18,543` traces) separated by a **74-day temporal gap**. Using strictly chronological development folds to select the fusion rule among 45 candidate operators and weights, symmetric geometric probability fusion (`0.50 / 0.50`) emerges as the top development configuration.

Our main contributions are fourfold:

1. **Leak-free historical-only multi-objective feature engineering (`BASE-128`).** We formalize a chronological feature-selection pipeline that evaluates 311 candidate descriptors strictly within historical development data across three axes—inter-site discriminability (D), temporal stability (T), and site-level persistence (P)—combined with dual-space redundancy clustering (`311 → 148 → 128` non-redundant features).
2. **Leak-free fusion operator selection.** We benchmark 45 probability-fusion configurations (five operators across nine weight pairs) strictly on chronological development folds, establishing symmetric geometric fusion (`0.50 / 0.50`) as the optimal rule without touching internal or future evaluation cohorts.
3. **State-of-the-art comparative performance without test-time adaptation.** Our frozen `Micro + XGB-BASE128` hybrid achieves **97.10%** internal accuracy and **49.83%** future accuracy (**81.04%** top-5), significantly outperforming all seven source-adapted WF baselines in **14/14** paired contrasts (exact Holm-14 $p \le 0.0068$).
4. **Model-agnostic plugin robustness across the entire WF benchmark.** Fusing the exact same frozen `XGB-BASE128` classifier with each of the eight evaluated deep models (`Micro`, `Var-CNN`, `RoFiRe`, `DF`, `NetCLR`, `Swallow v2`, `Tik-Tok`, and `WFCAT`) yields statistically significant accuracy gains in **16/16** model–cohort pairs (exact Holm-16 $p \le 0.0078$), improving future top-1 accuracy by **+3.90 pp to +13.95 pp**.

---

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

---

<!-- VARIANT MANUSCRIPT | Section 3 | DRAFT 2026-12-14 -->

# 3. Problem Setting and Threat Model

## 3.1 Threat Model
We consider the standard local passive network adversary in Tor website fingerprinting (Wang et al., 2014; Sirinam et al., 2018; Bhat et al., 2019). The adversary observes encrypted traffic between a Tor client and its entry guard without decrypting payloads or actively modifying packets. From each delimited visit trace $x_i$, the adversary observes packet directions, packet sizes, and inter-packet timestamps.

Crucially, **no auxiliary deployment-time reference bank and no test-time adaptation are assumed**. Once trained on historical data, all model parameters, scalers, and feature definitions remain permanently frozen during inference. We operate in a closed-world setting over $K=65$ monitored website classes ($\mathcal{Y}=\{1,\ldots,65\}$). Visit segmentation, concurrent browsing separation, and open-world unknown-site detection are outside the scope of this study.

## 3.2 Hybrid Single-Trace Classification Formulation
For any single query trace $x_i$, we extract two complementary views:
1. A **sequential view** $x_i^{\text{seq}}$ (packet direction, size, or timing sequences, according to the deep model's native input specification), producing a calibrated class-probability vector $p_{\text{deep}}(y \mid x_i^{\text{seq}}) \in \Delta^{K-1}$.
2. A **tabular aggregate view** $x_i^{\text{tab}} \in \mathbb{R}^{128}$ corresponding to our frozen `BASE-128` descriptor set, producing a class-probability vector $p_{\text{xgb}}(y \mid x_i^{\text{tab}}) \in \Delta^{K-1}$ via a frozen `XGBoost` classifier.

A probability-level fusion operator $\mathcal{F}_w$ combines both frozen distributions into a unified prediction:
$$\hat{y}_i = \arg\max_{k \in \mathcal{Y}} \mathcal{F}_w\!\left(p_{\text{deep}}(y \mid x_i^{\text{seq}}),\, p_{\text{xgb}}(y \mid x_i^{\text{tab}})\right)_k.$$

## 3.3 Temporal Distribution Shift and Chronological Generalization
Let $P_t(X,Y) = P_t(Y \mid X) P_t(X)$ denote the joint distribution of traffic traces and website classes in observation period $t$. Temporal distribution shift encompasses both covariate shift in $P_t(X)$ and conditional concept drift in $P_t(Y \mid X)$, which cannot be separated from classification accuracy alone (Gama et al., 2014). Our objective is to evaluate whether combining frozen deep sequence models with leak-free tabular feature engineering improves chronological generalization across two unseen future periods without updating any parameters.

---

<!-- VARIANT MANUSCRIPT | Section 4 | DRAFT 2026-12-14 -->

# 4. Methodology

## 4.1 Strictly Historical-Only Feature Engineering (`BASE-128`)
A common pitfall in drift-resilient feature engineering is *future-informed selection*—choosing features whose distributions appear stable between historical and future datasets. Such procedures leak future distributional information into the feature basis. To eliminate leakage completely, our feature-selection pipeline accesses **exclusively the 41-day historical development corpus (`DEV`)**, partitioned chronologically into `DEV_EARLY` (14 days), `DEV_MIDDLE` (14 days), and `DEV_LATE` (13 days). Neither the internal evaluation cohort nor the future cohort participates in candidate filtering, ranking, clustering, or subset sizing.

1. **Candidate eligibility (Stage 01A):** Starting from 320 numerical traffic descriptors (volume, packet-size statistics, burst structure, cumulative curves, directional n-grams, and spectral energy), 9 zero-variance features are removed, yielding **311 non-constant DEV-eligible features**.
2. **Multi-objective longitudinal scoring (Stages 02–04):** Every candidate feature $f$ is scored across the three chronological DEV periods along three normalized percentile axes:
   - **Discriminability ($D$):** worst-period mean percentile of normalized Mutual Information, $\eta^2$, and Kruskal–Wallis $\varepsilon^2$ across the 65 websites.
   - **Temporal stability ($T$):** worst pairwise period shift across site-balanced Kolmogorov–Smirnov distance, robustly scaled Wasserstein distance, and normalized median displacement.
   - **Site-level persistence ($P$):** worst-period preservation of site-level median fingerprints measured via Spearman rank correlation, intra-site drift-to-separation ratio, and identity retrieval MRR / Top-5.
3. **Dual-space redundancy clustering (Stages 05–06A):** Features exhibiting $|\rho_{\text{sample}}| \ge 0.95$ across all 57,916 DEV traces *and* $|\rho_{\text{longitudinal}}| \ge 0.95$ across 195 site-period profiles (with consistent sign) are grouped via complete-linkage clustering, reducing 311 features to **148 non-redundant clusters** (52.4% dimensionality reduction). One representative per cluster is frozen by lexicographically maximizing $\min(D, T, P)$, followed by geometric mean, arithmetic mean, and minimum imbalance $\max - \min$.
4. **Parsimonious subset selection (Stage 06B-R1):** Nested subsets of the 148 representatives are evaluated on chronological DEV folds (`EARLY → MIDDLE` and `EARLY+MIDDLE → LATE`) across Logistic Regression (converged at `max_iter=3000`, 0 warnings), Random Forest, and XGBoost. Predictive performance plateaus between 128 and 148 features, freezing **`BASE-128`** (primary temporal score `0.6811`, mean Macro-F1 `0.6883`) as our canonical tabular representation.

## 4.2 Tabular Branch (`XGB-BASE128`)
The tabular branch is a standard multi-class gradient-boosted decision tree classifier (`XGBoost`) trained strictly on the `BASE-128` features extracted from historical training traces. Once fitted on the 57,916-trace DEV corpus, `XGB-BASE128` outputs a 65-class probability distribution $p_{\text{xgb}}(y \mid x_i^{\text{tab}})$ for any single query trace without requiring scaling across future cohorts or historical lookup tables.

## 4.3 Sequential Deep Branch (`Micro`) and SOTA Benchmark Models
Our primary sequential branch (`Micro`) is a hybrid **CNN–Transformer** operating on 3,000-position packet direction and size sequences, trained for 30 epochs (seed 42) strictly on historical DEV. To test whether `XGB-BASE128` generalizes beyond our own sequential model, we additionally evaluate **seven source-adapted SOTA deep WF models**—`DF` (Sirinam et al., 2018), `Var-CNN` direction-only (Bhat et al., 2019), `Tik-Tok` (Rahman et al., 2020), `NetCLR` (Bahramali et al., 2023), `Swallow BNtrain v2` (Shen et al., 2025), `RoFiRe DyWin 10×` (Jeon et al., 2026), and `WFCAT IAT` (Gong et al., 2026)—trained under the exact same 65-class chronological DEV protocol.

## 4.4 Leak-Free Fusion Operator Selection
Rather than fixing a fusion rule ad hoc or tuning on future cohorts, we systematically evaluate **45 probability-fusion configurations** strictly on historical DEV Fold A (`EARLY → MIDDLE`, $N=20{,}160$) and validate transfer on DEV Fold B (`EARLY+MIDDLE → LATE`, $N=18{,}658$), crossing five operators—**Geometric** ($p_k \propto p_{1,k}^w p_{2,k}^{1-w}$), **Arithmetic** ($w p_{1,k} + (1-w) p_{2,k}$), **Power-Sqrt** ($w\sqrt{p_{1,k}} + (1-w)\sqrt{p_{2,k}}$), **Harmonic**, and **Reciprocal Rank Fusion (RRF)**—with nine weights $w \in \{0.30, 0.35, \ldots, 0.70\}$. The single winner selected by DEV Fold A Macro-F1 is **symmetric geometric fusion (`w = 0.50 / 0.50`)**:
$$p_{\text{hyb}}(y=k \mid x_i) = \frac{\exp\!\left(0.50\log \tilde{p}_{\text{deep},k} + 0.50\log \tilde{p}_{\text{xgb},k}\right)}{\sum_{j=1}^{K} \exp\!\left(0.50\log \tilde{p}_{\text{deep},j} + 0.50\log \tilde{p}_{\text{xgb},j}\right)},$$
where $\tilde{p} = \max(p, 10^{-12})$. This single frozen rule is then applied identically—with zero per-model weight tuning—to `Micro` and to all seven SOTA baselines on both evaluation cohorts.

---

<!-- VARIANT MANUSCRIPT | Section 5 | DRAFT 2026-12-14 -->

# 5. Datasets and Chronological Evaluation Protocol

## 5.1 Corpus Composition
Our retrospective closed-world benchmark comprises **91,146 Tor traffic traces** across **65 monitored websites** collected over **68 distinct capture days** between November 2025 and April 2026:

| Dataset / Partition | Capture Period | Traces | Capture Days | Sites | Role |
|---|---|---:|---:|---:|---|
| **Dataset A — Historical** | 2025-11-18 – 2026-01-08 | **72,603** | **52** | **65** | Development + Internal Eval |
| · DEV Early | 2025-11-18 – 2025-12-01 | 19,098 | 14 | 65 | Chronological DEV Fold A/B train |
| · DEV Middle | 2025-12-02 – 2025-12-15 | 20,160 | 14 | 65 | Fold A valid / Fold B train |
| · DEV Late | 2025-12-16 – 2025-12-28 | 18,658 | 13 | 65 | Fold B valid / SOTA epoch select |
| · **Internal Evaluation (09B)** | 2025-12-29 – 2026-01-08 | **14,687** | **11** | **65** | Frozen near-term evaluation |
| **Dataset B — Future (10B)** | 2026-03-23 – 2026-04-07 | **18,543** | **16** | **65** | Frozen shifted evaluation (74d gap) |
| **Total (A + B)** | 2025-11-18 – 2026-04-07 | **91,146** | **68** | **65** | Exact `pcap_uid` alignment |

## 5.2 Chronological Discipline and Alignment
All models are developed exclusively on the 41-day DEV corpus (`57,916` traces): hyperparameters and epochs are selected on `DEV_LATE` (`18,658` traces) after training on `DEV_EARLY + DEV_MIDDLE` (`39,258` traces), followed by a single frozen refit on all `57,916` DEV traces. The exact same frozen checkpoints are evaluated without modification on both `09B` (`14,687` traces, 11 days) and `Future-B` (`18,543` traces, 16 days, 74 days after the last historical date). Every sequential and tabular probability matrix is aligned 1-to-1 by immutable capture identifier (`pcap_uid`) and canonical 65-class label order (`aligned = True` verified across 100% of models).

---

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

---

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

---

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

---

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

---

<!-- VARIANT MANUSCRIPT | Section 10 | DRAFT 2026-12-14 -->

# 10. Threats to Validity and Ethics

## 10.1 Internal and Construct Validity
Although feature selection (`BASE-128`), model training, and fusion-operator selection (`Geometric 50/50`) were strictly confined to the 41-day historical DEV corpus, the benchmark itself is **retrospective**: the common set of 65 websites may reflect site availability across both acquisition periods, and prior exploratory analyses had inspected the datasets. Furthermore, temporal performance degradation between `09B` and `Future-B` reflects interacting changes in website content, browser behavior, and Tor network conditions rather than an isolated causal mechanism of concept drift.

## 10.2 Comparative and External Validity
The seven comparison models are identifiable source-adapted implementations trained for one realization (seed 42) under modified computational budgets (e.g., `Var-CNN` direction-only, `RoFiRe DyWin 10×`, reduced pretraining epochs for `NetCLR` and `Swallow BNtrain v2`). The unresolved collector timestamp-unit provenance relevant to `WFCAT` limits causal interpretation of its pronounced temporal drop. External validity is bounded by the 65-site closed-world assumption and delimited single-visit traces; open-world detection, concurrent browsing, and performance against WF defenses (e.g., WTF-PAD, FRONT) require dedicated future evaluation on independently collected prospective traffic.

## 10.3 Statistical Validity and Reproducibility
Capture-day clustering accounts for within-day dependence across 11 internal and 16 future dates, but cannot capture seed-to-seed variance for single-seed baselines or arbitrary long-range serial dependence. All probability evaluations and exact statistical tests are fully reproducible in CPU from frozen `pcap_uid`-aligned `.npz` artifacts via `scripts/variant_xgb/eval_micro_xgb_and_sota_plugin_v1.py`.

## 10.4 Ethical Considerations
Website fingerprinting research has dual-use implications for anonymity systems. This study evaluates website-class predictability in a bounded research benchmark and does not identify individual users. All traffic acquisition, retention, and artifact dissemination must adhere to institutional authorization, data minimization, and responsible disclosure practices so that findings inform stronger temporal privacy defenses rather than unauthorized user surveillance.

---

<!-- VARIANT MANUSCRIPT | Section 11 | DRAFT 2026-12-14 -->

# 11. Conclusion and Future Work

We demonstrated that strictly historical-only, multi-objective tabular feature engineering (`BASE-128` + `XGBoost`) provides a simple, leak-free, and model-agnostic robustness layer for deep Tor website fingerprinting classifiers under temporal distribution shift. Selected exclusively on chronological historical development folds from 45 candidates, symmetric `0.50 / 0.50` geometric probability fusion yields two decisive empirical findings across 91,146 Tor traces and 65 monitored websites: (1) our frozen `Micro + XGB-BASE128` hybrid achieves **97.10%** internal and **49.83%** future top-1 accuracy (**81.04%** top-5), outperforming all seven source-adapted SOTA baselines in **14/14** paired contrasts (exact Holm-14 $p \le 0.0068$); and (2) pairing the exact same frozen `XGB-BASE128` branch with *every* evaluated deep model produces statistically significant accuracy gains in **16/16** model–cohort combinations (exact Holm-16 $p \le 0.0078$), raising future accuracy by **+3.90 pp to +13.95 pp** without test-time adaptation or auxiliary reference banks.

Future work includes prospective blind validation on independently acquired traffic (with synchronized NTP provenance), multi-seed evaluation of adapted baselines, extension to open-world and defended Tor traffic, and investigation of the remaining Top-5 to Top-1 ranking gap (31.21 pp in `Micro + XGB` on `Future-B`).
