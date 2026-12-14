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
