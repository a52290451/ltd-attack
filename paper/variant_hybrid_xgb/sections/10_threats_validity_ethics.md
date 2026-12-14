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
