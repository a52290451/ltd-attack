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
