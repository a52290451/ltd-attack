<!-- LTD-ATTACK | APPROVED / EDITORIALLY LOCKED | 2026-12-08 | Author-provided canonical English text. Do not silently replace or paraphrase. -->
# LTD-Attack: Longitudinally Informed Website Fingerprinting on Tor under Temporal Distribution Shift

**Abstract**

Website fingerprinting (WF) poses a significant threat to the privacy of Tor users by enabling website identification through observable patterns in encrypted network traffic. However, the effectiveness of existing methods can deteriorate substantially as traffic characteristics evolve over time. In this work, we introduce LTD-Attack, a longitudinally informed website fingerprinting framework that integrates complementary traffic representations at different temporal scales. LTD-Micro characterizes traffic patterns within individual website visits, whereas LTD-Macro combines aggregate traffic characteristics with historical observations of candidate websites. LTD-Hybrid integrates their class-probability distributions into a unified prediction.

We evaluate the proposed framework in a retrospective closed-world benchmark comprising 91,146 traffic traces from 65 websites, comparing the three LTD configurations against seven source-adapted baselines across two chronologically separated evaluation cohorts, without adaptation to either cohort.

LTD-Hybrid achieves top-1 accuracies of 97.44% and 49.45% in the internal and future evaluations, outperforming the strongest adapted baselines by 3.23 and 4.90 percentage points, respectively. All fourteen pairwise accuracy differences against these baselines have positive 95% confidence intervals, although statistical significance depends on the testing procedure and scope of multiple-comparison correction. LTD-Hybrid also achieves the highest relative accuracy retention and consistently outperforms its individual components across all 27 evaluation dates. Ablation studies reveal that the contribution of longitudinal information varies across training configurations.

These findings establish the empirical relevance of integrating complementary temporal representations for website fingerprinting and highlight the importance of longitudinal information in characterizing the persistence of website-specific traffic patterns under temporal distribution shift.

**Keywords:** Website fingerprinting; Tor; longitudinal traffic modeling; temporal distribution shift; temporal generalization; traffic analysis.
