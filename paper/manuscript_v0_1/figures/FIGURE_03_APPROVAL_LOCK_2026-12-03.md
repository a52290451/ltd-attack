# Figure 3 — Dataset composition and chronological protocol (APPROVED / LOCKED)

Approval: 2026-12-03. Canonical editable Figma frame 107:3 on page 107:2 is locked. No visual modifications without researcher approval.

- PNG: figure_03_dataset_protocol_approved.png (native Figma export, 2002 × 785 px; not byte-identical to the uploaded WebP screenshot).
- Editable source: https://www.figma.com/design/gVoDKr5ImuCkvD99nL8NzZ/LTD-Attack--Figure-1--Frozen-Architecture--Editable-?node-id=107-3
- Total scope: Dataset A + Dataset B, 91,146 traces, 65 closed-world site labels.
- Dataset A: 72,603 traces, 52 capture dates, 2025-11-18 to 2026-01-08. Development corpus: 57,916 traces, 41 days (Early 19,098, Nov 18–Dec 1; Middle 20,160, Dec 2–15; Late 18,658, Dec 16–28, 2025). Internal evaluation: 14,687 traces, 11 days, 2025-12-29 to 2026-01-08.
- Dataset B: 18,543 traces, 16 days, 2026-03-23 to 2026-04-07. Temporal separation: 74 elapsed days between last A date and first B date. Box widths are schematic, not proportional to elapsed time or sample counts.
- Six steps summarize LTD-ATTACK: historical partitioning, training/model selection with chronological folds Early→Middle and Early+Middle→Late, historical development refit, internal evaluation, full historical refit with fixed configuration, future evaluation.
- Both frozen LTD-ATTACK configurations evaluate B without adaptation. Only the development refit is used for independent internal evaluation; the full historical refit incorporates the internal cohort. Arrows between consecutive stages represent workflow order, not tuning using evaluation results. The same development checkpoint supports cross-cohort deterioration analysis. This is a retrospective frozen evaluation, not a prospective blind test. Site-set selection caveat remains in manuscript.
- Baseline fitting can differ (typically Early+Middle fit, Late selection, then full development refit); the two-fold and two-track diagram is not a universal assertion about baseline procedures. Causal LTD training excludes dates lacking required prior history. The sample counts refer to the allowed corpus rather than claiming every capture is eligible for every component.
- Dataset C is outside the illustrated A/B experimental scope.

Sources: docs/evidence/MACRO-V2-HIST/01_temporal_split_summary.csv; docs/evidence/MACRO-V2-HIST/06B_R1_manifest_dev_model_selection.json; docs/evidence/LTD-HYBRID-DEV/08D_manifest.json; docs/evidence/FINAL/09A_manifest_final_dev_refit.json; docs/evidence/FINAL/09B_manifest_internal_test.json; docs/evidence/FINAL/10A_manifest_full_historical_refit.json; docs/evidence/FINAL/FUTURE-B/10B_manifest_future_b.json.
