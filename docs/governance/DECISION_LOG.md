# LTD-Attack — Registro Cronológico Unificado de Decisiones

Este registro unifica la línea histórica de decisiones enlazando las fuentes originales inmutables (sin reescribir `docs/DECISIONS.md`).

| Fecha | ID | Decisión | Justificación / Evidencia | Fuente canónica |
|---|---|---|---|---|
| 2026-09-18 | DEC-01 | Reclasificar `MACRO-45` y `MACRO-94` como *future-informed* y excluirlas del protocolo canónico | Auditoría confirmó uso de comparación/KS Historical vs. Future | `docs/DECISIONS.md` |
| 2026-09-18 | DEC-02 | Congelar `TEMPORAL-SPLIT-V1` (DEV 41d / Internal 11d) y compuerta `01A` (311 features DEV-eligible) | Prohibición estricta de Future en ingeniería, selección y tuning | `docs/DECISIONS.md` |
| 2026-09-19 | DEC-03 | Congelar `MACRO-V2-BASE-128` | Réplica `06B-R1` convergente (0 warnings), meseta validada en TOP-128 | `docs/DECISIONS.md`, `configs/features/MACRO-V2-BASE-128.txt` |
| 2026-09-20 – 10-04 | DEC-04 | Congelar `MACRO-LTD-FINAL` (`W=5`, `alpha_LTD=0.375`), `MICRO-FINAL` y `LTD-HYBRID-FINAL` (`0.45/0.55`) | Fusión geométrica simple superó gates adaptativos (`08F`) y reranker (`08G`) | `docs/EXPERIMENT_MAP.md`, `configs/models/LTD-HYBRID-FINAL.yaml` |
| 2026-10-04 | DEC-05 | Apertura única de `09B` Internal Test y `10B` Future-B; prohibición de selección futura sobre ambos | Preservar integridad confirmatoria; análisis posteriores son *post hoc* | `docs/RESULTS_HISTORY.md` |
| 2026-10-04 – 10-12 | DEC-06 | Cerrar ramas negativas de robustez (`11A/C/D/E/G/I/J`, `12A`, `13B`, `15B`, `15C/D` M1 en Hybrid) | Ningún mecanismo superó de forma consistente los gates predeclarados en Hybrid | `docs/research/P15_SCIENTIFIC_MILESTONE_20261012.md` |
| 2026-11-02 | DEC-07 | Mantener política de repositorio paraguas único (`~/ltd-attack`) y `/data` solo para datos/resultados; pausar cutover de `~/ltd-storage` y mantener Dataset C en `QA_ONLY` | Raíz de Perseo al 95–96 %, NTP no sincronizado | `docs/operations/LTD_PERSEO_LAYOUT_CONSOLIDATION_20261102.md`, `CHECKPOINT_20261102_SOTA_S3_DATASET_C_PARALLEL.md` |
| 2026-11-13 | DEC-08 | Cerrar batería SOTA con **7 baselines adaptados** en Zeus; excluir Swallow v1 colapsado y CUMUL de terceros; distinguir Holm-14 exacto (*post hoc*) de Holm-168 MC | Rigor inferencial y delimitación explícita de fidelidad fuente-adaptada | `docs/research/sota_2026/SCIENTIFIC_CLOSEOUT_20261113.md`, `PUBLICATION_RELEASE_REVIEW_20261113.md` |
| 2026-12-08 | DEC-09 | Bloquear editorialmente Título, Abstract, Keywords, Tablas 1–6 y Secciones 1–9 y 11; integrar Sección 10 como borrador y ensamblar Word canónico (Intro A; Intro B alternativa) | Consolidación editorial controlada sin reescrituras silenciosas | `paper/approved_sections/README.md`, `WORD_INTEGRATION_20261208.md` |
| 2026-12-14 | DEC-10 | Establecer capa de memoria persistente `docs/governance/` en GitHub mediante PR hacia `feature/macro-v2-historical-only` | Toma de control en Orca (Tarea 001) evitando fuentes paralelas y preservando historia | `docs/governance/TAREA_001_AUDIT_REPORT_20261214.md` |
