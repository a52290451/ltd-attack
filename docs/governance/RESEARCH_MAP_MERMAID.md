# LTD-Attack — Mapas Mermaid Modulares v3 (4 niveles, Auto-generados)

> Fuente única: `docs/governance/research_tree.json` (133 nodos · actualizado: 2026-12-14).  
> Para regenerar: `python3 scripts/docs/render_research_mindmap.py`.

## 1. Mapa Maestro (Macro-Ramas y Subgrupos)

```mermaid
flowchart LR
    n_LTD_ATTACK["LTD-Attack (2026-08 → 2026-12)"]
    n_G_LEGACY["1. Antecedentes y Auditoría (2026-08 → 09-18)"]
    n_G_MACRO_V2["2. Ingeniería Macro V2 (2026-09-18 → 09-19)"]
    n_G_MACRO_LTD["3. Macro Longitudinal LTD (2026-09-20 → 09-25)"]
    n_G_HYBRID["4. Micro y Híbrido Base (2026-09-26 → 09-28)"]
    n_G_HOLDOUT["5. Holdout y Concept Drift (2026-09-29 → 09-30)"]
    n_G_ROBUST_MACRO["6. Robustez Macro — Fase 11 (2026-10-01 → 10-03)"]
    n_G_ROBUST_MICRO["7. Robustez Micro/Hybrid y P15 (2026-10-04 → 10-12)"]
    n_G_SOTA["8. Benchmark SOTA — 7 Baselines (2026-11-02 → 11-13)"]
    n_G_NEXT["9. Qué Falta por Hacer y Explorar (2026-12 → Futuro)"]
    n_SG_LEG_MICRO["Micro Legacy (2 exp) (2026-08 (est.))"]
    n_SG_LEG_HYB["Hybrids Legacy & DML (6 exp) (2026-08/09 (est.))"]
    n_SG_REP_AUDIT["Reproducciones Limpias & 94F (5 exp) (2026-09-18)"]
    n_SG_M2_DATA["Auditoría y Split Temporal (00–01A) (2026-09-18)"]
    n_SG_M2_FE["Feature Engineering D/T/P (02–06A) (2026-09-18)"]
    n_SG_M2_BASE["Selección BASE-128 y XGB (06B-R1) (2026-09-19)"]
    n_SG_LTD_PROTO["Perfiles Diarios y Prototipos (06C–06E) (2026-09-20 (est.))"]
    n_SG_LTD_ENC["LTDPairScorer y Fusión (07A–07B) (2026-09-22 (est.))"]
    n_SG_LTD_REF["Ablaciones de Parámetros (07C–07G) (2026-09-24 (est.))"]
    n_SG_HYB_MICRO["Alineación y Baseline Micro (08A–08B) (2026-09-26 (est.))"]
    n_SG_HYB_FUSION["Complementariedad y Fusión (08C–08E) (2026-09-27 (est.))"]
    n_SG_HYB_REF["Refinamientos Híbridos (08F–08G) (2026-09-28 (est.))"]
    n_SG_HOLD_INT["Internal Test (09A–09B) (2026-09-29 (est.))"]
    n_SG_HOLD_FUT["Future-B y Ablación (10A–10C) (2026-09-30 (est.))"]
    n_SG_P11_REP["Representación e Invarianza (11A/C/D/E) (2026-10-01 (est.))"]
    n_SG_P11_MEM["Memoria y Refresh (11B/F/G) (2026-10-02 (est.))"]
    n_SG_P11_ENS["Expertos Temporales XGB (11H–11L) (2026-10-03 (est.))"]
    n_SG_P12_13["Integración Hybrid y Micro Temporal (12A–13C) (2026-10-04 → 10-12)"]
    n_SG_P14_GAP["Análisis de Gap Top-1/Top-5 (14A–15A) (2026-10-12)"]
    n_SG_P15_FUS["Agregadores e Incertidumbre M0/M1 (15B–15D) (2026-10-12)"]
    n_SG_SOTA_TOP["Competidores Más Fuertes (3 modelos) (2026-11-11 → 11-13)"]
    n_SG_SOTA_REP["Autosupervisados y Timing (4 modelos) (2026-11-11 → 11-13)"]
    n_SG_SOTA_STAT["Inferencia Estadística Pareada (2 familias) (2026-11-13)"]
    n_SG_SOTA_EXCL["Comparadores Excluidos (3 modelos) (2026-11-12 → 11-13)"]
    n_SG_NEXT_EDIT["Cierre Editorial y Suplementos (5 tareas) (2026-12-14 →)"]
    n_SG_NEXT_INFRA["Infraestructura y Dataset C (2 frentes) (2026-12-14 →)"]
    n_SG_NEXT_SCI["Nuevas Ramas Científicas (4 líneas) (2026-12 → 2027)"]
    n_LTD_ATTACK --> n_G_LEGACY
    n_LTD_ATTACK --> n_G_MACRO_V2
    n_LTD_ATTACK --> n_G_MACRO_LTD
    n_LTD_ATTACK --> n_G_HYBRID
    n_LTD_ATTACK --> n_G_HOLDOUT
    n_LTD_ATTACK --> n_G_ROBUST_MACRO
    n_LTD_ATTACK --> n_G_ROBUST_MICRO
    n_LTD_ATTACK --> n_G_SOTA
    n_LTD_ATTACK --> n_G_NEXT
    n_G_LEGACY --> n_SG_LEG_MICRO
    n_G_LEGACY --> n_SG_LEG_HYB
    n_G_LEGACY --> n_SG_REP_AUDIT
    n_G_MACRO_V2 --> n_SG_M2_DATA
    n_G_MACRO_V2 --> n_SG_M2_FE
    n_G_MACRO_V2 --> n_SG_M2_BASE
    n_G_MACRO_LTD --> n_SG_LTD_PROTO
    n_G_MACRO_LTD --> n_SG_LTD_ENC
    n_G_MACRO_LTD --> n_SG_LTD_REF
    n_G_HYBRID --> n_SG_HYB_MICRO
    n_G_HYBRID --> n_SG_HYB_FUSION
    n_G_HYBRID --> n_SG_HYB_REF
    n_G_HOLDOUT --> n_SG_HOLD_INT
    n_G_HOLDOUT --> n_SG_HOLD_FUT
    n_G_ROBUST_MACRO --> n_SG_P11_REP
    n_G_ROBUST_MACRO --> n_SG_P11_MEM
    n_G_ROBUST_MACRO --> n_SG_P11_ENS
    n_G_ROBUST_MICRO --> n_SG_P12_13
    n_G_ROBUST_MICRO --> n_SG_P14_GAP
    n_G_ROBUST_MICRO --> n_SG_P15_FUS
    n_G_SOTA --> n_SG_SOTA_TOP
    n_G_SOTA --> n_SG_SOTA_REP
    n_G_SOTA --> n_SG_SOTA_STAT
    n_G_SOTA --> n_SG_SOTA_EXCL
    n_G_NEXT --> n_SG_NEXT_EDIT
    n_G_NEXT --> n_SG_NEXT_INFRA
    n_G_NEXT --> n_SG_NEXT_SCI
```

## 2. Antecedentes y Auditoría

```mermaid
flowchart LR
    n_G_LEGACY["1. Antecedentes y Auditoría | 13 exp · Generaciones previas y auditorí"]
    n_SG_LEG_MICRO["Micro Legacy (2 exp) | Micro original y +230F"]
    n_SG_LEG_HYB["Hybrids Legacy & DML (6 exp) | 45F, HYB-003/005/006 y DML"]
    n_SG_REP_AUDIT["Reproducciones Limpias & 94F (5 exp) | DF, Rimmer, MICRO-002-R, 94F"]
    n_LEG_MICRO["LEG-MICRO · Legacy Micro | Historical 97.26%; Future 33.08%"]
    n_LEG_MICRO230["LEG-MICRO230 · Legacy Micro | Historical 97.01%; Future 22.78%"]
    n_LEG_HYB45N["LEG-HYB45N · Legacy Hybrid | Historical 95.70%; Future 30.06%"]
    n_LEG_HYB45M["LEG-HYB45M · Legacy Hybrid | Historical 96.42%; Future 34.98%"]
    n_LEG_HYB003["LEG-HYB003 · Legacy Hybrid | Historical 96.02%; Future 37.02%"]
    n_LEG_HYB005["LEG-HYB005 · Legacy Hybrid | Historical 95.15%; Future 41.38%"]
    n_LEG_HYB006["LEG-HYB006 · Legacy Hybrid | Historical 95.02%; Future 40.65%"]
    n_LEG_DML["LEG-DML · DML | Historical 95.40%; Future 43.37%"]
    n_REP_MICRO002R["REP-MICRO002R · Reproduced baseline | Historical 95.94%; Future 22.97%"]
    n_REP_DF["REP-DF · SOTA | Historical 93.17%; Future 34.85%"]
    n_REP_RIMMER["REP-RIMMER · SOTA | Historical 84.22%; Future 9.49%"]
    n_REP_MACRO94["REP-MACRO94 · Legacy Macro | Historical 86.76%; Future 15.34%"]
    n_REP_HYB006R["REP-HYB006R · Reproduced Hybrid | Historical 95.98%; Future 32.97%"]
    n_G_LEGACY --> n_SG_LEG_MICRO
    n_G_LEGACY --> n_SG_LEG_HYB
    n_G_LEGACY --> n_SG_REP_AUDIT
    n_SG_LEG_MICRO --> n_LEG_MICRO
    n_SG_LEG_MICRO --> n_LEG_MICRO230
    n_SG_LEG_HYB --> n_LEG_HYB45N
    n_SG_LEG_HYB --> n_LEG_HYB45M
    n_SG_LEG_HYB --> n_LEG_HYB003
    n_SG_LEG_HYB --> n_LEG_HYB005
    n_SG_LEG_HYB --> n_LEG_HYB006
    n_SG_LEG_HYB --> n_LEG_DML
    n_SG_REP_AUDIT --> n_REP_MICRO002R
    n_SG_REP_AUDIT --> n_REP_DF
    n_SG_REP_AUDIT --> n_REP_RIMMER
    n_SG_REP_AUDIT --> n_REP_MACRO94
    n_SG_REP_AUDIT --> n_REP_HYB006R
```

## 3. Ingeniería Macro V2 (00–06B-R1)

```mermaid
flowchart LR
    n_G_MACRO_V2["2. Ingeniería Macro V2 | 10 etapas · Historical-only hasta BASE-1"]
    n_SG_M2_DATA["Auditoría y Split Temporal (00–01A) | Cohorte 65 sitios · DEV 41d / Int 11d"]
    n_SG_M2_FE["Feature Engineering D/T/P (02–06A) | 5 etapas: D, T, P, Redundancia y Pareto"]
    n_SG_M2_BASE["Selección BASE-128 y XGB (06B-R1) | TOP-128 congelado + referencia XGB"]
    n_00["00 · Dataset audit | 65 sites; 72,603 captures; 52 dates"]
    n_01["01 · Temporal split | DEV 57,916/41d; Internal 14,687/11d"]
    n_01A["01A · Eligibility audit | 320 candidates; 311 DEV eligible; exact "]
    n_02["02 · Feature engineering | D scores"]
    n_03["03 · Feature engineering | T scores"]
    n_04["04 · Feature engineering | P scores"]
    n_05["05 · Feature engineering | 311→148 effective dims"]
    n_06A["06A · Feature engineering | 148 reps; 18 Pareto fronts"]
    n_06B_R1["06B-R1 · Macro base | TOP-128; primary .681121; mean F1 .68829"]
    n_BASE_XGB["BASE-XGB · Macro base | Fold-B Acc 76.74%; F1 75.36%"]
    n_G_MACRO_V2 --> n_SG_M2_DATA
    n_G_MACRO_V2 --> n_SG_M2_FE
    n_G_MACRO_V2 --> n_SG_M2_BASE
    n_SG_M2_DATA --> n_00
    n_SG_M2_DATA --> n_01
    n_SG_M2_DATA --> n_01A
    n_SG_M2_FE --> n_02
    n_SG_M2_FE --> n_03
    n_SG_M2_FE --> n_04
    n_SG_M2_FE --> n_05
    n_SG_M2_FE --> n_06A
    n_SG_M2_BASE --> n_06B_R1
    n_SG_M2_BASE --> n_BASE_XGB
```

## 4. Macro Longitudinal LTD (06C–07G)

```mermaid
flowchart LR
    n_G_MACRO_LTD["3. Macro Longitudinal LTD | 13 exp · Perfiles diarios, Transformer y"]
    n_SG_LTD_PROTO["Perfiles Diarios y Prototipos (06C–06E) | DAY-128, estático y recencia"]
    n_SG_LTD_ENC["LTDPairScorer y Fusión (07A–07B) | Transformer + Fusión geométrica XGB"]
    n_SG_LTD_REF["Ablaciones de Parámetros (07C–07G) | 6 pruebas: Gate, W=5, Orden, Edad, Stale"]
    n_06C["06C · Longitudinal Macro | 2,653 profiles; Fold-B prototype Acc ~66"]
    n_06D["06D · Longitudinal Macro | Fold-B Acc ~22.61%; Top-5 ~59.04%"]
    n_06E["06E · Longitudinal Macro | Fold-B Acc +3.00pp; F1 +2.74pp"]
    n_07A["07A · Longitudinal Macro | Fold-B F1 66.41 vs 66.88; Top-5 95.19 vs"]
    n_07B_1["07B-1 · Macro fusion | Fold-B oracle 84.45%; rescue 33.14%; +7."]
    n_07B_2["07B-2 · Macro fusion | Fold-B Acc 76.74→79.46; F1 75.36→77.93"]
    n_07C_1["07C-1 · Macro refinement | Low-confidence LTD gain strong"]
    n_07C_2["07C-2 · Macro refinement | Fold-B Acc -0.64pp; F1 -0.53pp"]
    n_07D_1["07D-1 · Macro refinement | W5; Fold-B Acc +0.34pp; F1 +0.41pp"]
    n_07E_1["07E-1 · Macro refinement | Fold-A F1 -0.09pp; Fold-B +0.59pp"]
    n_07F_1["07F-1 · Macro refinement | Fold-B Acc -0.41pp; F1 -0.55pp"]
    n_07G_1["07G-1 · Macro refinement | Fold-A F1 -0.61pp; Fold-B -0.31pp"]
    n_MACRO_FINAL["MACRO-FINAL · Macro final | Fold-B Acc 79.80%; F1 78.34%"]
    n_G_MACRO_LTD --> n_SG_LTD_PROTO
    n_G_MACRO_LTD --> n_SG_LTD_ENC
    n_G_MACRO_LTD --> n_SG_LTD_REF
    n_SG_LTD_PROTO --> n_06C
    n_SG_LTD_PROTO --> n_06D
    n_SG_LTD_PROTO --> n_06E
    n_SG_LTD_ENC --> n_07A
    n_SG_LTD_ENC --> n_07B_1
    n_SG_LTD_ENC --> n_07B_2
    n_SG_LTD_REF --> n_07C_1
    n_SG_LTD_REF --> n_07C_2
    n_SG_LTD_REF --> n_07D_1
    n_SG_LTD_REF --> n_07E_1
    n_SG_LTD_REF --> n_07F_1
    n_SG_LTD_REF --> n_07G_1
    n_G_MACRO_LTD --> n_MACRO_FINAL
```

## 5. Micro y Híbrido Base (08A–08G)

```mermaid
flowchart LR
    n_G_HYBRID["4. Micro y Híbrido Base | 8 exp · MICRO-FINAL + Fusión geométrica "]
    n_SG_HYB_MICRO["Alineación y Baseline Micro (08A–08B) | Bridge pcap_uid + MICRO-FINAL"]
    n_SG_HYB_FUSION["Complementariedad y Fusión (08C–08E) | Oracle 93.61% + Fusión 0.45/0.55"]
    n_SG_HYB_REF["Refinamientos Híbridos (08F–08G) | Alpha adaptativo y Reranker"]
    n_08A["08A · Micro alignment | Exact paired alignment"]
    n_08B["08B · Micro baseline | Fold-B Acc 86.32%; F1 85.75%"]
    n_08C["08C · Hybrid | Fold-B oracle 93.61%; rescue 53.29%"]
    n_08D["08D · Hybrid | Fold-B Acc 92.05%; F1 91.74%"]
    n_08E["08E · Hybrid diagnostic | Any-alpha 95.27%; union Top5 99.53%"]
    n_08F["08F · Hybrid refinement | Fold-B Acc -0.41pp; F1 -0.46pp"]
    n_08G["08G · Hybrid refinement | Fold-B Acc -0.38pp; F1 -0.43pp"]
    n_HYBRID_FINAL["HYBRID-FINAL · Hybrid final | Fold-B Acc 92.05%; F1 91.74%"]
    n_G_HYBRID --> n_SG_HYB_MICRO
    n_G_HYBRID --> n_SG_HYB_FUSION
    n_G_HYBRID --> n_SG_HYB_REF
    n_SG_HYB_MICRO --> n_08A
    n_SG_HYB_MICRO --> n_08B
    n_SG_HYB_FUSION --> n_08C
    n_SG_HYB_FUSION --> n_08D
    n_SG_HYB_FUSION --> n_08E
    n_SG_HYB_REF --> n_08F
    n_SG_HYB_REF --> n_08G
    n_G_HYBRID --> n_HYBRID_FINAL
```

## 6. Holdout y Concept Drift (09A–10C)

```mermaid
flowchart LR
    n_G_HOLDOUT["5. Holdout y Concept Drift | 6 exp · Internal 09B, Future-B 10B y Abl"]
    n_SG_HOLD_INT["Internal Test (09A–09B) | Refit all-DEV + Apertura única 11 días"]
    n_SG_HOLD_FUT["Future-B y Ablación (10A–10C) | Brecha 74 días · Track A/B + Ablación"]
    n_09A["09A · Final refit | Artifacts only; no Internal eval"]
    n_09B["09B · Internal holdout | Micro 95.00; Macro 84.07; Hybrid 97.44 A"]
    n_10A["10A · Operational refit | Secondary operational artifacts"]
    n_10B_A["10B-A · Future-B | Micro 43.12; Macro 22.30; Hybrid 49.45; "]
    n_10B_B["10B-B · Future-B | Micro 22.20; Macro 23.55; Hybrid 30.24"]
    n_10C["10C · Post-hoc mechanism | Micro+XGB 49.70; Micro+LTD 36.23; actual"]
    n_G_HOLDOUT --> n_SG_HOLD_INT
    n_G_HOLDOUT --> n_SG_HOLD_FUT
    n_SG_HOLD_INT --> n_09A
    n_SG_HOLD_INT --> n_09B
    n_SG_HOLD_FUT --> n_10A
    n_SG_HOLD_FUT --> n_10B_A
    n_SG_HOLD_FUT --> n_10B_B
    n_SG_HOLD_FUT --> n_10C
```

## 7. Robustez Macro — Fase 11 (11A–11L)

```mermaid
flowchart LR
    n_G_ROBUST_MACRO["6. Robustez Macro — Fase 11 | 12 exp · 3 familias de mecanismos tempor"]
    n_SG_P11_REP["Representación e Invarianza (11A/C/D/E) | 4 hipótesis: estable, contrastivo, proto"]
    n_SG_P11_MEM["Memoria y Refresh (11B/F/G) | Multiescala, Oracle y Pseudo-refresh"]
    n_SG_P11_ENS["Expertos Temporales XGB (11H–11L) | 5 pruebas: Sym3, Reweight, GroupDRO, Ari"]
    n_11A["11A · Macro robustness | FAR F1 61.12 vs 53.24"]
    n_11B["11B · Macro robustness | LTD improves 6/6; mean fusion FAR ~+0.33"]
    n_11C["11C · Macro robustness | FAR LTD F1 -2.07/-4.60pp"]
    n_11D["11D · Macro robustness | FAR fusion -0.05/+0.05pp"]
    n_11E["11E · Macro robustness | FAR fusion ~0/+0.21pp"]
    n_11F["11F · Mechanism diagnostic | FAR fusion +2.16/+1.13pp"]
    n_11G["11G · Adaptation diagnostic | FAR fusion -0.31/-0.37pp"]
    n_11H["11H · Macro robustness | Positive 6/6; FAR +0.47/+0.27pp"]
    n_11I["11I · Macro robustness | Mean FAR +0.084pp vs uniform; -0.287pp v"]
    n_11J["11J · Macro robustness | Mean FAR -0.72pp vs 11H"]
    n_11K["11K · Macro robustness | Mean FAR +0.354pp vs uniform; -0.016pp v"]
    n_11L["11L · Macro robustness | FAR +0.559/+0.599pp; mean +0.579pp"]
    n_G_ROBUST_MACRO --> n_SG_P11_REP
    n_G_ROBUST_MACRO --> n_SG_P11_MEM
    n_G_ROBUST_MACRO --> n_SG_P11_ENS
    n_SG_P11_REP --> n_11A
    n_SG_P11_MEM --> n_11B
    n_SG_P11_REP --> n_11C
    n_SG_P11_REP --> n_11D
    n_SG_P11_REP --> n_11E
    n_SG_P11_MEM --> n_11F
    n_SG_P11_MEM --> n_11G
    n_SG_P11_ENS --> n_11H
    n_SG_P11_ENS --> n_11I
    n_SG_P11_ENS --> n_11J
    n_SG_P11_ENS --> n_11K
    n_SG_P11_ENS --> n_11L
```

## 8. Robustez Micro/Hybrid y P15 (12A–15D)

```mermaid
flowchart LR
    n_G_ROBUST_MICRO["7. Robustez Micro/Hybrid y P15 | 11 exp · 12A, 13A–13C, 14A/B y 15A–15D"]
    n_SG_P12_13["Integración Hybrid y Micro Temporal (12A–13C) | 4 exp: 12A, 13A, 13B (T3 vs U3), 13C"]
    n_SG_P14_GAP["Análisis de Gap Top-1/Top-5 (14A–15A) | 4 diagnósticos: 14A, 14B, 15A, 15A-MECH"]
    n_SG_P15_FUS["Agregadores e Incertidumbre M0/M1 (15B–15D) | 3 exp: Aritmética/RRF, M0 vs M1, Bootstr"]
    n_12A["12A · Hybrid robustness | FAR +0.338/+0.081pp; mean +0.2095pp < ga"]
    n_13A["13A · Micro robustness | FAR F1 69.88→73.47 and 77.39→86.71; Accu"]
    n_13B["13B · Control Micro Temporal (T3 vs U3) | T3_S42 falla gate ORIGIN14 FAR vs U3"]
    n_13C["13C · Factorial Micro × Macro | T9×M0 mejor descriptivo FAR (9 vs 3 expe"]
    n_14A["14A · Gap de Ranking Future-B | Rank1: 9,170 | Rank2–5: 5,768 (31.11 pp)"]
    n_14B["14B · Estratificación por Sitio | 41/65 recoverable_gap | 11 high-Top1 | 1"]
    n_15A["15A · Reproducción Histórica del Gap | NEAR→FAR reduce Top-1 y sube >Top-5"]
    n_15A_MECH["15A-MECH · Rescate vs Daño Pareado | Top-1 +18/18 | ORIGIN14 Top-5 baja 9/9"]
    n_15B["15B · Agregadores Aritmético y RRF | Aritmética -1.13 pp | RRF -3.26 pp FAR"]
    n_15C["15C · Comparación Congelada M0 vs M1 | O14 U3×M1 78.45% vs M0 78.06% | O28 90.3"]
    n_15D["15D · Incertidumbre Pareada M0/M1 | 12/12 pares + 5/5 SHA verificados; signo"]
    n_G_ROBUST_MICRO --> n_SG_P12_13
    n_G_ROBUST_MICRO --> n_SG_P14_GAP
    n_G_ROBUST_MICRO --> n_SG_P15_FUS
    n_SG_P12_13 --> n_12A
    n_SG_P12_13 --> n_13A
    n_SG_P12_13 --> n_13B
    n_SG_P12_13 --> n_13C
    n_SG_P14_GAP --> n_14A
    n_SG_P14_GAP --> n_14B
    n_SG_P14_GAP --> n_15A
    n_SG_P14_GAP --> n_15A_MECH
    n_SG_P15_FUS --> n_15B
    n_SG_P15_FUS --> n_15C
    n_SG_P15_FUS --> n_15D
```

## 9. Benchmark SOTA — 7 Baselines (Zeus)

```mermaid
flowchart LR
    n_G_SOTA["8. Benchmark SOTA — 7 Baselines | 12 nodos · 7 adaptados + inferencia + 3 "]
    n_SG_SOTA_TOP["Competidores Más Fuertes (3 modelos) | Var-CNN dir · RoFiRe 10× · DF"]
    n_SG_SOTA_REP["Autosupervisados y Timing (4 modelos) | NetCLR · Swallow v2 · Tik-Tok · WFCAT"]
    n_SG_SOTA_STAT["Inferencia Estadística Pareada (2 familias) | Holm-14 Exacto vs Holm-168 MC"]
    n_SG_SOTA_EXCL["Comparadores Excluidos (3 modelos) | Swallow v1 · CUMUL · Proteus"]
    n_SOTA_VARCNN["Var-CNN (direction-only) | 09B: 91.37% → Fut: 44.55% | Top-5: 80.98"]
    n_SOTA_ROFIRE["RoFiRe (DyWin 10×) | 09B: 94.21% → Fut: 40.57% | Δ -53.64 pp"]
    n_SOTA_DF["DF (Deep Fingerprinting) | 09B: 93.65% → Fut: 39.23% | Δ -54.42 pp"]
    n_SOTA_NETCLR["NetCLR (Self-Supervised) | 09B: 93.03% → Fut: 28.65% | Δ -64.38 pp"]
    n_SOTA_SWALLOW_V2["Swallow (BNtrain v2) | 09B: 92.61% → Fut: 26.62% | Δ -65.99 pp"]
    n_SOTA_TIKTOK["Tik-Tok (Directional Timing) | 09B: 93.99% → Fut: 17.68% | Δ -76.31 pp"]
    n_SOTA_WFCAT["WFCAT (IAT Attention) | 09B: 94.08% → Fut: 3.72% | Δ -90.36 pp"]
    n_SOTA_HOLM14["Inferencia Focalizada (Holm-14 Exacto) | 14/14 p < 0.05 (post hoc) | 100% verific"]
    n_SOTA_HOLM168["Familia Exploratoria (Holm-168 MC) | 0/14 p < 0.05 (min p = 0.067173)"]
    n_SOTA_SWALLOW_V1["Swallow BYOL v1 (Colapsado) | Excluido — sustituido por BNtrain v2"]
    n_SOTA_CUMUL["CUMUL (Terceros incompleto) | Excluido — lsvih/CUMUL no oficial"]
    n_SOTA_PROTEUS["Proteus (Solo Related Work) | Excluido — usa adaptación futura"]
    n_G_SOTA --> n_SG_SOTA_TOP
    n_G_SOTA --> n_SG_SOTA_REP
    n_G_SOTA --> n_SG_SOTA_STAT
    n_G_SOTA --> n_SG_SOTA_EXCL
    n_SG_SOTA_TOP --> n_SOTA_VARCNN
    n_SG_SOTA_TOP --> n_SOTA_ROFIRE
    n_SG_SOTA_TOP --> n_SOTA_DF
    n_SG_SOTA_REP --> n_SOTA_NETCLR
    n_SG_SOTA_REP --> n_SOTA_SWALLOW_V2
    n_SG_SOTA_REP --> n_SOTA_TIKTOK
    n_SG_SOTA_REP --> n_SOTA_WFCAT
    n_SG_SOTA_STAT --> n_SOTA_HOLM14
    n_SG_SOTA_STAT --> n_SOTA_HOLM168
    n_SG_SOTA_EXCL --> n_SOTA_SWALLOW_V1
    n_SG_SOTA_EXCL --> n_SOTA_CUMUL
    n_SG_SOTA_EXCL --> n_SOTA_PROTEUS
```

## 10. Qué Falta por Hacer y Explorar

```mermaid
flowchart LR
    n_G_NEXT["9. Qué Falta por Hacer y Explorar | 11 ramas · Editorial, Infra y Nuevas Hip"]
    n_SG_NEXT_EDIT["Cierre Editorial y Suplementos (5 tareas) | S1/S2, Sec 10, BibTeX, 7 Figs, LaTeX"]
    n_SG_NEXT_INFRA["Infraestructura y Dataset C (2 frentes) | Disco Zeus 100%, NVML y NTP Perseo"]
    n_SG_NEXT_SCI["Nuevas Ramas Científicas (4 líneas) | Variante Micro+XGB, Fase 16, Gap Top-5, "]
    n_NEXT_S1S2_ZEUS["T-03 · Suplementos S1/S2 (PR #3 abierto) | 8 archivos verificados SHA-256 · Tabla 5"]
    n_NEXT_SEC10["T-01 · Aprobar Sección 10 (Validez y Ética) | Única sección en borrador (10/11 bloquea"]
    n_NEXT_BIBTEX["T-02 · Normalizar Bibliografía (31+ citas) | 5 entradas en references.bib vs 31 en Wo"]
    n_NEXT_FIGURES["T-04 · Exportar 7 Figuras desde Figma | 7/7 páginas verificadas en gVoDKr5ImuCkv"]
    n_NEXT_LATEX_SYNC["T-07 · Sincronizar Markdown ↔ LaTeX ↔ Word | manuscript_v0_1 obsoleto · v0.2 fuera de"]
    n_NEXT_ZEUS_DISK["T-00 · Disco / Zeus (100%) y NVML | 1.4 GB libres (~665 GB ajenos) + NVML 59"]
    n_NEXT_DATASETC["Dataset C · Validación Externa Virgen | QA_ONLY en Perseo (NTP -49 min, cron ina"]
    n_NEXT_VARIANT_XGB["Variante Artículo: Micro+XGB & SOTA+XGB | Alcance B aprobado · 100% viable CPU (0 "]
    n_NEXT_P16_FRESH["Fase 16 · Frescura vs Edad de Memoria | Hipótesis predeclarada post-P15D"]
    n_NEXT_TOP5_GAP["Cierre del Gap Top-5 → Top-1 (31.11 pp) | Future-B: 49.45% Top-1 vs 80.56% Top-5"]
    n_NEXT_MULTISEED_OW["Multi-Seed SOTA, Open-World y Defensas | Límites actuales: 1 seed SOTA, closed-wo"]
    n_G_NEXT --> n_SG_NEXT_EDIT
    n_G_NEXT --> n_SG_NEXT_INFRA
    n_G_NEXT --> n_SG_NEXT_SCI
    n_SG_NEXT_EDIT --> n_NEXT_S1S2_ZEUS
    n_SG_NEXT_EDIT --> n_NEXT_SEC10
    n_SG_NEXT_EDIT --> n_NEXT_BIBTEX
    n_SG_NEXT_EDIT --> n_NEXT_FIGURES
    n_SG_NEXT_EDIT --> n_NEXT_LATEX_SYNC
    n_SG_NEXT_INFRA --> n_NEXT_ZEUS_DISK
    n_SG_NEXT_INFRA --> n_NEXT_DATASETC
    n_SG_NEXT_SCI --> n_NEXT_VARIANT_XGB
    n_SG_NEXT_SCI --> n_NEXT_P16_FRESH
    n_SG_NEXT_SCI --> n_NEXT_TOP5_GAP
    n_SG_NEXT_SCI --> n_NEXT_MULTISEED_OW
```
