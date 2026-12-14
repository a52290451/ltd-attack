# LTD-Attack — Mapas Mermaid Modulares (Auto-generados)

> Fuente única: `docs/governance/research_tree.json` (actualizado: 2026-12-14).  
> Para editar o ramificar, modifica `research_tree.json` y ejecuta `python3 scripts/docs/render_research_mindmap.py`.

## 1. Mapa Maestro de Macro-Ramas

```mermaid
flowchart LR
    n_LTD_ATTACK["LTD-Attack (FROZEN)"]
    n_G_LEGACY["1. Antecedentes y Auditoría (LEGACY)"]
    n_G_MACRO_V2["2. Ingeniería Macro V2 (FROZEN)"]
    n_G_MACRO_LTD["3. Macro Longitudinal (LTD) (FROZEN)"]
    n_G_HYBRID["4. Micro y Híbrido Base (FROZEN)"]
    n_G_HOLDOUT["5. Holdout y Concept Drift (FROZEN)"]
    n_G_ROBUST["6. Robustez Temporal (P11–P15) (RETAINED)"]
    n_G_SOTA["7. Benchmark SOTA (7 Baselines) (FROZEN)"]
    n_G_NEXT["8. Continuidad y Nuevas Ramas (NEXT)"]
    n_LTD_ATTACK --> n_G_LEGACY
    n_LTD_ATTACK --> n_G_MACRO_V2
    n_LTD_ATTACK --> n_G_MACRO_LTD
    n_LTD_ATTACK --> n_G_HYBRID
    n_LTD_ATTACK --> n_G_HOLDOUT
    n_LTD_ATTACK --> n_G_ROBUST
    n_LTD_ATTACK --> n_G_SOTA
    n_LTD_ATTACK --> n_G_NEXT
```

## 2. Antecedentes y Auditoría

```mermaid
flowchart LR
    n_G_LEGACY["1. Antecedentes y Auditoría — LEGACY"]
    n_LEG_MICRO["Micro Legacy & +230F — LEGACY"]
    n_LEG_45_94["MACRO-45 & MACRO-94 — EXCLUDED"]
    n_REP_BASELINES["Reproducciones Limpias — RETAINED"]
    n_G_LEGACY --> n_LEG_MICRO
    n_G_LEGACY --> n_LEG_45_94
    n_G_LEGACY --> n_REP_BASELINES
```

## 3. Ingeniería Macro Historical-Only

```mermaid
flowchart LR
    n_G_MACRO_V2["2. Ingeniería Macro V2 — FROZEN"]
    n_00_01A_SPLIT["00–01A Split y Elegibilidad — FROZEN"]
    n_02_06A_DTP["02–06A Ejes D/T/P y Pareto — RETAINED"]
    n_06B_BASE128["06B-R1 BASE-128 + XGB — FROZEN"]
    n_G_MACRO_V2 --> n_00_01A_SPLIT
    n_00_01A_SPLIT --> n_02_06A_DTP
    n_02_06A_DTP --> n_06B_BASE128
```

## 4. Macro Longitudinal (LTD)

```mermaid
flowchart LR
    n_G_MACRO_LTD["3. Macro Longitudinal (LTD) — FROZEN"]
    n_06C_06E_PROTO["06C–06E Perfiles y Recencia — RETAINED"]
    n_07A_07B_FUSION["07A–07B LTDPairScorer + Fusión — PROMOTED"]
    n_07D_W5["07D Ventana W=5 — PROMOTED"]
    n_07C_07G_REJ["07C / 07E / 07F / 07G — REJECTED"]
    n_G_MACRO_LTD --> n_06C_06E_PROTO
    n_06C_06E_PROTO --> n_07A_07B_FUSION
    n_07A_07B_FUSION --> n_07D_W5
    n_07A_07B_FUSION --> n_07C_07G_REJ
```

## 5. Micro y Híbrido Base

```mermaid
flowchart LR
    n_G_HYBRID["4. Micro y Híbrido Base — FROZEN"]
    n_08B_MICRO["08B MICRO-FINAL — FROZEN"]
    n_08C_08D_FUSION["08C–08D Fusión 0.45/0.55 — PROMOTED"]
    n_08F_08G_REJ["08F Gate & 08G Reranker — REJECTED"]
    n_G_HYBRID --> n_08B_MICRO
    n_G_HYBRID --> n_08C_08D_FUSION
    n_08C_08D_FUSION --> n_08F_08G_REJ
```

## 6. Holdout Confirmatorio y Concept Drift

```mermaid
flowchart LR
    n_G_HOLDOUT["5. Holdout y Concept Drift — FROZEN"]
    n_09B_INT["09B Internal Test — FROZEN"]
    n_10B_FUT["10B Future-B (Track A & B) — FROZEN"]
    n_10C_ABL["10C Ablación Mecanicista — DIAGNOSTIC"]
    n_G_HOLDOUT --> n_09B_INT
    n_G_HOLDOUT --> n_10B_FUT
    n_10B_FUT --> n_10C_ABL
```

## 7. Robustez Temporal (Fases 11–15)

```mermaid
flowchart LR
    n_G_ROBUST["6. Robustez Temporal (P11–P15) — RETAINED"]
    n_P11_CLOSED["11A/C/D/E/G/I/J Cerradas — REJECTED"]
    n_11F_ORACLE["11F Oracle Refresh — DIAGNOSTIC"]
    n_11L_12A["11L Macro Robusto → 12A Hybrid — RETAINED"]
    n_13A_13B["13A–13B Micro Temporal — REJECTED"]
    n_14A_15D["14A–15D Gap Top-5 y Fusión — DIAGNOSTIC"]
    n_G_ROBUST --> n_P11_CLOSED
    n_G_ROBUST --> n_11F_ORACLE
    n_G_ROBUST --> n_11L_12A
    n_G_ROBUST --> n_13A_13B
    n_G_ROBUST --> n_14A_15D
```

## 8. Benchmark SOTA (7 Baselines Adaptados)

```mermaid
flowchart LR
    n_G_SOTA["7. Benchmark SOTA (7 Baselines) — FROZEN"]
    n_SOTA_TOP["Competidores Más Fuertes — FROZEN"]
    n_SOTA_MID["Representación & Timing — FROZEN"]
    n_SOTA_EXCL["Excluidos del Ranking — EXCLUDED"]
    n_G_SOTA --> n_SOTA_TOP
    n_G_SOTA --> n_SOTA_MID
    n_G_SOTA --> n_SOTA_EXCL
```

## 9. Continuidad y Futuras Ramas

```mermaid
flowchart LR
    n_G_NEXT["8. Continuidad y Nuevas Ramas — NEXT"]
    n_NEXT_PAPER["Cierre Editorial & S1/S2 — NEXT"]
    n_NEXT_DATASETC["Dataset C (Validación Virgen) — NEXT"]
    n_NEXT_BRANCHES["Futuras Ramas de Investigación — NEXT"]
    n_G_NEXT --> n_NEXT_PAPER
    n_G_NEXT --> n_NEXT_DATASETC
    n_G_NEXT --> n_NEXT_BRANCHES
```
