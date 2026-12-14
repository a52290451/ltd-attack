#!/usr/bin/env python3
"""Build v3 deep-hierarchy (4-level) docs/governance/research_tree.json with
real/estimated dates and rich descriptions directly from
docs/catalog/RESEARCH_BRANCHES.csv + verified post-13A phases, SOTA 7-baselines,
and pending/future branches. Stdlib only."""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CATALOG_CSV = ROOT / "docs" / "catalog" / "RESEARCH_BRANCHES.csv"
OUT_JSON = ROOT / "docs" / "governance" / "research_tree.json"


def map_status(raw: str) -> str:
    r = raw.upper().strip()
    if r in ("FROZEN", "OPEN-FROZEN", "FROZEN-MILESTONE"):
        return "FROZEN"
    if r in ("PROMOTED", "PROMOTION-GATE-PASSED"):
        return "PROMOTED"
    if r in ("CLOSED-POSITIVE", "POSITIVE-NOT-PROMOTED", "POSITIVE-LEADING", "CLOSED", "SECONDARY"):
        return "RETAINED"
    if r in ("DIAGNOSTIC", "DIAGNOSTIC-POSITIVE", "INCONCLUSIVE"):
        return "DIAGNOSTIC"
    if "REJECT" in r:
        return "REJECTED"
    if r in ("NON-CANONICAL",):
        return "LEGACY"
    if r in ("NEXT", "PLANNED", "PLANNED-POSTHOC", "PARKED"):
        return "NEXT"
    return "RETAINED"


def assign_subgroup_and_date(rid: str, phase: str) -> tuple[str, str, str]:
    """Return (group, parent_subgroup_id, date_str)."""
    # 1. Legacy & Audit
    if rid in ("LEG-MICRO", "LEG-MICRO230"):
        return "legacy", "SG-LEG-MICRO", "2026-08 (est.)"
    if rid.startswith("LEG-"):
        return "legacy", "SG-LEG-HYB", "2026-08/09 (est.)"
    if rid.startswith("REP-"):
        return "legacy", "SG-REP-AUDIT", "2026-09-18"

    # 2. Macro V2 FE
    if rid in ("00", "01", "01A"):
        return "macro_fe", "SG-M2-DATA", "2026-09-18"
    if rid in ("02", "03", "04", "05", "06A"):
        return "macro_fe", "SG-M2-FE", "2026-09-18"
    if rid in ("06B-R1", "BASE-XGB"):
        return "macro_fe", "SG-M2-BASE", "2026-09-19"

    # 3. Macro Longitudinal
    if rid in ("06C", "06D", "06E"):
        return "macro_ltd", "SG-LTD-PROTO", "2026-09-20 (est.)"
    if rid in ("07A", "07B-1", "07B-2"):
        return "macro_ltd", "SG-LTD-ENC", "2026-09-22 (est.)"
    if rid in ("07C-1", "07C-2", "07D-1", "07E-1", "07F-1", "07G-1"):
        return "macro_ltd", "SG-LTD-REF", "2026-09-24 (est.)"
    if rid == "MACRO-FINAL":
        return "macro_ltd", "G-MACRO-LTD", "2026-09-25 (est.)"

    # 4. Micro & Hybrid Base
    if rid in ("08A", "08B"):
        return "hybrid", "SG-HYB-MICRO", "2026-09-26 (est.)"
    if rid in ("08C", "08D", "08E"):
        return "hybrid", "SG-HYB-FUSION", "2026-09-27 (est.)"
    if rid in ("08F", "08G"):
        return "hybrid", "SG-HYB-REF", "2026-09-28 (est.)"
    if rid == "HYBRID-FINAL":
        return "hybrid", "G-HYBRID", "2026-09-28 (est.)"

    # 5. Holdout & Concept Drift
    if rid in ("09A", "09B"):
        return "holdout", "SG-HOLD-INT", "2026-09-29 (est.)"
    if rid in ("10A", "10B-A", "10B-B", "10C"):
        return "holdout", "SG-HOLD-FUT", "2026-09-30 (est.)"

    # 6. Phase 11 Macro Robustness (grouped by mechanism)
    if rid in ("11A", "11C", "11D", "11E"):
        return "robust_macro", "SG-P11-REP", "2026-10-01 (est.)"
    if rid in ("11B", "11F", "11G"):
        return "robust_macro", "SG-P11-MEM", "2026-10-02 (est.)"
    if rid in ("11H", "11I", "11J", "11K", "11L"):
        return "robust_macro", "SG-P11-ENS", "2026-10-03 (est.)"

    # 7. Phase 12-13A
    if rid in ("12A", "13A"):
        return "robust_micro_hyb", "SG-P12-13", "2026-10-04"

    return "future", "SG-NEXT-SCI", "Pendiente"


def mk(nid, pid, grp, ph, date, lbl, sub, st, hyp, mth, met, dec, ev, desc=""):
    return {
        "id": nid,
        "parent_id": pid,
        "group": grp,
        "phase": ph,
        "date": date,
        "label": lbl,
        "subtitle": sub,
        "status": st,
        "hypothesis": hyp,
        "description": desc or f"{hyp} Método aplicado: {mth}.",
        "method": mth,
        "metrics": met,
        "decision": dec,
        "evidence": ev,
    }


def main() -> None:
    nodes: list[dict] = [
        mk(
            "LTD-ATTACK", None, "root", "ROOT", "2026-08 → 2026-12",
            "LTD-Attack", "WF Longitudinal en Tor · 91,146 trazas · 65 sitios", "FROZEN",
            "¿La información longitudinal por sitio complementa representaciones de visita individual bajo temporal distribution shift sin adaptación en inferencia?",
            "Marco híbrido congelado (Micro CNN+Transformer + Macro XGBoost/LTDPairScorer) evaluado cronológicamente.",
            "09B: 97.44% (+3.23 pp) | Future-B: 49.45% (+4.90 pp) | Top-5: 80.56%",
            "Benchmark retrospectivo consolidado (10 modelos: 3 LTD + 7 SOTA adaptados).",
            "paper/approved_sections/consolidated_01_11_20261208.md",
            "Proyecto paraguas de Website Fingerprinting sobre Tor bajo cambio temporal de distribución. Incluye reconstrucción Historical-only, desarrollo Micro/Macro/Hybrid, baterías de robustez Fases 11–15, cierre SOTA de 7 baselines en Zeus y manuscrito consolidado."
        ),

        # --- LEVEL 1: 9 MACRO-BRANCHES ---
        mk("G-LEGACY", "LTD-ATTACK", "legacy", "P-LEGACY/AUDIT", "2026-08 → 09-18",
           "1. Antecedentes y Auditoría", "13 exp · Generaciones previas y auditoría de fuga", "LEGACY",
           "Auditar si generaciones previas (230F, 45F, 94F, DML) cumplían protocolo Historical-only.",
           "Auditoría de código + reproducción limpia de baselines.",
           "DF clean: 34.85% | MACRO-45/94: future-informed",
           "Reconstruir toda la ingeniería Macro exclusivamente con Historical.", "docs/DECISIONS.md"),

        mk("G-MACRO-V2", "LTD-ATTACK", "macro_fe", "P0–P2", "2026-09-18 → 09-19",
           "2. Ingeniería Macro V2", "10 etapas · Historical-only hasta BASE-128", "FROZEN",
           "Construir una base Macro libre de Future optimizando discriminabilidad (D), estabilidad (T), persistencia (P) y baja redundancia.",
           "Split cronológico + 5 etapas de Feature Engineering + selección anidada.",
           "320→311→148→TOP-128 | XGB Fold-B: 76.74% Acc",
           "Congelado MACRO-V2-BASE-128.", "docs/evidence/MACRO-V2-HIST/"),

        mk("G-MACRO-LTD", "LTD-ATTACK", "macro_ltd", "P3–P6", "2026-09-20 → 09-25",
           "3. Macro Longitudinal LTD", "13 exp · Perfiles diarios, Transformer y ablaciones", "FROZEN",
           "Modelar perfiles diarios históricos con LTDPairScorer y fusionarlo con XGBoost.",
           "DAY-128 + prototipos + Transformer condicionado por candidato + 6 ablaciones 07C–07G.",
           "MACRO-LTD-FINAL Fold-B: 79.80% Acc, 78.34% F1, Top-5 96.93%",
           "Congelado W=5, seeds 11/42/73, alpha_LTD=0.375.", "configs/models/MACRO-LTD-FINAL.yaml"),

        mk("G-HYBRID", "LTD-ATTACK", "hybrid", "P7–P10", "2026-09-26 → 09-28",
           "4. Micro y Híbrido Base", "8 exp · MICRO-FINAL + Fusión geométrica 0.45/0.55", "FROZEN",
           "Integrar LTD-Micro y LTD-Macro aprovechando su complementariedad.",
           "Alineación pcap_uid + Micro CNN+Transformer + fusión geométrica + 2 refinamientos.",
           "Fold-B: 92.05% Acc (+5.72 pp vs Micro), Top-5 99.27%",
           "Congelado LTD-HYBRID-FINAL (08D).", "configs/models/LTD-HYBRID-FINAL.yaml"),

        mk("G-HOLDOUT", "LTD-ATTACK", "holdout", "P10–P12", "2026-09-29 → 09-30",
           "5. Holdout y Concept Drift", "6 exp · Internal 09B, Future-B 10B y Ablación 10C", "FROZEN",
           "Cuantificar generalización temporal congelada (brecha 74 días) y contribución de cada rama.",
           "Apertura única 09B (11d) y 10B Future-B (16d) + ablación post-hoc 10C.",
           "09B: 97.44% → Future-B: 49.45% (Top-5 80.56%, ret. 50.75%)",
           "Holdouts abiertos y congelados; XGB domina robustez en D.", "docs/evidence/FINAL/"),

        mk("G-ROBUST-MACRO", "LTD-ATTACK", "robust_macro", "P11 (11A–11L)", "2026-10-01 → 10-03",
           "6. Robustez Macro — Fase 11", "12 exp · 3 familias de mecanismos temporales", "RETAINED",
           "Explorar 12 mecanismos de robustez temporal Macro sin fuga de Future-B.",
           "Representación/invarianza (4), Memoria/refresh (3) y Expertos temporales/reweighting (5).",
           "11L (11B×11H): +0.579 pp FAR (PASS) | 8 ramas cerradas",
           "11L retenido como mejor Macro robusto; adaptación online cerrada.", "docs/evidence/LTD-ROBUSTNESS-PHASE11/"),

        mk("G-ROBUST-MICRO", "LTD-ATTACK", "robust_micro_hyb", "P12–P15D", "2026-10-04 → 10-12",
           "7. Robustez Micro/Hybrid y P15", "11 exp · 12A, 13A–13C, 14A/B y 15A–15D", "DIAGNOSTIC",
           "Integrar Macro robusto, evaluar expertos temporales Micro y analizar gap Top-5 y agregadores.",
           "Controles de igual presupuesto (T3 vs U3), análisis de rangos y bootstrap pareado (15D).",
           "12A +0.21pp (FAIL) | 13B T3<U3 (FAIL) | 15B/C/D sin promoción",
           "LTD-HYBRID-FINAL sin cambios; evidencia P15 cerrada y verificada.", "docs/research/P15_SCIENTIFIC_MILESTONE_20261012.md"),

        mk("G-SOTA", "LTD-ATTACK", "sota", "SOTA-2026 (Zeus)", "2026-11-02 → 11-13",
           "8. Benchmark SOTA — 7 Baselines", "12 nodos · 7 adaptados + inferencia + 3 excluidos", "FROZEN",
           "Comparar LTD-Hybrid contra 7 baselines SOTA de código de autor bajo mismo protocolo cronológico.",
           "65 clases, DEV-only, evaluación congelada 09B y Future-B en Zeus + Holm-14 exacto / Holm-168 MC.",
           "Hybrid +3.23 pp (09B vs RoFiRe) y +4.90 pp (Future-B vs Var-CNN)",
           "Cierre científico completado y verificado con SHA-256 (Suplementos S1/S2).", "docs/research/sota_2026/SCIENTIFIC_CLOSEOUT_20261113.md"),

        mk("G-NEXT", "LTD-ATTACK", "future", "PENDIENTE / FUTURO", "2026-12 → Futuro",
           "9. Qué Falta por Hacer y Explorar", "11 ramas · Editorial, Infra y Nuevas Hipótesis", "NEXT",
           "Cerrar brechas editoriales/operativas y abrir nuevas ramas científicas (incluida Variante Micro+XGB).",
           "Cierre editorial, saneamiento Zeus/Perseo, Dataset C y nuevas hipótesis.",
           "10/11 sec | 7 figs Figma | PR #3 S1/S2 | Variante Micro+XGB aprobada",
           "Ejecución en paralelo bajo gobierno en docs/governance/.", "docs/governance/TASK_MATRIX.md"),

        # --- LEVEL 2: 27 SEMANTIC SUBGROUPS ---
        mk("SG-LEG-MICRO", "G-LEGACY", "legacy", "P-LEGACY", "2026-08 (est.)", "Micro Legacy (2 exp)", "Micro original y +230F", "LEGACY",
           "Evaluar rendimiento inicial Micro y primera expansión estadística 230F.", "Modelos legacy previos al protocolo limpio.", "Micro 33.08% | +230F 22.78% (Future)", "Antecedentes históricos.", "docs/RESULTS_HISTORY.md"),
        mk("SG-LEG-HYB", "G-LEGACY", "legacy", "P-LEGACY", "2026-08/09 (est.)", "Hybrids Legacy & DML (6 exp)", "45F, HYB-003/005/006 y DML", "LEGACY",
           "Explorar arquitecturas híbridas y DML antes de la auditoría de fuga.", "Selección 45F y combinaciones previas.", "Future 30.06% – 43.37% (no canónicos)", "Conservados solo como trazabilidad.", "docs/RESULTS_HISTORY.md"),
        mk("SG-REP-AUDIT", "G-LEGACY", "legacy", "P-AUDIT", "2026-09-18", "Reproducciones Limpias & 94F (5 exp)", "DF, Rimmer, MICRO-002-R, 94F", "RETAINED",
           "Establecer referencias limpias y confirmar fuga en MACRO-94.", "Reproducción controlada en Historical.", "DF clean 34.85% | HYB-006-R 32.97%", "Separa referencias limpias de 94F future-informed.", "docs/DECISIONS.md"),

        mk("SG-M2-DATA", "G-MACRO-V2", "macro_fe", "P0", "2026-09-18", "Auditoría y Split Temporal (00–01A)", "Cohorte 65 sitios · DEV 41d / Int 11d", "FROZEN",
           "Fijar cohorte, partición cronológica y elegibilidad DEV-only.", "Auditoría de dataset y compuerta 01A.", "72,603 capturas · 311 elegibles DEV", "TEMPORAL-SPLIT-V1 congelado.", "docs/evidence/MACRO-V2-HIST/01A_manifest_dev_feature_eligibility.json"),
        mk("SG-M2-FE", "G-MACRO-V2", "macro_fe", "P1", "2026-09-18", "Feature Engineering D/T/P (02–06A)", "5 etapas: D, T, P, Redundancia y Pareto", "RETAINED",
           "Evaluar las 311 features en 3 ejes longitudinales y eliminar redundancia.", "MI/eta²/KW (D), KS/Wass (T), Persistencia (P), Clustering 0.95 y Pareto.", "311 → 148 clusters efectivos (18 frentes)", "Ranking por min(D,T,P) congelado.", "docs/evidence/MACRO-V2-HIST/06A_manifest_representatives_pareto.json"),
        mk("SG-M2-BASE", "G-MACRO-V2", "macro_fe", "P1–P2", "2026-09-19", "Selección BASE-128 y XGB (06B-R1)", "TOP-128 congelado + referencia XGB", "FROZEN",
           "Seleccionar tamaño parsimonioso óptimo de features y baseline tabular.", "Selección temporal anidada (0 warnings) + XGBoost.", "TOP-128 F1 0.6883 | XGB Fold-B 76.74%", "MACRO-V2-BASE-128 congelado.", "configs/features/MACRO-V2-BASE-128.txt"),

        mk("SG-LTD-PROTO", "G-MACRO-LTD", "macro_ltd", "P3", "2026-09-20 (est.)", "Perfiles Diarios y Prototipos (06C–06E)", "DAY-128, estático y recencia", "RETAINED",
           "Medir si la historia diaria y recencia contienen señal discriminativa.", "2,653 perfiles site-day + prototipos euclídeos.", "Recent-7 +3.00 pp vs estático", "Justifica encoder temporal aprendido.", "docs/evidence/MACRO-V2-HIST/06E_manifest_dynamic_prototype_baseline.json"),
        mk("SG-LTD-ENC", "G-MACRO-LTD", "macro_ltd", "P3–P4", "2026-09-22 (est.)", "LTDPairScorer y Fusión (07A–07B)", "Transformer + Fusión geométrica XGB", "PROMOTED",
           "Evaluar LTDPairScorer y su complementariedad con XGBoost.", "Transformer condicionado por candidato + fusión alpha=0.375.", "Rescata 33.14% errores XGB | Acc 79.46%", "Promovido como MACRO-LTD-V1.", "docs/evidence/MACRO-V2-HIST/07B_02_manifest_geometric_fusion.json"),
        mk("SG-LTD-REF", "G-MACRO-LTD", "macro_ltd", "P5", "2026-09-24 (est.)", "Ablaciones de Parámetros (07C–07G)", "6 pruebas: Gate, W=5, Orden, Edad, Stale", "DIAGNOSTIC",
           "Probar variaciones de hiperparámetros y arquitectura sobre MACRO-LTD-V1.", "Ablaciones controladas Fold A → Fold B.", "Solo 07D (W=5, +0.41pp) promovido; 4 rechazadas", "Activa stop rule Macro tras 07G.", "docs/evidence/MACRO-V2-HIST/07D_01_manifest_context_ablation.json"),

        mk("SG-HYB-MICRO", "G-HYBRID", "hybrid", "P7", "2026-09-26 (est.)", "Alineación y Baseline Micro (08A–08B)", "Bridge pcap_uid + MICRO-FINAL", "FROZEN",
           "Alinear exactamente Micro y Macro y entrenar Micro limpio.", "CNN+Transformer dirección+tamaño, 30 épocas, seed 42.", "MICRO-FINAL Fold-B: 86.32% Acc", "MICRO-FINAL congelado.", "docs/evidence/MICRO-TEMPORAL-V1/08B_manifest.json"),
        mk("SG-HYB-FUSION", "G-HYBRID", "hybrid", "P8–P9", "2026-09-27 (est.)", "Complementariedad y Fusión (08C–08E)", "Oracle 93.61% + Fusión 0.45/0.55", "PROMOTED",
           "Medir rescate entre Micro y Macro y congelar fusión geométrica.", "Fusión geométrica fija + diagnóstico de headroom residual.", "Fold-B: 92.05% Acc (+5.72 pp vs Micro)", "Promovido LTD-HYBRID-V1.", "docs/evidence/LTD-HYBRID-DEV/08D_manifest.json"),
        mk("SG-HYB-REF", "G-HYBRID", "hybrid", "P9", "2026-09-28 (est.)", "Refinamientos Híbridos (08F–08G)", "Alpha adaptativo y Reranker", "REJECTED",
           "Comprobar si un gate adaptativo o reranker mejoran la fusión fija.", "Logistic gate (08F) y reranker residual (08G).", "08F -0.46pp | 08G -0.43pp", "Ambos rechazados; stop rule híbrido.", "docs/evidence/LTD-HYBRID-DEV/08G_manifest.json"),

        mk("SG-HOLD-INT", "G-HOLDOUT", "holdout", "P10–P11", "2026-09-29 (est.)", "Internal Test (09A–09B)", "Refit all-DEV + Apertura única 11 días", "FROZEN",
           "Validación confirmatoria en los últimos 11 días del periodo histórico.", "Refit congelado 57,916 trazas → eval 14,687 trazas.", "Hybrid 97.44% | Micro 95.00% | Macro 84.07%", "Internal abierto una sola vez.", "docs/evidence/FINAL/09B_manifest_internal_test.json"),
        mk("SG-HOLD-FUT", "G-HOLDOUT", "holdout", "P12", "2026-09-30 (est.)", "Future-B y Ablación (10A–10C)", "Brecha 74 días · Track A/B + Ablación", "FROZEN",
           "Medir deterioro por concept drift y atribución XGB vs LTD.", "Evaluación 18,543 trazas (16 días) + ablación 10C.", "Track A: 49.45% (Top-5 80.56%) | Sin XGB -4.79pp", "Future-B congelado; XGB es pilar Macro.", "docs/RESULTS_HISTORY.md"),

        mk("SG-P11-REP", "G-ROBUST-MACRO", "robust_macro", "P11", "2026-10-01 (est.)", "Representación e Invarianza (11A/C/D/E)", "4 hipótesis: estable, contrastivo, proto, ray", "REJECTED",
           "¿Eliminar variación temporal o resumirla en prototipos/trayectorias mejora FAR?", "Selección estable, contrastivo, prototipos y ray scoring.", "4/4 rechazadas (hasta -7.88 pp FAR)", "Forzar invarianza destruye discriminabilidad.", "docs/evidence/LTD-ROBUSTNESS-PHASE11/"),
        mk("SG-P11-MEM", "G-ROBUST-MACRO", "robust_macro", "P11", "2026-10-02 (est.)", "Memoria y Refresh (11B/F/G)", "Multiescala, Oracle y Pseudo-refresh", "DIAGNOSTIC",
           "¿El envejecimiento de memoria explica la caída y cómo mitigarlo?", "MULTISCALE5 (11B), Oracle causal (11F) y Pseudo-labels (11G).", "11B +0.33pp | 11F +2.16pp | 11G -0.37pp", "Confirma stale memory; cierra adaptación online.", "docs/evidence/LTD-ROBUSTNESS-PHASE11/11F_manifest.json"),
        mk("SG-P11-ENS", "G-ROBUST-MACRO", "robust_macro", "P11", "2026-10-03 (est.)", "Expertos Temporales XGB (11H–11L)", "5 pruebas: Sym3, Reweight, GroupDRO, Arith, 11L", "PROMOTED",
           "¿Entrenar expertos con distintas perspectivas temporales mejora FAR?", "EARLY/UNIFORM/LATE XGB, GroupDRO y factorial 11B×11H.", "11L PASS: +0.579 pp FAR (CI 100% > 0)", "11L promovido como Macro robusto.", "docs/evidence/LTD-ROBUSTNESS-PHASE11/11L_manifest.json"),

        mk("SG-P12-13", "G-ROBUST-MICRO", "robust_micro_hyb", "P12–P15", "2026-10-04 → 10-12", "Integración Hybrid y Micro Temporal (12A–13C)", "4 exp: 12A, 13A, 13B (T3 vs U3), 13C", "REJECTED",
           "¿Las mejoras de Macro robusto (11L) o Micro temporal (13A) pasan gates en Hybrid y control U3?", "Gates predeclarados Historical-only con igual presupuesto.", "12A +0.21pp (FAIL) | 13B T3<U3 (FAIL)", "Sin promoción al Hybrid base.", "docs/research/P13_B1_CLOSEOUT_20261012.md"),
        mk("SG-P14-GAP", "G-ROBUST-MICRO", "robust_micro_hyb", "P15", "2026-10-12", "Análisis de Gap Top-1/Top-5 (14A–15A)", "4 diagnósticos: 14A, 14B, 15A, 15A-MECH", "DIAGNOSTIC",
           "Caracterizar el gap de 31.11 pp entre Top-1 y Top-5 y el rescate/daño pareado.", "Análisis post-hoc de rangos por día y sitio.", "31.11 pp en rangos 2–5 | 15A-MECH Top-5 baja 9/9 O14", "Base diagnóstica para futura investigación.", "docs/research/P15A_MECH_CLOSEOUT_20261012.md"),
        mk("SG-P15-FUS", "G-ROBUST-MICRO", "robust_micro_hyb", "P15", "2026-10-12", "Agregadores e Incertidumbre M0/M1 (15B–15D)", "3 exp: Aritmética/RRF, M0 vs M1, Bootstrap", "DIAGNOSTIC",
           "Evaluar agregadores alternativos y confirmar incertidumbre pareada de M1 en Hybrid.", "Sustitución congelada + bootstrap day-block verificado SHA.", "15B falla (-1.13/-3.26pp) | 15D signos opuestos O14/O28", "Cierra Hito P15 sin promociones.", "docs/research/P15D_FINAL_CHECKPOINT_CLOSEOUT_20261012.md"),

        mk("SG-SOTA-TOP", "G-SOTA", "sota", "SOTA-2026", "2026-11-11 → 11-13", "Competidores Más Fuertes (3 modelos)", "Var-CNN dir · RoFiRe 10× · DF", "FROZEN",
           "Evaluar los 3 baselines adaptados de mayor rendimiento.", "Código de autor adaptado en Zeus (65 clases, DEV-only).", "Var-CNN 44.55% | RoFiRe 40.57% | DF 39.23% (Fut)", "LTD-Hybrid lidera Top-1 en ambas cohortes.", "paper/approved_tables/table_03_main_performance.tex"),
        mk("SG-SOTA-REP", "G-SOTA", "sota", "SOTA-2026", "2026-11-11 → 11-13", "Autosupervisados y Timing (4 modelos)", "NetCLR · Swallow v2 · Tik-Tok · WFCAT", "FROZEN",
           "Evaluar preentrenamiento contrastivo y representaciones temporales bajo drift.", "Adaptaciones documentadas en Tabla 2 (Zeus).", "NetCLR 28.65% | Swallow 26.62% | Tik-Tok 17.68% | WFCAT 3.72%", "Mayor vulnerabilidad al shift de 74 días.", "paper/approved_tables/table_02_baseline_adaptation.tex"),
        mk("SG-SOTA-STAT", "G-SOTA", "sota", "SOTA-STATS", "2026-11-13", "Inferencia Estadística Pareada (2 familias)", "Holm-14 Exacto vs Holm-168 MC", "FROZEN",
           "Cuantificar incertidumbre y significancia sin confundir familias de hipótesis.", "2,500 bootstrap diario + enumeración exacta 2^11/2^16 + 168 MC.", "14/14 Holm-14 (p<0.05) | 0/14 Holm-168 MC", "Certificados Zeus verificados y en PR #3.", "paper/supplements/README.md"),
        mk("SG-SOTA-EXCL", "G-SOTA", "sota", "EXCLUDED", "2026-11-12 → 11-13", "Comparadores Excluidos (3 modelos)", "Swallow v1 · CUMUL · Proteus", "EXCLUDED",
           "Asegurar validez comparativa excluyendo corridas colapsadas o incomparables.", "Auditoría funcional de código fuente.", "Excluidos formalmente del ranking", "Documentados en limitaciones.", "docs/research/article_evidence/SOTA_ADAPTED_METHOD_VALIDITY_AUDIT_20261112.md"),

        mk("SG-NEXT-EDIT", "G-NEXT", "future", "P0–P1 EDIT", "2026-12-14 →", "Cierre Editorial y Suplementos (5 tareas)", "S1/S2, Sec 10, BibTeX, 7 Figs, LaTeX", "NEXT",
           "Completar requisitos para envío camera-ready del artículo LTD-Attack.", "Verificación Zeus + Figma + normalización editorial.", "PR #3 S1/S2 abierto | Sec 10 y BibTeX pendientes", "Frente editorial prioritario.", "docs/governance/TASK_MATRIX.md"),
        mk("SG-NEXT-INFRA", "G-NEXT", "future", "P0–P2 INFRA", "2026-12-14 →", "Infraestructura y Dataset C (2 frentes)", "Disco Zeus 100%, NVML y NTP Perseo", "NEXT",
           "Mantener estabilidad operativa en Zeus/Perseo y viabilidad futura de Dataset C.", "Auditoría completada; coordinar admin para / de Zeus y NVML.", "Zeus / 1.4 GB | Perseo NTP -49m", "Sin acciones destructivas.", "docs/governance/RISK_REGISTER.md"),
        mk("SG-NEXT-SCI", "G-NEXT", "future", "NUEVAS RAMAS", "2026-12 → 2027", "Nuevas Ramas Científicas (4 líneas)", "Variante Micro+XGB, Fase 16, Gap Top-5, Multi-seed", "NEXT",
           "Expandir la investigación con variantes de alto impacto y nuevas hipótesis.", "Evaluación CPU Alcance B (0 GPU) + futuras baterías.", "Variante Micro+XGB: 49.70% Fut (+5.15pp vs Var-CNN)", "Espacio activo para ramificar.", "docs/governance/TASK_MATRIX.md"),
    ]

    # Import EVERY row from RESEARCH_BRANCHES.csv into its exact Level-2 subgroup
    override_ids = {"13B", "13C", "13D", "13E", "DATASET-C"}
    with CATALOG_CSV.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rid = row["id"].strip()
            if rid in override_ids:
                continue
            grp, parent_sg, date_str = assign_subgroup_and_date(rid, row["phase"].strip())
            st = map_status(row["status"])
            if rid in ("LEG-HYB45N", "LEG-HYB45M", "REP-MACRO94", "REP-HYB006R"):
                st = "EXCLUDED"
            hyp = row["question_or_hypothesis"].strip()
            mth = f"{row['method_or_algorithm'].strip()} (Control: {row['control_or_reference'].strip()})"
            met = row["key_result"].strip()
            dec = f"{row['decision'].strip()} [{row['data_policy'].strip()}]"
            desc = (
                f"Experimento {rid} ({row['phase'].strip()} · {row['family'].strip()}). "
                f"Pregunta científica: {hyp}. Método: {row['method_or_algorithm'].strip()} "
                f"comparado frente a {row['control_or_reference'].strip()} bajo política de datos '{row['data_policy'].strip()}'. "
                f"Resultado observado: {met}. Decisión adoptada: {row['decision'].strip()}."
            )
            nodes.append(
                mk(rid, parent_sg, grp, row["phase"].strip(), date_str,
                   f"{rid} · {row['family'].strip()}", met, st, hyp, mth, met, dec, row["evidence"].strip(), desc)
            )

    # Verified post-13A phases
    extras = [
        mk("13B", "SG-P12-13", "robust_micro_hyb", "P15", "2026-10-12", "13B · Control Micro Temporal (T3 vs U3)",
           "T3_S42 falla gate ORIGIN14 FAR vs U3", "REJECTED",
           "¿El beneficio de 13A (+6.45 pp vs U1) se debe a temporalidad específica o a ensembling genérico?",
           "Comparación a igual presupuesto: U1, U3 (3 seeds uniformes), T3_S11/42/73 y T9.",
           "T3_S42 no superó el gate predeclarado vs U3 en ORIGIN14 FAR",
           "Sin promoción; gran parte del salto 13A provenía de ensembling genérico.",
           "docs/research/P13_B1_CLOSEOUT_20261012.md"),
        mk("13C", "SG-P12-13", "robust_micro_hyb", "P15", "2026-10-12", "13C · Factorial Micro × Macro",
           "T9×M0 mejor descriptivo FAR (9 vs 3 expertos)", "DIAGNOSTIC",
           "¿Qué combinación fija U1/U3/T3/T9 × M0/M1 logra mejor rendimiento FAR?",
           "Factorial congelado Micro=0.45 / Macro=0.55 sin tuning.",
           "T9×M0 mejor descriptivo FAR pero con 3× presupuesto (9 expertos)",
           "Solo exploratorio; sin promoción por asimetría de cómputo.",
           "docs/research/P13_B1_CLOSEOUT_20261012.md"),
        mk("14A", "SG-P14-GAP", "robust_micro_hyb", "P15", "2026-10-12", "14A · Gap de Ranking Future-B",
           "Rank1: 9,170 | Rank2–5: 5,768 (31.11 pp) | >5: 3,605", "DIAGNOSTIC",
           "¿Cuántos errores Top-1 en Future-B tienen la clase verdadera dentro del Top-5?",
           "Análisis post-hoc sobre NPZ congelado de 10B (N=18,543).",
           "49.45% Rank 1 | 31.11 pp en Ranks 2–5 | 19.44% fuera de Top-5",
           "Descriptivo únicamente; no implica que Top-1 futuro pueda alcanzar 80.56%.",
           "docs/research/P14_TOP5_GAP_RESEARCH_ROADMAP_20261012.md"),
        mk("14B", "SG-P14-GAP", "robust_micro_hyb", "P15", "2026-10-12", "14B · Estratificación por Sitio",
           "41/65 recoverable_gap | 11 high-Top1 | 13 residual", "DIAGNOSTIC",
           "¿El gap Top-1/Top-5 se concentra en subconjuntos específicos de los 65 sitios?",
           "Regla descriptiva de gap recuperable sobre predicciones congeladas.",
           "41/65 sitios en recoverable_gap; 11 high-Top1; 13 residual",
           "Material descriptivo; prohibido usar para seleccionar sitios o pesos.",
           "docs/research/P14B_PRESENTATION_EVIDENCE_INDEX.md"),
        mk("15A", "SG-P14-GAP", "robust_micro_hyb", "P15", "2026-10-12", "15A · Reproducción Histórica del Gap",
           "NEAR→FAR reduce Top-1 y sube >Top-5", "DIAGNOSTIC",
           "¿El patrón de gap Top-1/Top-5 se reproduce dentro del periodo Historical?",
           "Evaluación por horizonte NEAR/MID/FAR en ORIGIN14 y ORIGIN28.",
           "Degradación progresiva NEAR→FAR reproduce el gap de Future-B",
           "Mecanismo respaldado descriptivamente en Historical.",
           "docs/research/P15A_HIST_AGGREGATE_FINDINGS_20261012.md"),
        mk("15A-MECH", "SG-P14-GAP", "robust_micro_hyb", "P15", "2026-10-12", "15A-MECH · Rescate vs Daño Pareado",
           "Top-1 +18/18 | ORIGIN14 Top-5 baja 9/9", "DIAGNOSTIC",
           "¿Macro mejora siempre tanto Top-1 como el recall Top-5 del Hybrid?",
           "Análisis pareado rescate/daño por día y sitio.",
           "18/18 ganancias Top-1, pero ORIGIN14 Top-5 baja 9/9 al fusionar Macro",
           "Rechazado supuesto de que Macro siempre mejora recall Top-5.",
           "docs/research/P15A_MECH_CLOSEOUT_20261012.md"),
        mk("15B", "SG-P15-FUS", "robust_micro_hyb", "P15", "2026-10-12", "15B · Agregadores Aritmético y RRF",
           "Aritmética -1.13 pp | RRF -3.26 pp FAR", "REJECTED",
           "¿Sustituir la fusión geométrica por media aritmética o RRF mejora FAR?",
           "Sustitución congelada sin reentrenamiento.",
           "Mean FAR Δ Macro-F1: Aritmética -0.011285 | RRF -0.032588",
           "Ambos gates fallaron; se conserva fusión geométrica.",
           "docs/research/P15B_INTERPRETATION_AND_P15C_DECISION_20261012.md"),
        mk("15C", "SG-P15-FUS", "robust_micro_hyb", "P15", "2026-10-12", "15C · Comparación Congelada M0 vs M1",
           "O14 U3×M1 78.45% vs M0 78.06% | O28 90.36% vs 90.59%", "REJECTED",
           "¿El Macro robusto M1 mejora consistentemente al Hybrid U3×M0 en ambos orígenes?",
           "Evaluación controlada U3, M0, M1, U3×M0, U3×M1 en ORIGIN14 y ORIGIN28.",
           "Macro solo mejora ambos orígenes, pero Hybrid es inconsistente (+0.38 pp O14, -0.24 pp O28)",
           "Sin promoción de M1 al Hybrid.",
           "docs/research/P15_SCIENTIFIC_MILESTONE_20261012.md"),
        mk("15D", "SG-P15-FUS", "robust_micro_hyb", "P15", "2026-10-12", "15D · Incertidumbre Pareada M0/M1",
           "12/12 pares + 5/5 SHA verificados; signos opuestos", "DIAGNOSTIC",
           "¿Las diferencias M1−M0 de 15C son estadísticamente estables por bloques diarios?",
           "Day-block bootstrap pareado post-hoc con verificación SHA independiente.",
           "O14 FAR +0.382 pp [+0.060,+0.717] | O28 FAR -0.236 pp [-0.370,-0.114]",
           "Hito P15 cerrado; efecto de M1 depende del origen temporal.",
           "docs/research/P15D_FINAL_CHECKPOINT_CLOSEOUT_20261012.md"),

        # SOTA 7 baselines + stats + excluded
        mk("SOTA-VARCNN", "SG-SOTA-TOP", "sota", "SOTA-2026", "2026-11-12", "Var-CNN (direction-only)",
           "09B: 91.37% → Fut: 44.55% | Top-5: 80.98%", "FROZEN",
           "Evaluar rama direccional ResNet18 de autor bajo protocolo cronológico compartido.",
           "Código autor (Bhat et al., PoPETs 2019), 5,000 pos dirección; 1 seed; sin rama timing/metadata.",
           "09B Acc 91.37% (F1 91.31) | Future-B Acc 44.55% (F1 42.99, Top-5 80.98%, ret. 48.76%)",
           "Mejor competidor SOTA en Future-B; Hybrid gana +4.90 pp en Top-1.",
           "paper/approved_tables/table_03_main_performance.tex"),
        mk("SOTA-ROFIRE", "SG-SOTA-TOP", "sota", "SOTA-2026", "2026-11-12", "RoFiRe (DyWin 10×)",
           "09B: 94.21% → Fut: 40.57% | Δ -53.64 pp", "FROZEN",
           "Evaluar DFVarNet + RMSNorm + aumentación DyWin adaptada.",
           "Código autor (Jeon et al., WWW 2026), DyWin 10× (vs 200× original), 5 trazas fuente/clase.",
           "09B Acc 94.21% (F1 94.14) | Future-B Acc 40.57% (F1 38.59, Top-5 74.21%, ret. 43.06%)",
           "Mejor competidor SOTA en 09B; Hybrid gana +3.23 pp (09B) y +8.89 pp (Future-B).",
           "paper/approved_tables/table_03_main_performance.tex"),
        mk("SOTA-DF", "SG-SOTA-TOP", "sota", "SOTA-2026", "2026-11-12", "DF (Deep Fingerprinting)",
           "09B: 93.65% → Fut: 39.23% | Δ -54.42 pp", "FROZEN",
           "Evaluar DFNet convolucional de autor sobre 65 clases y split cronológico.",
           "Código autor Keras (Sirinam et al., CCS 2018) adaptado a 65 clases.",
           "09B Acc 93.65% (F1 93.62) | Future-B Acc 39.23% (F1 38.01, Top-5 74.85%, ret. 41.89%)",
           "Hybrid supera en +3.79 pp (09B) y +10.22 pp (Future-B).",
           "paper/approved_tables/table_03_main_performance.tex"),
        mk("SOTA-NETCLR", "SG-SOTA-REP", "sota", "SOTA-2026", "2026-11-11", "NetCLR (Self-Supervised)",
           "09B: 93.03% → Fut: 28.65% | Δ -64.38 pp", "FROZEN",
           "Evaluar preentrenamiento contrastivo DFsimCLR + NetAugment solo en Historical.",
           "Código autor (Bahramali et al., CCS 2023), 100 épocas (vs 401), batch 64, fix CDF.",
           "09B Acc 93.03% (F1 92.97) | Future-B Acc 28.65% (F1 26.62, Top-5 65.73%, ret. 30.80%)",
           "Hybrid supera en +4.41 pp (09B) y +20.80 pp (Future-B).",
           "paper/approved_tables/table_03_main_performance.tex"),
        mk("SOTA-SWALLOW-V2", "SG-SOTA-REP", "sota", "SOTA-2026", "2026-11-13", "Swallow (BNtrain v2)",
           "09B: 92.61% → Fut: 26.62% | Δ -65.99 pp", "FROZEN",
           "Evaluar CIF + ResNet18 + BYOL restaurando modo target BNtrain del autor.",
           "Código autor (Shen et al., CCS 2025), 100 vs 200 épocas, batch 32 vs 512, fix bucle.",
           "09B Acc 92.61% (F1 92.46) | Future-B Acc 26.62% (F1 26.14, Top-5 57.34%, ret. 28.74%)",
           "Reemplaza a v1 colapsado; Hybrid supera en +4.83 pp (09B) y +22.83 pp (Future-B).",
           "paper/approved_tables/table_03_main_performance.tex"),
        mk("SOTA-TIKTOK", "SG-SOTA-REP", "sota", "SOTA-2026", "2026-11-12", "Tik-Tok (Directional Timing)",
           "09B: 93.99% → Fut: 17.68% | Δ -76.31 pp", "FROZEN",
           "Evaluar representación directional-timing de autor bajo drift de 74 días.",
           "Código autor (Rahman et al., PoPETs 2020), 5,000 pos directional timing.",
           "09B Acc 93.99% (F1 93.95) | Future-B Acc 17.68% (F1 16.07, Top-5 50.71%, ret. 18.81%)",
           "Fuerte caída temporal; Hybrid supera en +3.45 pp (09B) y +31.77 pp (Future-B).",
           "paper/approved_tables/table_03_main_performance.tex"),
        mk("SOTA-WFCAT", "SG-SOTA-REP", "sota", "SOTA-2026", "2026-11-12", "WFCAT (IAT Attention)",
           "09B: 94.08% → Fut: 3.72% | Δ -90.36 pp", "FROZEN",
           "Evaluar histogramas IAT (18×1,800) y atención por canales bajo shift temporal.",
           "Código autor (Gong et al., TDSC 2026), 30 vs 50 épocas, batch 16; procedencia temporal abierta.",
           "09B Acc 94.08% (F1 93.58) | Future-B Acc 3.72% (F1 2.82, Top-5 14.21%, ret. 3.96%)",
           "Caída observacional severa; no atribuir causalidad hasta auditar unidad temporal.",
           "paper/approved_tables/table_03_main_performance.tex"),
        mk("SOTA-HOLM14", "SG-SOTA-STAT", "sota", "SOTA-STATS", "2026-11-13", "Inferencia Focalizada (Holm-14 Exacto)",
           "14/14 p < 0.05 (post hoc) | 100% verificado Zeus", "FROZEN",
           "Contrastar los 14 pares LTD-Hybrid vs 7 SOTA enumerando todos los sign-flips diarios.",
           "Enumeración exacta 2^11=2,048 (09B) y 2^16=65,536 (Future-B) + Holm-14 post hoc.",
           "09B vs RoFiRe p=0.006836 | Future-B vs Var-CNN p=0.001709 (14/14 verificados)",
           "Certificado verificado bit a bit desde Zeus (PR #3); coincide al 6.º decimal con Tabla 5.",
           "paper/supplements/S2_focused_14_exact_tests/focused_14_exact_p_and_ci95.csv"),
        mk("SOTA-HOLM168", "SG-SOTA-STAT", "sota", "SOTA-STATS", "2026-11-13", "Familia Exploratoria (Holm-168 MC)",
           "0/14 p < 0.05 (min p = 0.067173)", "DIAGNOSTIC",
           "Ajuste global sobre las 168 combinaciones vía Monte Carlo.",
           "2,500 permutaciones pareadas por día con corrección plus-one + Holm-168.",
           "09B vs RoFiRe p=0.098361 | Future-B vs Var-CNN p=0.067173",
           "0/14 rechazan al 5%; nunca confundir con Holm-14.",
           "paper/supplements/S1_statistical_168_contrasts/all_168_p_values_and_ci95.csv"),
        mk("SOTA-SWALLOW-V1", "SG-SOTA-EXCL", "sota", "EXCLUDED", "2026-11-12", "Swallow BYOL v1 (Colapsado)",
           "Excluido — sustituido por BNtrain v2", "EXCLUDED",
           "Primera corrida de Swallow con modo target BN incorrecto.",
           "Auditoría funcional detectó colapso representacional.",
           "Colapso de representación (excluido)",
           "Nunca incluir en tablas de ranking.",
           "docs/research/sota_2026/SCIENTIFIC_CLOSEOUT_20261113.md"),
        mk("SOTA-CUMUL", "SG-SOTA-EXCL", "sota", "EXCLUDED", "2026-11-06", "CUMUL (Terceros incompleto)",
           "Excluido — lsvih/CUMUL no oficial", "EXCLUDED",
           "Evaluar CUMUL clásico como comparador SOTA.",
           "Implementación pública de terceros incompleta.",
           "No comparable como benchmark oficial de autor",
           "Mantenido fuera de la batería de 7 baselines.",
           "docs/research/article_evidence/SOTA_PERSEO_ZEUS_MIGRATION_EXECUTION_RUNBOOK_20261111.md"),
        mk("SOTA-PROTEUS", "SG-SOTA-EXCL", "sota", "EXCLUDED", "2026-11-11", "Proteus (Solo Related Work)",
           "Excluido — usa adaptación futura", "EXCLUDED",
           "Evaluar si Proteus entra en el benchmark congelado.",
           "Revisión metodológica de supuestos de acceso.",
           "Incompatible con protocolo sin adaptación",
           "Citado únicamente en estado del arte.",
           "docs/research/article_evidence/SOTA_PERSEO_ZEUS_MIGRATION_EXECUTION_RUNBOOK_20261111.md"),

        # Pending & Future branches
        mk("NEXT-S1S2-ZEUS", "SG-NEXT-EDIT", "future", "P0-REPROD", "2026-12-14", "T-03 · Suplementos S1/S2 (PR #3 abierto)",
           "8 archivos verificados SHA-256 · Tabla 5 cerrada", "PROMOTED",
           "Incorporar certificados originales de Zeus y cerrar caveat de Tabla 5.",
           "Extraídos de Zeus y versionados en PR #3.",
           "14/14 coincidencias exactas con Tabla 5 + 168 contrastes completos",
           "PR #3 listo para fusión en feature/macro-v2-historical-only.",
           "paper/supplements/README.md"),
        mk("NEXT-SEC10", "SG-NEXT-EDIT", "future", "P0-EDIT", "Pendiente", "T-01 · Aprobar Sección 10 (Validez y Ética)",
           "Única sección en borrador (10/11 bloqueadas)", "NEXT",
           "Completar procedencia de adquisición (T-05) y hechos éticos (T-06).",
           "Revisión con autor y bloqueo en paper/approved_sections/.",
           "Sec 1–9 y 11 bloqueadas | Sec 10 borrador",
           "Obligatorio previo a envío a venue.",
           "paper/draft_sections/10_threats_validity_ethics.md"),
        mk("NEXT-BIBTEX", "SG-NEXT-EDIT", "future", "P0-EDIT", "Pendiente", "T-02 · Normalizar Bibliografía (31+ citas)",
           "5 entradas en references.bib vs 31 en Word", "NEXT",
           "Consolidar BibTeX canónico con DOIs y autores completos.",
           "Reconciliar registro Sec. 2 y citas de todo el manuscrito.",
           "5/31 entradas actuales",
           "Ejecutable de inmediato sin servidores.",
           "docs/governance/TASK_MATRIX.md"),
        mk("NEXT-FIGURES", "SG-NEXT-EDIT", "future", "P1-EDIT", "Pendiente", "T-04 · Exportar 7 Figuras desde Figma",
           "7/7 páginas verificadas en gVoDKr5ImuCkvD99nL8NzZ", "NEXT",
           "Archivar SVG/PDF + PNG alta resolución en GitHub.",
           "Exportar páginas 18:2..141:2 y corregir typo 'LTF-Macro'.",
           "2/7 en Git | 7/7 confirmadas en Figma",
           "Garantiza edición independiente para venue.",
           "docs/governance/APPROVALS_LOG.md"),
        mk("NEXT-LATEX-SYNC", "SG-NEXT-EDIT", "future", "P1-EDIT", "Pendiente", "T-07 · Sincronizar Markdown ↔ LaTeX ↔ Word",
           "manuscript_v0_1 obsoleto · v0.2 fuera de Git", "NEXT",
           "Generar paquete final alineado con el venue elegido.",
           "Compilación limpia desde consolidated_01_11 + Sec 10 + BibTeX + 7 figs.",
           "Pendiente selección de venue",
           "Cierre camera-ready.",
           "docs/governance/TASK_MATRIX.md"),
        mk("NEXT-ZEUS-DISK", "SG-NEXT-INFRA", "future", "P0-INFRA", "2026-12-14", "T-00 · Disco / Zeus (100%) y NVML",
           "1.4 GB libres (~665 GB ajenos) + NVML 595.112", "NEXT",
           "Evitar caída en Zeus y restaurar GPU en Zeus y Perseo.",
           "bsierra usa solo 89 GB; coordinar con admin sin borrar datos.",
           "Zeus /: 100% (1.4 GB) | Perseo /: 95% | NVML mismatch ambos",
           "Prioridad operativa antes de nuevos entrenamientos GPU.",
           "docs/governance/RISK_REGISTER.md"),
        mk("NEXT-DATASETC", "SG-NEXT-INFRA", "future", "P2-CIENCIA", "Pendiente", "Dataset C · Validación Externa Virgen",
           "QA_ONLY en Perseo (NTP -49 min, cron inactivo)", "NEXT",
           "Obtener evidencia prospectiva independiente fuera de los 65 sitios.",
           "Corregir NTP en Perseo y reactivar captura controlada.",
           "Perseo /data: 300 GB libres (89%)",
           "Mantener aislado del artículo retrospectivo actual.",
           "docs/research/CHECKPOINT_20261102_SOTA_S3_DATASET_C_PARALLEL.md"),
        mk("NEXT-VARIANT-XGB", "SG-NEXT-SCI", "future", "TAREA-003", "2026-12-14", "Variante Artículo: Micro+XGB & SOTA+XGB",
           "Alcance B aprobado · 100% viable CPU (0 GPU)", "NEXT",
           "Evaluar XGBoost (BASE-128) sin LTDPairScorer como capa de robustez sobre Micro y los 7 SOTA.",
           "Fusión geométrica sobre NPZ congelados ya verificados en Zeus (09B y Future-B).",
           "Micro+XGB Future-B: 49.70% Acc, 80.67% Top-5 (sin banco histórico)",
           "Pendiente autorización final en Item 24 para ejecutar CPU y redactar variante aislada.",
           "paper/approved_tables/table_06_component_ablation.tex"),
        mk("NEXT-P16-FRESH", "SG-NEXT-SCI", "future", "FASE-16", "Pendiente", "Fase 16 · Frescura vs Edad de Memoria",
           "Hipótesis predeclarada post-P15D", "NEXT",
           "Aislar efecto de edad de memoria vs truncamiento o shift de adquisición.",
           "Splits Historical-only con presupuestos fijos de historia.",
           "Sin ejecutar",
           "Primera rama experimental tras cierre editorial.",
           "docs/research/P15_SCIENTIFIC_MILESTONE_20261012.md"),
        mk("NEXT-TOP5-GAP", "SG-NEXT-SCI", "future", "FUTURO", "Pendiente", "Cierre del Gap Top-5 → Top-1 (31.11 pp)",
           "Future-B: 49.45% Top-1 vs 80.56% Top-5", "NEXT",
           "Desambiguar los 5,768 casos ya presentes en rangos 2–5 sin fuga.",
           "Calibración temporal y análisis de confusión por sitio.",
           "Headroom descriptivo: +31.11 pp (41/65 sitios)",
           "Línea principal para extensión futura.",
           "docs/research/P14_TOP5_GAP_RESEARCH_ROADMAP_20261012.md"),
        mk("NEXT-MULTISEED-OW", "SG-NEXT-SCI", "future", "FUTURO", "Pendiente", "Multi-Seed SOTA, Open-World y Defensas",
           "Límites actuales: 1 seed SOTA, closed-world 65 sitios", "NEXT",
           "Cuantificar varianza entre semillas, open-world y defensas (WTF-PAD, FRONT).",
           "Batería GPU tras resolver NVML.",
           "Pendiente de priorización post-envío",
           "Abierta para ramificar en etapa posterior.",
           "paper/draft_sections/10_threats_validity_ethics.md"),
    ]
    nodes.extend(extras)

    payload = {
        "meta": {
            "project": "LTD-Attack",
            "title": f"LTD-Attack — Mapa Mental Dinámico v3 ({len(nodes)} nodos · 4 niveles)",
            "updated": "2026-12-14",
            "branch": "feature/macro-v2-historical-only",
            "repo_url": "https://github.com/a52290451/ltd-attack/blob/feature/macro-v2-historical-only/",
            "source_catalog": "docs/catalog/RESEARCH_BRANCHES.csv",
            "total_nodes": len(nodes),
        },
        "nodes": nodes,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(nodes)} nodes (4-level hierarchy with dates) to {OUT_JSON}")


if __name__ == "__main__":
    main()
