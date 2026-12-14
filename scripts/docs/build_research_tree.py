#!/usr/bin/env python3
"""Build complete docs/governance/research_tree.json directly from
docs/catalog/RESEARCH_BRANCHES.csv + verified post-13A phases (13B-15D),
SOTA 7-baseline closeout (Zeus 2026-11-13), and pending/future branches.
Zero omitted experiments. Stdlib only."""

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


def assign_group_and_parent(row_id: str, phase: str) -> tuple[str, str]:
    if phase in ("P-LEGACY", "P-AUDIT"):
        return "legacy", "G-LEGACY"
    if phase in ("P0", "P1", "P2"):
        return "macro_fe", "G-MACRO-V2"
    if phase in ("P3", "P4", "P5", "P6"):
        return "macro_ltd", "G-MACRO-LTD"
    if phase in ("P7", "P8", "P9") or row_id == "HYBRID-FINAL":
        return "hybrid", "G-HYBRID"
    if phase in ("P10", "P11", "P12"):
        return "holdout", "G-HOLDOUT"
    if phase == "P13":
        return "robust_macro", "G-ROBUST-MACRO"
    if phase in ("P14", "P15", "P16"):
        return "robust_micro_hyb", "G-ROBUST-MICRO"
    return "future", "G-NEXT"


def main() -> None:
    nodes: list[dict] = [
        {
            "id": "LTD-ATTACK",
            "parent_id": None,
            "group": "root",
            "phase": "ROOT",
            "label": "LTD-Attack",
            "subtitle": "WF Longitudinal en Tor · 91,146 trazas · 65 sitios",
            "status": "FROZEN",
            "hypothesis": "¿La información longitudinal por sitio complementa representaciones de visita individual bajo temporal distribution shift sin adaptación en inferencia?",
            "method": "Marco híbrido congelado (Micro CNN+Transformer + Macro XGBoost/LTDPairScorer) con evaluación cronológica estricta.",
            "metrics": "09B: 97.44% (+3.23 pp) | Future-B: 49.45% (+4.90 pp) | Top-5: 80.56%",
            "decision": "Benchmark retrospectivo consolidado (10 modelos: 3 LTD + 7 SOTA adaptados).",
            "evidence": "paper/approved_sections/consolidated_01_11_20261208.md",
        },
        {
            "id": "G-LEGACY",
            "parent_id": "LTD-ATTACK",
            "group": "legacy",
            "phase": "P-LEGACY/AUDIT",
            "label": "1. Antecedentes y Auditoría (13 exp)",
            "subtitle": "Generaciones previas + reproducciones limpias",
            "status": "LEGACY",
            "hypothesis": "Auditar generaciones previas (230F, 45F, 94F, DML) y reproducir baselines limpios.",
            "method": "Auditoría forense de fuga temporal y reproducción Historical-only.",
            "metrics": "DF clean: 34.85% | MACRO-45/94: future-informed",
            "decision": "Reconstruir toda la ingeniería Macro exclusivamente con Historical.",
            "evidence": "docs/DECISIONS.md",
        },
        {
            "id": "G-MACRO-V2",
            "parent_id": "LTD-ATTACK",
            "group": "macro_fe",
            "phase": "P0-P2",
            "label": "2. Ingeniería Macro V2 (10 etapas)",
            "subtitle": "00 → 06B-R1 → BASE-128 + XGB",
            "status": "FROZEN",
            "hypothesis": "Seleccionar base Macro sin fuga optimizando D, T, P y baja redundancia.",
            "method": "Split cronológico DEV/Internal + clustering dual-space + selección anidada.",
            "metrics": "320→311→148→TOP-128 | XGB Fold-B: 76.74% Acc",
            "decision": "Congelado MACRO-V2-BASE-128.",
            "evidence": "docs/evidence/MACRO-V2-HIST/",
        },
        {
            "id": "G-MACRO-LTD",
            "parent_id": "LTD-ATTACK",
            "group": "macro_ltd",
            "phase": "P3-P6",
            "label": "3. Macro Longitudinal LTD (13 exp)",
            "subtitle": "06C → 07G → MACRO-LTD-FINAL",
            "status": "FROZEN",
            "hypothesis": "Modelar perfiles diarios históricos con LTDPairScorer y fusionar con XGB.",
            "method": "DAY-128 + prototipos + Transformer condicionado por candidato + ablaciones 07C–07G.",
            "metrics": "MACRO-LTD-FINAL Fold-B: 79.80% Acc, 78.34% F1, Top-5 96.93%",
            "decision": "Congelado W=5, seeds 11/42/73, alpha_LTD=0.375; cerradas 07C/E/F/G.",
            "evidence": "configs/models/MACRO-LTD-FINAL.yaml",
        },
        {
            "id": "G-HYBRID",
            "parent_id": "LTD-ATTACK",
            "group": "hybrid",
            "phase": "P7-P10",
            "label": "4. Micro y Híbrido Base (8 exp)",
            "subtitle": "08A → 08G → LTD-HYBRID-FINAL",
            "status": "FROZEN",
            "hypothesis": "Integrar LTD-Micro y LTD-Macro aprovechando complementariedad de errores.",
            "method": "Alineación pcap_uid + CNN+Transformer Micro + fusión geométrica 0.45/0.55.",
            "metrics": "Fold-B: 92.05% Acc (+5.72 pp vs Micro), Top-5 99.27%",
            "decision": "Congelado LTD-HYBRID-FINAL (08D); rechazados 08F y 08G.",
            "evidence": "configs/models/LTD-HYBRID-FINAL.yaml",
        },
        {
            "id": "G-HOLDOUT",
            "parent_id": "LTD-ATTACK",
            "group": "holdout",
            "phase": "P10-P12",
            "label": "5. Holdout y Concept Drift (6 exp)",
            "subtitle": "09A/09B Internal · 10A/10B Future-B · 10C",
            "status": "FROZEN",
            "hypothesis": "Medir generalización temporal congelada (brecha 74 días) y atribución de componentes.",
            "method": "Apertura única 09B (11d) y 10B Future-B (16d) + ablación post-hoc 10C.",
            "metrics": "09B: 97.44% → Future-B: 49.45% (Top-5 80.56%, ret. 50.75%)",
            "decision": "Holdouts congelados; XGB domina robustez en D, LTD aporta en F.",
            "evidence": "docs/evidence/FINAL/",
        },
        {
            "id": "G-ROBUST-MACRO",
            "parent_id": "LTD-ATTACK",
            "group": "robust_macro",
            "phase": "P11 (11A-11L)",
            "label": "6. Robustez Macro — Fase 11 (12 exp)",
            "subtitle": "Todas las 12 ramas: 11A hasta 11L",
            "status": "RETAINED",
            "hypothesis": "Explorar 12 mecanismos de robustez temporal Macro (Historical-only, ORIGIN14/28 FAR).",
            "method": "Estabilidad, multiescala, contrastivo, prototipos, trayectorias, oracle/pseudo refresh, expertos temporales XGB, GroupDRO.",
            "metrics": "11L (11B×11H): +0.579 pp FAR (PASS) | 8 ramas cerradas por evidencia negativa",
            "decision": "11L retenido como mejor Macro robusto; adaptación online cerrada (11G).",
            "evidence": "docs/evidence/LTD-ROBUSTNESS-PHASE11/",
        },
        {
            "id": "G-ROBUST-MICRO",
            "parent_id": "LTD-ATTACK",
            "group": "robust_micro_hyb",
            "phase": "P12-P15D",
            "label": "7. Robustez Micro/Hybrid y P15 (12 exp)",
            "subtitle": "12A · 13A–13C · 14A/B · 15A–15D",
            "status": "DIAGNOSTIC",
            "hypothesis": "Integrar Macro robusto (12A), probar expertos temporales Micro (13A–13C) y analizar gap Top-5/agregadores (14A–15D).",
            "method": "Gates predeclarados Historical-only + incertidumbre pareada day-block (15D).",
            "metrics": "12A +0.21pp (FAIL) | 13B T3<U3 (FAIL) | 15B/C/D sin promoción",
            "decision": "LTD-HYBRID-FINAL permanece sin cambios; evidencia P15 cerrada y verificada.",
            "evidence": "docs/research/P15_SCIENTIFIC_MILESTONE_20261012.md",
        },
        {
            "id": "G-SOTA",
            "parent_id": "LTD-ATTACK",
            "group": "sota",
            "phase": "SOTA-2026 (Zeus)",
            "label": "8. Benchmark SOTA — 7 Baselines (12 nodos)",
            "subtitle": "7 adaptados + 2 inferencia + 3 excluidos",
            "status": "FROZEN",
            "hypothesis": "Comparar LTD-Hybrid contra 7 baselines SOTA de código de autor bajo mismo protocolo cronológico.",
            "method": "65 clases, DEV-only, evaluación congelada 09B y Future-B en Zeus; 2,500 bootstrap + Holm-14 exacto / Holm-168 MC.",
            "metrics": "Hybrid +3.23 pp (09B vs RoFiRe) y +4.90 pp (Future-B vs Var-CNN)",
            "decision": "Cierre científico completado (2026-11-13); 14/14 Holm-14 exacto, 0/14 Holm-168 MC.",
            "evidence": "docs/research/sota_2026/SCIENTIFIC_CLOSEOUT_20261113.md",
        },
        {
            "id": "G-NEXT",
            "parent_id": "LTD-ATTACK",
            "group": "future",
            "phase": "PENDIENTE / FUTURO",
            "label": "9. Qué Falta por Hacer y Explorar (10 ramas)",
            "subtitle": "Cierre editorial · Zeus/Perseo · Futura investigación",
            "status": "NEXT",
            "hypothesis": "Cerrar brechas editoriales/reproducibilidad y abrir nuevas líneas científicas trazables.",
            "method": "Gobierno en docs/governance/ + extracción certificados Zeus + exportación Figma + nuevas hipótesis.",
            "metrics": "10/11 sec aprobadas | 7 figs Figma | 5 cert Zeus verificados | Gap Top-5: 31.11 pp",
            "decision": "Priorizar P0 (S1/S2, Sec 10, BibTeX, disco Zeus) antes de nuevos experimentos.",
            "evidence": "docs/governance/TASK_MATRIX.md",
        },
    ]

    # Import EVERY row from RESEARCH_BRANCHES.csv (except stale planned 13B-13E/DATASET-C which we replace with verified results below)
    override_ids = {"13B", "13C", "13D", "13E", "DATASET-C"}
    with CATALOG_CSV.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rid = row["id"].strip()
            if rid in override_ids:
                continue
            group, parent_id = assign_group_and_parent(rid, row["phase"].strip())
            st = map_status(row["status"])
            if rid in ("LEG-HYB45N", "LEG-HYB45M", "REP-MACRO94", "REP-HYB006R"):
                st = "EXCLUDED"
            nodes.append(
                {
                    "id": rid,
                    "parent_id": parent_id,
                    "group": group,
                    "phase": row["phase"].strip(),
                    "label": f"{rid} · {row['family'].strip()}",
                    "subtitle": row["key_result"].strip(),
                    "status": st,
                    "hypothesis": row["question_or_hypothesis"].strip(),
                    "method": f"{row['method_or_algorithm'].strip()} (Control: {row['control_or_reference'].strip()})",
                    "metrics": row["key_result"].strip(),
                    "decision": f"{row['decision'].strip()} [{row['data_policy'].strip()}]",
                    "evidence": row["evidence"].strip(),
                }
            )

    # Verified post-13A phases (13B through 15D)
    post_13a = [
        ("13B", "G-ROBUST-MICRO", "robust_micro_hyb", "P15", "13B · Control Micro Temporal (T3 vs U3)",
         "T3_S42 falla gate ORIGIN14 FAR vs U3", "REJECTED",
         "¿El beneficio de 13A (+6.45 pp vs U1) se debe a temporalidad específica o a ensembling genérico (3 seeds)?",
         "Comparación a igual presupuesto: U1, U3 (3 seeds uniformes), T3_S11/42/73 y T9.",
         "T3_S42 no superó el gate predeclarado vs U3 en ORIGIN14 FAR",
         "Sin promoción; gran parte del salto 13A provenía de ensembling genérico.",
         "docs/research/P13_B1_CLOSEOUT_20261012.md"),
        ("13C", "G-ROBUST-MICRO", "robust_micro_hyb", "P15", "13C · Factorial Micro × Macro",
         "T9×M0 mejor descriptivo FAR (9 vs 3 expertos)", "DIAGNOSTIC",
         "¿Qué combinación fija U1/U3/T3/T9 × M0/M1 ofrece mejor rendimiento FAR?",
         "Factorial congelado Micro=0.45 / Macro=0.55 sin tuning de pesos.",
         "T9×M0 mejor descriptivo FAR pero con 3× presupuesto (9 expertos)",
         "Solo exploratorio; sin promoción por asimetría de presupuesto.",
         "docs/research/P13_B1_CLOSEOUT_20261012.md"),
        ("14A", "G-ROBUST-MICRO", "robust_micro_hyb", "P15", "14A · Gap de Ranking Future-B",
         "Rank1: 9,170 | Rank2–5: 5,768 (31.11 pp) | >5: 3,605", "DIAGNOSTIC",
         "¿Cuántos errores Top-1 en Future-B tienen la clase verdadera dentro del Top-5?",
         "Análisis estrictamente post-hoc sobre NPZ congelado de 10B (N=18,543).",
         "49.45% Rank 1 | 31.11 pp en Ranks 2–5 | 19.44% fuera de Top-5",
         "Descriptivo únicamente; no implica que Top-1 futuro pueda alcanzar 80.56%.",
         "docs/research/P14_TOP5_GAP_RESEARCH_ROADMAP_20261012.md"),
        ("14B", "G-ROBUST-MICRO", "robust_micro_hyb", "P15", "14B · Estratificación por Sitio",
         "41/65 recoverable_gap | 11 high-Top1 | 13 residual", "DIAGNOSTIC",
         "¿El gap Top-1/Top-5 se concentra en subconjuntos específicos de los 65 sitios?",
         "Regla descriptiva de gap recuperable sobre predicciones congeladas.",
         "41/65 sitios en recoverable_gap; 11 high-Top1; 13 residual",
         "Solo material de presentación; prohibido usar para seleccionar sitios o pesos.",
         "docs/research/P14B_PRESENTATION_EVIDENCE_INDEX.md"),
        ("15A", "G-ROBUST-MICRO", "robust_micro_hyb", "P15", "15A · Reproducción Histórica del Gap",
         "NEAR→FAR reduce Top-1 y sube >Top-5", "DIAGNOSTIC",
         "¿El patrón de gap Top-1/Top-5 se reproduce dentro del periodo Historical?",
         "Evaluación por horizonte NEAR/MID/FAR en ORIGIN14 y ORIGIN28.",
         "Degradación progresiva NEAR→FAR reproduce cualitativamente el gap de Future-B",
         "Mecanismo respaldado descriptivamente en Historical.",
         "docs/research/P15A_HIST_AGGREGATE_FINDINGS_20261012.md"),
        ("15A-MECH", "G-ROBUST-MICRO", "robust_micro_hyb", "P15", "15A-MECH · Rescate vs Daño Pareado",
         "Top-1 +18/18 | ORIGIN14 Top-5 baja 9/9", "DIAGNOSTIC",
         "¿Macro mejora siempre tanto Top-1 como el recall Top-5 del Hybrid?",
         "Análisis pareado rescate/daño por día y sitio.",
         "18/18 ganancias Top-1, pero ORIGIN14 Top-5 baja 9/9 al fusionar Macro",
         "Rechazado supuesto de que Macro siempre mejora recall Top-5.",
         "docs/research/P15A_MECH_CLOSEOUT_20261012.md"),
        ("15B", "G-ROBUST-MICRO", "robust_micro_hyb", "P15", "15B · Agregadores Aritmético y RRF",
         "Aritmética -1.13 pp | RRF -3.26 pp FAR", "REJECTED",
         "¿Sustituir la fusión geométrica por media aritmética o Reciprocal Rank Fusion mejora FAR?",
         "Sustitución congelada sin reentrenamiento.",
         "Mean FAR Δ Macro-F1: Aritmética -0.011285 | RRF -0.032588",
         "Ambos gates fallaron; se conserva fusión geométrica.",
         "docs/research/P15B_INTERPRETATION_AND_P15C_DECISION_20261012.md"),
        ("15C", "G-ROBUST-MICRO", "robust_micro_hyb", "P15", "15C · Comparación Congelada M0 vs M1",
         "O14 U3×M1 78.45% vs M0 78.06% | O28 90.36% vs 90.59%", "REJECTED",
         "¿El Macro robusto M1 mejora consistentemente al Hybrid U3×M0 en ambos orígenes?",
         "Evaluación controlada U3, M0, M1, U3×M0, U3×M1 en ORIGIN14 y ORIGIN28.",
         "Macro solo mejora ambos orígenes, pero Hybrid es inconsistente (+0.38 pp O14, -0.24 pp O28)",
         "Sin promoción de M1 al Hybrid.",
         "docs/research/P15_SCIENTIFIC_MILESTONE_20261012.md"),
        ("15D", "G-ROBUST-MICRO", "robust_micro_hyb", "P15", "15D · Incertidumbre Pareada M0/M1",
         "12/12 pares + 5/5 SHA verificados; signos opuestos", "DIAGNOSTIC",
         "¿Las diferencias M1−M0 de 15C son estadísticamente estables por bloques diarios?",
         "Day-block bootstrap pareado post-hoc con verificación SHA independiente.",
         "O14 FAR +0.382 pp [+0.060,+0.717] | O28 FAR -0.236 pp [-0.370,-0.114]",
         "Hito P15 cerrado; efecto de M1 depende del origen temporal.",
         "docs/research/P15D_FINAL_CHECKPOINT_CLOSEOUT_20261012.md"),
    ]

    # SOTA 7 individual adapted baselines + 2 statistical nodes + 3 excluded
    sota_nodes = [
        ("SOTA-VARCNN", "G-SOTA", "sota", "SOTA-2026", "Var-CNN (direction-only)",
         "09B: 91.37% → Fut: 44.55% | Top-5: 80.98%", "FROZEN",
         "Evaluar rama direccional ResNet18 de autor bajo protocolo cronológico compartido.",
         "Código autor (Bhat et al., PoPETs 2019), 5,000 pos dirección; 1 seed; sin rama timing/metadata.",
         "09B Acc 91.37% (F1 91.31) | Future-B Acc 44.55% (F1 42.99, Top-5 80.98%, ret. 48.76%)",
         "Mejor competidor SOTA en Future-B; Hybrid gana +4.90 pp en Top-1, Var-CNN gana descriptivamente en Top-5.",
         "paper/approved_tables/table_03_main_performance.tex"),
        ("SOTA-ROFIRE", "G-SOTA", "sota", "SOTA-2026", "RoFiRe (DyWin 10×)",
         "09B: 94.21% → Fut: 40.57% | Δ -53.64 pp", "FROZEN",
         "Evaluar DFVarNet + RMSNorm + aumentación DyWin adaptada.",
         "Código autor (Jeon et al., WWW 2026), DyWin 10× (vs 200× original), 5 trazas fuente/clase.",
         "09B Acc 94.21% (F1 94.14) | Future-B Acc 40.57% (F1 38.59, Top-5 74.21%, ret. 43.06%)",
         "Mejor competidor SOTA en 09B; Hybrid gana +3.23 pp (09B) y +8.89 pp (Future-B).",
         "paper/approved_tables/table_03_main_performance.tex"),
        ("SOTA-DF", "G-SOTA", "sota", "SOTA-2026", "DF (Deep Fingerprinting)",
         "09B: 93.65% → Fut: 39.23% | Δ -54.42 pp", "FROZEN",
         "Evaluar DFNet convolucional de autor sobre 65 clases y split cronológico.",
         "Código autor Keras (Sirinam et al., CCS 2018) adaptado a 65 clases y compatibilidad.",
         "09B Acc 93.65% (F1 93.62) | Future-B Acc 39.23% (F1 38.01, Top-5 74.85%, ret. 41.89%)",
         "Hybrid supera en +3.79 pp (09B) y +10.22 pp (Future-B).",
         "paper/approved_tables/table_03_main_performance.tex"),
        ("SOTA-NETCLR", "G-SOTA", "sota", "SOTA-2026", "NetCLR (Self-Supervised)",
         "09B: 93.03% → Fut: 28.65% | Δ -64.38 pp", "FROZEN",
         "Evaluar preentrenamiento contrastivo DFsimCLR + NetAugment solo en Historical.",
         "Código autor (Bahramali et al., CCS 2023), 100 épocas (vs 401), batch 64, fix CDF.",
         "09B Acc 93.03% (F1 92.97) | Future-B Acc 28.65% (F1 26.62, Top-5 65.73%, ret. 30.80%)",
         "Hybrid supera en +4.41 pp (09B) y +20.80 pp (Future-B).",
         "paper/approved_tables/table_03_main_performance.tex"),
        ("SOTA-SWALLOW-V2", "G-SOTA", "sota", "SOTA-2026", "Swallow (BNtrain v2)",
         "09B: 92.61% → Fut: 26.62% | Δ -65.99 pp", "FROZEN",
         "Evaluar CIF + ResNet18 + BYOL restaurando modo target BNtrain del autor.",
         "Código autor (Shen et al., CCS 2025), 100 vs 200 épocas, batch 32 vs 512, fix bucle.",
         "09B Acc 92.61% (F1 92.46) | Future-B Acc 26.62% (F1 26.14, Top-5 57.34%, ret. 28.74%)",
         "Reemplaza a v1 colapsado; Hybrid supera en +4.83 pp (09B) y +22.83 pp (Future-B).",
         "paper/approved_tables/table_03_main_performance.tex"),
        ("SOTA-TIKTOK", "G-SOTA", "sota", "SOTA-2026", "Tik-Tok (Directional Timing)",
         "09B: 93.99% → Fut: 17.68% | Δ -76.31 pp", "FROZEN",
         "Evaluar representación directional-timing de autor bajo drift de 74 días.",
         "Código autor (Rahman et al., PoPETs 2020), 5,000 pos directional timing.",
         "09B Acc 93.99% (F1 93.95) | Future-B Acc 17.68% (F1 16.07, Top-5 50.71%, ret. 18.81%)",
         "Fuerte caída temporal; Hybrid supera en +3.45 pp (09B) y +31.77 pp (Future-B).",
         "paper/approved_tables/table_03_main_performance.tex"),
        ("SOTA-WFCAT", "G-SOTA", "sota", "SOTA-2026", "WFCAT (IAT Attention)",
         "09B: 94.08% → Fut: 3.72% | Δ -90.36 pp", "FROZEN",
         "Evaluar histogramas IAT (18×1,800) y atención por canales bajo shift temporal.",
         "Código autor (Gong et al., TDSC 2026), 30 vs 50 épocas, batch 16; procedencia de unidad temporal abierta.",
         "09B Acc 94.08% (F1 93.58) | Future-B Acc 3.72% (F1 2.82, Top-5 14.21%, ret. 3.96%)",
         "Caída observacional severa; no atribuir causalidad hasta auditar unidad temporal del recolector.",
         "paper/approved_tables/table_03_main_performance.tex"),
        ("SOTA-HOLM14", "G-SOTA", "sota", "SOTA-STATS", "Inferencia Focalizada (Holm-14 Exacto)",
         "14/14 p < 0.05 (post hoc) | CI 95% todos > 0", "FROZEN",
         "Contrastar los 14 pares LTD-Hybrid vs 7 SOTA (09B y Future-B) enumerando todos los sign-flips diarios.",
         "Enumeración exacta 2^11=2,048 (09B) y 2^16=65,536 (Future-B) + ajuste Holm-14 post hoc.",
         "09B vs RoFiRe p_Holm14=0.006836 | Future-B vs Var-CNN p_Holm14=0.001709",
         "14/14 significativos bajo Holm-14 post hoc; certificado en Zeus verificado con SHA-256.",
         "paper/approved_tables/table_05_paired_inference.tex"),
        ("SOTA-HOLM168", "G-SOTA", "sota", "SOTA-STATS", "Familia Exploratoria (Holm-168 MC)",
         "0/14 p < 0.05 (min p = 0.067173)", "DIAGNOSTIC",
         "Ajuste global sobre las 168 combinaciones (modelos × métricas × cohortes) vía Monte Carlo.",
         "2,500 permutaciones pareadas por día con corrección plus-one + Holm-168.",
         "09B vs RoFiRe p_Holm168=0.098361 | Future-B vs Var-CNN p_Holm168=0.067173",
         "0/14 rechazan al 5% por resolución MC y tamaño de familia; nunca confundir con Holm-14.",
         "docs/research/sota_2026/SCIENTIFIC_CLOSEOUT_20261113.md"),
        ("SOTA-SWALLOW-V1", "G-SOTA", "sota", "EXCLUDED", "Swallow BYOL v1 (Colapsado)",
         "Excluido del ranking — reemplazado por BNtrain v2", "EXCLUDED",
         "Primera corrida de Swallow con modo target BN incorrecto.",
         "Auditoría funcional detectó colapso representacional por desviación del modo BN.",
         "Colapso de representación (excluido)",
         "Nunca incluir en tablas de ranking; sustituido por Swallow BNtrain v2.",
         "docs/research/sota_2026/SCIENTIFIC_CLOSEOUT_20261113.md"),
        ("SOTA-CUMUL", "G-SOTA", "sota", "EXCLUDED", "CUMUL (Terceros incompleto)",
         "Excluido — lsvih/CUMUL no es código oficial", "EXCLUDED",
         "Evaluar CUMUL clásico como comparador SOTA.",
         "Revisión de fuentes (S7) mostró implementación de terceros incompleta.",
         "No comparable como benchmark oficial de autor",
         "Mantenido separado fuera de la batería de 7 baselines de código de autor.",
         "docs/research/article_evidence/SOTA_PERSEO_ZEUS_MIGRATION_EXECUTION_RUNBOOK_20261111.md"),
        ("SOTA-PROTEUS", "G-SOTA", "sota", "EXCLUDED", "Proteus (Solo Related Work)",
         "Excluido — usa adaptación futura no etiquetada", "EXCLUDED",
         "Evaluar si Proteus puede entrar en el benchmark congelado.",
         "Revisión metodológica de supuestos de acceso.",
         "Incompatible con protocolo sin adaptación",
         "Citado solo como trabajo relacionado.",
         "docs/research/article_evidence/SOTA_PERSEO_ZEUS_MIGRATION_EXECUTION_RUNBOOK_20261111.md"),
    ]

    # Pending editorial, operational, and future scientific branches (what remains to explore!)
    future_nodes = [
        ("NEXT-ZEUS-DISK", "G-NEXT", "future", "P0-INFRA", "T-00 · Disco / de Zeus (100%) y NVML",
         "1.4 GB libres (~665 GB fuera de bsierra) + NVML 595.112", "NEXT",
         "Evitar caída operativa en Zeus y restaurar visibilidad GPU en Zeus y Perseo.",
         "Auditoría completada (bsierra solo usa 89 GB); coordinar con admin sin borrar datos.",
         "Zeus /: 100% (1.4 GB) | Perseo /: 95% | NVML mismatch en ambos",
         "Prioridad operativa inmediata antes de cualquier ejecución GPU.",
         "docs/governance/RISK_REGISTER.md"),
        ("NEXT-S1S2-ZEUS", "G-NEXT", "future", "P0-REPROD", "T-03 · Suplementos S1/S2 desde Zeus",
         "5 certificados SHA-256 verificados · listo para extraer", "NEXT",
         "Cerrar caveat de Tabla 5 con pruebas exactas originales y tabla completa de 168 contrastes.",
         "Extraer CSVs/JSONs verificados de Zeus y versionar en GitHub como suplemento.",
         "168 filas MC + 14 pruebas exactas verificadas en Zeus",
         "Pendiente autorización del propietario en Item 22.",
         "docs/governance/TASK_MATRIX.md"),
        ("NEXT-SEC10", "G-NEXT", "future", "P0-EDIT", "T-01 · Aprobar Sección 10 (Validez y Ética)",
         "Única sección en borrador (10/11 bloqueadas)", "NEXT",
         "Completar procedencia de adquisición (T-05) y hechos éticos/institucionales (T-06).",
         "Revisión conjunta con el autor y bloqueo en paper/approved_sections/.",
         "Sec 1–9 y 11 bloqueadas | Sec 10 borrador",
         "Requisito obligatorio previo a envío a venue.",
         "paper/draft_sections/10_threats_validity_ethics.md"),
        ("NEXT-BIBTEX", "G-NEXT", "future", "P0-EDIT", "T-02 · Normalización Bibliografía (31+ citas)",
         "Solo 5 entradas en references.bib vs 31 en Word", "NEXT",
         "Consolidar BibTeX canónico con 100% de DOIs, autores completos y venues verificados.",
         "Reconciliar registro de Sec. 2 + citas de Intro A/B y Sec. 3–10.",
         "5/31 entradas en BibTeX actual",
         "Puede ejecutarse de inmediato sin depender de servidores.",
         "docs/governance/TASK_MATRIX.md"),
        ("NEXT-FIGURES", "G-NEXT", "future", "P1-EDIT", "T-04 · Exportar 7 Figuras Editables (Figma)",
         "7/7 páginas verificadas en gVoDKr5ImuCkvD99nL8NzZ", "NEXT",
         "Archivar fuentes vectoriales (SVG/PDF) + PNG alta resolución en GitHub.",
         "Exportar páginas 18:2..141:2 de Figma y corregir typo 'LTF-Macro' en página 2.",
         "2/7 en Git actualmente | 7/7 confirmadas en Figma",
         "Garantiza edición independiente y adaptación a plantilla de venue.",
         "docs/governance/APPROVALS_LOG.md"),
        ("NEXT-LATEX-SYNC", "G-NEXT", "future", "P1-EDIT", "T-07 · Sincronizar Markdown ↔ LaTeX ↔ Word",
         "manuscript_v0_1 obsoleto · v0.2 ausente de Git", "NEXT",
         "Generar paquete LaTeX/Word final alineado con el venue elegido y validar paginación.",
         "Compilación limpia desde consolidated_01_11 + Sec 10 + BibTeX + 7 figuras.",
         "Pendiente elección de venue",
         "Cierra el ciclo editorial camera-ready.",
         "docs/governance/TASK_MATRIX.md"),
        ("NEXT-DATASETC", "G-NEXT", "future", "P2-CIENCIA", "Dataset C · Validación Externa Virgen",
         "QA_ONLY en Perseo (NTP ~49 min desfase, cron inactivo)", "NEXT",
         "Validar LTD-Attack en un conjunto prospectivo completamente independiente.",
         "Corregir NTP en Perseo, auditar paridad A/B–C y reactivar captura controlada.",
         "Perseo /data: 300 GB libres (89%); reloj no sincronizado",
         "Mantener estrictamente fuera del artículo retrospectivo actual.",
         "docs/research/CHECKPOINT_20261102_SOTA_S3_DATASET_C_PARALLEL.md"),
        ("NEXT-P16-FRESH", "G-NEXT", "future", "FASE-16", "Fase 16 · Frescura vs Edad de Memoria",
         "Hipótesis predeclarada post-P15D", "NEXT",
         "Aislar el efecto de la edad del banco histórico vs truncamiento de trazas o shift de adquisición.",
         "Splits Historical-only con presupuestos fijos de historia y controles pareados.",
         "Sin ejecutar (autorización requerida)",
         "Primera rama experimental recomendada tras cierre editorial.",
         "docs/research/P15_SCIENTIFIC_MILESTONE_20261012.md"),
        ("NEXT-TOP5-GAP", "G-NEXT", "future", "FUTURO", "Cierre del Gap Top-5 → Top-1 (31.11 pp)",
         "Future-B: 49.45% Top-1 vs 80.56% Top-5", "NEXT",
         "¿Qué señal adicional desambigua los 5,768 casos que ya están en rangos 2–5 sin fuga de Future?",
         "Calibración temporal, análisis de confusión por sitio y nuevas representaciones longitudinales.",
         "Headroom descriptivo: +31.11 pp (41/65 sitios)",
         "Línea de investigación principal para segunda publicación / extensión.",
         "docs/research/P14_TOP5_GAP_RESEARCH_ROADMAP_20261012.md"),
        ("NEXT-MULTISEED-OW", "G-NEXT", "future", "FUTURO", "Multi-Seed SOTA, Open-World y Defensas WF",
         "Límites actuales: 1 seed SOTA, closed-world 65 sitios", "NEXT",
         "Cuantificar varianza entre semillas, generalización open-world y resiliencia frente a defensas (WTF-PAD, FRONT).",
         "Diseño experimental futuro con presupuesto GPU renovado tras resolver NVML.",
         "Pendiente de priorización post-envío",
         "Abierta para ramificar en etapa posterior.",
         "paper/draft_sections/10_threats_validity_ethics.md"),
    ]

    for tup in post_13a + sota_nodes + future_nodes:
        nid, pid, grp, ph, lbl, sub, st, hyp, mth, met, dec, ev = tup
        nodes.append(
            {
                "id": nid,
                "parent_id": pid,
                "group": grp,
                "phase": ph,
                "label": lbl,
                "subtitle": sub,
                "status": st,
                "hypothesis": hyp,
                "method": mth,
                "metrics": met,
                "decision": dec,
                "evidence": ev,
            }
        )

    payload = {
        "meta": {
            "project": "LTD-Attack",
            "title": "LTD-Attack — Tablero Dinámico Completo de Investigación (96 nodos)",
            "updated": "2026-12-14",
            "branch": "feature/macro-v2-historical-only",
            "source_catalog": "docs/catalog/RESEARCH_BRANCHES.csv",
            "total_nodes": len(nodes),
            "how_to_edit": "Edita docs/governance/research_tree.json (o usa '+ Ramificar' en el visor y guarda el JSON) y ejecuta: python3 scripts/docs/render_research_mindmap.py",
        },
        "nodes": nodes,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(nodes)} nodes to {OUT_JSON}")


if __name__ == "__main__":
    main()
