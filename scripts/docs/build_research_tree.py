#!/usr/bin/env python3
"""Build v5 deep-hierarchy (4-level) docs/governance/research_tree.json with:
- Explicit own_champion flag for gold styling of our own winning models
- Structured metrics_grid (verified numbers from CSV, approved LaTeX tables, and Zeus JSON)
- Prominent headline_metric for every card
- Clean non-repetitive scientific descriptions and metadata (control, data_policy)
Stdlib only."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CATALOG_CSV = ROOT / "docs" / "catalog" / "RESEARCH_BRANCHES.csv"
OUT_JSON = ROOT / "docs" / "governance" / "research_tree.json"

# Nodes belonging to our own champion model lineage (styled in GOLD in v5)
OWN_CHAMPION_IDS = {
    "LTD-ATTACK",
    "G-MACRO-V2",
    "G-MACRO-LTD",
    "G-HYBRID",
    "G-HOLDOUT",
    "SG-M2-BASE",
    "SG-LTD-ENC",
    "SG-HYB-MICRO",
    "SG-HYB-FUSION",
    "SG-HOLD-INT",
    "SG-HOLD-FUT",
    "06B-R1",
    "BASE-XGB",
    "07B-2",
    "07D-1",
    "MACRO-FINAL",
    "08B",
    "08D",
    "HYBRID-FINAL",
    "09B",
    "10B-A",
    "NEXT-VARIANT-XGB",
}

# Verified structured metrics_grid and headline_metric overrides (100% from repo/Zeus evidence)
VERIFIED_METRICS: dict[str, tuple[str, list[dict]]] = {
    "LTD-ATTACK": (
        "09B 97.44% · Fut 49.45% · VarXGB 49.83%",
        [
            {"label": "Internal 09B Acc", "value": "97.44%", "highlight": True},
            {"label": "Future-B Acc (74d)", "value": "49.45%", "highlight": True},
            {"label": "Variante Micro+XGB", "value": "49.83% (+5.28 pp)", "highlight": True},
            {"label": "Future-B Top-5", "value": "80.56% (81.04% Var)", "highlight": False},
            {"label": "Cohorte Total", "value": "91,146 trazas · 65 sitios", "highlight": False},
            {"label": "Benchmark SOTA", "value": "14/14 Holm-14 · 16/16 +XGB", "highlight": False},
        ],
    ),
    "06B-R1": (
        "TOP-128 · F1 68.83% · 0 warnings",
        [
            {"label": "Features Congeladas", "value": "128 (de 320)", "highlight": True},
            {"label": "DEV Nested Macro-F1", "value": "68.83%", "highlight": True},
            {"label": "Warnings de Fuga", "value": "0 (DEV-only)", "highlight": False},
            {"label": "Clústeres Pareto", "value": "148 efectivos", "highlight": False},
        ],
    ),
    "BASE-XGB": (
        "Fold-B 76.74% · 09B 82.48% · Fut 23.33%",
        [
            {"label": "DEV Fold-B Acc", "value": "76.74%", "highlight": True},
            {"label": "DEV Fold-B Macro-F1", "value": "75.36%", "highlight": False},
            {"label": "Internal 09B Acc", "value": "82.48%", "highlight": True},
            {"label": "Future-B Acc", "value": "23.33%", "highlight": True},
            {"label": "Features", "value": "MACRO-V2-BASE-128", "highlight": False},
            {"label": "Rol en Híbrido", "value": "Pilar dominante Macro (10C)", "highlight": False},
        ],
    ),
    "07B-2": (
        "Fold-B 79.46% (+2.72 pp) · F1 77.93%",
        [
            {"label": "Fold-B Accuracy", "value": "79.46%", "highlight": True},
            {"label": "Δ Acc vs XGB Base", "value": "+2.72 pp (76.74→79.46)", "highlight": True},
            {"label": "Fold-B Macro-F1", "value": "77.93%", "highlight": True},
            {"label": "Δ F1 vs XGB Base", "value": "+2.57 pp (75.36→77.93)", "highlight": False},
            {"label": "Rescate Errores XGB", "value": "33.14% (07A)", "highlight": False},
            {"label": "Peso Fusión α_LTD", "value": "0.375 (geométrica)", "highlight": False},
        ],
    ),
    "07D-1": (
        "W=5 · Fold-B 79.87% (+0.41 pp)",
        [
            {"label": "Ventana Óptima", "value": "W = 5 días previos", "highlight": True},
            {"label": "Δ Fold-B vs W=7", "value": "+0.41 pp", "highlight": True},
            {"label": "Estado", "value": "Promovido a MACRO-FINAL", "highlight": False},
        ],
    ),
    "MACRO-FINAL": (
        "Fold-B 79.80% · 09B 84.07% · Fut 22.30%",
        [
            {"label": "DEV Fold-B Acc", "value": "79.80%", "highlight": True},
            {"label": "DEV Fold-B F1 / Top-5", "value": "78.34% / 96.93%", "highlight": False},
            {"label": "Internal 09B Acc / F1", "value": "84.07% / 83.95%", "highlight": True},
            {"label": "Internal 09B Top-5 / MRR", "value": "98.52% / 90.39", "highlight": False},
            {"label": "Future-B Acc / F1", "value": "22.30% / 18.33%", "highlight": True},
            {"label": "Future-B Top-5 / MRR", "value": "57.99% / 38.65", "highlight": False},
        ],
    ),
    "08B": (
        "09B 95.00% · Fut 43.12% · Top-5 72.39%",
        [
            {"label": "DEV Fold-B Acc", "value": "86.32%", "highlight": False},
            {"label": "Internal 09B Acc", "value": "95.00%", "highlight": True},
            {"label": "Internal 09B Macro-F1", "value": "94.82%", "highlight": False},
            {"label": "Internal 09B Top-5 / MRR", "value": "99.02% / 96.85", "highlight": False},
            {"label": "Future-B Acc", "value": "43.12%", "highlight": True},
            {"label": "Future-B Macro-F1", "value": "44.14%", "highlight": True},
            {"label": "Future-B Top-5 / MRR", "value": "72.39% / 56.15", "highlight": False},
            {"label": "Arquitectura", "value": "CNN+Transformer (3k pos)", "highlight": False},
        ],
    ),
    "08D": (
        "Fold-B 92.05% (+5.72 pp) · Top-5 99.27%",
        [
            {"label": "DEV Fold-B Acc", "value": "92.05%", "highlight": True},
            {"label": "Δ vs LTD-Micro", "value": "+5.72 pp (86.32→92.05)", "highlight": True},
            {"label": "DEV Fold-B Top-5", "value": "99.27%", "highlight": True},
            {"label": "Pesos Geométricos", "value": "Micro 0.45 / Macro 0.55", "highlight": False},
            {"label": "Techo Oracle (08C)", "value": "93.61% (captura 78%)", "highlight": False},
        ],
    ),
    "HYBRID-FINAL": (
        "09B 97.44% · Fut 49.45% · Top-5 80.56%",
        [
            {"label": "Internal 09B Acc", "value": "97.44%", "highlight": True},
            {"label": "Internal 09B Macro-F1", "value": "97.38%", "highlight": False},
            {"label": "Internal 09B Top-5 / MRR", "value": "99.82% / 98.53", "highlight": False},
            {"label": "Future-B Acc", "value": "49.45%", "highlight": True},
            {"label": "Future-B Macro-F1", "value": "49.26%", "highlight": True},
            {"label": "Future-B Top-5 / MRR", "value": "80.56% / 63.06", "highlight": True},
            {"label": "Δ 09B vs RoFiRe (SOTA)", "value": "+3.23 pp (p_H14=0.0068)", "highlight": False},
            {"label": "Δ Fut vs Var-CNN (SOTA)", "value": "+4.90 pp (p_H14=0.0017)", "highlight": False},
        ],
    ),
    "09B": (
        "Hybrid 97.44% · Micro 95.00% · Macro 84.07%",
        [
            {"label": "LTD-Hybrid Acc / F1", "value": "97.44% / 97.38%", "highlight": True},
            {"label": "LTD-Hybrid Top-5 / MRR", "value": "99.82% / 98.53", "highlight": True},
            {"label": "LTD-Micro Acc / F1", "value": "95.00% / 94.82%", "highlight": False},
            {"label": "LTD-Macro Acc / F1", "value": "84.07% / 83.95%", "highlight": False},
            {"label": "Mejor SOTA (RoFiRe)", "value": "94.21% (Δ +3.23 pp)", "highlight": True},
            {"label": "Muestra", "value": "n = 14,687 · 11 días", "highlight": False},
        ],
    ),
    "10B-A": (
        "Fut 49.45% · Top-5 80.56% · Ret 50.75%",
        [
            {"label": "Future-B Acc", "value": "49.45%", "highlight": True},
            {"label": "Future-B Macro-F1", "value": "49.26%", "highlight": True},
            {"label": "Future-B Top-5", "value": "80.56%", "highlight": True},
            {"label": "Future-B MRR ×100", "value": "63.06", "highlight": False},
            {"label": "Retención (Fut/09B)", "value": "50.75% (-47.99 pp)", "highlight": False},
            {"label": "Δ vs Var-CNN (SOTA)", "value": "+4.90 pp [3.47, 6.24]", "highlight": True},
            {"label": "Exact p / Holm-14", "value": "0.000214 / 0.001709", "highlight": False},
            {"label": "Muestra / Brecha", "value": "n = 18,543 · 16d · gap 74d", "highlight": False},
        ],
    ),
    "10B-B": (
        "Full-Hist F: 30.24% (vs 49.45% DEV D)",
        [
            {"label": "Full-Hist (F) Acc", "value": "30.24%", "highlight": True},
            {"label": "Full-Hist (F) Macro-F1", "value": "28.75%", "highlight": False},
            {"label": "Full-Hist (F) Top-5 / MRR", "value": "68.34% / 47.26", "highlight": False},
            {"label": "Δ vs DEV Refit (D)", "value": "-19.21 pp (regresión)", "highlight": True},
        ],
    ),
    "10C": (
        "Sin XGB -4.79 pp · Micro+XGB 49.70%",
        [
            {"label": "Full LTD-Hybrid (D)", "value": "49.45% Acc / 49.26% F1", "highlight": True},
            {"label": "Micro + XGB (0.45/0.55)", "value": "49.70% Acc (+0.24 pp)", "highlight": True},
            {"label": "Sin LTD (renorm.)", "value": "49.16% Acc (-0.29 pp)", "highlight": False},
            {"label": "Sin XGB (renorm.)", "value": "44.66% Acc (-4.79 pp)", "highlight": True},
            {"label": "Micro + LTD solo", "value": "36.23% Acc (-13.22 pp)", "highlight": False},
            {"label": "LTD-Micro solo", "value": "43.12% Acc (-6.34 pp)", "highlight": False},
        ],
    ),
    "NEXT-VARIANT-XGB": (
        "★ Fut 49.83% (+5.28 pp) · 16/16 Holm-16",
        [
            {"label": "DEV Winner (45 var.)", "value": "Geométrica 50/50", "highlight": True},
            {"label": "DEV Fold-A / Fold-B F1", "value": "87.73% / 91.01%", "highlight": False},
            {"label": "Internal 09B Acc / F1", "value": "97.10% / 97.02%", "highlight": True},
            {"label": "Internal 09B Top-5 / MRR", "value": "99.69% / 98.31", "highlight": False},
            {"label": "Future-B Acc / F1", "value": "49.83% / 49.16%", "highlight": True},
            {"label": "Future-B Top-5 / MRR", "value": "81.04% / 63.60", "highlight": True},
            {"label": "Δ Fut vs Var-CNN", "value": "+5.28 pp [4.05, 6.40]", "highlight": True},
            {"label": "Holm-14 vs 7 SOTA", "value": "14/14 (p <= 0.0068)", "highlight": False},
            {"label": "Plugin +XGB (8 modelos)", "value": "16/16 (p_H16 <= 0.0078)", "highlight": True},
            {"label": "Complejidad", "value": "0 banco histórico · 0 GPU", "highlight": False},
        ],
    ),
    "11L": (
        "FAR +0.579 pp (CI 100% > 0 · PASS)",
        [
            {"label": "Δ FAR Macro-F1", "value": "+0.579 pp", "highlight": True},
            {"label": "Bootstrap CI", "value": "100% > 0 (PASS)", "highlight": True},
            {"label": "Combinación", "value": "11B (Multiscale) × 11H (Sym3)", "highlight": False},
            {"label": "Decisión", "value": "Mejor Macro robusto (M1)", "highlight": False},
        ],
    ),
    "SOTA-VARCNN": (
        "09B 91.37% · Fut 44.55% · +XGB 48.45%",
        [
            {"label": "Internal 09B Acc / F1", "value": "91.37% / 91.31%", "highlight": True},
            {"label": "Internal 09B Top-5 / MRR", "value": "98.75% / 94.62", "highlight": False},
            {"label": "Future-B Acc / F1", "value": "44.55% / 42.99%", "highlight": True},
            {"label": "Future-B Top-5 / MRR", "value": "80.98% / 60.21", "highlight": True},
            {"label": "Retención Temporal", "value": "48.76% (-46.82 pp)", "highlight": False},
            {"label": "Hybrid − Var-CNN (Fut)", "value": "+4.90 pp (p_H14=0.0017)", "highlight": False},
            {"label": "Var-CNN + XGB (50/50)", "value": "48.45% (+3.90 pp, p=0.0005)", "highlight": True},
            {"label": "Var-CNN+XGB Top-5", "value": "83.86% (MRR 63.69)", "highlight": False},
        ],
    ),
    "SOTA-ROFIRE": (
        "09B 94.21% · Fut 40.57% · +XGB 45.18%",
        [
            {"label": "Internal 09B Acc / F1", "value": "94.21% / 94.14%", "highlight": True},
            {"label": "Internal 09B Top-5 / MRR", "value": "99.28% / 96.45", "highlight": False},
            {"label": "Future-B Acc / F1", "value": "40.57% / 38.59%", "highlight": True},
            {"label": "Future-B Top-5 / MRR", "value": "74.21% / 55.40", "highlight": False},
            {"label": "Retención Temporal", "value": "43.06% (-53.64 pp)", "highlight": False},
            {"label": "Hybrid − RoFiRe (09B/Fut)", "value": "+3.23 pp / +8.89 pp", "highlight": False},
            {"label": "RoFiRe + XGB (50/50)", "value": "45.18% (+4.62 pp, p=0.0005)", "highlight": True},
            {"label": "RoFiRe+XGB Top-5", "value": "81.20% (MRR 60.59)", "highlight": False},
        ],
    ),
    "SOTA-DF": (
        "09B 93.65% · Fut 39.23% · +XGB 44.11%",
        [
            {"label": "Internal 09B Acc / F1", "value": "93.65% / 93.62%", "highlight": True},
            {"label": "Internal 09B Top-5 / MRR", "value": "99.09% / 96.07", "highlight": False},
            {"label": "Future-B Acc / F1", "value": "39.23% / 38.01%", "highlight": True},
            {"label": "Future-B Top-5 / MRR", "value": "74.85% / 54.85", "highlight": False},
            {"label": "Retención Temporal", "value": "41.89% (-54.42 pp)", "highlight": False},
            {"label": "Hybrid − DF (09B/Fut)", "value": "+3.79 pp / +10.22 pp", "highlight": False},
            {"label": "DF + XGB (50/50)", "value": "44.11% (+4.88 pp, p=0.0005)", "highlight": True},
            {"label": "DF+XGB Top-5", "value": "80.38% (MRR 59.56)", "highlight": False},
        ],
    ),
    "SOTA-NETCLR": (
        "09B 93.03% · Fut 28.65% · +XGB 33.71%",
        [
            {"label": "Internal 09B Acc / F1", "value": "93.03% / 92.97%", "highlight": True},
            {"label": "Internal 09B Top-5 / MRR", "value": "99.16% / 95.72", "highlight": False},
            {"label": "Future-B Acc / F1", "value": "28.65% / 26.62%", "highlight": True},
            {"label": "Future-B Top-5 / MRR", "value": "65.73% / 45.43", "highlight": False},
            {"label": "Retención Temporal", "value": "30.80% (-64.38 pp)", "highlight": False},
            {"label": "Hybrid − NetCLR (Fut)", "value": "+20.80 pp [19.50, 21.91]", "highlight": False},
            {"label": "NetCLR + XGB (50/50)", "value": "33.71% (+5.06 pp, p=0.0005)", "highlight": True},
        ],
    ),
    "SOTA-SWALLOW-V2": (
        "09B 92.61% · Fut 26.62% · +XGB 39.35%",
        [
            {"label": "Internal 09B Acc / F1", "value": "92.61% / 92.46%", "highlight": True},
            {"label": "Internal 09B Top-5 / MRR", "value": "98.48% / 95.18", "highlight": False},
            {"label": "Future-B Acc / F1", "value": "26.62% / 26.14%", "highlight": True},
            {"label": "Future-B Top-5 / MRR", "value": "57.34% / 41.08", "highlight": False},
            {"label": "Retención Temporal", "value": "28.74% (-65.99 pp)", "highlight": False},
            {"label": "Hybrid − Swallow (Fut)", "value": "+22.83 pp [21.46, 24.24]", "highlight": False},
            {"label": "Swallow + XGB (50/50)", "value": "39.35% (+12.73 pp, p=0.0005)", "highlight": True},
        ],
    ),
    "SOTA-TIKTOK": (
        "09B 93.99% · Fut 17.68% · +XGB 25.64%",
        [
            {"label": "Internal 09B Acc / F1", "value": "93.99% / 93.95%", "highlight": True},
            {"label": "Internal 09B Top-5 / MRR", "value": "99.17% / 96.27", "highlight": False},
            {"label": "Future-B Acc / F1", "value": "17.68% / 16.07%", "highlight": True},
            {"label": "Future-B Top-5 / MRR", "value": "50.71% / 33.18", "highlight": False},
            {"label": "Retención Temporal", "value": "18.81% (-76.31 pp)", "highlight": False},
            {"label": "Hybrid − Tik-Tok (Fut)", "value": "+31.77 pp [30.35, 32.89]", "highlight": False},
            {"label": "Tik-Tok + XGB (50/50)", "value": "25.64% (+7.95 pp, p=0.0005)", "highlight": True},
        ],
    ),
    "SOTA-WFCAT": (
        "09B 94.08% · Fut 3.72% · +XGB 17.67%",
        [
            {"label": "Internal 09B Acc / F1", "value": "94.08% / 93.58%", "highlight": True},
            {"label": "Internal 09B Top-5 / MRR", "value": "98.75% / 96.15", "highlight": False},
            {"label": "Future-B Acc / F1", "value": "3.72% / 2.82%", "highlight": True},
            {"label": "Future-B Top-5 / MRR", "value": "14.21% / 10.96", "highlight": False},
            {"label": "Retención Temporal", "value": "3.96% (-90.36 pp)", "highlight": False},
            {"label": "Hybrid − WFCAT (Fut)", "value": "+45.73 pp [44.47, 46.90]", "highlight": False},
            {"label": "WFCAT + XGB (50/50)", "value": "17.67% (+13.95 pp, p=0.0005)", "highlight": True},
            {"label": "WFCAT+XGB (09B)", "value": "97.51% (+3.42 pp)", "highlight": False},
        ],
    ),
    "SOTA-HOLM14": (
        "14/14 p < 0.05 · 100% verificado Zeus",
        [
            {"label": "Contrastes Significativos", "value": "14 / 14 (α=0.05)", "highlight": True},
            {"label": "Enumeración 09B", "value": "2^11 = 2,048 sign-flips", "highlight": False},
            {"label": "Enumeración Future-B", "value": "2^16 = 65,536 sign-flips", "highlight": False},
            {"label": "09B vs RoFiRe (Holm-14)", "value": "p = 0.006836", "highlight": True},
            {"label": "Fut vs Var-CNN (Holm-14)", "value": "p = 0.001709", "highlight": True},
            {"label": "Verificación SHA-256", "value": "14/14 exactos (PR #3)", "highlight": False},
        ],
    ),
    "SOTA-HOLM168": (
        "0/14 p < 0.05 · min p = 0.067173",
        [
            {"label": "Contrastes Significativos", "value": "0 / 14 (α=0.05)", "highlight": True},
            {"label": "Permutaciones MC", "value": "2,500 (+1 correction)", "highlight": False},
            {"label": "Min p Future-B (Holm-168)", "value": "0.067173", "highlight": True},
            {"label": "Min p 09B (Holm-168)", "value": "0.080768 (Tik-Tok)", "highlight": False},
        ],
    ),
    "14A": (
        "Rank1 49.45% · Rank2–5 31.11 pp · >5 19.44%",
        [
            {"label": "Rank 1 (Top-1)", "value": "9,170 (49.45%)", "highlight": True},
            {"label": "Ranks 2–5 (Gap)", "value": "5,768 (31.11 pp)", "highlight": True},
            {"label": "Fuera de Top-5 (>5)", "value": "3,605 (19.44%)", "highlight": False},
            {"label": "Total Future-B", "value": "18,543 trazas", "highlight": False},
        ],
    ),
    "15D": (
        "O14 +0.382 pp · O28 -0.236 pp (opuestos)",
        [
            {"label": "ORIGIN14 FAR (M1−M0)", "value": "+0.382 pp [+0.060, +0.717]", "highlight": True},
            {"label": "ORIGIN28 FAR (M1−M0)", "value": "-0.236 pp [-0.370, -0.114]", "highlight": True},
            {"label": "Pares / SHA Auditados", "value": "12/12 pares · 5/5 SHA", "highlight": False},
        ],
    ),
}


def auto_parse_metrics_grid(raw_metrics: str) -> list[dict]:
    """Parse raw semicolon/pipe metric strings into clean labeled KPI items."""
    if not raw_metrics or raw_metrics.strip() in ("—", "Sin ejecutar"):
        return [{"label": "Estado", "value": raw_metrics or "Sin métricas aún", "highlight": False}]
    parts = [p.strip() for p in re.split(r"[|;]+", raw_metrics) if p.strip()]
    grid: list[dict] = []
    for idx, part in enumerate(parts):
        # Pattern "Label: Value"
        if ":" in part and not part.startswith("http"):
            k, v = part.split(":", 1)
            if len(k.strip()) <= 28 and v.strip():
                grid.append({"label": k.strip(), "value": v.strip(), "highlight": idx < 2})
                continue
        # Pattern "Fold-B Acc 76.74->79.46" or "Historical 97.26%"
        m = re.match(r"^([A-Za-z0-9ÁÉÍÓÚáéíóúñÑ\-_/.\s]{2,22}?)\s+([+\-]?\d[\d.,%→\-\s/pp\[\]]+.*)$", part)
        if m:
            grid.append({"label": m.group(1).strip(), "value": m.group(2).strip(), "highlight": idx < 2})
        else:
            grid.append({"label": f"Métrica {idx + 1}", "value": part, "highlight": idx == 0})
    return grid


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
    if rid in ("LEG-MICRO", "LEG-MICRO230"):
        return "legacy", "SG-LEG-MICRO", "2026-08 (est.)"
    if rid.startswith("LEG-"):
        return "legacy", "SG-LEG-HYB", "2026-08/09 (est.)"
    if rid.startswith("REP-"):
        return "legacy", "SG-REP-AUDIT", "2026-09-18"

    if rid in ("00", "01", "01A"):
        return "macro_fe", "SG-M2-DATA", "2026-09-18"
    if rid in ("02", "03", "04", "05", "06A"):
        return "macro_fe", "SG-M2-FE", "2026-09-18"
    if rid in ("06B-R1", "BASE-XGB"):
        return "macro_fe", "SG-M2-BASE", "2026-09-19"

    if rid in ("06C", "06D", "06E"):
        return "macro_ltd", "SG-LTD-PROTO", "2026-09-20 (est.)"
    if rid in ("07A", "07B-1", "07B-2"):
        return "macro_ltd", "SG-LTD-ENC", "2026-09-22 (est.)"
    if rid in ("07C-1", "07C-2", "07D-1", "07E-1", "07F-1", "07G-1"):
        return "macro_ltd", "SG-LTD-REF", "2026-09-24 (est.)"
    if rid == "MACRO-FINAL":
        return "macro_ltd", "G-MACRO-LTD", "2026-09-25 (est.)"

    if rid in ("08A", "08B"):
        return "hybrid", "SG-HYB-MICRO", "2026-09-26 (est.)"
    if rid in ("08C", "08D", "08E"):
        return "hybrid", "SG-HYB-FUSION", "2026-09-27 (est.)"
    if rid in ("08F", "08G"):
        return "hybrid", "SG-HYB-REF", "2026-09-28 (est.)"
    if rid == "HYBRID-FINAL":
        return "hybrid", "G-HYBRID", "2026-09-28 (est.)"

    if rid in ("09A", "09B"):
        return "holdout", "SG-HOLD-INT", "2026-09-29 (est.)"
    if rid in ("10A", "10B-A", "10B-B", "10C"):
        return "holdout", "SG-HOLD-FUT", "2026-09-30 (est.)"

    if rid in ("11A", "11C", "11D", "11E"):
        return "robust_macro", "SG-P11-REP", "2026-10-01 (est.)"
    if rid in ("11B", "11F", "11G"):
        return "robust_macro", "SG-P11-MEM", "2026-10-02 (est.)"
    if rid in ("11H", "11I", "11J", "11K", "11L"):
        return "robust_macro", "SG-P11-ENS", "2026-10-03 (est.)"

    if rid in ("12A", "13A"):
        return "robust_micro_hyb", "SG-P12-13", "2026-10-04"

    return "future", "SG-NEXT-SCI", "Pendiente"


def mk(
    nid, pid, grp, ph, date, lbl, sub, st, hyp, mth, met, dec, ev,
    desc="", control="—", data_policy="Historical DEV-only"
):
    override = VERIFIED_METRICS.get(nid)
    headline = override[0] if override else (sub or met)
    mgrid = override[1] if override else auto_parse_metrics_grid(met)
    return {
        "id": nid,
        "parent_id": pid,
        "group": grp,
        "phase": ph,
        "date": date,
        "label": lbl,
        "subtitle": sub,
        "headline_metric": headline,
        "status": st,
        "own_champion": nid in OWN_CHAMPION_IDS,
        "hypothesis": hyp,
        "description": desc or hyp,
        "method": mth,
        "control": control,
        "data_policy": data_policy,
        "metrics": met,
        "metrics_grid": mgrid,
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
            "09B: 97.44% (+3.23 pp) | Future-B: 49.45% (+4.90 pp) | Variante Micro+XGB: 49.83% (+5.28 pp)",
            "Benchmark retrospectivo consolidado (10 modelos + Variante Micro+XGB 50/50).",
            "paper/approved_sections/consolidated_01_11_20261208.md",
            "Proyecto paraguas de Website Fingerprinting sobre Tor bajo cambio temporal de distribución. Incluye reconstrucción Historical-only, desarrollo Micro/Macro/Hybrid, baterías de robustez Fases 11–15, cierre SOTA de 7 baselines en Zeus y variante Micro+XGB.",
            control="7 SOTA adaptados", data_policy="Strict chronological split"
        ),

        # --- LEVEL 1: 9 MACRO-BRANCHES ---
        mk("G-LEGACY", "LTD-ATTACK", "legacy", "P-LEGACY/AUDIT", "2026-08 → 09-18",
           "1. Antecedentes y Auditoría", "DF clean 34.85% · 45F/94F excluidos", "LEGACY",
           "Auditar si generaciones previas (230F, 45F, 94F, DML) cumplían protocolo Historical-only.",
           "Auditoría de código + reproducción limpia de baselines.",
           "DF clean: 34.85% | MACRO-45/94: future-informed",
           "Reconstruir toda la ingeniería Macro exclusivamente con Historical.", "docs/DECISIONS.md",
           control="Auditoría código", data_policy="Mixto (legacy auditado)"),

        mk("G-MACRO-V2", "LTD-ATTACK", "macro_fe", "P0–P2", "2026-09-18 → 09-19",
           "2. Ingeniería Macro V2", "320→128 features · XGB 76.74% Fold-B", "FROZEN",
           "Construir una base Macro libre de Future optimizando discriminabilidad (D), estabilidad (T), persistencia (P) y baja redundancia.",
           "Split cronológico + 5 etapas de Feature Engineering + selección anidada.",
           "320→311→148→TOP-128 | XGB Fold-B: 76.74% Acc | 09B: 82.48% | Fut: 23.33%",
           "Congelado MACRO-V2-BASE-128.", "docs/evidence/MACRO-V2-HIST/",
           control="All-311 features", data_policy="Historical DEV-only"),

        mk("G-MACRO-LTD", "LTD-ATTACK", "macro_ltd", "P3–P6", "2026-09-20 → 09-25",
           "3. Macro Longitudinal LTD", "Fold-B 79.80% · 09B 84.07% · Fut 22.30%", "FROZEN",
           "Modelar perfiles diarios históricos con LTDPairScorer y fusionarlo con XGBoost.",
           "DAY-128 + prototipos + Transformer condicionado por candidato + 6 ablaciones 07C–07G.",
           "MACRO-LTD-FINAL Fold-B: 79.80% Acc, 78.34% F1, Top-5 96.93% | 09B: 84.07% | Fut: 22.30%",
           "Congelado W=5, seeds 11/42/73, alpha_LTD=0.375.", "configs/models/MACRO-LTD-FINAL.yaml",
           control="BASE-XGB (76.74%)", data_policy="Historical DEV-only"),

        mk("G-HYBRID", "LTD-ATTACK", "hybrid", "P7–P10", "2026-09-26 → 09-28",
           "4. Micro y Híbrido Base", "Fold-B 92.05% (+5.72 pp) · Top-5 99.27%", "FROZEN",
           "Integrar LTD-Micro y LTD-Macro aprovechando su complementariedad.",
           "Alineación pcap_uid + Micro CNN+Transformer + fusión geométrica + 2 refinamientos.",
           "Fold-B: 92.05% Acc (+5.72 pp vs Micro) | Top-5: 99.27% | Micro: 86.32%",
           "Congelado LTD-HYBRID-FINAL (08D).", "configs/models/LTD-HYBRID-FINAL.yaml",
           control="MICRO-FINAL (86.32%)", data_policy="Historical DEV-only"),

        mk("G-HOLDOUT", "LTD-ATTACK", "holdout", "P10–P12", "2026-09-29 → 09-30",
           "5. Holdout y Concept Drift", "09B 97.44% → Fut 49.45% (Top-5 80.56%)", "FROZEN",
           "Cuantificar generalización temporal congelada (brecha 74 días) y contribución de cada rama.",
           "Apertura única 09B (11d) y 10B Future-B (16d) + ablación post-hoc 10C.",
           "09B: 97.44% | Future-B: 49.45% | Top-5: 80.56% | Retención: 50.75%",
           "Holdouts abiertos y congelados; XGB domina robustez en D.", "docs/evidence/FINAL/",
           control="Single-open holdout", data_policy="09B (11d) & Future-B (16d)"),

        mk("G-ROBUST-MACRO", "LTD-ATTACK", "robust_macro", "P11 (11A–11L)", "2026-10-01 → 10-03",
           "6. Robustez Macro — Fase 11", "11L +0.579 pp FAR (PASS) · 8 cerradas", "RETAINED",
           "Explorar 12 mecanismos de robustez temporal Macro sin fuga de Future-B.",
           "Representación/invarianza (4), Memoria/refresh (3) y Expertos temporales/reweighting (5).",
           "11L (11B×11H): +0.579 pp FAR (PASS) | 8 ramas cerradas",
           "11L retenido como mejor Macro robusto; adaptación online cerrada.", "docs/evidence/LTD-ROBUSTNESS-PHASE11/",
           control="MACRO-FINAL (M0)", data_policy="Historical-only FAR"),

        mk("G-ROBUST-MICRO", "LTD-ATTACK", "robust_micro_hyb", "P12–P15D", "2026-10-04 → 10-12",
           "7. Robustez Micro/Hybrid y P15", "12A/13B FAIL · Gap 31.11 pp · P15 cerrado", "DIAGNOSTIC",
           "Integrar Macro robusto, evaluar expertos temporales Micro y analizar gap Top-5 y agregadores.",
           "Controles de igual presupuesto (T3 vs U3), análisis de rangos y bootstrap pareado (15D).",
           "12A +0.21pp (FAIL) | 13B T3<U3 (FAIL) | 15B/C/D sin promoción",
           "LTD-HYBRID-FINAL sin cambios; evidencia P15 cerrada y verificada.", "docs/research/P15_SCIENTIFIC_MILESTONE_20261012.md",
           control="U3 / M0 / Geo", data_policy="Historical-only + post-hoc"),

        mk("G-SOTA", "LTD-ATTACK", "sota", "SOTA-2026 (Zeus)", "2026-11-02 → 11-13",
           "8. Benchmark SOTA — 7 Baselines", "Hybrid +3.23 pp (09B) · +4.90 pp (Fut)", "FROZEN",
           "Comparar LTD-Hybrid contra 7 baselines SOTA de código de autor bajo mismo protocolo cronológico.",
           "65 clases, DEV-only, evaluación congelada 09B y Future-B en Zeus + Holm-14 exacto / Holm-168 MC.",
           "09B vs RoFiRe: +3.23 pp | Future-B vs Var-CNN: +4.90 pp | 14/14 Holm-14",
           "Cierre científico completado y verificado con SHA-256 (Suplementos S1/S2).", "docs/research/sota_2026/SCIENTIFIC_CLOSEOUT_20261113.md",
           control="7 SOTA en Zeus", data_policy="Frozen 09B & Future-B"),

        mk("G-NEXT", "LTD-ATTACK", "future", "PENDIENTE / FUTURO", "2026-12 → Futuro",
           "9. Qué Falta por Hacer y Explorar", "Var Micro+XGB 49.83% · Sec 10 · BibTeX", "NEXT",
           "Cerrar brechas editoriales/operativas y abrir nuevas ramas científicas (incluida Variante Micro+XGB).",
           "Cierre editorial, saneamiento Zeus/Perseo, Dataset C y nuevas hipótesis.",
           "Sec 10/11 | 7 figs Figma | S1/S2 fusionados | Variante Micro+XGB 49.83% redactada",
           "Ejecución en paralelo bajo gobierno en docs/governance/.", "docs/governance/TASK_MATRIX.md",
           control="Gobernanza GitHub", data_policy="Vivo"),

        # --- LEVEL 2: 27 SEMANTIC SUBGROUPS ---
        mk("SG-LEG-MICRO", "G-LEGACY", "legacy", "P-LEGACY", "2026-08 (est.)", "Micro Legacy (2 exp)", "Micro 33.08% · +230F 22.78% (Fut)", "LEGACY",
           "Evaluar rendimiento inicial Micro y primera expansión estadística 230F.", "Modelos legacy previos al protocolo limpio.", "Micro: 33.08% Fut | +230F: 22.78% Fut", "Antecedentes históricos.", "docs/RESULTS_HISTORY.md"),
        mk("SG-LEG-HYB", "G-LEGACY", "legacy", "P-LEGACY", "2026-08/09 (est.)", "Hybrids Legacy & DML (6 exp)", "Fut 30.06% – 43.37% (no canónicos)", "LEGACY",
           "Explorar arquitecturas híbridas y DML antes de la auditoría de fuga.", "Selección 45F y combinaciones previas.", "Future: 30.06% – 43.37% (no canónicos)", "Conservados solo como trazabilidad.", "docs/RESULTS_HISTORY.md"),
        mk("SG-REP-AUDIT", "G-LEGACY", "legacy", "P-AUDIT", "2026-09-18", "Reproducciones Limpias & 94F (5 exp)", "DF clean 34.85% · 94F excluido", "RETAINED",
           "Establecer referencias limpias y confirmar fuga en MACRO-94.", "Reproducción controlada en Historical.", "DF clean: 34.85% | HYB-006-R: 32.97%", "Separa referencias limpias de 94F future-informed.", "docs/DECISIONS.md"),

        mk("SG-M2-DATA", "G-MACRO-V2", "macro_fe", "P0", "2026-09-18", "Auditoría y Split Temporal (00–01A)", "72,603 capturas · 311 elegibles DEV", "FROZEN",
           "Fijar cohorte, partición cronológica y elegibilidad DEV-only.", "Auditoría de dataset y compuerta 01A.", "Capturas: 72,603 | Features elegibles: 311 | Sitios: 65", "TEMPORAL-SPLIT-V1 congelado.", "docs/evidence/MACRO-V2-HIST/01A_manifest_dev_feature_eligibility.json"),
        mk("SG-M2-FE", "G-MACRO-V2", "macro_fe", "P1", "2026-09-18", "Feature Engineering D/T/P (02–06A)", "311 → 148 clústeres (18 frentes Pareto)", "RETAINED",
           "Evaluar las 311 features en 3 ejes longitudinales y eliminar redundancia.", "MI/eta²/KW (D), KS/Wass (T), Persistencia (P), Clustering 0.95 y Pareto.", "Elegibles: 311 | Clústeres: 148 | Frentes Pareto: 18", "Ranking por min(D,T,P) congelado.", "docs/evidence/MACRO-V2-HIST/06A_manifest_representatives_pareto.json"),
        mk("SG-M2-BASE", "G-MACRO-V2", "macro_fe", "P1–P2", "2026-09-19", "Selección BASE-128 y XGB (06B-R1)", "TOP-128 · XGB 76.74% Fold-B · 82.48% 09B", "FROZEN",
           "Seleccionar tamaño parsimonioso óptimo de features y baseline tabular.", "Selección temporal anidada (0 warnings) + XGBoost.", "TOP-128 F1: 68.83% | XGB Fold-B: 76.74% | 09B: 82.48%", "MACRO-V2-BASE-128 congelado.", "configs/features/MACRO-V2-BASE-128.txt"),

        mk("SG-LTD-PROTO", "G-MACRO-LTD", "macro_ltd", "P3", "2026-09-20 (est.)", "Perfiles Diarios y Prototipos (06C–06E)", "2,653 perfiles · Recent-7 +3.00 pp", "RETAINED",
           "Medir si la historia diaria y recencia contienen señal discriminativa.", "2,653 perfiles site-day + prototipos euclídeos.", "Perfiles: 2,653 | Recent-7 vs estático: +3.00 pp", "Justifica encoder temporal aprendido.", "docs/evidence/MACRO-V2-HIST/06E_manifest_dynamic_prototype_baseline.json"),
        mk("SG-LTD-ENC", "G-MACRO-LTD", "macro_ltd", "P3–P4", "2026-09-22 (est.)", "LTDPairScorer y Fusión (07A–07B)", "Fold-B 79.46% (+2.72 pp) · Rescate 33.1%", "PROMOTED",
           "Evaluar LTDPairScorer y su complementariedad con XGBoost.", "Transformer condicionado por candidato + fusión alpha=0.375.", "Rescate XGB: 33.14% | Fold-B Acc: 79.46% | F1: 77.93%", "Promovido como MACRO-LTD-V1.", "docs/evidence/MACRO-V2-HIST/07B_02_manifest_geometric_fusion.json"),
        mk("SG-LTD-REF", "G-MACRO-LTD", "macro_ltd", "P5", "2026-09-24 (est.)", "Ablaciones de Parámetros (07C–07G)", "Solo 07D (W=5, +0.41 pp) pasa · 4 FAIL", "DIAGNOSTIC",
           "Probar variaciones de hiperparámetros y arquitectura sobre MACRO-LTD-V1.", "Ablaciones controladas Fold A → Fold B.", "07D (W=5): +0.41 pp PASS | 07C/E/F/G: rechazadas", "Activa stop rule Macro tras 07G.", "docs/evidence/MACRO-V2-HIST/07D_01_manifest_context_ablation.json"),

        mk("SG-HYB-MICRO", "G-HYBRID", "hybrid", "P7", "2026-09-26 (est.)", "Alineación y Baseline Micro (08A–08B)", "MICRO-FINAL: 09B 95.00% · Fut 43.12%", "FROZEN",
           "Alinear exactamente Micro y Macro y entrenar Micro limpio.", "CNN+Transformer dirección+tamaño, 30 épocas, seed 42.", "Fold-B: 86.32% | 09B: 95.00% | Future-B: 43.12%", "MICRO-FINAL congelado.", "docs/evidence/MICRO-TEMPORAL-V1/08B_manifest.json"),
        mk("SG-HYB-FUSION", "G-HYBRID", "hybrid", "P8–P9", "2026-09-27 (est.)", "Complementariedad y Fusión (08C–08E)", "Fold-B 92.05% (+5.72 pp) · Oracle 93.61%", "PROMOTED",
           "Medir rescate entre Micro y Macro y congelar fusión geométrica.", "Fusión geométrica fija + diagnóstico de headroom residual.", "Fold-B Acc: 92.05% (+5.72 pp) | Top-5: 99.27% | Oracle: 93.61%", "Promovido LTD-HYBRID-V1.", "docs/evidence/LTD-HYBRID-DEV/08D_manifest.json"),
        mk("SG-HYB-REF", "G-HYBRID", "hybrid", "P9", "2026-09-28 (est.)", "Refinamientos Híbridos (08F–08G)", "08F -0.46 pp · 08G -0.43 pp (rechazados)", "REJECTED",
           "Comprobar si un gate adaptativo o reranker mejoran la fusión fija.", "Logistic gate (08F) y reranker residual (08G).", "08F Gate: -0.46 pp | 08G Reranker: -0.43 pp", "Ambos rechazados; stop rule híbrido.", "docs/evidence/LTD-HYBRID-DEV/08G_manifest.json"),

        mk("SG-HOLD-INT", "G-HOLDOUT", "holdout", "P10–P11", "2026-09-29 (est.)", "Internal Test (09A–09B)", "Hybrid 97.44% · Micro 95.00% · Macro 84.07%", "FROZEN",
           "Validación confirmatoria en los últimos 11 días del periodo histórico.", "Refit congelado 57,916 trazas → eval 14,687 trazas.", "Hybrid: 97.44% | Micro: 95.00% | Macro: 84.07% | n: 14,687", "Internal abierto una sola vez.", "docs/evidence/FINAL/09B_manifest_internal_test.json"),
        mk("SG-HOLD-FUT", "G-HOLDOUT", "holdout", "P12", "2026-09-30 (est.)", "Future-B y Ablación (10A–10C)", "Fut 49.45% · Top-5 80.56% · Sin XGB -4.79 pp", "FROZEN",
           "Medir deterioro por concept drift y atribución XGB vs LTD.", "Evaluación 18,543 trazas (16 días) + ablación 10C.", "Track A: 49.45% | Top-5: 80.56% | Sin XGB: -4.79 pp", "Future-B congelado; XGB es pilar Macro.", "docs/RESULTS_HISTORY.md"),

        mk("SG-P11-REP", "G-ROBUST-MACRO", "robust_macro", "P11", "2026-10-01 (est.)", "Representación e Invarianza (11A/C/D/E)", "4/4 rechazadas (hasta -7.88 pp FAR)", "REJECTED",
           "¿Eliminar variación temporal o resumirla en prototipos/trayectorias mejora FAR?", "Selección estable, contrastivo, prototipos y ray scoring.", "Resultado: 4/4 rechazadas | Peor caída: -7.88 pp FAR", "Forzar invarianza destruye discriminabilidad.", "docs/evidence/LTD-ROBUSTNESS-PHASE11/"),
        mk("SG-P11-MEM", "G-ROBUST-MACRO", "robust_macro", "P11", "2026-10-02 (est.)", "Memoria y Refresh (11B/F/G)", "11B +0.33 · 11F Oracle +2.16 · 11G -0.37 pp", "DIAGNOSTIC",
           "¿El envejecimiento de memoria explica la caída y cómo mitigarlo?", "MULTISCALE5 (11B), Oracle causal (11F) y Pseudo-labels (11G).", "11B: +0.33 pp | 11F Oracle: +2.16 pp | 11G Pseudo: -0.37 pp", "Confirma stale memory; cierra adaptación online.", "docs/evidence/LTD-ROBUSTNESS-PHASE11/11F_manifest.json"),
        mk("SG-P11-ENS", "G-ROBUST-MACRO", "robust_macro", "P11", "2026-10-03 (est.)", "Expertos Temporales XGB (11H–11L)", "11L +0.579 pp FAR (CI 100% > 0 · PASS)", "PROMOTED",
           "¿Entrenar expertos con distintas perspectivas temporales mejora FAR?", "EARLY/UNIFORM/LATE XGB, GroupDRO y factorial 11B×11H.", "11L FAR: +0.579 pp | CI: 100% > 0 (PASS)", "11L promovido como Macro robusto.", "docs/evidence/LTD-ROBUSTNESS-PHASE11/11L_manifest.json"),

        mk("SG-P12-13", "G-ROBUST-MICRO", "robust_micro_hyb", "P12–P15", "2026-10-04 → 10-12", "Integración Hybrid y Micro Temporal (12A–13C)", "12A +0.21pp FAIL · 13B T3<U3 FAIL", "REJECTED",
           "¿Las mejoras de Macro robusto (11L) o Micro temporal (13A) pasan gates en Hybrid y control U3?", "Gates predeclarados Historical-only con igual presupuesto.", "12A: +0.21 pp (FAIL) | 13B: T3 < U3 (FAIL)", "Sin promoción al Hybrid base.", "docs/research/P13_B1_CLOSEOUT_20261012.md"),
        mk("SG-P14-GAP", "G-ROBUST-MICRO", "robust_micro_hyb", "P15", "2026-10-12", "Análisis de Gap Top-1/Top-5 (14A–15A)", "31.11 pp en Ranks 2–5 · 41/65 sitios", "DIAGNOSTIC",
           "Caracterizar el gap de 31.11 pp entre Top-1 y Top-5 y el rescate/daño pareado.", "Análisis post-hoc de rangos por día y sitio.", "Gap Ranks 2-5: 31.11 pp | Sitios recuperables: 41/65 | 15A-MECH: Top-5 baja 9/9", "Base diagnóstica para futura investigación.", "docs/research/P15A_MECH_CLOSEOUT_20261012.md"),
        mk("SG-P15-FUS", "G-ROBUST-MICRO", "robust_micro_hyb", "P15", "2026-10-12", "Agregadores e Incertidumbre M0/M1 (15B–15D)", "15B -1.13/-3.26pp · 15D signos opuestos", "DIAGNOSTIC",
           "Evaluar agregadores alternativos y confirmar incertidumbre pareada de M1 en Hybrid.", "Sustitución congelada + bootstrap day-block verificado SHA.", "15B Aritm: -1.13 pp | 15B RRF: -3.26 pp | 15D: +0.382 O14 vs -0.236 O28", "Cierra Hito P15 sin promociones.", "docs/research/P15D_FINAL_CHECKPOINT_CLOSEOUT_20261012.md"),

        mk("SG-SOTA-TOP", "G-SOTA", "sota", "SOTA-2026", "2026-11-11 → 11-13", "Competidores Más Fuertes (3 modelos)", "Var-CNN 44.55% · RoFiRe 40.57% · DF 39.23%", "FROZEN",
           "Evaluar los 3 baselines adaptados de mayor rendimiento.", "Código de autor adaptado en Zeus (65 clases, DEV-only).", "Var-CNN: 44.55% | RoFiRe: 40.57% | DF: 39.23% (Future-B)", "LTD-Hybrid lidera Top-1 en ambas cohortes.", "paper/approved_tables/table_03_main_performance.tex"),
        mk("SG-SOTA-REP", "G-SOTA", "sota", "SOTA-2026", "2026-11-11 → 11-13", "Autosupervisados y Timing (4 modelos)", "NetCLR 28.65 · Sw2 26.62 · TikTok 17.68 · WFCAT 3.72%", "FROZEN",
           "Evaluar preentrenamiento contrastivo y representaciones temporales bajo drift.", "Adaptaciones documentadas en Tabla 2 (Zeus).", "NetCLR: 28.65% | Swallow v2: 26.62% | Tik-Tok: 17.68% | WFCAT: 3.72%", "Mayor vulnerabilidad al shift de 74 días.", "paper/approved_tables/table_02_baseline_adaptation.tex"),
        mk("SG-SOTA-STAT", "G-SOTA", "sota", "SOTA-STATS", "2026-11-13", "Inferencia Estadística Pareada (2 familias)", "14/14 Holm-14 Exacto · 0/14 Holm-168 MC", "FROZEN",
           "Cuantificar incertidumbre y significancia sin confundir familias de hipótesis.", "2,500 bootstrap diario + enumeración exacta 2^11/2^16 + 168 MC.", "Holm-14 Exacto: 14/14 (p<0.05) | Holm-168 MC: 0/14 (min p=0.067)", "Certificados Zeus verificados y fusionados (PR #3).", "paper/supplements/README.md"),
        mk("SG-SOTA-EXCL", "G-SOTA", "sota", "EXCLUDED", "2026-11-12 → 11-13", "Comparadores Excluidos (3 modelos)", "Swallow v1 · CUMUL · Proteus (fuera)", "EXCLUDED",
           "Asegurar validez comparativa excluyendo corridas colapsadas o incomparables.", "Auditoría funcional de código fuente.", "Excluidos: 3 modelos (colapso / no oficial / adaptación futura)", "Documentados en limitaciones.", "docs/research/article_evidence/SOTA_ADAPTED_METHOD_VALIDITY_AUDIT_20261112.md"),

        mk("SG-NEXT-EDIT", "G-NEXT", "future", "P0–P1 EDIT", "2026-12-14 →", "Cierre Editorial y Suplementos (5 tareas)", "S1/S2 OK · Sec 10 · BibTeX · 7 Figs", "NEXT",
           "Completar requisitos para envío camera-ready del artículo LTD-Attack.", "Verificación Zeus + Figma + normalización editorial.", "S1/S2: Fusionado | Sec 10: Borrador | BibTeX: 5/31 | Figs: 7/7 Figma", "Frente editorial prioritario.", "docs/governance/TASK_MATRIX.md"),
        mk("SG-NEXT-INFRA", "G-NEXT", "future", "P0–P2 INFRA", "2026-12-14 →", "Infraestructura y Dataset C (2 frentes)", "Zeus / 100% (1.4 GB) · NVML · NTP -49m", "NEXT",
           "Mantener estabilidad operativa en Zeus/Perseo y viabilidad futura de Dataset C.", "Auditoría completada; coordinar admin para / de Zeus y NVML.", "Zeus /: 100% (1.4 GB) | Perseo /: 95% | NTP: -49 min", "Sin acciones destructivas.", "docs/governance/RISK_REGISTER.md"),
        mk("SG-NEXT-SCI", "G-NEXT", "future", "NUEVAS RAMAS", "2026-12 → 2027", "Nuevas Ramas Científicas (4 líneas)", "★ Micro+XGB 49.83% · Fase 16 · Gap Top-5", "NEXT",
           "Expandir la investigación con variantes de alto impacto y nuevas hipótesis.", "Evaluación CPU Alcance B (0 GPU) + futuras baterías.", "Micro+XGB 50/50: 49.83% Fut (+5.28 pp vs Var-CNN) | 16/16 Holm-16", "Espacio activo para ramificar.", "docs/governance/TASK_MATRIX.md"),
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
            ctrl = row["control_or_reference"].strip()
            pol = row["data_policy"].strip()
            mth = row["method_or_algorithm"].strip()
            met = row["key_result"].strip()
            dec = row["decision"].strip()
            desc = f"{row['family'].strip()} ({row['phase'].strip()}). {hyp}"
            nodes.append(
                mk(
                    rid, parent_sg, grp, row["phase"].strip(), date_str,
                    f"{rid} · {row['family'].strip()}", met, st, hyp, mth, met, dec,
                    row["evidence"].strip(), desc, control=ctrl, data_policy=pol
                )
            )

    # Verified post-13A phases, SOTA, and pending/future branches
    extras = [
        mk("13B", "SG-P12-13", "robust_micro_hyb", "P15", "2026-10-12", "13B · Control Micro Temporal (T3 vs U3)",
           "T3_S42 < U3 en ORIGIN14 FAR (FAIL)", "REJECTED",
           "¿El beneficio de 13A (+6.45 pp vs U1) se debe a temporalidad específica o a ensembling genérico?",
           "Comparación a igual presupuesto: U1, U3 (3 seeds uniformes), T3_S11/42/73 y T9.",
           "Gate ORIGIN14 FAR: T3_S42 < U3 (FAIL) | Causa 13A: ensembling genérico",
           "Sin promoción; gran parte del salto 13A provenía de ensembling genérico.",
           "docs/research/P13_B1_CLOSEOUT_20261012.md", control="U3 (3 seeds uniformes)", data_policy="Historical-only"),
        mk("13C", "SG-P12-13", "robust_micro_hyb", "P15", "2026-10-12", "13C · Factorial Micro × Macro",
           "T9×M0 mejor FAR descriptivo (3× cómputo)", "DIAGNOSTIC",
           "¿Qué combinación fija U1/U3/T3/T9 × M0/M1 logra mejor rendimiento FAR?",
           "Factorial congelado Micro=0.45 / Macro=0.55 sin tuning.",
           "Mejor FAR: T9×M0 | Coste: 9 expertos (3× presupuesto)",
           "Solo exploratorio; sin promoción por asimetría de cómputo.",
           "docs/research/P13_B1_CLOSEOUT_20261012.md", control="U3×M0", data_policy="Historical-only"),
        mk("14A", "SG-P14-GAP", "robust_micro_hyb", "P15", "2026-10-12", "14A · Gap de Ranking Future-B",
           "Rank1 49.45% · Rank2–5 31.11 pp · >5 19.44%", "DIAGNOSTIC",
           "¿Cuántos errores Top-1 en Future-B tienen la clase verdadera dentro del Top-5?",
           "Análisis post-hoc sobre NPZ congelado de 10B (N=18,543).",
           "Rank 1: 49.45% (9,170) | Ranks 2–5: 31.11 pp (5,768) | >5: 19.44% (3,605)",
           "Descriptivo únicamente; no implica que Top-1 futuro pueda alcanzar 80.56%.",
           "docs/research/P14_TOP5_GAP_RESEARCH_ROADMAP_20261012.md", control="10B Frozen NPZ", data_policy="Post-hoc Future-B"),
        mk("14B", "SG-P14-GAP", "robust_micro_hyb", "P15", "2026-10-12", "14B · Estratificación por Sitio",
           "41/65 recoverable_gap · 11 high-Top1 · 13 res.", "DIAGNOSTIC",
           "¿El gap Top-1/Top-5 se concentra en subconjuntos específicos de los 65 sitios?",
           "Regla descriptiva de gap recuperable sobre predicciones congeladas.",
           "Recoverable gap: 41/65 sitios | High-Top1: 11/65 | Residual: 13/65",
           "Material descriptivo; prohibido usar para seleccionar sitios o pesos.",
           "docs/research/P14B_PRESENTATION_EVIDENCE_INDEX.md", control="65 sitios", data_policy="Post-hoc Future-B"),
        mk("15A", "SG-P14-GAP", "robust_micro_hyb", "P15", "2026-10-12", "15A · Reproducción Histórica del Gap",
           "NEAR→FAR degrada Top-1 y eleva >Top-5", "DIAGNOSTIC",
           "¿El patrón de gap Top-1/Top-5 se reproduce dentro del periodo Historical?",
           "Evaluación por horizonte NEAR/MID/FAR en ORIGIN14 y ORIGIN28.",
           "Tendencia: NEAR→FAR degrada Top-1 y replica el gap de Future-B",
           "Mecanismo respaldado descriptivamente en Historical.",
           "docs/research/P15A_HIST_AGGREGATE_FINDINGS_20261012.md", control="ORIGIN14 / ORIGIN28", data_policy="Historical-only"),
        mk("15A-MECH", "SG-P14-GAP", "robust_micro_hyb", "P15", "2026-10-12", "15A-MECH · Rescate vs Daño Pareado",
           "Top-1 +18/18 · O14 Top-5 baja 9/9", "DIAGNOSTIC",
           "¿Macro mejora siempre tanto Top-1 como el recall Top-5 del Hybrid?",
           "Análisis pareado rescate/daño por día y sitio.",
           "Top-1 ganancias: 18/18 | ORIGIN14 Top-5: baja 9/9 al fusionar Macro",
           "Rechazado supuesto de que Macro siempre mejora recall Top-5.",
           "docs/research/P15A_MECH_CLOSEOUT_20261012.md", control="Micro solo", data_policy="Historical-only"),
        mk("15B", "SG-P15-FUS", "robust_micro_hyb", "P15", "2026-10-12", "15B · Agregadores Aritmético y RRF",
           "Aritmética -1.13 pp · RRF -3.26 pp FAR", "REJECTED",
           "¿Sustituir la fusión geométrica por media aritmética o RRF mejora FAR?",
           "Sustitución congelada sin reentrenamiento.",
           "Δ FAR Aritmética: -1.13 pp (-0.011285) | Δ FAR RRF: -3.26 pp (-0.032588)",
           "Ambos gates fallaron; se conserva fusión geométrica.",
           "docs/research/P15B_INTERPRETATION_AND_P15C_DECISION_20261012.md", control="Fusión geométrica", data_policy="Historical-only"),
        mk("15C", "SG-P15-FUS", "robust_micro_hyb", "P15", "2026-10-12", "15C · Comparación Congelada M0 vs M1",
           "O14 +0.38 pp (78.45%) · O28 -0.24 pp (90.36%)", "REJECTED",
           "¿El Macro robusto M1 mejora consistentemente al Hybrid U3×M0 en ambos orígenes?",
           "Evaluación controlada U3, M0, M1, U3×M0, U3×M1 en ORIGIN14 y ORIGIN28.",
           "O14 U3×M1: 78.45% vs 78.06% (+0.38 pp) | O28 U3×M1: 90.36% vs 90.59% (-0.24 pp)",
           "Sin promoción de M1 al Hybrid.",
           "docs/research/P15_SCIENTIFIC_MILESTONE_20261012.md", control="U3×M0", data_policy="Historical-only"),
        mk("15D", "SG-P15-FUS", "robust_micro_hyb", "P15", "2026-10-12", "15D · Incertidumbre Pareada M0/M1",
           "O14 +0.382 pp · O28 -0.236 pp (5/5 SHA)", "DIAGNOSTIC",
           "¿Las diferencias M1−M0 de 15C son estadísticamente estables por bloques diarios?",
           "Day-block bootstrap pareado post-hoc con verificación SHA independiente.",
           "O14 FAR: +0.382 pp [+0.060,+0.717] | O28 FAR: -0.236 pp [-0.370,-0.114]",
           "Hito P15 cerrado; efecto de M1 depende del origen temporal.",
           "docs/research/P15D_FINAL_CHECKPOINT_CLOSEOUT_20261012.md", control="M0 vs M1", data_policy="Bootstrap SHA verified"),

        # SOTA 7 baselines + stats + excluded
        mk("SOTA-VARCNN", "SG-SOTA-TOP", "sota", "SOTA-2026", "2026-11-12", "Var-CNN (direction-only)",
           "09B 91.37% · Fut 44.55% · +XGB 48.45%", "FROZEN",
           "Evaluar rama direccional ResNet18 de autor bajo protocolo cronológico compartido.",
           "Código autor (Bhat et al., PoPETs 2019), 5,000 pos dirección; 1 seed; sin rama timing/metadata.",
           "09B: 91.37% (F1 91.31) | Future-B: 44.55% (F1 42.99, Top-5 80.98%, MRR 60.21) | +XGB Fut: 48.45% (+3.90 pp)",
           "Mejor competidor SOTA en Future-B; LTD-Hybrid gana +4.90 pp y Micro+XGB gana +5.28 pp.",
           "paper/approved_tables/table_03_main_performance.tex", control="LTD-Hybrid / Micro+XGB", data_policy="Frozen 09B & Future-B"),
        mk("SOTA-ROFIRE", "SG-SOTA-TOP", "sota", "SOTA-2026", "2026-11-12", "RoFiRe (DyWin 10×)",
           "09B 94.21% · Fut 40.57% · +XGB 45.18%", "FROZEN",
           "Evaluar DFVarNet + RMSNorm + aumentación DyWin adaptada.",
           "Código autor (Jeon et al., WWW 2026), DyWin 10× (vs 200× original), 5 trazas fuente/clase.",
           "09B: 94.21% (F1 94.14) | Future-B: 40.57% (F1 38.59, Top-5 74.21%, MRR 55.40) | +XGB Fut: 45.18% (+4.62 pp)",
           "Mejor competidor SOTA en 09B; LTD-Hybrid gana +3.23 pp (09B) y +8.89 pp (Future-B).",
           "paper/approved_tables/table_03_main_performance.tex", control="LTD-Hybrid / Micro+XGB", data_policy="Frozen 09B & Future-B"),
        mk("SOTA-DF", "SG-SOTA-TOP", "sota", "SOTA-2026", "2026-11-12", "DF (Deep Fingerprinting)",
           "09B 93.65% · Fut 39.23% · +XGB 44.11%", "FROZEN",
           "Evaluar DFNet convolucional de autor sobre 65 clases y split cronológico.",
           "Código autor Keras (Sirinam et al., CCS 2018) adaptado a 65 clases.",
           "09B: 93.65% (F1 93.62) | Future-B: 39.23% (F1 38.01, Top-5 74.85%, MRR 54.85) | +XGB Fut: 44.11% (+4.88 pp)",
           "Hybrid supera en +3.79 pp (09B) y +10.22 pp (Future-B).",
           "paper/approved_tables/table_03_main_performance.tex", control="LTD-Hybrid / Micro+XGB", data_policy="Frozen 09B & Future-B"),
        mk("SOTA-NETCLR", "SG-SOTA-REP", "sota", "SOTA-2026", "2026-11-11", "NetCLR (Self-Supervised)",
           "09B 93.03% · Fut 28.65% · +XGB 33.71%", "FROZEN",
           "Evaluar preentrenamiento contrastivo DFsimCLR + NetAugment solo en Historical.",
           "Código autor (Bahramali et al., CCS 2023), 100 épocas (vs 401), batch 64, fix CDF.",
           "09B: 93.03% (F1 92.97) | Future-B: 28.65% (F1 26.62, Top-5 65.73%, MRR 45.43) | +XGB Fut: 33.71% (+5.06 pp)",
           "Hybrid supera en +4.41 pp (09B) y +20.80 pp (Future-B).",
           "paper/approved_tables/table_03_main_performance.tex", control="LTD-Hybrid / Micro+XGB", data_policy="Frozen 09B & Future-B"),
        mk("SOTA-SWALLOW-V2", "SG-SOTA-REP", "sota", "SOTA-2026", "2026-11-13", "Swallow (BNtrain v2)",
           "09B 92.61% · Fut 26.62% · +XGB 39.35%", "FROZEN",
           "Evaluar CIF + ResNet18 + BYOL restaurando modo target BNtrain del autor.",
           "Código autor (Shen et al., CCS 2025), 100 vs 200 épocas, batch 32 vs 512, fix bucle.",
           "09B: 92.61% (F1 92.46) | Future-B: 26.62% (F1 26.14, Top-5 57.34%, MRR 41.08) | +XGB Fut: 39.35% (+12.73 pp)",
           "Reemplaza a v1 colapsado; Hybrid supera en +4.83 pp (09B) y +22.83 pp (Future-B).",
           "paper/approved_tables/table_03_main_performance.tex", control="LTD-Hybrid / Micro+XGB", data_policy="Frozen 09B & Future-B"),
        mk("SOTA-TIKTOK", "SG-SOTA-REP", "sota", "SOTA-2026", "2026-11-12", "Tik-Tok (Directional Timing)",
           "09B 93.99% · Fut 17.68% · +XGB 25.64%", "FROZEN",
           "Evaluar representación directional-timing de autor bajo drift de 74 días.",
           "Código autor (Rahman et al., PoPETs 2020), 5,000 pos directional timing.",
           "09B: 93.99% (F1 93.95) | Future-B: 17.68% (F1 16.07, Top-5 50.71%, MRR 33.18) | +XGB Fut: 25.64% (+7.95 pp)",
           "Fuerte caída temporal; Hybrid supera en +3.45 pp (09B) y +31.77 pp (Future-B).",
           "paper/approved_tables/table_03_main_performance.tex", control="LTD-Hybrid / Micro+XGB", data_policy="Frozen 09B & Future-B"),
        mk("SOTA-WFCAT", "SG-SOTA-REP", "sota", "SOTA-2026", "2026-11-12", "WFCAT (IAT Attention)",
           "09B 94.08% · Fut 3.72% · +XGB 17.67%", "FROZEN",
           "Evaluar histogramas IAT (18×1,800) y atención por canales bajo shift temporal.",
           "Código autor (Gong et al., TDSC 2026), 30 vs 50 épocas, batch 16; procedencia temporal abierta.",
           "09B: 94.08% (F1 93.58) | Future-B: 3.72% (F1 2.82, Top-5 14.21%, MRR 10.96) | +XGB Fut: 17.67% (+13.95 pp)",
           "Caída observacional severa; no atribuir causalidad hasta auditar unidad temporal.",
           "paper/approved_tables/table_03_main_performance.tex", control="LTD-Hybrid / Micro+XGB", data_policy="Frozen 09B & Future-B"),
        mk("SOTA-HOLM14", "SG-SOTA-STAT", "sota", "SOTA-STATS", "2026-11-13", "Inferencia Focalizada (Holm-14 Exacto)",
           "14/14 p < 0.05 · 100% verificado Zeus", "FROZEN",
           "Contrastar los 14 pares LTD-Hybrid vs 7 SOTA enumerando todos los sign-flips diarios.",
           "Enumeración exacta 2^11=2,048 (09B) y 2^16=65,536 (Future-B) + Holm-14 post hoc.",
           "09B vs RoFiRe: p=0.006836 | Future-B vs Var-CNN: p=0.001709 | Verificados: 14/14",
           "Certificado verificado bit a bit desde Zeus (PR #3); coincide al 6.º decimal con Tabla 5.",
           "paper/supplements/S2_focused_14_exact_tests/focused_14_exact_p_and_ci95.csv", control="Sign-flip exacto", data_policy="Day-block paired"),
        mk("SOTA-HOLM168", "SG-SOTA-STAT", "sota", "SOTA-STATS", "2026-11-13", "Familia Exploratoria (Holm-168 MC)",
           "0/14 p < 0.05 · min p = 0.067173", "DIAGNOSTIC",
           "Ajuste global sobre las 168 combinaciones vía Monte Carlo.",
           "2,500 permutaciones pareadas por día con corrección plus-one + Holm-168.",
           "09B vs RoFiRe: p=0.098361 | Future-B vs Var-CNN: p=0.067173 | Significativos: 0/14",
           "0/14 rechazan al 5%; nunca confundir con Holm-14.",
           "paper/supplements/S1_statistical_168_contrasts/all_168_p_values_and_ci95.csv", control="2,500 MC swaps", data_policy="Day-block paired"),
        mk("SOTA-SWALLOW-V1", "SG-SOTA-EXCL", "sota", "EXCLUDED", "2026-11-12", "Swallow BYOL v1 (Colapsado)",
           "Excluido — sustituido por BNtrain v2", "EXCLUDED",
           "Primera corrida de Swallow con modo target BN incorrecto.",
           "Auditoría funcional detectó colapso representacional.",
           "Estado: Colapso representacional (excluido)",
           "Nunca incluir en tablas de ranking.",
           "docs/research/sota_2026/SCIENTIFIC_CLOSEOUT_20261113.md"),
        mk("SOTA-CUMUL", "SG-SOTA-EXCL", "sota", "EXCLUDED", "2026-11-06", "CUMUL (Terceros incompleto)",
           "Excluido — lsvih/CUMUL no oficial", "EXCLUDED",
           "Evaluar CUMUL clásico como comparador SOTA.",
           "Implementación pública de terceros incompleta.",
           "Estado: No comparable como código de autor",
           "Mantenido fuera de la batería de 7 baselines.",
           "docs/research/article_evidence/SOTA_PERSEO_ZEUS_MIGRATION_EXECUTION_RUNBOOK_20261111.md"),
        mk("SOTA-PROTEUS", "SG-SOTA-EXCL", "sota", "EXCLUDED", "2026-11-11", "Proteus (Solo Related Work)",
           "Excluido — requiere adaptación futura", "EXCLUDED",
           "Evaluar si Proteus entra en el benchmark congelado.",
           "Revisión metodológica de supuestos de acceso.",
           "Estado: Incompatible con protocolo sin adaptación",
           "Citado únicamente en estado del arte.",
           "docs/research/article_evidence/SOTA_PERSEO_ZEUS_MIGRATION_EXECUTION_RUNBOOK_20261111.md"),

        # Pending & Future branches
        mk("NEXT-S1S2-ZEUS", "SG-NEXT-EDIT", "future", "P0-REPROD", "2026-12-14", "T-03 · Suplementos S1/S2 (Fusionado)",
           "8 archivos SHA-256 · 14/14 Tabla 5 OK", "PROMOTED",
           "Incorporar certificados originales de Zeus y cerrar caveat de Tabla 5.",
           "Extraídos de Zeus y versionados en PR #3 (fusionado).",
           "Exactos Tabla 5: 14/14 | Contrastes S1: 168 | Archivos: 8 SHA-256",
           "PR #3 fusionado en feature/macro-v2-historical-only.",
           "paper/supplements/README.md"),
        mk("NEXT-SEC10", "SG-NEXT-EDIT", "future", "P0-EDIT", "Pendiente", "T-01 · Aprobar Sección 10 (Validez y Ética)",
           "10/11 secciones bloqueadas · Sec 10 borrador", "NEXT",
           "Completar procedencia de adquisición (T-05) y hechos éticos (T-06).",
           "Revisión con autor y bloqueo en paper/approved_sections/.",
           "Aprobadas: 10/11 | Pendiente: Sección 10",
           "Obligatorio previo a envío a venue.",
           "paper/draft_sections/10_threats_validity_ethics.md"),
        mk("NEXT-BIBTEX", "SG-NEXT-EDIT", "future", "P0-EDIT", "Pendiente", "T-02 · Normalizar Bibliografía (31+ citas)",
           "5/31 entradas actuales en references.bib", "NEXT",
           "Consolidar BibTeX canónico con DOIs y autores completos.",
           "Reconciliar registro Sec. 2 y citas de todo el manuscrito.",
           "BibTeX actual: 5 | Citas Word: 31+",
           "Ejecutable de inmediato sin servidores.",
           "docs/governance/TASK_MATRIX.md"),
        mk("NEXT-FIGURES", "SG-NEXT-EDIT", "future", "P1-EDIT", "Pendiente", "T-04 · Exportar 7 Figuras desde Figma",
           "7/7 páginas en Figma · 2/7 en Git", "NEXT",
           "Archivar SVG/PDF + PNG alta resolución en GitHub.",
           "Exportar páginas 18:2..141:2 y corregir typo 'LTF-Macro'.",
           "Figma: 7/7 verificadas | Git: 2/7 | Typo: Fig 2 'LTF-Macro'",
           "Garantiza edición independiente para venue.",
           "docs/governance/APPROVALS_LOG.md"),
        mk("NEXT-LATEX-SYNC", "SG-NEXT-EDIT", "future", "P1-EDIT", "Pendiente", "T-07 · Sincronizar Markdown ↔ LaTeX ↔ Word",
           "manuscript_v0_1 obsoleto · pendiente venue", "NEXT",
           "Generar paquete final alineado con el venue elegido.",
           "Compilación limpia desde consolidated_01_11 + Sec 10 + BibTeX + 7 figs.",
           "Estado: Pendiente selección de venue",
           "Cierre camera-ready.",
           "docs/governance/TASK_MATRIX.md"),
        mk("NEXT-ZEUS-DISK", "SG-NEXT-INFRA", "future", "P0-INFRA", "2026-12-14", "T-00 · Disco / Zeus (100%) y NVML",
           "Zeus / 1.4 GB libres · NVML 595.112", "NEXT",
           "Evitar caída en Zeus y restaurar GPU en Zeus y Perseo.",
           "bsierra usa solo 89 GB; coordinar con admin sin borrar datos.",
           "Zeus /: 100% (1.4 GB) | Perseo /: 95% | GPU: NVML mismatch",
           "Prioridad operativa antes de nuevos entrenamientos GPU.",
           "docs/governance/RISK_REGISTER.md"),
        mk("NEXT-DATASETC", "SG-NEXT-INFRA", "future", "P2-CIENCIA", "Pendiente", "Dataset C · Validación Externa Virgen",
           "QA_ONLY en Perseo · 300 GB libres · NTP -49m", "NEXT",
           "Obtener evidencia prospectiva independiente fuera de los 65 sitios.",
           "Corregir NTP en Perseo y reactivar captura controlada.",
           "Perseo /data: 300 GB libres (89%) | NTP: -49 min",
           "Mantener aislado del artículo retrospectivo actual.",
           "docs/research/CHECKPOINT_20261102_SOTA_S3_DATASET_C_PARALLEL.md"),
        mk("NEXT-VARIANT-XGB", "SG-NEXT-SCI", "future", "TAREA-003", "2026-12-14", "★ Variante Micro+XGB & SOTA+XGB (50/50)",
           "★ Fut 49.83% (+5.28 pp) · 16/16 Holm-16", "PROMOTED",
           "Evaluar XGBoost (BASE-128) sin LTDPairScorer como capa universal de robustez sobre Micro y los 7 SOTA.",
           "Selección leak-free en DEV Fold A (45 variantes) → Geométrica 50/50 congelada sobre NPZ de Zeus (0 GPU).",
           "09B: 97.10% (F1 97.02) | Future-B: 49.83% (F1 49.16, Top-5 81.04%, MRR 63.60) | +5.28 pp vs Var-CNN | 16/16 Holm-16",
           "PR #5 y PR #6 fusionados: resultados Zeus + borrador completo de 11 secciones y 3 tablas LaTeX.",
           "paper/variant_hybrid_xgb/consolidated_variant_manuscript_20261214.md",
           control="7 SOTA + 8 base sin XGB", data_policy="DEV Fold-A -> Frozen Zeus"),
        mk("NEXT-P16-FRESH", "SG-NEXT-SCI", "future", "FASE-16", "Pendiente", "Fase 16 · Frescura vs Edad de Memoria",
           "Hipótesis predeclarada post-P15D", "NEXT",
           "Aislar efecto de edad de memoria vs truncamiento o shift de adquisición.",
           "Splits Historical-only con presupuestos fijos de historia.",
           "Estado: Sin ejecutar",
           "Primera rama experimental tras cierre editorial.",
           "docs/research/P15_SCIENTIFIC_MILESTONE_20261012.md"),
        mk("NEXT-TOP5-GAP", "SG-NEXT-SCI", "future", "FUTURO", "Pendiente", "Cierre del Gap Top-5 → Top-1 (31.11 pp)",
           "Headroom +31.11 pp · 5,768 casos · 41 sitios", "NEXT",
           "Desambiguar los 5,768 casos ya presentes en rangos 2–5 sin fuga.",
           "Calibración temporal y análisis de confusión por sitio.",
           "Top-1: 49.45% | Top-5: 80.56% | Gap: +31.11 pp (41/65 sitios)",
           "Línea principal para extensión futura.",
           "docs/research/P14_TOP5_GAP_RESEARCH_ROADMAP_20261012.md"),
        mk("NEXT-MULTISEED-OW", "SG-NEXT-SCI", "future", "FUTURO", "Pendiente", "Multi-Seed SOTA, Open-World y Defensas",
           "1 seed SOTA · Closed-world 65 sitios", "NEXT",
           "Cuantificar varianza entre semillas, open-world y defensas (WTF-PAD, FRONT).",
           "Batería GPU tras resolver NVML.",
           "Estado: Pendiente post-envío (requiere GPU)",
           "Abierta para ramificar en etapa posterior.",
           "paper/draft_sections/10_threats_validity_ethics.md"),
    ]
    nodes.extend(extras)

    payload = {
        "meta": {
            "project": "LTD-Attack",
            "title": f"LTD-Attack — Mapa Mental Futurista v5 ({len(nodes)} nodos · 4 niveles)",
            "updated": "2026-12-14",
            "branch": "feature/macro-v2-historical-only",
            "repo_url": "https://github.com/a52290451/ltd-attack/blob/feature/macro-v2-historical-only/",
            "source_catalog": "docs/catalog/RESEARCH_BRANCHES.csv",
            "total_nodes": len(nodes),
        },
        "nodes": nodes,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote v5 {len(nodes)} nodes (own_champion + structured metrics_grid) to {OUT_JSON}")


if __name__ == "__main__":
    main()
