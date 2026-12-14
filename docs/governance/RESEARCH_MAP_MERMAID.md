# LTD-Attack — Mapa Maestro por Enfoque (v5, Auto-generado)

> Fuente única: `docs/governance/research_tree.json` (133 nodos · actualizado: 2026-12-14).

```mermaid
flowchart LR
    ROOT["★ LTD-Attack (91,146 trazas, 65 sitios)"]
    MICRO["★ Enfoque MICRO — MICRO-FINAL (95.00% / 43.12%)"]
    MACRO["★ Enfoque MACRO — BASE-128 + XGB (82.48% / 23.33%)"]
    HYB["★ Enfoque HYBRID — LTD-Hybrid (97.44% / 49.45%) & Micro+XGB 50/50 (97.10% / 49.83%)"]
    SOTA["Benchmark SOTA — 7 Baselines en Zeus (16/16 mejoran con +XGB)"]
    NEXT["Pendientes y Futuras Ramas"]
    ROOT --> MICRO & MACRO & HYB & SOTA & NEXT
```
