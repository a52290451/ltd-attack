#!/usr/bin/env python3
"""Generate v5 Futuristic Mind-Map + Metrics Table workspace HTML:
- Futuristic dark-space scientific canvas with subtle dot-grid and radial glow
- Animated SVG energy-flow pulses along branches (gold beams for our own champion models)
- Rich metallic GOLD card styling for all nodes belonging to our own champion models (own_champion)
- Prominent bold numerical KPI highlight strip on EVERY card
- Overhauled Scientific Dossier Detail Drawer showing ALL structured metrics in a 2-col KPI grid
  at the top, followed by technical metadata, concise hypothesis, method, decision, and GitHub link
- Preserves all v4 controls: Por Enfoque / Por Cronología, Ocultar antiguo/descartado,
  bottom-left zoom controls, depth N1/N2/N3/Todo, breadcrumbs, search, +Ramificar, SVG/JSON/CSV
Stdlib only."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TREE_JSON = ROOT / "docs" / "governance" / "research_tree.json"
OUT_HTML = ROOT / "docs" / "governance" / "research_mindmap.html"
OUT_MERMAID = ROOT / "docs" / "governance" / "RESEARCH_MAP_MERMAID.md"


def build_mermaid(data: dict) -> str:
    nodes = data["nodes"]
    lines = [
        "# LTD-Attack — Mapa Maestro por Enfoque (v5, Auto-generado)",
        "",
        f"> Fuente única: `docs/governance/research_tree.json` ({len(nodes)} nodos · actualizado: {data['meta']['updated']}).",
        "",
        "```mermaid",
        "flowchart LR",
        '    ROOT["★ LTD-Attack (91,146 trazas, 65 sitios)"]',
        '    MICRO["★ Enfoque MICRO — MICRO-FINAL (95.00% / 43.12%)"]',
        '    MACRO["★ Enfoque MACRO — BASE-128 + XGB (82.48% / 23.33%)"]',
        '    HYB["★ Enfoque HYBRID — LTD-Hybrid (97.44% / 49.45%) & Micro+XGB 50/50 (97.10% / 49.83%)"]',
        '    SOTA["Benchmark SOTA — 7 Baselines en Zeus (16/16 mejoran con +XGB)"]',
        '    NEXT["Pendientes y Futuras Ramas"]',
        "    ROOT --> MICRO & MACRO & HYB & SOTA & NEXT",
        "```",
        "",
    ]
    return "\n".join(lines)


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LTD-Attack — Mapa Mental Futurista v5</title>
<style>
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; width: 100%;
    background: var(--background, #090d16);
    color: var(--foreground, #e2e8f0);
    font-family: var(--font-sans, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif);
    font-size: 13px; line-height: 1.4;
  }
  .workspace { width: 100%; display: flex; flex-direction: column; gap: 8px; }

  /* KPI Strip */
  .kpi-strip { display: grid; grid-template-columns: repeat(auto-fit, minmax(138px, 1fr)); gap: 7px; }
  .kpi {
    background: var(--card, #0f172a); border: 1px solid var(--border, #1e293b);
    border-radius: var(--radius, 10px); padding: 8px 11px; cursor: pointer;
    transition: transform 0.14s, border-color 0.14s, box-shadow 0.14s;
  }
  .kpi:hover { transform: translateY(-1px); border-color: #38bdf8; }
  .kpi.kpi-gold {
    background: linear-gradient(135deg, rgba(245,158,11,0.16), rgba(180,83,9,0.08));
    border-color: rgba(251,191,36,0.55);
  }
  .kpi.kpi-gold:hover { border-color: #fbbf24; box-shadow: 0 0 14px rgba(251,191,36,0.22); }
  .kpi-num { font-size: 19px; font-weight: 800; line-height: 1.1; font-family: var(--font-mono, ui-monospace, monospace); }
  .kpi-lbl { font-size: 10.5px; color: var(--muted-foreground, #94a3b8); font-weight: 600; margin-top: 2px; }

  /* Toolbar */
  .toolbar {
    display: flex; flex-wrap: wrap; align-items: center; gap: 6px;
    padding: 8px 10px; background: var(--card, #0f172a);
    border: 1px solid var(--border, #1e293b); border-radius: var(--radius, 10px);
  }
  .sep { width: 1px; height: 22px; background: var(--border, #334155); margin: 0 2px; }
  .search-wrap { display: inline-flex; align-items: center; gap: 4px; }
  .search-input, .select-input {
    padding: 5px 8px; border-radius: var(--radius, 7px);
    border: 1px solid var(--input, #334155);
    background: var(--background, #090d16); color: var(--foreground, #f1f5f9); font-size: 12px;
  }
  .search-input { width: 172px; }
  .select-input { max-width: 215px; }
  .match-badge { font-size: 11px; font-weight: 700; color: #38bdf8; padding: 0 4px; display: none; }
  .btn {
    padding: 5px 9px; border-radius: var(--radius, 7px);
    border: 1px solid var(--border, #334155);
    background: var(--background, #090d16); color: var(--foreground, #e2e8f0);
    font-size: 11.5px; font-weight: 600; cursor: pointer; white-space: nowrap;
    transition: all 0.14s;
  }
  .btn:hover { background: var(--accent, #1e293b); color: var(--accent-foreground, #ffffff); border-color: #38bdf8; }
  .btn-active { background: #0284c7; color: #ffffff; border-color: #38bdf8; }
  .btn-primary { background: linear-gradient(135deg, #0284c7, #2563eb); color: #ffffff; border-color: transparent; }
  .btn-primary:hover { opacity: 0.92; background: linear-gradient(135deg, #0284c7, #2563eb); color: #ffffff; }
  .btn-gold-on { background: #f59e0b; color: #0b1120; border-color: #fbbf24; font-weight: 700; }
  .btn-gold-on:hover { background: #fbbf24; color: #0b1120; border-color: #fde047; }
  .btn-flow-on { background: rgba(6,182,212,0.22); color: var(--foreground, #e0f2fe); border-color: #22d3ee; }

  .subbar { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px; }
  .filters { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
  .chip {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 4px 10px; border-radius: 999px;
    border: 1px solid var(--border, #334155);
    background: var(--card, #0f172a); color: var(--foreground, #e2e8f0);
    font-size: 11.5px; font-weight: 700; cursor: pointer; user-select: none;
    transition: all 0.14s;
  }
  .chip:hover { border-color: #38bdf8; }
  .chip.active { border-color: #38bdf8; background: #0284c7; color: #ffffff; }
  .chip.chip-gold { border-color: rgba(245,158,11,0.65); }
  .chip.chip-gold.active { border-color: #fde047; background: #f59e0b; color: #0b1120; }
  .dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }

  .breadcrumbs {
    display: flex; flex-wrap: wrap; align-items: center; gap: 5px;
    font-size: 11.5px; color: var(--muted-foreground, #94a3b8);
    padding: 4px 10px; background: var(--card, #0f172a);
    border: 1px solid var(--border, #1e293b); border-radius: 8px;
  }
  .crumb { cursor: pointer; font-weight: 600; color: var(--foreground, #e2e8f0); padding: 1px 5px; border-radius: 4px; }
  .crumb:hover { background: var(--accent, #1e293b); }

  /* Futuristic Dark-Space Canvas (scoped dark viewport so neon & gold shine cleanly) */
  .stage { position: relative; width: 100%; }
  .canvas-wrap {
    position: relative; width: 100%; height: 680px;
    background:
      radial-gradient(ellipse at 18% 22%, rgba(245,158,11,0.09) 0%, transparent 48%),
      radial-gradient(ellipse at 82% 78%, rgba(34,211,238,0.10) 0%, transparent 52%),
      linear-gradient(180deg, #060a14 0%, #0b1120 100%);
    border: 1px solid rgba(56,189,248,0.28);
    border-radius: var(--radius, 12px);
    overflow: hidden; cursor: grab;
    box-shadow: inset 0 0 40px rgba(2,6,23,0.8);
  }
  .canvas-wrap:active { cursor: grabbing; }
  svg#mindmap { width: 100%; height: 100%; display: block; }

  /* Energy-flow animations along SVG Bezier branches */
  @keyframes energyStream {
    from { stroke-dashoffset: 48; }
    to { stroke-dashoffset: 0; }
  }
  @keyframes energyStreamFast {
    from { stroke-dashoffset: 56; }
    to { stroke-dashoffset: 0; }
  }
  .energy-edge {
    stroke-dasharray: 8 16;
    animation: energyStream 1.8s linear infinite;
    pointer-events: none;
  }
  .energy-edge-gold {
    stroke-dasharray: 12 16;
    animation: energyStreamFast 1.25s linear infinite;
    pointer-events: none;
  }
  .flow-paused .energy-edge,
  .flow-paused .energy-edge-gold {
    animation-play-state: paused;
    opacity: 0;
  }

  /* Floating Glass Controls inside dark canvas */
  .canvas-hint {
    position: absolute; left: 12px; top: 10px;
    font-size: 11px; color: #cbd5e1;
    background: rgba(15, 23, 42, 0.82);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(148, 163, 184, 0.25);
    padding: 4px 10px; border-radius: 7px; pointer-events: none; z-index: 10;
  }
  .zoom-controls {
    position: absolute; left: 12px; bottom: 12px;
    display: flex; align-items: center; gap: 4px;
    background: rgba(15, 23, 42, 0.90);
    backdrop-filter: blur(10px);
    border: 1px solid rgba(56, 189, 248, 0.35);
    padding: 4px 5px; border-radius: 9px;
    box-shadow: 0 4px 18px rgba(0,0,0,0.45);
    z-index: 40;
  }
  .zoom-controls .btn {
    background: rgba(30, 41, 59, 0.85); color: #f1f5f9;
    border-color: rgba(148, 163, 184, 0.28);
  }
  .zoom-controls .btn:hover { background: rgba(56, 189, 248, 0.24); border-color: #38bdf8; color: #ffffff; }
  .zoom-pct { font-family: var(--font-mono, monospace); font-size: 11px; font-weight: 700; min-width: 42px; text-align: center; color: #7dd3fc; }

  /* Table View */
  .table-wrap {
    display: none; width: 100%; height: 680px; overflow: auto;
    background: var(--card, #0f172a); border: 1px solid var(--border, #1e293b);
    border-radius: var(--radius, 12px);
  }
  table.exp-table { width: 100%; border-collapse: collapse; font-size: 11.5px; }
  table.exp-table th {
    position: sticky; top: 0; background: var(--secondary, #1e293b);
    color: var(--secondary-foreground, #f1f5f9); text-align: left;
    padding: 9px 10px; font-weight: 700; border-bottom: 1px solid var(--border, #334155); cursor: pointer;
  }
  table.exp-table td { padding: 8px 10px; border-bottom: 1px solid var(--border, #1e293b); vertical-align: top; }
  table.exp-table tr { cursor: pointer; }
  table.exp-table tr:hover { background: var(--accent, rgba(56,189,248,0.08)); }
  table.exp-table tr.row-gold { background: rgba(245, 158, 11, 0.08); }
  table.exp-table tr.selected { background: rgba(56, 189, 248, 0.16); }
  .st-pill { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 10px; font-weight: 700; white-space: nowrap; }

  /* Overhauled Scientific Dossier Detail Drawer */
  .drawer {
    position: absolute; top: 0; right: 0; width: min(448px, 94vw); height: 100%;
    background: #0c1322; color: #e2e8f0;
    border-left: 1px solid rgba(56, 189, 248, 0.35);
    border-top-right-radius: var(--radius, 12px); border-bottom-right-radius: var(--radius, 12px);
    box-shadow: -12px 0 34px rgba(0, 0, 0, 0.55);
    padding: 0; display: none; flex-direction: column; overflow: hidden; z-index: 30;
  }
  .drawer.open { display: flex; }
  .drawer.drawer-gold { border-left: 2px solid #fbbf24; }
  .drawer-header {
    padding: 14px 16px 12px 16px;
    background: linear-gradient(180deg, rgba(30,41,59,0.75), rgba(15,23,42,0.45));
    border-bottom: 1px solid rgba(148,163,184,0.18);
    display: flex; flex-direction: column; gap: 6px;
  }
  .drawer.drawer-gold .drawer-header {
    background: linear-gradient(135deg, rgba(245,158,11,0.22), rgba(120,53,15,0.28) 60%, rgba(15,23,42,0.5));
    border-bottom: 1px solid rgba(251,191,36,0.4);
  }
  .drawer-top { display: flex; align-items: center; justify-content: space-between; gap: 6px; flex-wrap: wrap; }
  .drawer-badges { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
  .ins-badge { display: inline-flex; align-items: center; gap: 5px; font-size: 10.5px; font-weight: 800; padding: 3px 9px; border-radius: 999px; letter-spacing: 0.02em; }
  .gold-crown-pill {
    display: none; align-items: center; gap: 4px; font-size: 10px; font-weight: 800;
    padding: 3px 9px; border-radius: 999px;
    background: linear-gradient(135deg, #f59e0b, #fde047); color: #1c1000;
    box-shadow: 0 0 12px rgba(251,191,36,0.4);
  }
  .drawer.drawer-gold .gold-crown-pill { display: inline-flex; }
  .date-pill { font-size: 10.5px; font-weight: 600; color: #cbd5e1; background: rgba(30,41,59,0.85); border: 1px solid rgba(148,163,184,0.25); padding: 2px 8px; border-radius: 999px; }
  .drawer-close {
    background: rgba(30,41,59,0.9); color: #e2e8f0; border: 1px solid rgba(148,163,184,0.3);
    border-radius: 7px; padding: 3px 8px; font-size: 12px; font-weight: 700; cursor: pointer;
  }
  .drawer-close:hover { background: rgba(239,68,68,0.25); border-color: #f87171; color: #ffffff; }
  .ins-title { font-size: 16px; font-weight: 800; margin: 2px 0 0 0; color: #f8fafc; line-height: 1.25; }
  .drawer.drawer-gold .ins-title { color: #fef08a; }
  .ins-path { font-size: 10.5px; font-family: var(--font-mono, monospace); color: #94a3b8; margin: 0; }

  .drawer-body { padding: 14px 16px; overflow-y: auto; display: flex; flex-direction: column; gap: 13px; flex: 1; }
  .sec-head {
    font-size: 10px; text-transform: uppercase; letter-spacing: 0.10em;
    font-weight: 800; color: #38bdf8; margin-bottom: 7px;
    padding-left: 8px; border-left: 2px solid #38bdf8;
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
  }
  .drawer.drawer-gold .sec-head { color: #fbbf24; border-left-color: #fbbf24; }

  /* Inline SVG Chart Container inside Detail Drawer */
  .chart-wrap {
    background: rgba(9, 14, 26, 0.92);
    border: 1px solid rgba(148, 163, 184, 0.20);
    border-radius: 9px; padding: 10px 10px 8px 10px;
  }
  .drawer.drawer-gold .chart-wrap {
    border-color: rgba(251, 191, 36, 0.32);
  }
  .chart-tabs { display: inline-flex; gap: 4px; }
  .chart-tab {
    font-size: 9.5px; font-weight: 700; letter-spacing: 0.03em; text-transform: none;
    padding: 2px 7px; border-radius: 5px; cursor: pointer;
    background: rgba(30, 41, 59, 0.85); color: #94a3b8;
    border: 1px solid rgba(148, 163, 184, 0.22);
  }
  .chart-tab.active {
    background: rgba(56, 189, 248, 0.20); color: #e0f2fe; border-color: #38bdf8;
  }
  .drawer.drawer-gold .chart-tab.active {
    background: rgba(251, 191, 36, 0.22); color: #fef08a; border-color: #fbbf24;
  }
  .chart-caption {
    font-size: 10px; color: #64748b; margin-top: 5px;
    font-family: var(--font-mono, monospace);
  }

  /* Structured 2-Column KPI Metrics Grid */
  .kpi-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 7px; }
  .m-card {
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid rgba(148, 163, 184, 0.20);
    border-radius: 8px; padding: 7px 9px;
    display: flex; flex-direction: column; gap: 2px;
  }
  .m-card.m-hi {
    background: rgba(14, 165, 233, 0.12);
    border-color: rgba(56, 189, 248, 0.45);
  }
  .drawer.drawer-gold .m-card.m-hi {
    background: linear-gradient(135deg, rgba(245,158,11,0.18), rgba(180,83,9,0.10));
    border-color: rgba(251, 191, 36, 0.55);
  }
  .m-lbl { font-size: 9.5px; text-transform: uppercase; letter-spacing: 0.04em; color: #94a3b8; font-weight: 700; }
  .m-val { font-size: 13px; font-weight: 800; font-family: var(--font-mono, ui-monospace, monospace); color: #f8fafc; word-break: break-word; }
  .m-card.m-hi .m-val { color: #67e8f9; }
  .drawer.drawer-gold .m-card.m-hi .m-val { color: #fde047; }

  /* Technical Metadata 2x2 Grid */
  .meta-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 6px; }
  .meta-item {
    background: rgba(30, 41, 59, 0.45); border: 1px solid rgba(148,163,184,0.14);
    border-radius: 7px; padding: 6px 8px;
  }
  .meta-k { font-size: 9.5px; text-transform: uppercase; color: #64748b; font-weight: 700; }
  .meta-v { font-size: 11.5px; color: #e2e8f0; font-weight: 600; margin-top: 1px; word-break: break-word; }

  .ins-text-box {
    background: rgba(15, 23, 42, 0.65); border: 1px solid rgba(148,163,184,0.16);
    border-radius: 8px; padding: 9px 11px; font-size: 12.2px; color: #e2e8f0; margin: 0; line-height: 1.48;
  }
  .ins-decision-box {
    background: rgba(16, 185, 129, 0.10); border: 1px solid rgba(45, 212, 191, 0.35);
    border-left: 3px solid #2dd4bf; border-radius: 8px; padding: 9px 11px;
    font-size: 12.2px; color: #ccfbf1; margin: 0; font-weight: 600;
  }
  .drawer.drawer-gold .ins-decision-box {
    background: rgba(245, 158, 11, 0.12); border-color: rgba(251, 191, 36, 0.42);
    border-left-color: #fbbf24; color: #fef3c7;
  }
  .ev-link {
    display: inline-block; font-family: var(--font-mono, monospace); font-size: 11px;
    color: #38bdf8; text-decoration: none; word-break: break-all;
    background: rgba(14,165,233,0.10); border: 1px solid rgba(56,189,248,0.28);
    padding: 6px 9px; border-radius: 7px; width: 100%;
  }
  .ev-link:hover { background: rgba(14,165,233,0.20); text-decoration: underline; }

  .drawer-footer {
    padding: 10px 16px; background: rgba(15,23,42,0.92);
    border-top: 1px solid rgba(148,163,184,0.18);
    display: flex; flex-wrap: wrap; gap: 6px;
  }
  .drawer-footer .btn { background: #1e293b; color: #f1f5f9; border-color: #334155; }
  .drawer-footer .btn:hover { background: #334155; border-color: #38bdf8; }
  .drawer-footer .btn-primary { background: linear-gradient(135deg, #0284c7, #2563eb); border-color: transparent; }

  /* Modal & Toast */
  .modal-backdrop { display: none; position: fixed; inset: 0; background: rgba(2, 6, 23, 0.72); backdrop-filter: blur(4px); align-items: center; justify-content: center; z-index: 50; }
  .modal-backdrop.open { display: flex; }
  .modal {
    width: min(500px, 92vw); background: #0f172a; color: #f1f5f9;
    border: 1px solid rgba(56,189,248,0.35); border-radius: 12px;
    padding: 18px; display: flex; flex-direction: column; gap: 9px;
  }
  .modal h3 { margin: 0; font-size: 15px; color: #f8fafc; }
  .field { display: flex; flex-direction: column; gap: 3px; }
  .field label { font-size: 11px; font-weight: 600; color: #94a3b8; }
  .field input, .field select, .field textarea {
    padding: 6px 8px; border-radius: 6px; border: 1px solid #334155;
    background: #060a14; color: #f1f5f9; font-family: inherit; font-size: 12px;
  }
  .toast {
    display: none; position: fixed; right: 16px; bottom: 16px;
    background: linear-gradient(135deg, #0284c7, #2563eb); color: #ffffff;
    padding: 8px 13px; border-radius: 8px; font-size: 12px; font-weight: 700; z-index: 60;
    box-shadow: 0 4px 16px rgba(0,0,0,0.4);
  }
  .toast.show { display: block; }
</style>
</head>
<body>
<div class="workspace">
  <div class="kpi-strip" id="kpiStrip"></div>

  <div class="toolbar">
    <button class="btn btn-active" id="btnGroupApproach" title="Agrupar por Enfoque Científico">Por Enfoque</button>
    <button class="btn" id="btnGroupChrono" title="Agrupar por Fases Cronológicas">Por Cronología</button>
    <span class="sep"></span>
    <button class="btn btn-active" id="btnViewMap">Mapa Mental</button>
    <button class="btn" id="btnViewTable">Tabla</button>
    <span class="sep"></span>
    <button class="btn" id="btnHideArchived">Ocultar antiguo / descartado</button>
    <button class="btn" id="btnIsolateFilter" title="Al filtrar por categoría, elimina las demás ramas y expande solo las filtradas">Aislar filtro: OFF</button>
    <button class="btn btn-flow-on" id="btnToggleFlow" title="Activar/pausar flujo de energía">Flujo: ON</button>
    <select class="select-input" id="focusBranch" title="Enfocar rama"></select>
    <span class="sep"></span>
    <button class="btn" id="btnDepth1">N1</button>
    <button class="btn btn-active" id="btnDepth2">N2</button>
    <button class="btn" id="btnDepth3">N3</button>
    <button class="btn" id="btnDepthAll">Todo</button>
    <span class="sep"></span>
    <div class="search-wrap">
      <input type="text" class="search-input" id="searchBox" placeholder="Buscar (/): ID, fecha, %...">
      <span class="match-badge" id="matchBadge"></span>
      <button class="btn" id="btnNextMatch" style="display:none;">Ir →</button>
    </div>
    <span class="sep"></span>
    <button class="btn btn-primary" id="btnAddBranch">+ Ramificar</button>
    <button class="btn" id="btnExportSvg">SVG</button>
    <button class="btn" id="btnExportJson">JSON</button>
    <button class="btn" id="btnExportCsv">CSV</button>
  </div>

  <div class="subbar">
    <div class="filters" id="statusFilters"></div>
    <div class="breadcrumbs" id="breadcrumbs"></div>
  </div>

  <div class="stage">
    <div class="canvas-wrap" id="canvasWrap">
      <svg id="mindmap" xmlns="http://www.w3.org/2000/svg"></svg>
      <div class="canvas-hint">Dorado = Nuestro Modelo Campeón · Arrastra para mover · Pulsa "Detalle ↗" para ver métricas y gráficas comparativas</div>
      <div class="zoom-controls">
        <button class="btn" id="zOut" title="Alejar (-)">−</button>
        <span class="zoom-pct" id="zPct">85%</span>
        <button class="btn" id="zIn" title="Acercar (+)">+</button>
        <button class="btn" id="zReset" title="100%">1:1</button>
        <button class="btn" id="zFit" title="Ajustar vista (F)">Ajustar</button>
        <button class="btn" id="zCenter" title="Centrar nodo seleccionado">Centrar</button>
      </div>
    </div>

    <div class="table-wrap" id="tableWrap">
      <table class="exp-table">
        <thead>
          <tr>
            <th data-sort="date">Fecha ↕</th>
            <th data-sort="id">ID ↕</th>
            <th data-sort="pillar">Enfoque ↕</th>
            <th data-sort="label">Experimento / Grupo ↕</th>
            <th data-sort="cat4">Estado ↕</th>
            <th>Resultados Numéricos</th>
            <th>Acción</th>
          </tr>
        </thead>
        <tbody id="tableBody"></tbody>
      </table>
    </div>

    <aside class="drawer" id="detailDrawer">
      <div class="drawer-header">
        <div class="drawer-top">
          <div class="drawer-badges">
            <span class="ins-badge" id="insBadge">VIGENTE</span>
            <span class="gold-crown-pill" id="insGoldPill">NUESTRO CAMPEÓN</span>
            <span class="date-pill" id="insDate">2026-12-14</span>
          </div>
          <button class="drawer-close" id="btnCloseDrawer" title="Cerrar (Esc)">✕</button>
        </div>
        <h2 class="ins-title" id="insTitle">LTD-Attack</h2>
        <p class="ins-path" id="insPath"></p>
      </div>

      <div class="drawer-body">
        <div>
          <div class="sec-head"><span>Resultados y Métricas Verificadas</span></div>
          <div class="kpi-grid" id="insMetricsGrid"></div>
        </div>

        <div id="insChartSection" style="display:none;">
          <div class="sec-head">
            <span id="insChartTitle">Visualización de Métricas</span>
            <div class="chart-tabs" id="insChartTabs"></div>
          </div>
          <div class="chart-wrap">
            <svg id="insChartSvg" width="100%" xmlns="http://www.w3.org/2000/svg"></svg>
            <div class="chart-caption" id="insChartCaption"></div>
          </div>
        </div>

        <div>
          <div class="sec-head"><span>Ficha Técnica del Experimento</span></div>
          <div class="meta-grid" id="insMetaGrid"></div>
        </div>

        <div>
          <div class="sec-head"><span>Hipótesis / Pregunta Científica</span></div>
          <p class="ins-text-box" id="insHyp"></p>
        </div>

        <div>
          <div class="sec-head"><span>Método y Arquitectura</span></div>
          <p class="ins-text-box" id="insMethod"></p>
        </div>

        <div>
          <div class="sec-head"><span>Decisión y Hallazgo Científico</span></div>
          <p class="ins-decision-box" id="insDec"></p>
        </div>

        <div>
          <div class="sec-head"><span>Evidencia Verificable en GitHub</span></div>
          <a class="ev-link" id="insEvLink" href="#" target="_blank" rel="noopener"></a>
        </div>
      </div>

      <div class="drawer-footer">
        <button class="btn" id="btnFocusHere">Enfocar sub-árbol</button>
        <button class="btn" id="btnEditNode">Editar</button>
        <button class="btn btn-primary" id="btnAddChild">+ Sub-rama</button>
      </div>
    </aside>
  </div>
</div>

<div class="modal-backdrop" id="modalBackdrop">
  <div class="modal">
    <h3 id="modalTitle">Nueva rama experimental</h3>
    <div class="field" id="parentField"><label>Rama padre</label><select id="mParent"></select></div>
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;">
      <div class="field"><label>ID del experimento</label><input id="mId" placeholder="ej. 16A"></div>
      <div class="field"><label>Fecha (real o est.)</label><input id="mDate" placeholder="2026-12-15"></div>
    </div>
    <div class="field"><label>Título</label><input id="mLabel" placeholder="ej. 16A · Nueva hipótesis"></div>
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;">
      <div class="field">
        <label>Estado (4 categorías)</label>
        <select id="mStatus">
          <option value="NEXT">Por Explorar</option>
          <option value="FINDING">Hallazgo / Explorado</option>
          <option value="CHAMPION">Vigente / Campeón</option>
          <option value="ARCHIVED">Antiguo / Descartado</option>
        </select>
      </div>
      <div class="field">
        <label>¿Nuestro Modelo Campeón? (Dorado)</label>
        <select id="mGold">
          <option value="false">No (color de estado)</option>
          <option value="true">★ Sí (Tarjeta Dorada)</option>
        </select>
      </div>
    </div>
    <div class="field"><label>Hipótesis / Pregunta</label><textarea id="mHyp" rows="2"></textarea></div>
    <div class="field"><label>Métricas / Resultados (separa con |)</label><input id="mMetrics" placeholder="09B: 97.6% | Future-B: 50.8% | Top-5: 82.0%"></div>
    <div class="field"><label>Decisión</label><input id="mDec" placeholder="Pendiente de gate"></div>
    <div style="display:flex;justify-content:flex-end;gap:8px;margin-top:4px;">
      <button class="btn" id="btnCancelModal">Cancelar</button>
      <button class="btn btn-primary" id="btnSaveModal">Guardar</button>
    </div>
  </div>
</div>

<div class="toast" id="toast">Listo</div>

<script>
const RAW_DATA = __TREE_JSON__;
const REPO_BASE = RAW_DATA.meta.repo_url || "https://github.com/a52290451/ltd-attack/blob/feature/macro-v2-historical-only/";

// Futuristic neon + metallic gold palette
const GOLD_STYLE = {
  stroke: "#fbbf24",
  edge: "#f59e0b",
  pulse: "#fef08a",
  metricText: "#fde047",
  metricBg: "rgba(251, 191, 36, 0.16)",
  metricBorder: "rgba(251, 191, 36, 0.45)",
  badgeBg: "rgba(251, 191, 36, 0.22)",
  badgeFg: "#fef08a",
  short: "★ NUESTRO CAMPEÓN"
};

const CAT4_META = {
  CHAMPION: { label: "Vigente / Referencia",  short: "VIGENTE",      color: "#22d3ee", pulse: "#a5f3fc", bg: "rgba(34,211,238,0.16)", fg: "#67e8f9", cardFill: "#0d1b2e" },
  FINDING:  { label: "Hallazgo / Explorado",  short: "HALLAZGO",     color: "#2dd4bf", pulse: "#99f6e4", bg: "rgba(45,212,191,0.15)", fg: "#5eead4", cardFill: "#0c1f24" },
  ARCHIVED: { label: "Antiguo / Descartado",  short: "DESCARTADO",   color: "#64748b", pulse: "#94a3b8", bg: "rgba(100,116,139,0.18)", fg: "#94a3b8", cardFill: "#111827" },
  NEXT:     { label: "Por Explorar",          short: "POR EXPLORAR", color: "#a78bfa", pulse: "#ddd6fe", bg: "rgba(167,139,250,0.16)", fg: "#c4b5fd", cardFill: "#17142b" }
};

function toCat4(rawStatus, id) {
  if (rawStatus === "CHAMPION" || rawStatus === "FINDING" || rawStatus === "ARCHIVED" || rawStatus === "NEXT") return rawStatus;
  if (id === "NEXT-VARIANT-XGB") return "CHAMPION";
  if (rawStatus === "FROZEN" || rawStatus === "PROMOTED") return "CHAMPION";
  if (rawStatus === "RETAINED" || rawStatus === "DIAGNOSTIC") return "FINDING";
  if (rawStatus === "REJECTED" || rawStatus === "EXCLUDED" || rawStatus === "LEGACY") return "ARCHIVED";
  return "NEXT";
}

const chronoNodes = JSON.parse(JSON.stringify(RAW_DATA.nodes)).map(n => {
  n.cat4 = toCat4(n.status, n.id);
  n.own_champion = Boolean(n.own_champion);
  return n;
});

function buildApproachTree(srcNodes) {
  const byId = Object.fromEntries(srcNodes.map(n => [n.id, n]));
  const root = { ...byId["LTD-ATTACK"], pillar: "ROOT", parent_id: null, own_champion: true };

  const pillars = [
    {
      id: "P-MICRO", parent_id: "LTD-ATTACK", pillar: "MICRO", phase: "ENFOQUE MICRO",
      date: "2026-08 → 10-12", label: "1. Enfoque MICRO (Secuencia)",
      subtitle: "09B 95.00% · Fut 43.12% · Top-5 72.39%",
      headline_metric: "09B 95.00% · Fut 43.12% · Top-5 72.39%",
      cat4: "CHAMPION", status: "CHAMPION", own_champion: true,
      hypothesis: "Modelar la dinámica paquete a paquete dentro de una visita individual (dirección y tamaño).",
      method: "CNN+Transformer sobre 3,000 posiciones + controles de ensemble temporal (U3 vs T3).",
      control: "7 SOTA & U3", data_policy: "Historical DEV-only",
      metrics: "09B: 95.00% | Future-B: 43.12% | Top-5: 72.39% | MRR: 56.15",
      metrics_grid: [
        { label: "Internal 09B Acc / F1", value: "95.00% / 94.82%", highlight: true },
        { label: "Future-B Acc / F1", value: "43.12% / 44.14%", highlight: true },
        { label: "Future-B Top-5 / MRR", value: "72.39% / 56.15", highlight: false },
        { label: "Campeón Micro", value: "08B · MICRO-FINAL", highlight: true }
      ],
      decision: "MICRO-FINAL (08B) es el campeón Micro vigente; 13B descartó temporalidad vs U3.",
      evidence: "docs/evidence/MICRO-TEMPORAL-V1/08B_manifest.json"
    },
    {
      id: "P-MACRO", parent_id: "LTD-ATTACK", pillar: "MACRO", phase: "ENFOQUE MACRO",
      date: "2026-09 → 10-03", label: "2. Enfoque MACRO (Features + Historia)",
      subtitle: "BASE-XGB 82.48%/23.33% · LTD 84.07%/22.30%",
      headline_metric: "XGB 82.48% / 23.33% · LTD 84.07% / 22.30%",
      cat4: "CHAMPION", status: "CHAMPION", own_champion: true,
      hypothesis: "Combinar ingeniería de características Historical-only (D/T/P) con contexto histórico por sitio.",
      method: "MACRO-V2-BASE-128 + XGBoost + LTDPairScorer W=5 + batería de robustez Fase 11.",
      control: "All-311 / M0", data_policy: "Historical DEV-only",
      metrics: "BASE-XGB 09B 82.48% / Fut 23.33% | MACRO-FINAL 84.07% / 22.30% | 11L +0.579pp FAR",
      metrics_grid: [
        { label: "Features Congeladas", value: "BASE-128 (de 320)", highlight: true },
        { label: "BASE-XGB (09B / Fut)", value: "82.48% / 23.33%", highlight: true },
        { label: "MACRO-FINAL (09B / Fut)", value: "84.07% / 22.30%", highlight: false },
        { label: "Robustez 11L (FAR)", value: "+0.579 pp (PASS)", highlight: true }
      ],
      decision: "XGBoost sobre BASE-128 es el pilar dominante de robustez Macro (confirmado en 10C).",
      evidence: "configs/features/MACRO-V2-BASE-128.txt"
    },
    {
      id: "P-HYBRID", parent_id: "LTD-ATTACK", pillar: "HYBRID", phase: "ENFOQUE HYBRID",
      date: "2026-09 → 12-14", label: "3. Enfoque HYBRID (Micro + Macro)",
      subtitle: "LTD-Hyb 49.45% · ★ Micro+XGB 49.83%",
      headline_metric: "LTD-Hyb 49.45% · ★ Micro+XGB 49.83%",
      cat4: "CHAMPION", status: "CHAMPION", own_champion: true,
      hypothesis: "Integrar representaciones secuenciales (Micro) y tabulares/longitudinales (Macro) sin adaptación.",
      method: "Fusión geométrica congelada seleccionada en Historical DEV (0.45/0.55 y 50/50).",
      control: "7 SOTA adaptados", data_policy: "Frozen 09B & Future-B",
      metrics: "LTD-Hybrid: 97.44% / 49.45% | Micro+XGB 50/50: 97.10% / 49.83% (Top-5 81.04%)",
      metrics_grid: [
        { label: "LTD-Hybrid (09B / Fut)", value: "97.44% / 49.45%", highlight: true },
        { label: "Micro+XGB 50/50 (09B / Fut)", value: "97.10% / 49.83%", highlight: true },
        { label: "Δ Fut vs Mejor SOTA", value: "+4.90 pp / +5.28 pp", highlight: true },
        { label: "Plugin +XGB (16 pares)", value: "16 / 16 Holm-16", highlight: true }
      ],
      decision: "Dos campeones auditados: LTD-Hybrid (artículo principal) y Variante Micro+XGB 50/50 (sin banco histórico).",
      evidence: "paper/approved_sections/consolidated_01_11_20261208.md"
    },
    {
      id: "P-SOTA", parent_id: "LTD-ATTACK", pillar: "SOTA", phase: "SOTA-2026",
      date: "2026-11-02 → 12-14", label: "4. Benchmark SOTA (7 Baselines Zeus)",
      subtitle: "RoFiRe 94.21% (09B) · Var-CNN 44.55% (Fut)",
      headline_metric: "RoFiRe 94.21% (09B) · Var-CNN 44.55% (Fut)",
      cat4: "CHAMPION", status: "CHAMPION", own_champion: false,
      hypothesis: "Comparar contra 7 baselines SOTA de código de autor bajo protocolo cronológico compartido.",
      method: "65 clases, DEV-only, evaluación congelada 09B/Future-B en Zeus + Holm-14 / Holm-168.",
      control: "LTD-Hybrid & Micro+XGB", data_policy: "Frozen 09B & Future-B",
      metrics: "Mejor 09B: RoFiRe 94.21% | Mejor Fut: Var-CNN 44.55% | 14/14 Holm-14 exacto",
      metrics_grid: [
        { label: "Mejor SOTA 09B", value: "RoFiRe 94.21%", highlight: true },
        { label: "Mejor SOTA Future-B", value: "Var-CNN 44.55%", highlight: true },
        { label: "Holm-14 Exacto", value: "14 / 14 (p < 0.05)", highlight: true },
        { label: "Mejora con +XGB-BASE128", value: "16 / 16 (p <= 0.0078)", highlight: true }
      ],
      decision: "Benchmark cerrado y verificado bit a bit con SHA-256 (Suplementos S1/S2 en PR #3).",
      evidence: "paper/supplements/README.md"
    },
    {
      id: "P-NEXT", parent_id: "LTD-ATTACK", pillar: "FUTURO", phase: "PENDIENTE",
      date: "2026-12 → 2027", label: "5. Pendientes y Futuras Ramas",
      subtitle: "Sec 10 · BibTeX · 7 Figs · Zeus · Fase 16",
      headline_metric: "Sec 10 · BibTeX 5/31 · Zeus / 100%",
      cat4: "NEXT", status: "NEXT", own_champion: false,
      hypothesis: "Completar publicación camera-ready y habilitar futuras líneas experimentales.",
      method: "Gobernanza persistente en docs/governance/.",
      control: "Checklist editorial", data_policy: "Vivo",
      metrics: "PR #1-#6 fusionados | P0: Sec 10, BibTeX (31 citas), disco Zeus",
      metrics_grid: [
        { label: "PRs Fusionados", value: "6 / 6 (PR #1–#6)", highlight: true },
        { label: "Secciones Bloqueadas", value: "10 / 11 (falta Sec 10)", highlight: false },
        { label: "BibTeX Actual", value: "5 / 31+ citas", highlight: false },
        { label: "Zeus Disco /", value: "100% (1.4 GB libres)", highlight: true }
      ],
      decision: "Hoja de ruta viva y trazable en GitHub.",
      evidence: "docs/governance/TASK_MATRIX.md"
    }
  ];

  const sgParentMap = {
    "SG-LEG-MICRO":  ["P-MICRO", "MICRO"],
    "SG-HYB-MICRO":  ["P-MICRO", "MICRO"],
    "SG-M2-DATA":    ["P-MACRO", "MACRO"],
    "SG-M2-FE":      ["P-MACRO", "MACRO"],
    "SG-M2-BASE":    ["P-MACRO", "MACRO"],
    "SG-LTD-PROTO":  ["P-MACRO", "MACRO"],
    "SG-LTD-ENC":    ["P-MACRO", "MACRO"],
    "SG-LTD-REF":    ["P-MACRO", "MACRO"],
    "SG-P11-REP":    ["P-MACRO", "MACRO"],
    "SG-P11-MEM":    ["P-MACRO", "MACRO"],
    "SG-P11-ENS":    ["P-MACRO", "MACRO"],
    "SG-LEG-HYB":    ["P-HYBRID", "HYBRID"],
    "SG-REP-AUDIT":  ["P-HYBRID", "HYBRID"],
    "SG-HYB-FUSION": ["P-HYBRID", "HYBRID"],
    "SG-HYB-REF":    ["P-HYBRID", "HYBRID"],
    "SG-HOLD-INT":   ["P-HYBRID", "HYBRID"],
    "SG-HOLD-FUT":   ["P-HYBRID", "HYBRID"],
    "SG-P12-13":     ["P-HYBRID", "HYBRID"],
    "SG-P14-GAP":    ["P-HYBRID", "HYBRID"],
    "SG-P15-FUS":    ["P-HYBRID", "HYBRID"],
    "SG-SOTA-TOP":   ["P-SOTA", "SOTA"],
    "SG-SOTA-REP":   ["P-SOTA", "SOTA"],
    "SG-SOTA-STAT":  ["P-SOTA", "SOTA"],
    "SG-SOTA-EXCL":  ["P-SOTA", "SOTA"],
    "SG-NEXT-EDIT":  ["P-NEXT", "FUTURO"],
    "SG-NEXT-INFRA": ["P-NEXT", "FUTURO"],
    "SG-NEXT-SCI":   ["P-NEXT", "FUTURO"]
  };

  const out = [root, ...pillars];
  srcNodes.forEach(n => {
    if (n.id === "LTD-ATTACK" || n.id.startsWith("G-")) return;
    const copy = { ...n };
    if (sgParentMap[n.id]) {
      copy.parent_id = sgParentMap[n.id][0];
      copy.pillar = sgParentMap[n.id][1];
    } else if (n.id === "MACRO-FINAL") {
      copy.parent_id = "P-MACRO"; copy.pillar = "MACRO";
    } else if (n.id === "HYBRID-FINAL" || n.id === "NEXT-VARIANT-XGB") {
      copy.parent_id = "P-HYBRID"; copy.pillar = "HYBRID";
    } else if (n.id === "13A" || n.id === "13B") {
      copy.parent_id = "SG-HYB-MICRO"; copy.pillar = "MICRO";
    } else {
      const parentMap = sgParentMap[n.parent_id];
      copy.pillar = parentMap ? parentMap[1] : "GENERAL";
    }
    out.push(copy);
  });
  return out;
}

let groupMode = "approach";
let nodes = buildApproachTree(chronoNodes);
let collapsed = new Set();
let hideArchived = false;
let isolateFilter = false;
let flowEnabled = true;
let focusRootId = "LTD-ATTACK";
let selectedId = "LTD-ATTACK";
let activeFilter = "ALL"; // ALL | GOLD | CHAMPION | FINDING | ARCHIVED | NEXT
let searchQuery = "";
let searchMatches = [];
let searchIdx = 0;
let viewMode = "map";
let modalMode = "add";
let tableSort = { key: "date", asc: true };

let view = { x: 24, y: 20, scale: 0.78 };
let dragging = false;
let dragStart = { x: 0, y: 0 };

const svg = document.getElementById("mindmap");
const wrap = document.getElementById("canvasWrap");
const tableWrap = document.getElementById("tableWrap");
const drawer = document.getElementById("detailDrawer");

function syncStandaloneHeight() {
  try {
    if (window.self === window.top) {
      const topUsed = wrap.getBoundingClientRect().top;
      const h = Math.max(560, window.innerHeight - topUsed - 14);
      wrap.style.height = h + "px";
      tableWrap.style.height = h + "px";
    }
  } catch {}
}
window.addEventListener("resize", syncStandaloneHeight);

function getNode(id) { return nodes.find(n => n.id === id); }
function isVisibleByArchive(n) { return !hideArchived || n.cat4 !== "ARCHIVED" || n.id === focusRootId; }

// When isolateFilter is ON and a filter is active, keep ONLY matching nodes + their ancestor path
function computeIsolatedKeepSet() {
  if (!isolateFilter || (activeFilter === "ALL" && !searchQuery)) return null;
  const keep = new Set([focusRootId]);
  nodes.forEach(n => {
    if (matchesFilter(n)) {
      getPath(n.id).forEach(p => keep.add(p.id));
    }
  });
  return keep;
}

function getChildren(id, keepSet = null) {
  return nodes.filter(n => n.parent_id === id && isVisibleByArchive(n) && (!keepSet || keepSet.has(n.id)));
}

function applyFilterSelection(nextFilter) {
  activeFilter = activeFilter === nextFilter ? "ALL" : nextFilter;
  if (isolateFilter && activeFilter !== "ALL") {
    // Auto-expand every ancestor of matching nodes so the isolated view is immediately expanded!
    collapsed.clear();
  }
  buildFilters();
  renderAll();
  if (isolateFilter && viewMode === "map") setTimeout(fitView, 35);
}
function getDepth(id) {
  let d = 0, cur = getNode(id);
  while (cur && cur.parent_id) { d++; cur = getNode(cur.parent_id); if (d > 10) break; }
  return d;
}
function getPath(id) {
  const arr = [];
  let cur = getNode(id), guard = 0;
  while (cur && guard < 12) { arr.unshift(cur); cur = cur.parent_id ? getNode(cur.parent_id) : null; guard++; }
  return arr;
}
function getSubtreeIds(rootId) {
  const res = new Set();
  (function walk(id){ res.add(id); getChildren(id).forEach(c => walk(c.id)); })(rootId);
  return res;
}

function setDepthLimit(maxDepth) {
  collapsed.clear();
  nodes.forEach(n => {
    if (getChildren(n.id).length && getDepth(n.id) >= maxDepth) collapsed.add(n.id);
  });
  ["btnDepth1","btnDepth2","btnDepth3","btnDepthAll"].forEach(b => document.getElementById(b).classList.remove("btn-active"));
  document.getElementById(maxDepth === 1 ? "btnDepth1" : maxDepth === 2 ? "btnDepth2" : maxDepth === 3 ? "btnDepth3" : "btnDepthAll").classList.add("btn-active");
  renderAll();
  setTimeout(fitView, 30);
}

function buildKpis() {
  const leaf = nodes.filter(n => n.parent_id !== null && !n.id.startsWith("P-") && !n.id.startsWith("G-") && !n.id.startsWith("SG-"));
  const items = [
    { num: leaf.filter(n => n.own_champion).length, lbl: "★ Nuestro Campeón (Dorado)", color: "#f59e0b", filter: "GOLD", gold: true },
    { num: leaf.length, lbl: "Total Experimentos", color: "#38bdf8", filter: "ALL" },
    { num: leaf.filter(n => n.cat4 === "CHAMPION").length, lbl: "Vigentes / SOTA Ref.", color: "#06b6d4", filter: "CHAMPION" },
    { num: leaf.filter(n => n.cat4 === "FINDING").length,  lbl: "Hallazgos / Explorados", color: "#14b8a6", filter: "FINDING" },
    { num: leaf.filter(n => n.cat4 === "ARCHIVED").length, lbl: "Antiguos / Descartados", color: "#64748b", filter: "ARCHIVED" },
    { num: leaf.filter(n => n.cat4 === "NEXT").length,     lbl: "Por Explorar", color: "#8b5cf6", filter: "NEXT" }
  ];
  const el = document.getElementById("kpiStrip");
  el.innerHTML = "";
  items.forEach(it => {
    const d = document.createElement("div");
    d.className = "kpi" + (it.gold ? " kpi-gold" : "");
    d.innerHTML = `<div class="kpi-num" style="color:${it.color}">${it.num}</div><div class="kpi-lbl">${it.lbl}</div>`;
    d.onclick = () => applyFilterSelection(it.filter);
    el.appendChild(d);
  });
}

function buildFocusDropdown() {
  const sel = document.getElementById("focusBranch");
  sel.innerHTML = "";
  const top = [nodes[0], ...nodes.filter(n => n.parent_id === "LTD-ATTACK"), ...nodes.filter(n => n.id.startsWith("SG-"))];
  top.forEach(n => {
    const opt = document.createElement("option");
    opt.value = n.id;
    opt.textContent = n.id === "LTD-ATTACK" ? "Árbol completo" : (n.id.startsWith("SG-") ? "   ↳ " + n.label : n.label);
    if (n.id === focusRootId) opt.selected = true;
    sel.appendChild(opt);
  });
}

function buildFilters() {
  const container = document.getElementById("statusFilters");
  container.innerHTML = "";
  const vis = nodes.filter(isVisibleByArchive);

  const mkChip = (key, html, extraClass = "") => {
    const chip = document.createElement("div");
    chip.className = "chip " + extraClass + (activeFilter === key ? " active" : "");
    chip.innerHTML = html;
    chip.onclick = () => applyFilterSelection(key);
    container.appendChild(chip);
  };

  mkChip("ALL", `Todos (${vis.length})`);
  mkChip("GOLD", `<span class="dot" style="background:#fbbf24;box-shadow:0 0 6px #fbbf24;"></span>★ Nuestro Campeón (${vis.filter(n => n.own_champion).length})`, "chip-gold");

  Object.entries(CAT4_META).forEach(([key, meta]) => {
    const count = vis.filter(n => n.cat4 === key).length;
    mkChip(key, `<span class="dot" style="background:${meta.color}"></span>${meta.label} (${count})`);
  });
}

function renderBreadcrumbs() {
  const bc = document.getElementById("breadcrumbs");
  bc.innerHTML = "";
  const path = getPath(selectedId);
  path.forEach((p, idx) => {
    const sp = document.createElement("span");
    sp.className = "crumb";
    sp.textContent = p.label.length > 28 ? p.label.slice(0, 27) + "…" : p.label;
    sp.onclick = () => {
      selectedId = p.id;
      if (idx === 0) focusRootId = "LTD-ATTACK";
      collapsed.delete(p.id);
      buildFocusDropdown(); renderAll(); centerOnNode(p.id);
    };
    bc.appendChild(sp);
    if (idx < path.length - 1) { const sep = document.createElement("span"); sep.textContent = "›"; bc.appendChild(sep); }
  });
}

function matchesFilter(node) {
  if (!isVisibleByArchive(node)) return false;
  if (activeFilter === "GOLD" && !node.own_champion) return false;
  if (activeFilter !== "ALL" && activeFilter !== "GOLD" && node.cat4 !== activeFilter) return false;
  if (!searchQuery) return true;
  const hay = (node.id + " " + (node.date||"") + " " + (node.pillar||"") + " " + node.label + " " + (node.headline_metric||"") + " " + node.metrics + " " + node.hypothesis).toLowerCase();
  return hay.includes(searchQuery.toLowerCase());
}

function computeLayout() {
  const NODE_W = 308, NODE_H = 88, H_GAP = 78, V_GAP = 16;
  const visibleNodes = [], edges = [];
  const keepSet = computeIsolatedKeepSet();
  function measure(id, depth) {
    const node = getNode(id);
    if (!node) return { height: NODE_H, children: [] };
    const kids = (collapsed.has(id) && id !== focusRootId && !keepSet) ? [] : getChildren(id, keepSet);
    if (!kids.length) return { node, depth, height: NODE_H, children: [] };
    const sub = kids.map(k => measure(k.id, depth + 1));
    const totalH = sub.reduce((a, s) => a + s.height, 0) + V_GAP * (sub.length - 1);
    return { node, depth, height: Math.max(NODE_H, totalH), children: sub };
  }
  function place(tree, x, yTop) {
    const yCenter = yTop + tree.height / 2;
    const pos = { node: tree.node, x, y: yCenter - NODE_H / 2, w: NODE_W, h: NODE_H, depth: tree.depth };
    visibleNodes.push(pos);
    let curY = yTop;
    tree.children.forEach(ch => {
      const chPos = place(ch, x + NODE_W + H_GAP, curY);
      edges.push({ from: pos, to: chPos });
      curY += ch.height + V_GAP;
    });
    return pos;
  }
  const rootTree = measure(focusRootId, 0);
  if (rootTree.node) place(rootTree, 26, 36);
  return { visibleNodes, edges, keepSet };
}

function createSvgDefs() {
  const defs = document.createElementNS("http://www.w3.org/2000/svg", "defs");
  defs.innerHTML = `
    <pattern id="dotGrid" width="24" height="24" patternUnits="userSpaceOnUse">
      <circle cx="2" cy="2" r="1" fill="rgba(148,163,184,0.16)" />
    </pattern>
    <clipPath id="cardInnerClip">
      <rect x="0.75" y="0.75" width="306.5" height="86.5" rx="9.5" ry="9.5"/>
    </clipPath>
    <linearGradient id="goldRootGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#b45309"/>
      <stop offset="50%" stop-color="#d97706"/>
      <stop offset="100%" stop-color="#f59e0b"/>
    </linearGradient>
    <linearGradient id="goldCardGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#452b05"/>
      <stop offset="55%" stop-color="#2a1a04"/>
      <stop offset="100%" stop-color="#1c1103"/>
    </linearGradient>
    <linearGradient id="goldBarGrad" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#fde047"/>
      <stop offset="100%" stop-color="#d97706"/>
    </linearGradient>
    <filter id="glowGold" x="-20%" y="-20%" width="140%" height="140%">
      <feDropShadow dx="0" dy="0" stdDeviation="4.5" flood-color="#fbbf24" flood-opacity="0.42"/>
    </filter>
    <filter id="glowCyan" x="-20%" y="-20%" width="140%" height="140%">
      <feDropShadow dx="0" dy="0" stdDeviation="3.5" flood-color="#22d3ee" flood-opacity="0.35"/>
    </filter>
  `;
  return defs;
}

function renderMap() {
  document.getElementById("zPct").textContent = Math.round(view.scale * 100) + "%";
  wrap.classList.toggle("flow-paused", !flowEnabled);
  const { visibleNodes, edges, keepSet } = computeLayout();
  svg.innerHTML = "";
  svg.appendChild(createSvgDefs());

  // Subtle futuristic dot-grid background
  const bg = document.createElementNS("http://www.w3.org/2000/svg", "rect");
  bg.setAttribute("width", "100%"); bg.setAttribute("height", "100%");
  bg.setAttribute("fill", "url(#dotGrid)");
  svg.appendChild(bg);

  const g = document.createElementNS("http://www.w3.org/2000/svg", "g");
  g.setAttribute("transform", `translate(${view.x},${view.y}) scale(${view.scale})`);
  svg.appendChild(g);

  // 1. Render base edges + animated energy-flow pulses
  edges.forEach(e => {
    const x1 = e.from.x + e.from.w, y1 = e.from.y + e.from.h / 2;
    const x2 = e.to.x, y2 = e.to.y + e.to.h / 2, mx = (x1 + x2) / 2;
    const dStr = `M ${x1} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${x2} ${y2}`;
    const isGold = Boolean(e.to.node.own_champion);
    const meta = CAT4_META[e.to.node.cat4] || CAT4_META.CHAMPION;
    const isMatch = matchesFilter(e.to.node);
    const isArch = e.to.node.cat4 === "ARCHIVED";

    const base = document.createElementNS("http://www.w3.org/2000/svg", "path");
    base.setAttribute("d", dStr);
    base.setAttribute("fill", "none");
    base.setAttribute("stroke", isGold ? GOLD_STYLE.edge : meta.color);
    base.setAttribute("stroke-width", isGold ? "2.8" : (isArch ? "1.3" : "1.9"));
    base.setAttribute("stroke-opacity", isMatch ? (isGold ? "0.78" : (isArch ? "0.35" : "0.48")) : "0.10");
    if (e.to.node.cat4 === "NEXT" || isArch) base.setAttribute("stroke-dasharray", "5,4");
    g.appendChild(base);

    // Animated energy pulse overlay on active (non-archived) visible branches
    if (isMatch && !isArch) {
      const pulse = document.createElementNS("http://www.w3.org/2000/svg", "path");
      pulse.setAttribute("d", dStr);
      pulse.setAttribute("fill", "none");
      pulse.setAttribute("stroke", isGold ? GOLD_STYLE.pulse : meta.pulse);
      pulse.setAttribute("stroke-width", isGold ? "2.6" : "1.8");
      pulse.setAttribute("stroke-linecap", "round");
      pulse.setAttribute("stroke-opacity", isGold ? "0.95" : "0.72");
      pulse.setAttribute("class", isGold ? "energy-edge-gold" : "energy-edge");
      if (isGold) pulse.setAttribute("filter", "url(#glowGold)");
      g.appendChild(pulse);
    }
  });

  // 2. Render futuristic cards with prominent numeric KPI bands & GOLD champion cards
  visibleNodes.forEach(item => {
    const n = item.node;
    const isGold = Boolean(n.own_champion);
    const meta = CAT4_META[n.cat4] || CAT4_META.CHAMPION;
    const match = matchesFilter(n);
    const isSel = n.id === selectedId;
    const kids = getChildren(n.id, keepSet);
    const isCol = collapsed.has(n.id) && n.id !== focusRootId && !keepSet;
    const isRoot = n.id === focusRootId;
    const isArch = n.cat4 === "ARCHIVED";

    const accentColor = isGold ? GOLD_STYLE.stroke : meta.color;
    const ng = document.createElementNS("http://www.w3.org/2000/svg", "g");
    ng.setAttribute("transform", `translate(${item.x},${item.y})`);
    ng.setAttribute("opacity", match ? (isArch ? "0.62" : "1") : "0.16");
    ng.style.cursor = "pointer";

    // Main Card Fill
    const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    rect.setAttribute("width", item.w); rect.setAttribute("height", item.h);
    rect.setAttribute("rx", isRoot ? "14" : "10");
    if (isRoot && isGold) rect.setAttribute("fill", "url(#goldRootGrad)");
    else if (isGold) rect.setAttribute("fill", "url(#goldCardGrad)");
    else rect.setAttribute("fill", meta.cardFill);
    if (isGold && match) rect.setAttribute("filter", "url(#glowGold)");
    else if (isSel) rect.setAttribute("filter", "url(#glowCyan)");
    ng.appendChild(rect);

    // Left vertical energy accent bar — clipped flush to card rounded interior!
    if (!isRoot) {
      const bar = document.createElementNS("http://www.w3.org/2000/svg", "rect");
      bar.setAttribute("x", "0"); bar.setAttribute("y", "0");
      bar.setAttribute("width", isGold ? "7" : "5.5"); bar.setAttribute("height", item.h);
      bar.setAttribute("fill", isGold ? "url(#goldBarGrad)" : meta.color);
      bar.setAttribute("clip-path", "url(#cardInnerClip)");
      ng.appendChild(bar);
    }

    // Crisp outer border on top so rounded corners wrap seamlessly over the left bar
    const borderRect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    borderRect.setAttribute("width", item.w); borderRect.setAttribute("height", item.h);
    borderRect.setAttribute("rx", isRoot ? "14" : "10");
    borderRect.setAttribute("fill", "none");
    borderRect.setAttribute("stroke", isSel ? "#ffffff" : accentColor);
    borderRect.setAttribute("stroke-width", isSel ? "2.6" : (isGold ? "1.9" : "1.25"));
    ng.appendChild(borderRect);

    // Row 1: Title
    const title = document.createElementNS("http://www.w3.org/2000/svg", "text");
    title.setAttribute("x", "14"); title.setAttribute("y", "21");
    title.setAttribute("font-size", isRoot ? "13.5" : "11.8");
    title.setAttribute("font-weight", "800");
    title.setAttribute("fill", isRoot ? "#1c1000" : (isGold ? "#fef9c3" : "#f1f5f9"));
    const cleanTitle = (isGold && !n.label.startsWith("★") ? "★ " : "") + n.label;
    title.textContent = cleanTitle.length > 37 ? cleanTitle.slice(0, 36) + "…" : cleanTitle;
    ng.appendChild(title);

    // Row 2: PROMINENT NUMERICAL KPI HIGHLIGHT STRIP (The visual star of every card!)
    const kpiBox = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    kpiBox.setAttribute("x", "13"); kpiBox.setAttribute("y", "29");
    kpiBox.setAttribute("width", String(item.w - 26)); kpiBox.setAttribute("height", "26");
    kpiBox.setAttribute("rx", "6");
    kpiBox.setAttribute("fill", isRoot ? "rgba(28,16,0,0.24)" : (isGold ? GOLD_STYLE.metricBg : meta.bg));
    kpiBox.setAttribute("stroke", isRoot ? "rgba(255,255,255,0.45)" : (isGold ? GOLD_STYLE.metricBorder : meta.color));
    kpiBox.setAttribute("stroke-width", isGold ? "1.1" : "0.7");
    ng.appendChild(kpiBox);

    const metricLine = document.createElementNS("http://www.w3.org/2000/svg", "text");
    metricLine.setAttribute("x", "20"); metricLine.setAttribute("y", "46");
    metricLine.setAttribute("font-size", "11.2");
    metricLine.setAttribute("font-weight", "800");
    metricLine.setAttribute("font-family", "ui-monospace, SFMono-Regular, Menlo, monospace");
    metricLine.setAttribute("fill", isRoot ? "#ffffff" : (isGold ? GOLD_STYLE.metricText : meta.fg));
    const mTxt = n.headline_metric || n.subtitle || n.metrics || "—";
    metricLine.textContent = mTxt.length > 38 ? mTxt.slice(0, 37) + "…" : mTxt;
    ng.appendChild(metricLine);

    // Row 3: Date + Status badge (left) and "Detalle ↗" button (right)
    const metaTxt = document.createElementNS("http://www.w3.org/2000/svg", "text");
    metaTxt.setAttribute("x", "14"); metaTxt.setAttribute("y", "75");
    metaTxt.setAttribute("font-size", "9.5"); metaTxt.setAttribute("font-weight", "700");
    metaTxt.setAttribute("fill", isRoot ? "#451a03" : (isGold ? "#fcd34d" : "#94a3b8"));
    const tagShort = isGold ? GOLD_STYLE.short : meta.short;
    metaTxt.textContent = `${n.date || "—"} · ${tagShort}`;
    ng.appendChild(metaTxt);

    const detG = document.createElementNS("http://www.w3.org/2000/svg", "g");
    detG.setAttribute("transform", `translate(${item.w - (kids.length && !isRoot ? 82 : 70)}, 61)`);
    detG.style.cursor = "pointer";
    const detBg = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    detBg.setAttribute("width", "62"); detBg.setAttribute("height", "20"); detBg.setAttribute("rx", "5");
    detBg.setAttribute("fill", isRoot ? "rgba(28,16,0,0.32)" : (isGold ? "rgba(251,191,36,0.22)" : "rgba(30,41,59,0.92)"));
    detBg.setAttribute("stroke", isRoot ? "#fef08a" : accentColor); detBg.setAttribute("stroke-width", "1");
    const detLbl = document.createElementNS("http://www.w3.org/2000/svg", "text");
    detLbl.setAttribute("x", "31"); detLbl.setAttribute("y", "13.5"); detLbl.setAttribute("text-anchor", "middle");
    detLbl.setAttribute("font-size", "9.5"); detLbl.setAttribute("font-weight", "800");
    detLbl.setAttribute("fill", isRoot ? "#ffffff" : (isGold ? "#fef08a" : "#e2e8f0"));
    detLbl.textContent = "Detalle ↗";
    detG.appendChild(detBg); detG.appendChild(detLbl);
    detG.onclick = ev => { ev.stopPropagation(); selectedId = n.id; openDetailDrawer(n.id); renderBreadcrumbs(); renderMap(); };
    ng.appendChild(detG);

    // Expand/Collapse circle on right edge
    if (kids.length > 0 && !isRoot) {
      const badgeG = document.createElementNS("http://www.w3.org/2000/svg", "g");
      badgeG.setAttribute("transform", `translate(${item.w}, ${item.h / 2})`);
      const c = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      c.setAttribute("r", "11.5");
      c.setAttribute("fill", isCol ? accentColor : "#0b1120");
      c.setAttribute("stroke", accentColor); c.setAttribute("stroke-width", "1.8");
      const t = document.createElementNS("http://www.w3.org/2000/svg", "text");
      t.setAttribute("text-anchor", "middle"); t.setAttribute("y", "3.5"); t.setAttribute("font-size", "9.5"); t.setAttribute("font-weight", "800");
      t.setAttribute("fill", isCol ? "#060a14" : accentColor); t.textContent = isCol ? ("+" + kids.length) : "−";
      badgeG.appendChild(c); badgeG.appendChild(t);
      badgeG.onclick = ev => { ev.stopPropagation(); if (collapsed.has(n.id)) collapsed.delete(n.id); else collapsed.add(n.id); renderMap(); };
      ng.appendChild(badgeG);
    }

    ng.onclick = ev => { ev.stopPropagation(); selectedId = n.id; renderBreadcrumbs(); if (drawer.classList.contains("open")) openDetailDrawer(n.id); renderMap(); };
    ng.ondblclick = ev => { ev.stopPropagation(); if (kids.length && !isRoot) { if (collapsed.has(n.id)) collapsed.delete(n.id); else collapsed.add(n.id); renderMap(); } else openDetailDrawer(n.id); };
    g.appendChild(ng);
  });
}

function renderTable() {
  const tbody = document.getElementById("tableBody");
  tbody.innerHTML = "";
  const allowed = getSubtreeIds(focusRootId);
  const rows = nodes.filter(n => allowed.has(n.id) && matchesFilter(n));
  rows.sort((a, b) => {
    const va = (a[tableSort.key] || "").toString().toLowerCase();
    const vb = (b[tableSort.key] || "").toString().toLowerCase();
    return tableSort.asc ? va.localeCompare(vb) : vb.localeCompare(va);
  });
  rows.forEach(n => {
    const meta = CAT4_META[n.cat4] || CAT4_META.CHAMPION;
    const isGold = Boolean(n.own_champion);
    const tr = document.createElement("tr");
    if (isGold) tr.classList.add("row-gold");
    if (n.id === selectedId) tr.classList.add("selected");
    const pillBg = isGold ? "rgba(245,158,11,0.25)" : meta.bg;
    const pillFg = isGold ? "#d97706" : meta.color;
    const pillTxt = isGold ? "★ Nuestro Campeón" : meta.label;
    tr.innerHTML = `
      <td style="white-space:nowrap;font-family:var(--font-mono,monospace);font-size:11px;">${n.date || "—"}</td>
      <td style="font-family:var(--font-mono,monospace);font-weight:800;white-space:nowrap;color:${isGold ? "#d97706" : "inherit"}">${n.id}</td>
      <td style="white-space:nowrap;color:var(--muted-foreground,#94a3b8);">${n.pillar || n.phase || ""}</td>
      <td><strong>${isGold ? "★ " : ""}${n.label}</strong></td>
      <td><span class="st-pill" style="background:${pillBg};color:${pillFg};border:1px solid ${pillFg}44;">${pillTxt}</span></td>
      <td style="font-family:var(--font-mono,monospace);font-size:11.5px;font-weight:700;">${n.headline_metric || n.metrics || ""}</td>
      <td><button class="btn" style="padding:2px 8px;font-size:10.5px;">Detalle ↗</button></td>
    `;
    tr.onclick = () => { selectedId = n.id; openDetailDrawer(n.id); renderBreadcrumbs(); renderTable(); };
    tbody.appendChild(tr);
  });
}

function parseClientMetrics(raw) {
  if (!raw) return [{ label: "Resultado", value: "—", highlight: false }];
  return raw.split(/[|;]+/).map(s => s.trim()).filter(Boolean).map((p, idx) => {
    if (p.includes(":")) {
      const i = p.indexOf(":");
      return { label: p.slice(0, i).trim(), value: p.slice(i + 1).trim(), highlight: idx < 2 };
    }
    return { label: "Métrica " + (idx + 1), value: p, highlight: idx === 0 };
  });
}

// Verified frozen benchmark leaderboard for comparative charts inside Detail Drawer
const BENCHMARK_FUT = [
  { id: "NEXT-VARIANT-XGB", name: "Micro+XGB 50/50", acc: 49.83, intAcc: 97.10, own: true },
  { id: "HYBRID-FINAL",     name: "LTD-Hybrid",      acc: 49.45, intAcc: 97.44, own: true },
  { id: "SOTA-VARCNN",      name: "Var-CNN (dir)",   acc: 44.55, intAcc: 91.37, own: false, xgbAcc: 48.45 },
  { id: "08B",              name: "LTD-Micro",       acc: 43.12, intAcc: 95.00, own: true },
  { id: "SOTA-ROFIRE",      name: "RoFiRe (10x)",    acc: 40.57, intAcc: 94.21, own: false, xgbAcc: 45.18 },
  { id: "SOTA-DF",          name: "DF",              acc: 39.23, intAcc: 93.65, own: false, xgbAcc: 44.11 },
  { id: "SOTA-NETCLR",      name: "NetCLR",          acc: 28.65, intAcc: 93.03, own: false, xgbAcc: 33.71 },
  { id: "SOTA-SWALLOW-V2",  name: "Swallow v2",      acc: 26.62, intAcc: 92.61, own: false, xgbAcc: 39.35 },
  { id: "BASE-XGB",         name: "XGB-BASE128",     acc: 23.33, intAcc: 82.48, own: true },
  { id: "MACRO-FINAL",      name: "LTD-Macro",       acc: 22.30, intAcc: 84.07, own: true },
  { id: "SOTA-TIKTOK",      name: "Tik-Tok",         acc: 17.68, intAcc: 93.99, own: false, xgbAcc: 25.64 },
  { id: "SOTA-WFCAT",       name: "WFCAT (IAT)",     acc: 3.72,  intAcc: 94.08, own: false, xgbAcc: 17.67 }
];

const BENCH_LINK_MAP = {
  "LTD-ATTACK": "HYBRID-FINAL", "P-HYBRID": "HYBRID-FINAL", "10B-A": "HYBRID-FINAL", "09B": "HYBRID-FINAL",
  "10C": "HYBRID-FINAL", "P-MICRO": "08B", "P-MACRO": "BASE-XGB", "P-SOTA": "SOTA-VARCNN",
  "G-HYBRID": "HYBRID-FINAL", "G-HOLDOUT": "HYBRID-FINAL", "G-SOTA": "SOTA-VARCNN"
};

let currentChartMode = "compare";

function extractNodeChartBars(n) {
  const pctBars = [];
  const deltaBars = [];
  const grid = (Array.isArray(n.metrics_grid) && n.metrics_grid.length) ? n.metrics_grid : parseClientMetrics(n.metrics || n.headline_metric);

  // Special rich paired view for SOTA baselines (shows 09B, Future-B, +XGB gain, Top-5)
  const benchHit = BENCHMARK_FUT.find(b => b.id === n.id && !b.own && b.xgbAcc);
  if (benchHit) {
    return {
      kind: "pct",
      caption: `Cohorte congelada Zeus · Base vs +XGB-BASE128 (50/50)`,
      bars: [
        { label: "09B Internal", val: benchHit.intAcc, color: "#38bdf8" },
        { label: "Future-B Base", val: benchHit.acc, color: "#22d3ee" },
        { label: "Future-B +XGB", val: benchHit.xgbAcc, color: "#fbbf24" },
        { label: "LTD-Hybrid (Ref)", val: 49.45, color: "#94a3b8", ref: true },
        { label: "Micro+XGB (Ref)", val: 49.83, color: "#f59e0b", ref: true }
      ]
    };
  }

  grid.forEach(item => {
    const valStr = String(item.value || "");
    const lbl = String(item.label || "");
    // Check A -> B transition (e.g. "76.74→79.46")
    const arrow = valStr.match(/(\d+(?:\.\d+)?)\s*(?:→|->)\s*(\d+(?:\.\d+)?)/);
    if (arrow) {
      pctBars.push({ label: lbl.slice(0, 15) + " (Ant)", val: parseFloat(arrow[1]), color: "#64748b" });
      pctBars.push({ label: lbl.slice(0, 15) + " (Desp)", val: parseFloat(arrow[2]), color: n.own_champion ? "#fbbf24" : "#22d3ee" });
      return;
    }
    // Check signed delta in pp (e.g. "+0.579 pp" or "-4.79 pp")
    const dm = valStr.match(/^([+\-]\d+(?:\.\d+)?)\s*pp/i);
    if (dm) {
      deltaBars.push({ label: lbl.slice(0, 18), val: parseFloat(dm[1]) });
      return;
    }
    // Check percentage or 0-100 score (skip p-values, sample counts, dates)
    if (/\bp\s*=|\bn\s*=|2\^|SHA|sitios|trazas|días|features|clúster/i.test(valStr)) return;
    const pm = valStr.match(/(\d+(?:\.\d+)?)\s*%/);
    if (pm) {
      const v = parseFloat(pm[1]);
      if (v >= 0 && v <= 100) {
        pctBars.push({ label: lbl.slice(0, 18), val: v, color: item.highlight ? (n.own_champion ? "#fbbf24" : "#22d3ee") : "#38bdf8" });
      }
    }
  });

  if (pctBars.length >= 1) return { kind: "pct", caption: "Métricas porcentuales verificadas del experimento (escala 0–100%)", bars: pctBars.slice(0, 8) };
  if (deltaBars.length >= 1) return { kind: "delta", caption: "Variaciones pareadas en puntos porcentuales (Δ pp)", bars: deltaBars.slice(0, 8) };
  return null;
}

function renderDetailChart(n, forcedMode) {
  const sec = document.getElementById("insChartSection");
  const tabsEl = document.getElementById("insChartTabs");
  const svgEl = document.getElementById("insChartSvg");
  const capEl = document.getElementById("insChartCaption");
  const titleEl = document.getElementById("insChartTitle");

  const directBench = BENCHMARK_FUT.find(b => b.id === n.id);
  const mappedBenchId = directBench ? directBench.id : BENCH_LINK_MAP[n.id];
  const hasBench = Boolean(mappedBenchId);
  const nodeData = extractNodeChartBars(n);

  if (!hasBench && !nodeData) {
    sec.style.display = "none";
    return;
  }
  sec.style.display = "block";

  const mode = forcedMode || (hasBench && !directBench?.xgbAcc ? "compare" : (nodeData ? "node" : "compare"));
  currentChartMode = mode;

  // Render mode tabs when both views exist
  tabsEl.innerHTML = "";
  if (hasBench && nodeData) {
    const mkTab = (m, label) => {
      const b = document.createElement("button");
      b.className = "chart-tab" + (mode === m ? " active" : "");
      b.textContent = label;
      b.onclick = () => renderDetailChart(n, m);
      tabsEl.appendChild(b);
    };
    mkTab("node", "Métricas");
    mkTab("compare", "vs Benchmark");
  }

  const W = 392;
  svgEl.innerHTML = "";

  if (mode === "compare" && hasBench) {
    const is09B = n.id === "09B";
    titleEl.textContent = is09B ? "Comparativa Benchmark · Internal 09B" : "Comparativa Benchmark · Future-B (74d)";
    const list = [...BENCHMARK_FUT].sort((a, b) => (is09B ? b.intAcc - a.intAcc : b.acc - a.acc));
    const rowH = 19, padTop = 8, labelW = 114, barMaxW = 212, H = padTop + list.length * rowH + 14;
    svgEl.setAttribute("viewBox", `0 0 ${W} ${H}`);

    // Reference vertical dashed line at best SOTA (44.55% Future-B or 94.21% 09B)
    const sotaRef = is09B ? 94.21 : 44.55;
    const refX = labelW + (sotaRef / 100) * barMaxW;
    svgEl.innerHTML += `<line x1="${refX.toFixed(1)}" y1="2" x2="${refX.toFixed(1)}" y2="${H - 12}" stroke="rgba(148,163,184,0.38)" stroke-dasharray="3,3" stroke-width="1"/>`;

    list.forEach((b, i) => {
      const y = padTop + i * rowH;
      const val = is09B ? b.intAcc : b.acc;
      const isFocus = b.id === mappedBenchId;
      const bw = Math.max(3, (val / 100) * barMaxW);
      const fill = isFocus ? (b.own ? "#fbbf24" : "#22d3ee") : (b.own ? "rgba(245,158,11,0.52)" : "rgba(56,189,248,0.30)");
      const txtFill = isFocus ? "#ffffff" : (b.own ? "#fde68a" : "#94a3b8");
      const weight = isFocus ? "800" : "600";

      svgEl.innerHTML += `
        ${isFocus ? `<rect x="0" y="${y - 2}" width="${W}" height="${rowH - 1}" rx="4" fill="rgba(251,191,36,0.10)"/>` : ""}
        <text x="${labelW - 6}" y="${y + 11}" text-anchor="end" font-size="10" font-weight="${weight}" fill="${txtFill}">${b.name}</text>
        <rect x="${labelW}" y="${y + 2}" width="${barMaxW}" height="11" rx="3" fill="rgba(30,41,59,0.65)"/>
        <rect x="${labelW}" y="${y + 2}" width="${bw.toFixed(1)}" height="11" rx="3" fill="${fill}"/>
        <text x="${(labelW + bw + 5).toFixed(1)}" y="${y + 11}" font-size="10" font-weight="${weight}" font-family="ui-monospace,monospace" fill="${txtFill}">${val.toFixed(2)}%</text>
      `;
    });
    capEl.textContent = is09B
      ? "Línea punteada: mejor SOTA 09B (RoFiRe 94.21%) · Dorado: modelos propios"
      : "Línea punteada: mejor SOTA Future-B (Var-CNN 44.55%) · Dorado: modelos propios";
    return;
  }

  // Node-specific chart (Percentage bars OR Diverging Delta bars)
  if (nodeData.kind === "pct") {
    titleEl.textContent = "Perfil Cuantitativo del Experimento";
    const rowH = 24, padTop = 8, labelW = 122, barMaxW = 204, H = padTop + nodeData.bars.length * rowH + 8;
    svgEl.setAttribute("viewBox", `0 0 ${W} ${H}`);

    [25, 50, 75, 100].forEach(tick => {
      const gx = labelW + (tick / 100) * barMaxW;
      svgEl.innerHTML += `<line x1="${gx}" y1="2" x2="${gx}" y2="${H - 6}" stroke="rgba(148,163,184,0.12)" stroke-width="1"/>`;
    });

    nodeData.bars.forEach((b, i) => {
      const y = padTop + i * rowH;
      const bw = Math.max(3, (Math.min(100, b.val) / 100) * barMaxW);
      svgEl.innerHTML += `
        <text x="${labelW - 7}" y="${y + 13}" text-anchor="end" font-size="10" font-weight="${b.ref ? "600" : "700"}" fill="${b.ref ? "#94a3b8" : "#e2e8f0"}">${b.label}</text>
        <rect x="${labelW}" y="${y + 3}" width="${barMaxW}" height="13" rx="3.5" fill="rgba(30,41,59,0.72)"/>
        <rect x="${labelW}" y="${y + 3}" width="${bw.toFixed(1)}" height="13" rx="3.5" fill="${b.color}" ${b.ref ? 'opacity="0.65"' : ""}/>
        <text x="${(labelW + bw + 6).toFixed(1)}" y="${y + 13}" font-size="10.2" font-weight="800" font-family="ui-monospace,monospace" fill="${b.color}">${b.val.toFixed(2)}%</text>
      `;
    });
    capEl.textContent = nodeData.caption;
  } else {
    titleEl.textContent = "Impacto Relativo (Δ pp)";
    const maxAbs = Math.max(1, ...nodeData.bars.map(b => Math.abs(b.val)));
    const rowH = 24, padTop = 8, labelW = 128, halfW = 102, zeroX = labelW + halfW, H = padTop + nodeData.bars.length * rowH + 8;
    svgEl.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svgEl.innerHTML += `<line x1="${zeroX}" y1="2" x2="${zeroX}" y2="${H - 4}" stroke="rgba(148,163,184,0.45)" stroke-width="1.2"/>`;

    nodeData.bars.forEach((b, i) => {
      const y = padTop + i * rowH;
      const bw = Math.max(3, (Math.abs(b.val) / maxAbs) * (halfW - 44));
      const pos = b.val >= 0;
      const bx = pos ? zeroX : (zeroX - bw);
      const col = pos ? "#2dd4bf" : "#fb7185";
      const tx = pos ? (zeroX + bw + 5) : (zeroX - bw - 5);
      const anchor = pos ? "start" : "end";
      svgEl.innerHTML += `
        <text x="${labelW - 7}" y="${y + 13}" text-anchor="end" font-size="10" font-weight="700" fill="#e2e8f0">${b.label}</text>
        <rect x="${bx.toFixed(1)}" y="${y + 4}" width="${bw.toFixed(1)}" height="12" rx="3" fill="${col}"/>
        <text x="${tx.toFixed(1)}" y="${y + 13}" text-anchor="${anchor}" font-size="10" font-weight="800" font-family="ui-monospace,monospace" fill="${col}">${pos ? "+" : ""}${b.val.toFixed(2)} pp</text>
      `;
    });
    capEl.textContent = nodeData.caption;
  }
}

function openDetailDrawer(id) {
  const n = getNode(id) || nodes[0];
  const meta = CAT4_META[n.cat4] || CAT4_META.CHAMPION;
  const isGold = Boolean(n.own_champion);

  drawer.classList.toggle("drawer-gold", isGold);
  const badge = document.getElementById("insBadge");
  badge.textContent = meta.short + " · " + n.id;
  badge.style.background = meta.bg;
  badge.style.color = meta.fg;
  badge.style.border = `1px solid ${meta.color}66`;

  document.getElementById("insDate").textContent = n.date || "Sin fecha";
  document.getElementById("insTitle").textContent = n.label.replace(/^★\s*/, "");
  document.getElementById("insPath").textContent = getPath(n.id).map(x => x.id).join(" › ");

  // 1. Structured 2-column KPI Metrics Grid (ALL metrics clearly organized!)
  const mg = document.getElementById("insMetricsGrid");
  mg.innerHTML = "";
  const items = (Array.isArray(n.metrics_grid) && n.metrics_grid.length) ? n.metrics_grid : parseClientMetrics(n.metrics || n.headline_metric);
  items.forEach(it => {
    const card = document.createElement("div");
    card.className = "m-card" + (it.highlight ? " m-hi" : "");
    card.innerHTML = `<div class="m-lbl">${it.label}</div><div class="m-val">${it.value}</div>`;
    mg.appendChild(card);
  });

  // 1B. Visual Metrics & Comparative Benchmark Chart
  renderDetailChart(n);

  // 2. Clean 2x2 Technical Metadata Grid
  const metaEl = document.getElementById("insMetaGrid");
  metaEl.innerHTML = "";
  const metaRows = [
    ["Fase", n.phase || "—"],
    ["Enfoque / Pilar", n.pillar || n.group || "—"],
    ["Control / Referencia", n.control || "—"],
    ["Política de Datos", n.data_policy || "Historical DEV-only"]
  ];
  metaRows.forEach(([k, v]) => {
    const box = document.createElement("div");
    box.className = "meta-item";
    box.innerHTML = `<div class="meta-k">${k}</div><div class="meta-v">${v}</div>`;
    metaEl.appendChild(box);
  });

  // 3-5. Concise non-redundant scientific dossier text
  document.getElementById("insHyp").textContent = n.hypothesis || "—";
  document.getElementById("insMethod").textContent = n.method || "—";
  document.getElementById("insDec").textContent = n.decision || "—";

  // 6. GitHub Evidence link
  const evLink = document.getElementById("insEvLink");
  const ev = n.evidence || "";
  evLink.textContent = ev || "—";
  evLink.href = ev && !ev.startsWith("http") ? (REPO_BASE + ev) : (ev || "#");

  drawer.classList.add("open");
}

function renderAll() {
  buildKpis(); renderBreadcrumbs();
  if (viewMode === "map") { wrap.style.display = "block"; tableWrap.style.display = "none"; renderMap(); }
  else { wrap.style.display = "none"; tableWrap.style.display = "block"; renderTable(); }
}

function fitView() {
  const { visibleNodes } = computeLayout();
  if (!visibleNodes.length) return;
  const minX = Math.min(...visibleNodes.map(v => v.x)), minY = Math.min(...visibleNodes.map(v => v.y));
  const maxX = Math.max(...visibleNodes.map(v => v.x + v.w)), maxY = Math.max(...visibleNodes.map(v => v.y + v.h));
  const bw = maxX - minX + 48, bh = maxY - minY + 56;
  const rect = wrap.getBoundingClientRect();
  const scale = Math.min(1.0, Math.max(0.18, Math.min(rect.width / bw, rect.height / bh)));
  view.scale = scale;
  view.x = (rect.width - bw * scale) / 2 - minX * scale + 24 * scale;
  view.y = (rect.height - bh * scale) / 2 - minY * scale + 26 * scale;
  renderMap();
}

function centerOnNode(id) {
  getPath(id).forEach(p => { if (p.id !== id) collapsed.delete(p.id); });
  const { visibleNodes } = computeLayout();
  const target = visibleNodes.find(v => v.node.id === id);
  if (!target) return;
  const rect = wrap.getBoundingClientRect();
  view.scale = Math.max(view.scale, 0.85);
  view.x = rect.width / 2 - (target.x + target.w / 2) * view.scale;
  view.y = rect.height / 2 - (target.y + target.h / 2) * view.scale;
  renderMap();
}

function showToast(msg) {
  const t = document.getElementById("toast");
  t.textContent = msg; t.classList.add("show");
  setTimeout(() => t.classList.remove("show"), 2400);
}

// Grouping toggle
document.getElementById("btnGroupApproach").onclick = () => {
  groupMode = "approach";
  document.getElementById("btnGroupApproach").classList.add("btn-active");
  document.getElementById("btnGroupChrono").classList.remove("btn-active");
  nodes = buildApproachTree(chronoNodes);
  focusRootId = "LTD-ATTACK"; selectedId = "LTD-ATTACK";
  buildFocusDropdown(); buildFilters(); setDepthLimit(2);
};
document.getElementById("btnGroupChrono").onclick = () => {
  groupMode = "chrono";
  document.getElementById("btnGroupChrono").classList.add("btn-active");
  document.getElementById("btnGroupApproach").classList.remove("btn-active");
  nodes = JSON.parse(JSON.stringify(chronoNodes));
  focusRootId = "LTD-ATTACK"; selectedId = "LTD-ATTACK";
  buildFocusDropdown(); buildFilters(); setDepthLimit(2);
};

// Hide Archived toggle
document.getElementById("btnHideArchived").onclick = () => {
  hideArchived = !hideArchived;
  const btn = document.getElementById("btnHideArchived");
  btn.classList.toggle("btn-gold-on", hideArchived);
  btn.textContent = hideArchived ? "Solo vigente/activo ✓" : "Ocultar antiguo / descartado";
  buildFilters(); renderAll(); setTimeout(fitView, 30);
};

// Isolate Filter toggle (prunes non-matching branches & auto-expands matching ones!)
document.getElementById("btnIsolateFilter").onclick = () => {
  isolateFilter = !isolateFilter;
  const btn = document.getElementById("btnIsolateFilter");
  btn.classList.toggle("btn-gold-on", isolateFilter);
  btn.textContent = isolateFilter ? "Aislar filtro: ON" : "Aislar filtro: OFF";
  if (isolateFilter && activeFilter !== "ALL") {
    collapsed.clear();
  } else if (isolateFilter && activeFilter === "ALL") {
    showToast("Aislar activo: elige cualquiera de los 5 filtros para ver solo esas ramas.");
  }
  renderAll();
  if (viewMode === "map") setTimeout(fitView, 35);
};

// Energy-Flow animation toggle
document.getElementById("btnToggleFlow").onclick = () => {
  flowEnabled = !flowEnabled;
  const btn = document.getElementById("btnToggleFlow");
  btn.classList.toggle("btn-flow-on", flowEnabled);
  btn.textContent = flowEnabled ? "Flujo: ON" : "Flujo: OFF";
  wrap.classList.toggle("flow-paused", !flowEnabled);
};

// Pan & Zoom
wrap.addEventListener("mousedown", e => { dragging = true; dragStart = { x: e.clientX - view.x, y: e.clientY - view.y }; });
window.addEventListener("mousemove", e => { if (!dragging) return; view.x = e.clientX - dragStart.x; view.y = e.clientY - dragStart.y; renderMap(); });
window.addEventListener("mouseup", () => { dragging = false; });
wrap.addEventListener("wheel", e => { e.preventDefault(); view.scale = Math.min(2.0, Math.max(0.15, view.scale * (e.deltaY < 0 ? 1.12 : 0.89))); renderMap(); }, { passive: false });

document.getElementById("zIn").onclick = () => { view.scale = Math.min(2.0, view.scale * 1.18); renderMap(); };
document.getElementById("zOut").onclick = () => { view.scale = Math.max(0.15, view.scale * 0.84); renderMap(); };
document.getElementById("zReset").onclick = () => { view.scale = 1.0; renderMap(); };
document.getElementById("zFit").onclick = fitView;
document.getElementById("zCenter").onclick = () => centerOnNode(selectedId);

document.getElementById("btnViewMap").onclick = () => {
  viewMode = "map"; document.getElementById("btnViewMap").classList.add("btn-active");
  document.getElementById("btnViewTable").classList.remove("btn-active"); renderAll(); setTimeout(fitView, 30);
};
document.getElementById("btnViewTable").onclick = () => {
  viewMode = "table"; document.getElementById("btnViewTable").classList.add("btn-active");
  document.getElementById("btnViewMap").classList.remove("btn-active"); renderAll();
};
document.getElementById("btnDepth1").onclick = () => setDepthLimit(1);
document.getElementById("btnDepth2").onclick = () => setDepthLimit(2);
document.getElementById("btnDepth3").onclick = () => setDepthLimit(3);
document.getElementById("btnDepthAll").onclick = () => setDepthLimit(99);
document.getElementById("focusBranch").onchange = e => {
  focusRootId = e.target.value; collapsed.delete(focusRootId); selectedId = focusRootId;
  renderAll(); if (viewMode === "map") setTimeout(fitView, 30);
};

document.getElementById("searchBox").addEventListener("input", e => {
  searchQuery = e.target.value.trim();
  searchMatches = searchQuery ? nodes.filter(matchesFilter) : [];
  searchIdx = 0;
  const mb = document.getElementById("matchBadge"), nb = document.getElementById("btnNextMatch");
  if (searchQuery) { mb.style.display = "inline"; mb.textContent = searchMatches.length + " coinc."; nb.style.display = searchMatches.length ? "inline-block" : "none"; }
  else { mb.style.display = "none"; nb.style.display = "none"; }
  renderAll();
});
document.getElementById("btnNextMatch").onclick = () => {
  if (!searchMatches.length) return;
  const target = searchMatches[searchIdx++ % searchMatches.length];
  selectedId = target.id; focusRootId = "LTD-ATTACK";
  buildFocusDropdown(); openDetailDrawer(target.id); renderBreadcrumbs(); centerOnNode(target.id);
};

document.getElementById("btnCloseDrawer").onclick = () => drawer.classList.remove("open");
document.getElementById("btnFocusHere").onclick = () => {
  focusRootId = selectedId; collapsed.delete(focusRootId); buildFocusDropdown(); renderAll(); setTimeout(fitView, 30);
};

document.querySelectorAll("table.exp-table th[data-sort]").forEach(th => {
  th.onclick = () => {
    const k = th.getAttribute("data-sort");
    if (tableSort.key === k) tableSort.asc = !tableSort.asc; else { tableSort.key = k; tableSort.asc = true; }
    renderTable();
  };
});

function openModal(mode) {
  modalMode = mode;
  const sel = document.getElementById("mParent"); sel.innerHTML = "";
  nodes.forEach(n => { const o = document.createElement("option"); o.value = n.id; o.textContent = n.id + " — " + n.label; sel.appendChild(o); });
  const cur = getNode(selectedId) || nodes[0];
  if (mode === "edit") {
    document.getElementById("modalTitle").textContent = "Editar: " + cur.id;
    document.getElementById("parentField").style.display = "none";
    document.getElementById("mId").value = cur.id; document.getElementById("mId").disabled = true;
    document.getElementById("mDate").value = cur.date || ""; document.getElementById("mLabel").value = cur.label;
    document.getElementById("mStatus").value = cur.cat4;
    document.getElementById("mGold").value = cur.own_champion ? "true" : "false";
    document.getElementById("mHyp").value = cur.hypothesis || "";
    document.getElementById("mMetrics").value = cur.metrics || ""; document.getElementById("mDec").value = cur.decision || "";
  } else {
    document.getElementById("modalTitle").textContent = "Nueva rama experimental";
    document.getElementById("parentField").style.display = "flex"; sel.value = cur.id;
    document.getElementById("mId").disabled = false; document.getElementById("mId").value = "";
    document.getElementById("mDate").value = new Date().toISOString().slice(0, 10);
    document.getElementById("mLabel").value = ""; document.getElementById("mStatus").value = "NEXT";
    document.getElementById("mGold").value = "false";
    document.getElementById("mHyp").value = ""; document.getElementById("mMetrics").value = ""; document.getElementById("mDec").value = "";
  }
  document.getElementById("modalBackdrop").classList.add("open");
}

document.getElementById("btnAddBranch").onclick = () => openModal("add");
document.getElementById("btnAddChild").onclick = () => openModal("add");
document.getElementById("btnEditNode").onclick = () => openModal("edit");
document.getElementById("btnCancelModal").onclick = () => document.getElementById("modalBackdrop").classList.remove("open");

document.getElementById("btnSaveModal").onclick = () => {
  if (modalMode === "edit") {
    const cur = getNode(selectedId);
    if (cur) {
      cur.date = document.getElementById("mDate").value.trim() || cur.date;
      cur.label = document.getElementById("mLabel").value.trim() || cur.label;
      cur.cat4 = document.getElementById("mStatus").value; cur.status = cur.cat4;
      cur.own_champion = document.getElementById("mGold").value === "true";
      cur.hypothesis = document.getElementById("mHyp").value.trim();
      cur.metrics = document.getElementById("mMetrics").value.trim();
      cur.headline_metric = cur.metrics; cur.subtitle = cur.metrics;
      cur.metrics_grid = parseClientMetrics(cur.metrics);
      cur.decision = document.getElementById("mDec").value.trim();
    }
    showToast("Nodo actualizado.");
  } else {
    const id = document.getElementById("mId").value.trim() || ("EXP-" + (nodes.length + 1));
    const pid = document.getElementById("mParent").value;
    const parent = getNode(pid);
    const metrics = document.getElementById("mMetrics").value.trim() || "Pendiente";
    const hyp = document.getElementById("mHyp").value.trim() || "Por definir";
    const c4 = document.getElementById("mStatus").value;
    const isGold = document.getElementById("mGold").value === "true";
    nodes.push({
      id, parent_id: pid, group: parent ? parent.group : "future", pillar: parent ? parent.pillar : "FUTURO",
      phase: "NUEVA", date: document.getElementById("mDate").value.trim() || "Pendiente",
      label: document.getElementById("mLabel").value.trim() || id, subtitle: metrics, headline_metric: metrics,
      status: c4, cat4: c4, own_champion: isGold, hypothesis: hyp, description: hyp, method: "Añadido desde v5",
      control: "—", data_policy: "Por definir", metrics, metrics_grid: parseClientMetrics(metrics),
      decision: document.getElementById("mDec").value.trim() || "Borrador",
      evidence: "docs/governance/research_tree.json"
    });
    collapsed.delete(pid); selectedId = id;
    showToast("Rama añadida. Exporta JSON para versionar.");
  }
  document.getElementById("modalBackdrop").classList.remove("open");
  buildFocusDropdown(); buildFilters(); openDetailDrawer(selectedId); renderAll();
};

function downloadFile(content, filename, mime) {
  const blob = new Blob([content], { type: mime });
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = filename; a.click();
}
document.getElementById("btnExportSvg").onclick = () => { downloadFile(new XMLSerializer().serializeToString(svg), "ltd_attack_mindmap_v5.svg", "image/svg+xml;charset=utf-8"); showToast("SVG descargado"); };
document.getElementById("btnExportJson").onclick = async () => {
  const payload = JSON.stringify({ meta: RAW_DATA.meta, nodes }, null, 2);
  downloadFile(payload, "research_tree.json", "application/json;charset=utf-8");
  try { await navigator.clipboard.writeText(payload); } catch {}
  showToast("JSON descargado y copiado");
};
document.getElementById("btnExportCsv").onclick = () => {
  const cols = ["id","parent_id","pillar","date","label","cat4","own_champion","headline_metric","metrics","decision","evidence"];
  const esc = v => '"' + String(v ?? "").replace(/"/g, '""') + '"';
  downloadFile([cols.join(","), ...nodes.map(n => cols.map(c => esc(n[c])).join(","))].join("\n"), "ltd_attack_research_tree_v5.csv", "text/csv;charset=utf-8");
  showToast("CSV exportado");
};

window.addEventListener("keydown", e => {
  if (["INPUT","TEXTAREA","SELECT"].includes(e.target.tagName)) { if (e.key === "Escape") e.target.blur(); return; }
  if (e.key === "Escape") { drawer.classList.remove("open"); document.getElementById("modalBackdrop").classList.remove("open"); }
  else if (e.key === "f" || e.key === "F") fitView();
  else if (e.key === "+" || e.key === "=") { view.scale = Math.min(2.0, view.scale * 1.15); renderMap(); }
  else if (e.key === "-") { view.scale = Math.max(0.15, view.scale * 0.87); renderMap(); }
  else if (e.key === "/") { e.preventDefault(); document.getElementById("searchBox").focus(); }
});

syncStandaloneHeight();
buildFocusDropdown();
buildFilters();
setDepthLimit(2);
</script>
</body>
</html>
"""


def main() -> None:
    data = json.loads(TREE_JSON.read_text(encoding="utf-8"))
    mermaid_md = build_mermaid(data)
    OUT_MERMAID.write_text(mermaid_md, encoding="utf-8")
    html = HTML_TEMPLATE.replace("__TREE_JSON__", json.dumps(data, ensure_ascii=False))
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Generated v5 {OUT_HTML} ({len(html)} bytes) and {OUT_MERMAID} ({len(mermaid_md)} bytes)")


if __name__ == "__main__":
    main()
