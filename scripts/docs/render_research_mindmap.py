#!/usr/bin/env python3
"""Generate v4 Mind-Map + Metrics Table workspace HTML:
- Fix: zoom controls pinned bottom-left (never hidden by right detail drawer)
- 4 clear statuses: CHAMPION (Vigente/Campeón), FINDING (Hallazgo/Explorado),
  ARCHIVED (Antiguo/Descartado), NEXT (Por Explorar)
- Dual view toggle: Por Enfoque (Micro / Macro / Hybrid / SOTA / Pendientes)
  vs Por Cronología (Fases 00-15)
- 1-click toggle: 'Ocultar antiguo / descartado' + highlighted Ruta Campeona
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
        "# LTD-Attack — Mapa Maestro por Enfoque (v4, Auto-generado)",
        "",
        f"> Fuente única: `docs/governance/research_tree.json` ({len(nodes)} nodos · actualizado: {data['meta']['updated']}).",
        "",
        "```mermaid",
        "flowchart LR",
        '    ROOT["LTD-Attack (91,146 trazas, 65 sitios)"]',
        '    MICRO["Enfoque MICRO — ★ MICRO-FINAL (95.00% / 43.12%)"]',
        '    MACRO["Enfoque MACRO — ★ BASE-128 + XGB (82.48% / 23.33%)"]',
        '    HYB["Enfoque HYBRID — ★ LTD-Hybrid (97.44% / 49.45%) & ★ Micro+XGB 50/50 (97.10% / 49.83%)"]',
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
<title>LTD-Attack — Mapa Mental Dinámico v4 (Por Enfoque y Cronología)</title>
<style>
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; width: 100%;
    background: var(--background, #ffffff);
    color: var(--foreground, #171717);
    font-family: var(--font-sans, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif);
    font-size: 13px; line-height: 1.4;
  }
  .workspace { width: 100%; display: flex; flex-direction: column; gap: 8px; }
  .kpi-strip { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 7px; }
  .kpi {
    background: var(--card, #f8fafc); border: 1px solid var(--border, #e2e8f0);
    border-radius: var(--radius, 9px); padding: 7px 10px; cursor: pointer; transition: border-color 0.15s;
  }
  .kpi:hover { border-color: var(--primary, #2563eb); }
  .kpi-num { font-size: 18px; font-weight: 800; line-height: 1.1; }
  .kpi-lbl { font-size: 10.5px; color: var(--muted-foreground, #64748b); font-weight: 600; margin-top: 2px; }

  .toolbar {
    display: flex; flex-wrap: wrap; align-items: center; gap: 6px;
    padding: 8px 10px; background: var(--card, #f8fafc);
    border: 1px solid var(--border, #e2e8f0); border-radius: var(--radius, 9px);
  }
  .sep { width: 1px; height: 22px; background: var(--border, #cbd5e1); margin: 0 2px; }
  .search-wrap { display: inline-flex; align-items: center; gap: 4px; }
  .search-input, .select-input {
    padding: 5px 8px; border-radius: var(--radius, 7px);
    border: 1px solid var(--input, #cbd5e1);
    background: var(--background, #ffffff); color: var(--foreground, #171717); font-size: 12px;
  }
  .search-input { width: 175px; }
  .select-input { max-width: 225px; }
  .match-badge { font-size: 11px; font-weight: 700; color: var(--primary, #2563eb); padding: 0 4px; display: none; }
  .btn {
    padding: 5px 9px; border-radius: var(--radius, 7px);
    border: 1px solid var(--border, #cbd5e1);
    background: var(--background, #ffffff); color: var(--foreground, #171717);
    font-size: 11.5px; font-weight: 600; cursor: pointer; white-space: nowrap;
  }
  .btn:hover { background: var(--accent, #f1f5f9); color: var(--accent-foreground, #0f172a); }
  .btn-active { background: var(--secondary, #dbeafe); color: var(--secondary-foreground, #1e3a8a); border-color: var(--primary, #2563eb); }
  .btn-primary { background: var(--primary, #2563eb); color: var(--primary-foreground, #ffffff); border-color: transparent; }
  .btn-primary:hover { opacity: 0.92; background: var(--primary, #2563eb); color: var(--primary-foreground, #ffffff); }
  .btn-toggle-on { background: #fef3c7; color: #78350f; border-color: #d97706; }

  .subbar { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px; }
  .filters { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
  .chip {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 4px 10px; border-radius: 999px;
    border: 1px solid var(--border, #cbd5e1);
    background: var(--card, #f8fafc); color: var(--foreground, #171717);
    font-size: 11.5px; font-weight: 700; cursor: pointer; user-select: none;
  }
  .chip.active { border-color: var(--primary, #2563eb); background: var(--accent, #dbeafe); color: var(--accent-foreground, #1e3a8a); }
  .dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }

  .breadcrumbs {
    display: flex; flex-wrap: wrap; align-items: center; gap: 5px;
    font-size: 11.5px; color: var(--muted-foreground, #64748b);
    padding: 4px 10px; background: var(--card, #f8fafc);
    border: 1px solid var(--border, #e2e8f0); border-radius: 8px;
  }
  .crumb { cursor: pointer; font-weight: 600; color: var(--foreground, #1e293b); padding: 1px 5px; border-radius: 4px; }
  .crumb:hover { background: var(--accent, #e2e8f0); }

  .stage { position: relative; width: 100%; }
  .canvas-wrap {
    position: relative; width: 100%; height: 660px;
    background: var(--card, #f8fafc); border: 1px solid var(--border, #e2e8f0);
    border-radius: var(--radius, 10px); overflow: hidden; cursor: grab;
  }
  .canvas-wrap:active { cursor: grabbing; }
  svg#mindmap { width: 100%; height: 100%; display: block; }

  /* Hint moved top-left; Zoom controls moved bottom-left so right drawer NEVER covers them! */
  .canvas-hint {
    position: absolute; left: 12px; top: 10px;
    font-size: 11px; color: var(--muted-foreground, #64748b);
    background: var(--background, rgba(255,255,255,0.92));
    border: 1px solid var(--border, #e2e8f0);
    padding: 3px 8px; border-radius: 6px; pointer-events: none; z-index: 10;
  }
  .zoom-controls {
    position: absolute; left: 12px; bottom: 12px;
    display: flex; align-items: center; gap: 4px;
    background: var(--background, rgba(255,255,255,0.95));
    border: 1px solid var(--border, #cbd5e1);
    padding: 4px; border-radius: 8px;
    box-shadow: 0 2px 8px rgba(15,23,42,0.10);
    z-index: 40;
  }
  .zoom-pct { font-family: var(--font-mono, monospace); font-size: 11px; font-weight: 700; min-width: 40px; text-align: center; }

  .table-wrap {
    display: none; width: 100%; height: 660px; overflow: auto;
    background: var(--card, #f8fafc); border: 1px solid var(--border, #e2e8f0);
    border-radius: var(--radius, 10px);
  }
  table.exp-table { width: 100%; border-collapse: collapse; font-size: 11.5px; }
  table.exp-table th {
    position: sticky; top: 0; background: var(--secondary, #e2e8f0);
    color: var(--secondary-foreground, #0f172a); text-align: left;
    padding: 8px 9px; font-weight: 700; border-bottom: 1px solid var(--border, #cbd5e1); cursor: pointer;
  }
  table.exp-table td { padding: 7px 9px; border-bottom: 1px solid var(--border, #e2e8f0); vertical-align: top; }
  table.exp-table tr { cursor: pointer; }
  table.exp-table tr:hover { background: var(--accent, #f1f5f9); }
  table.exp-table tr.selected { background: var(--accent, #dbeafe); }
  .st-pill { display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 10px; font-weight: 700; white-space: nowrap; }

  .drawer {
    position: absolute; top: 0; right: 0; width: min(410px, 92vw); height: 100%;
    background: var(--popover, #ffffff); color: var(--popover-foreground, #171717);
    border-left: 1px solid var(--border, #cbd5e1);
    border-top-right-radius: var(--radius, 10px); border-bottom-right-radius: var(--radius, 10px);
    box-shadow: -8px 0 24px rgba(15, 23, 42, 0.14);
    padding: 16px; display: none; flex-direction: column; gap: 10px; overflow-y: auto; z-index: 30;
  }
  .drawer.open { display: flex; }
  .drawer-top { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
  .ins-badge { display: inline-flex; align-items: center; gap: 6px; font-size: 11px; font-weight: 700; padding: 3px 9px; border-radius: 999px; }
  .date-pill { font-size: 11px; font-weight: 600; color: var(--muted-foreground, #475569); background: var(--secondary, #f1f5f9); padding: 2px 8px; border-radius: 999px; }
  .ins-title { font-size: 15.5px; font-weight: 800; margin: 0; }
  .ins-path { font-size: 11px; color: var(--muted-foreground, #64748b); margin: 0; }
  .ins-section { border-top: 1px solid var(--border, #e2e8f0); padding-top: 8px; }
  .ins-label { font-size: 10px; text-transform: uppercase; letter-spacing: 0.05em; font-weight: 700; color: var(--muted-foreground, #64748b); margin-bottom: 3px; }
  .ins-val { font-size: 12.5px; margin: 0; word-break: break-word; }
  .metric-pills { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 4px; }
  .metric-pill {
    font-family: var(--font-mono, ui-monospace, SFMono-Regular, Menlo, monospace);
    font-size: 11px; font-weight: 600; background: var(--card, #f8fafc);
    border: 1px solid var(--border, #cbd5e1); border-radius: 6px; padding: 4px 8px;
  }
  .ev-link { font-family: var(--font-mono, monospace); font-size: 11px; color: var(--primary, #2563eb); text-decoration: none; word-break: break-all; }
  .ev-link:hover { text-decoration: underline; }
  .ins-actions { display: flex; flex-wrap: wrap; gap: 6px; margin-top: auto; padding-top: 10px; border-top: 1px solid var(--border, #e2e8f0); }

  .modal-backdrop { display: none; position: fixed; inset: 0; background: rgba(15, 23, 42, 0.48); align-items: center; justify-content: center; z-index: 50; }
  .modal-backdrop.open { display: flex; }
  .modal {
    width: min(500px, 92vw); background: var(--popover, #ffffff); color: var(--popover-foreground, #171717);
    border: 1px solid var(--border, #e2e8f0); border-radius: var(--radius, 12px);
    padding: 18px; display: flex; flex-direction: column; gap: 9px;
  }
  .modal h3 { margin: 0; font-size: 15px; }
  .field { display: flex; flex-direction: column; gap: 3px; }
  .field label { font-size: 11px; font-weight: 600; color: var(--muted-foreground, #475569); }
  .field input, .field select, .field textarea {
    padding: 6px 8px; border-radius: 6px; border: 1px solid var(--input, #cbd5e1);
    background: var(--background, #ffffff); color: var(--foreground, #171717); font-family: inherit; font-size: 12px;
  }
  .toast {
    display: none; position: fixed; right: 16px; bottom: 16px;
    background: var(--primary, #2563eb); color: var(--primary-foreground, #ffffff);
    padding: 8px 12px; border-radius: 8px; font-size: 12px; font-weight: 600; z-index: 60;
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
    <select class="select-input" id="focusBranch" title="Enfocar rama"></select>
    <span class="sep"></span>
    <button class="btn" id="btnDepth1">N1</button>
    <button class="btn btn-active" id="btnDepth2">N2</button>
    <button class="btn" id="btnDepth3">N3</button>
    <button class="btn" id="btnDepthAll">Todo</button>
    <span class="sep"></span>
    <div class="search-wrap">
      <input type="text" class="search-input" id="searchBox" placeholder="Buscar (/): ID, fecha, métrica...">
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
      <div class="canvas-hint">Arrastra para mover · Rueda o +/- para zoom · Pulsa "Detalle ↗" en cualquier tarjeta · Tecla F ajusta vista</div>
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
            <th data-sort="cat4">Estado (4) ↕</th>
            <th>Resultados / Métricas</th>
            <th>Acción</th>
          </tr>
        </thead>
        <tbody id="tableBody"></tbody>
      </table>
    </div>

    <aside class="drawer" id="detailDrawer">
      <div class="drawer-top">
        <span class="ins-badge" id="insBadge">★ VIGENTE</span>
        <span class="date-pill" id="insDate">2026-12-14</span>
        <button class="btn" id="btnCloseDrawer" title="Cerrar (Esc)">✕</button>
      </div>
      <h2 class="ins-title" id="insTitle">LTD-Attack</h2>
      <p class="ins-path" id="insPath"></p>

      <div class="ins-section"><div class="ins-label">Descripción Completa</div><p class="ins-val" id="insDesc"></p></div>
      <div class="ins-section"><div class="ins-label">Hipótesis / Pregunta</div><p class="ins-val" id="insHyp"></p></div>
      <div class="ins-section"><div class="ins-label">Método, Algoritmo y Control</div><p class="ins-val" id="insMethod"></p></div>
      <div class="ins-section"><div class="ins-label">Métricas y Resultados</div><div class="metric-pills" id="insMetricPills"></div></div>
      <div class="ins-section"><div class="ins-label">Decisión Científica</div><p class="ins-val" id="insDec"></p></div>
      <div class="ins-section"><div class="ins-label">Evidencia en GitHub</div><a class="ev-link" id="insEvLink" href="#" target="_blank" rel="noopener"></a></div>
      <div class="ins-actions">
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
    <div class="field">
      <label>Estado (4 categorías claras)</label>
      <select id="mStatus">
        <option value="NEXT">🧭 Por Explorar</option>
        <option value="FINDING">🧪 Hallazgo / Explorado</option>
        <option value="CHAMPION">★ Vigente / Campeón</option>
        <option value="ARCHIVED">✖ Antiguo / Descartado</option>
      </select>
    </div>
    <div class="field"><label>Descripción / Hipótesis</label><textarea id="mHyp" rows="2"></textarea></div>
    <div class="field"><label>Métricas / Resultados</label><input id="mMetrics" placeholder="09B: 97.6% | Future-B: 50.8%"></div>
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

// 4 SIMPLE, CRYSTAL-CLEAR CATEGORIES (replacing 8 confusing ones!)
const CAT4_META = {
  CHAMPION: { label: "★ Vigente / Campeón",  short: "★ VIGENTE",   color: "#1d4ed8", bg: "#dbeafe", fg: "#1e3a8a" },
  FINDING:  { label: "🧪 Hallazgo / Explorado", short: "HALLAZGO", color: "#0f766e", bg: "#ccfbf1", fg: "#134e4a" },
  ARCHIVED: { label: "✖ Antiguo / Descartado",  short: "DESCARTADO", color: "#94a3b8", bg: "#f1f5f9", fg: "#475569" },
  NEXT:     { label: "🧭 Por Explorar",         short: "POR EXPLORAR", color: "#d97706", bg: "#fef3c7", fg: "#78350f" }
};

function toCat4(rawStatus, id) {
  if (rawStatus === "CHAMPION" || rawStatus === "FINDING" || rawStatus === "ARCHIVED" || rawStatus === "NEXT") return rawStatus;
  if (id === "NEXT-VARIANT-XGB") return "CHAMPION";
  if (rawStatus === "FROZEN" || rawStatus === "PROMOTED") return "CHAMPION";
  if (rawStatus === "RETAINED" || rawStatus === "DIAGNOSTIC") return "FINDING";
  if (rawStatus === "REJECTED" || rawStatus === "EXCLUDED" || rawStatus === "LEGACY") return "ARCHIVED";
  return "NEXT";
}

// Update NEXT-VARIANT-XGB with freshly verified Zeus 50/50 results
const chronoNodes = JSON.parse(JSON.stringify(RAW_DATA.nodes)).map(n => {
  if (n.id === "NEXT-VARIANT-XGB") {
    n.label = "★ Variante Micro+XGB & SOTA+XGB (50/50)";
    n.subtitle = "Fut: 49.83% (+5.28pp vs Var-CNN) | 16/16 Holm-16";
    n.metrics = "DEV Winner: Geo 50/50 (F1 87.73/91.01) | 09B: 97.10% | Future-B: 49.83% (T5 81.04%) | 16/16 modelos mejoran (p_H16<=0.0078)";
    n.decision = "Ganador leak-free en DEV Fold A; 14/14 Holm-14 y 16/16 Holm-16 significativos sin banco histórico.";
  }
  n.cat4 = toCat4(n.status, n.id);
  return n;
});

// Build the 5-PILLAR APPROACH VIEW dynamically from the exact same experiments!
function buildApproachTree(srcNodes) {
  const byId = Object.fromEntries(srcNodes.map(n => [n.id, n]));
  const root = { ...byId["LTD-ATTACK"], pillar: "ROOT", parent_id: null };

  const pillars = [
    { id: "P-MICRO", parent_id: "LTD-ATTACK", pillar: "MICRO", date: "2026-08 → 10-12", label: "1. Enfoque MICRO (Secuencia de visita)", subtitle: "★ MICRO-FINAL: 09B 95.00% | Fut 43.12%", cat4: "CHAMPION", status: "CHAMPION",
      hypothesis: "Modelar la dinámica paquete a paquete dentro de una visita individual (dirección y tamaño).",
      description: "Reúne toda la línea Micro: desde generaciones legacy hasta el campeón vigente MICRO-FINAL (08B) y los experimentos de robustez temporal Micro (13A–13B).",
      method: "CNN+Transformer sobre 3,000 posiciones + controles de ensemble temporal.", metrics: "★ MICRO-FINAL: 09B 95.00% | Future-B 43.12% (Top-5 72.39%)", decision: "MICRO-FINAL es el campeón Micro vigente; 13B cerró temporalidad vs U3.", evidence: "docs/evidence/MICRO-TEMPORAL-V1/08B_manifest.json" },
    { id: "P-MACRO", parent_id: "LTD-ATTACK", pillar: "MACRO", date: "2026-09 → 10-03", label: "2. Enfoque MACRO (Features + Historia)", subtitle: "★ BASE-128+XGB: 82.48%/23.33% · LTD: 84.07%/22.30%", cat4: "CHAMPION", status: "CHAMPION",
      hypothesis: "Combinar ingeniería de características Historical-only (D/T/P) con contexto histórico por sitio.",
      description: "Agrupa las 3 vertientes Macro: (A) Ingeniería BASE-128 + XGBoost (pilar ganador actual), (B) LTDPairScorer longitudinal (06C–07G), y (C) las 12 pruebas de robustez Fase 11.",
      method: "BASE-128 + XGBoost + LTDPairScorer W=5 + Fase 11 (11A–11L).", metrics: "★ BASE-XGB 09B 82.48% / Fut 23.33% | 11L Macro +0.579pp FAR", decision: "XGB sobre BASE-128 es el pilar dominante de robustez Macro.", evidence: "configs/features/MACRO-V2-BASE-128.txt" },
    { id: "P-HYBRID", parent_id: "LTD-ATTACK", pillar: "HYBRID", date: "2026-09 → 12-14", label: "3. Enfoque HYBRID (Fusión Micro + Macro)", subtitle: "★ LTD-Hybrid 49.45% · ★ Variante Micro+XGB 49.83%", cat4: "CHAMPION", status: "CHAMPION",
      hypothesis: "Integrar representaciones secuenciales (Micro) y tabulares/longitudinales (Macro) sin adaptación.",
      description: "Contiene las dos líneas ganadoras actuales: LTD-Attack original (97.44% / 49.45%), su ablación 10C/P15, y la nueva Variante Micro+XGB 50/50 (97.10% / 49.83%) que mejora 16/16 modelos del benchmark.",
      method: "Fusión geométrica congelada seleccionada en Historical DEV.", metrics: "★ LTD-Hybrid 97.44%/49.45% | ★ Micro+XGB 50/50: 97.10%/49.83% (T5 81.04%)", decision: "Ambas líneas vigentes y auditadas; Micro+XGB elimina el banco histórico.", evidence: "paper/approved_sections/consolidated_01_11_20261208.md" },
    { id: "P-SOTA", parent_id: "LTD-ATTACK", pillar: "SOTA", date: "2026-11-02 → 12-14", label: "4. Benchmark SOTA (7 Baselines en Zeus)", subtitle: "Mejor SOTA: RoFiRe 94.21% (09B) · Var-CNN 44.55% (Fut)", cat4: "CHAMPION", status: "CHAMPION",
      hypothesis: "Comparar contra 7 baselines SOTA de código de autor bajo protocolo cronológico compartido.",
      description: "Incluye los 7 modelos adaptados, las 2 familias estadísticas (Holm-14 exacto y Holm-168 MC con certificados verificados en PR #3) y los 3 excluidos.",
      method: "65 clases, DEV-only, evaluación congelada 09B/Future-B en Zeus.", metrics: "14/14 Holm-14 exacto | 16/16 mejoran al sumar +XGB-BASE128", decision: "Benchmark cerrado y verificado con SHA-256.", evidence: "paper/supplements/README.md" },
    { id: "P-NEXT", parent_id: "LTD-ATTACK", pillar: "FUTURO", date: "2026-12 → 2027", label: "5. Pendientes y Futuras Ramas", subtitle: "Editorial · Infra Zeus/Perseo · Nuevas Hipótesis", cat4: "NEXT", status: "NEXT",
      hypothesis: "Completar publicación camera-ready y habilitar futuras líneas experimentales.",
      description: "Todo lo que falta por cerrar (Sec 10, BibTeX 31 citas, 7 figuras Figma, disco Zeus) y lo que falta por explorar (Dataset C, Fase 16, Gap Top-5→Top-1, multi-seed/open-world).",
      method: "Gestión en docs/governance/.", metrics: "PR #1,#2,#3 fusionados | Pendientes P0: Sec 10, BibTeX, disco Zeus", decision: "Hoja de ruta viva.", evidence: "docs/governance/TASK_MATRIX.md" }
  ];

  // Map existing Level-2 subgroups cleanly into the 5 pillars!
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

let groupMode = "approach"; // "approach" (default!) or "chrono"
let nodes = buildApproachTree(chronoNodes);
let collapsed = new Set();
let hideArchived = false;
let focusRootId = "LTD-ATTACK";
let selectedId = "LTD-ATTACK";
let activeCat4 = "ALL";
let searchQuery = "";
let searchMatches = [];
let searchIdx = 0;
let viewMode = "map";
let modalMode = "add";
let tableSort = { key: "date", asc: true };

let view = { x: 24, y: 20, scale: 0.8 };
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
      const h = Math.max(540, window.innerHeight - topUsed - 14);
      wrap.style.height = h + "px";
      tableWrap.style.height = h + "px";
    }
  } catch {}
}
window.addEventListener("resize", syncStandaloneHeight);

function getNode(id) { return nodes.find(n => n.id === id); }
function isVisibleByArchive(n) { return !hideArchived || n.cat4 !== "ARCHIVED" || n.id === focusRootId; }
function getChildren(id) { return nodes.filter(n => n.parent_id === id && isVisibleByArchive(n)); }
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
  const c = {
    champ: leaf.filter(n => n.cat4 === "CHAMPION").length,
    find:  leaf.filter(n => n.cat4 === "FINDING").length,
    arch:  leaf.filter(n => n.cat4 === "ARCHIVED").length,
    next:  leaf.filter(n => n.cat4 === "NEXT").length
  };
  const items = [
    { num: leaf.length, lbl: "Total Experimentos", color: "#0f172a", filter: "ALL" },
    { num: c.champ, lbl: "★ Vigentes / Campeones", color: "#1d4ed8", filter: "CHAMPION" },
    { num: c.find,  lbl: "🧪 Hallazgos / Explorados", color: "#0f766e", filter: "FINDING" },
    { num: c.arch,  lbl: "✖ Antiguos / Descartados", color: "#64748b", filter: "ARCHIVED" },
    { num: c.next,  lbl: "🧭 Por Explorar", color: "#d97706", filter: "NEXT" }
  ];
  const el = document.getElementById("kpiStrip");
  el.innerHTML = "";
  items.forEach(it => {
    const d = document.createElement("div");
    d.className = "kpi";
    d.innerHTML = `<div class="kpi-num" style="color:${it.color}">${it.num}</div><div class="kpi-lbl">${it.lbl}</div>`;
    d.onclick = () => { activeCat4 = activeCat4 === it.filter ? "ALL" : it.filter; buildFilters(); renderAll(); };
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
  const allChip = document.createElement("div");
  allChip.className = "chip" + (activeCat4 === "ALL" ? " active" : "");
  allChip.textContent = "Todos (" + nodes.filter(isVisibleByArchive).length + ")";
  allChip.onclick = () => { activeCat4 = "ALL"; buildFilters(); renderAll(); };
  container.appendChild(allChip);

  Object.entries(CAT4_META).forEach(([key, meta]) => {
    const count = nodes.filter(n => n.cat4 === key && isVisibleByArchive(n)).length;
    const chip = document.createElement("div");
    chip.className = "chip" + (activeCat4 === key ? " active" : "");
    chip.innerHTML = `<span class="dot" style="background:${meta.color}"></span>${meta.label} (${count})`;
    chip.onclick = () => { activeCat4 = activeCat4 === key ? "ALL" : key; buildFilters(); renderAll(); };
    container.appendChild(chip);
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
  if (activeCat4 !== "ALL" && node.cat4 !== activeCat4) return false;
  if (!searchQuery) return true;
  const hay = (node.id + " " + (node.date||"") + " " + (node.pillar||"") + " " + node.label + " " + node.subtitle + " " + node.metrics + " " + node.hypothesis).toLowerCase();
  return hay.includes(searchQuery.toLowerCase());
}

function computeLayout() {
  const NODE_W = 282, NODE_H = 74, H_GAP = 72, V_GAP = 14;
  const visibleNodes = [], edges = [];
  function measure(id, depth) {
    const node = getNode(id);
    if (!node) return { height: NODE_H, children: [] };
    const kids = (collapsed.has(id) && id !== focusRootId) ? [] : getChildren(id);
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
  if (rootTree.node) place(rootTree, 24, 34);
  return { visibleNodes, edges };
}

function renderMap() {
  document.getElementById("zPct").textContent = Math.round(view.scale * 100) + "%";
  const { visibleNodes, edges } = computeLayout();
  svg.innerHTML = "";
  const g = document.createElementNS("http://www.w3.org/2000/svg", "g");
  g.setAttribute("transform", `translate(${view.x},${view.y}) scale(${view.scale})`);
  svg.appendChild(g);

  edges.forEach(e => {
    const x1 = e.from.x + e.from.w, y1 = e.from.y + e.from.h / 2;
    const x2 = e.to.x, y2 = e.to.y + e.to.h / 2, mx = (x1 + x2) / 2;
    const meta = CAT4_META[e.to.node.cat4] || CAT4_META.CHAMPION;
    const isChamp = e.to.node.cat4 === "CHAMPION";
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.setAttribute("d", `M ${x1} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${x2} ${y2}`);
    path.setAttribute("fill", "none");
    path.setAttribute("stroke", meta.color);
    path.setAttribute("stroke-width", isChamp ? "3.0" : (e.to.node.cat4 === "ARCHIVED" ? "1.3" : "2.0"));
    path.setAttribute("stroke-opacity", matchesFilter(e.to.node) ? (isChamp ? "0.85" : "0.55") : "0.14");
    if (e.to.node.cat4 === "NEXT" || e.to.node.cat4 === "ARCHIVED") path.setAttribute("stroke-dasharray", "5,4");
    g.appendChild(path);
  });

  visibleNodes.forEach(item => {
    const n = item.node;
    const meta = CAT4_META[n.cat4] || CAT4_META.CHAMPION;
    const match = matchesFilter(n);
    const isSel = n.id === selectedId;
    const kids = getChildren(n.id);
    const isCol = collapsed.has(n.id) && n.id !== focusRootId;
    const isRoot = n.id === focusRootId;
    const isArch = n.cat4 === "ARCHIVED";

    const ng = document.createElementNS("http://www.w3.org/2000/svg", "g");
    ng.setAttribute("transform", `translate(${item.x},${item.y})`);
    ng.setAttribute("opacity", match ? (isArch ? "0.72" : "1") : "0.18");
    ng.style.cursor = "pointer";

    const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    rect.setAttribute("width", item.w); rect.setAttribute("height", item.h);
    rect.setAttribute("rx", isRoot ? "13" : "9");
    rect.setAttribute("fill", isRoot ? meta.color : (isArch ? "#f8fafc" : "var(--background, #ffffff)"));
    rect.setAttribute("stroke", isSel ? "#0f172a" : meta.color);
    rect.setAttribute("stroke-width", isSel ? "3" : (n.cat4 === "CHAMPION" ? "2.2" : "1.4"));
    ng.appendChild(rect);

    if (!isRoot) {
      const bar = document.createElementNS("http://www.w3.org/2000/svg", "rect");
      bar.setAttribute("x", "0"); bar.setAttribute("y", "0"); bar.setAttribute("width", "6"); bar.setAttribute("height", item.h);
      bar.setAttribute("rx", "3"); bar.setAttribute("fill", meta.color);
      ng.appendChild(bar);
    }

    const title = document.createElementNS("http://www.w3.org/2000/svg", "text");
    title.setAttribute("x", "13"); title.setAttribute("y", "20");
    title.setAttribute("font-size", isRoot ? "13" : "11.5"); title.setAttribute("font-weight", "700");
    title.setAttribute("fill", isRoot ? "#ffffff" : "var(--foreground, #171717)");
    title.textContent = n.label.length > 36 ? n.label.slice(0, 35) + "…" : n.label;
    ng.appendChild(title);

    const metricLine = document.createElementNS("http://www.w3.org/2000/svg", "text");
    metricLine.setAttribute("x", "13"); metricLine.setAttribute("y", "38");
    metricLine.setAttribute("font-size", "10"); metricLine.setAttribute("font-family", "ui-monospace, SFMono-Regular, Menlo, monospace");
    metricLine.setAttribute("fill", isRoot ? "#e0e7ff" : meta.fg);
    const mTxt = n.subtitle || n.metrics || "";
    metricLine.textContent = mTxt.length > 41 ? mTxt.slice(0, 40) + "…" : mTxt;
    ng.appendChild(metricLine);

    const metaTxt = document.createElementNS("http://www.w3.org/2000/svg", "text");
    metaTxt.setAttribute("x", "13"); metaTxt.setAttribute("y", "59");
    metaTxt.setAttribute("font-size", "9.5"); metaTxt.setAttribute("font-weight", "700");
    metaTxt.setAttribute("fill", isRoot ? "#c7d2fe" : "var(--muted-foreground, #64748b)");
    metaTxt.textContent = `${n.date || "—"} · ${meta.short}`;
    ng.appendChild(metaTxt);

    // "Detalle ↗" button inside card
    const detG = document.createElementNS("http://www.w3.org/2000/svg", "g");
    detG.setAttribute("transform", `translate(${item.w - (kids.length && !isRoot ? 82 : 68)}, 46)`);
    detG.style.cursor = "pointer";
    const detBg = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    detBg.setAttribute("width", "60"); detBg.setAttribute("height", "20"); detBg.setAttribute("rx", "5");
    detBg.setAttribute("fill", isRoot ? "rgba(255,255,255,0.22)" : meta.bg);
    detBg.setAttribute("stroke", isRoot ? "#ffffff" : meta.color); detBg.setAttribute("stroke-width", "1");
    const detLbl = document.createElementNS("http://www.w3.org/2000/svg", "text");
    detLbl.setAttribute("x", "30"); detLbl.setAttribute("y", "13.5"); detLbl.setAttribute("text-anchor", "middle");
    detLbl.setAttribute("font-size", "9.5"); detLbl.setAttribute("font-weight", "700");
    detLbl.setAttribute("fill", isRoot ? "#ffffff" : meta.fg); detLbl.textContent = "Detalle ↗";
    detG.appendChild(detBg); detG.appendChild(detLbl);
    detG.onclick = ev => { ev.stopPropagation(); selectedId = n.id; openDetailDrawer(n.id); renderBreadcrumbs(); renderMap(); };
    ng.appendChild(detG);

    if (kids.length > 0 && !isRoot) {
      const badgeG = document.createElementNS("http://www.w3.org/2000/svg", "g");
      badgeG.setAttribute("transform", `translate(${item.w}, ${item.h / 2})`);
      const c = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      c.setAttribute("r", "11"); c.setAttribute("fill", isCol ? meta.color : "var(--card, #f8fafc)");
      c.setAttribute("stroke", meta.color); c.setAttribute("stroke-width", "1.7");
      const t = document.createElementNS("http://www.w3.org/2000/svg", "text");
      t.setAttribute("text-anchor", "middle"); t.setAttribute("y", "3.5"); t.setAttribute("font-size", "9.5"); t.setAttribute("font-weight", "700");
      t.setAttribute("fill", isCol ? "#ffffff" : meta.color); t.textContent = isCol ? ("+" + kids.length) : "−";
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
    const tr = document.createElement("tr");
    if (n.id === selectedId) tr.className = "selected";
    tr.innerHTML = `
      <td style="white-space:nowrap;font-family:var(--font-mono,monospace);font-size:11px;">${n.date || "—"}</td>
      <td style="font-family:var(--font-mono,monospace);font-weight:700;white-space:nowrap;">${n.id}</td>
      <td style="white-space:nowrap;color:var(--muted-foreground,#64748b);">${n.pillar || n.phase || ""}</td>
      <td><strong>${n.label}</strong></td>
      <td><span class="st-pill" style="background:${meta.bg};color:${meta.fg}">${meta.label}</span></td>
      <td style="font-family:var(--font-mono,monospace);font-size:11px;">${n.metrics || n.subtitle || ""}</td>
      <td><button class="btn" style="padding:2px 7px;font-size:10.5px;">Detalle ↗</button></td>
    `;
    tr.onclick = () => { selectedId = n.id; openDetailDrawer(n.id); renderBreadcrumbs(); renderTable(); };
    tbody.appendChild(tr);
  });
}

function openDetailDrawer(id) {
  const n = getNode(id) || nodes[0];
  const meta = CAT4_META[n.cat4] || CAT4_META.CHAMPION;
  const badge = document.getElementById("insBadge");
  badge.textContent = meta.label + " · " + n.id;
  badge.style.background = meta.bg; badge.style.color = meta.fg;
  document.getElementById("insDate").textContent = "📅 " + (n.date || "Sin fecha");
  document.getElementById("insTitle").textContent = n.label;
  document.getElementById("insPath").textContent = getPath(n.id).map(x => x.id).join(" › ");
  document.getElementById("insDesc").textContent = n.description || n.hypothesis || "—";
  document.getElementById("insHyp").textContent = n.hypothesis || "—";
  document.getElementById("insMethod").textContent = n.method || "—";
  document.getElementById("insDec").textContent = n.decision || "—";

  const mp = document.getElementById("insMetricPills");
  mp.innerHTML = "";
  (n.metrics || n.subtitle || "—").split(/[|;]/).map(s => s.trim()).filter(Boolean).forEach(part => {
    const sp = document.createElement("span"); sp.className = "metric-pill"; sp.textContent = part; mp.appendChild(sp);
  });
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
  const bw = maxX - minX + 44, bh = maxY - minY + 54;
  const rect = wrap.getBoundingClientRect();
  const scale = Math.min(1.0, Math.max(0.18, Math.min(rect.width / bw, rect.height / bh)));
  view.scale = scale;
  view.x = (rect.width - bw * scale) / 2 - minX * scale + 22 * scale;
  view.y = (rect.height - bh * scale) / 2 - minY * scale + 24 * scale;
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

// Switch grouping: Approach vs Chrono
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

// Toggle Hide Archived/Legacy
document.getElementById("btnHideArchived").onclick = () => {
  hideArchived = !hideArchived;
  const btn = document.getElementById("btnHideArchived");
  btn.classList.toggle("btn-toggle-on", hideArchived);
  btn.textContent = hideArchived ? "Mostrando solo vigente/activo ✓" : "Ocultar antiguo / descartado";
  buildFilters(); renderAll(); setTimeout(fitView, 30);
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
    document.getElementById("mStatus").value = cur.cat4; document.getElementById("mHyp").value = cur.hypothesis || "";
    document.getElementById("mMetrics").value = cur.metrics || ""; document.getElementById("mDec").value = cur.decision || "";
  } else {
    document.getElementById("modalTitle").textContent = "Nueva rama experimental";
    document.getElementById("parentField").style.display = "flex"; sel.value = cur.id;
    document.getElementById("mId").disabled = false; document.getElementById("mId").value = "";
    document.getElementById("mDate").value = new Date().toISOString().slice(0, 10);
    document.getElementById("mLabel").value = ""; document.getElementById("mStatus").value = "NEXT";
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
      cur.hypothesis = document.getElementById("mHyp").value.trim(); cur.description = cur.hypothesis;
      cur.metrics = document.getElementById("mMetrics").value.trim(); cur.subtitle = cur.metrics;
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
    nodes.push({
      id, parent_id: pid, group: parent ? parent.group : "future", pillar: parent ? parent.pillar : "FUTURO",
      phase: "NUEVA", date: document.getElementById("mDate").value.trim() || "Pendiente",
      label: document.getElementById("mLabel").value.trim() || id, subtitle: metrics,
      status: c4, cat4: c4, hypothesis: hyp, description: hyp, method: "Añadido desde v4",
      metrics, decision: document.getElementById("mDec").value.trim() || "Borrador",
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
document.getElementById("btnExportSvg").onclick = () => { downloadFile(new XMLSerializer().serializeToString(svg), "ltd_attack_mindmap_v4.svg", "image/svg+xml;charset=utf-8"); showToast("SVG descargado"); };
document.getElementById("btnExportJson").onclick = async () => {
  const payload = JSON.stringify({ meta: RAW_DATA.meta, nodes }, null, 2);
  downloadFile(payload, "research_tree.json", "application/json;charset=utf-8");
  try { await navigator.clipboard.writeText(payload); } catch {}
  showToast("JSON descargado y copiado");
};
document.getElementById("btnExportCsv").onclick = () => {
  const cols = ["id","parent_id","pillar","date","label","cat4","metrics","decision","evidence"];
  const esc = v => '"' + String(v ?? "").replace(/"/g, '""') + '"';
  downloadFile([cols.join(","), ...nodes.map(n => cols.map(c => esc(n[c])).join(","))].join("\n"), "ltd_attack_research_tree_v4.csv", "text/csv;charset=utf-8");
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
    print(f"Generated v4 {OUT_HTML} ({len(html)} bytes) and {OUT_MERMAID} ({len(mermaid_md)} bytes)")


if __name__ == "__main__":
    main()
