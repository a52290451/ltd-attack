#!/usr/bin/env python3
"""Generate v3 full-width Mind-Map + Metrics Table workspace HTML (with slide-over
detail drawer, 'Detalle' button on every card, 4-level depth controls, breadcrumbs,
dates, search navigator, keyboard shortcuts, and SVG/JSON/CSV export) + modular
Mermaid docs from docs/governance/research_tree.json. Stdlib only."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TREE_JSON = ROOT / "docs" / "governance" / "research_tree.json"
OUT_HTML = ROOT / "docs" / "governance" / "research_mindmap.html"
OUT_MERMAID = ROOT / "docs" / "governance" / "RESEARCH_MAP_MERMAID.md"


def build_mermaid(data: dict) -> str:
    nodes = data["nodes"]
    by_id = {n["id"]: n for n in nodes}
    groups: dict[str, list[dict]] = {}
    for n in nodes:
        groups.setdefault(n["group"], []).append(n)

    def safe_id(nid: str) -> str:
        return "n_" + "".join(ch if ch.isalnum() else "_" for ch in nid)

    def safe_label(text: str) -> str:
        return text.replace('"', "'").replace("\n", " ")

    lines = [
        "# LTD-Attack — Mapas Mermaid Modulares v3 (4 niveles, Auto-generados)",
        "",
        f"> Fuente única: `docs/governance/research_tree.json` ({len(nodes)} nodos · actualizado: {data['meta']['updated']}).  ",
        "> Para regenerar: `python3 scripts/docs/render_research_mindmap.py`.",
        "",
        "## 1. Mapa Maestro (Macro-Ramas y Subgrupos)",
        "",
        "```mermaid",
        "flowchart LR",
    ]
    top_nodes = [n for n in nodes if n["parent_id"] in (None, "LTD-ATTACK") or n["id"].startswith("SG-")]
    for n in top_nodes:
        lines.append(f'    {safe_id(n["id"])}["{safe_label(n["label"])} ({n.get("date","")})"]')
    for n in top_nodes:
        if n["parent_id"]:
            lines.append(f'    {safe_id(n["parent_id"])} --> {safe_id(n["id"])}')
    lines.extend(["```", ""])

    group_titles = [
        ("legacy", "2. Antecedentes y Auditoría"),
        ("macro_fe", "3. Ingeniería Macro V2 (00–06B-R1)"),
        ("macro_ltd", "4. Macro Longitudinal LTD (06C–07G)"),
        ("hybrid", "5. Micro y Híbrido Base (08A–08G)"),
        ("holdout", "6. Holdout y Concept Drift (09A–10C)"),
        ("robust_macro", "7. Robustez Macro — Fase 11 (11A–11L)"),
        ("robust_micro_hyb", "8. Robustez Micro/Hybrid y P15 (12A–15D)"),
        ("sota", "9. Benchmark SOTA — 7 Baselines (Zeus)"),
        ("future", "10. Qué Falta por Hacer y Explorar"),
    ]
    for gkey, gtitle in group_titles:
        gnodes = groups.get(gkey, [])
        if not gnodes:
            continue
        lines.extend([f"## {gtitle}", "", "```mermaid", "flowchart LR"])
        for n in gnodes:
            short_m = (n.get("subtitle") or "")[:40]
            lines.append(f'    {safe_id(n["id"])}["{safe_label(n["label"])} | {safe_label(short_m)}"]')
        for n in gnodes:
            pid = n["parent_id"]
            if pid and pid in by_id and by_id[pid]["group"] == gkey:
                lines.append(f'    {safe_id(pid)} --> {safe_id(n["id"])}')
        lines.extend(["```", ""])
    return "\n".join(lines)


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LTD-Attack — Mapa Mental Dinámico v3</title>
<style>
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    width: 100%;
    background: var(--background, #ffffff);
    color: var(--foreground, #171717);
    font-family: var(--font-sans, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif);
    font-size: 13px;
    line-height: 1.4;
  }
  .workspace {
    width: 100%;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .kpi-strip {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
    gap: 7px;
  }
  .kpi {
    background: var(--card, #f8fafc);
    border: 1px solid var(--border, #e2e8f0);
    border-radius: var(--radius, 9px);
    padding: 7px 10px;
    cursor: pointer;
    transition: border-color 0.15s;
  }
  .kpi:hover { border-color: var(--primary, #2563eb); }
  .kpi-num { font-size: 17px; font-weight: 800; line-height: 1.1; }
  .kpi-lbl { font-size: 10.5px; color: var(--muted-foreground, #64748b); font-weight: 600; margin-top: 2px; }

  .toolbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
    padding: 8px 10px;
    background: var(--card, #f8fafc);
    border: 1px solid var(--border, #e2e8f0);
    border-radius: var(--radius, 9px);
  }
  .sep { width: 1px; height: 22px; background: var(--border, #cbd5e1); margin: 0 2px; }
  .search-wrap { display: inline-flex; align-items: center; gap: 4px; }
  .search-input, .select-input {
    padding: 5px 8px;
    border-radius: var(--radius, 7px);
    border: 1px solid var(--input, #cbd5e1);
    background: var(--background, #ffffff);
    color: var(--foreground, #171717);
    font-size: 12px;
  }
  .search-input { width: 185px; }
  .select-input { max-width: 225px; }
  .match-badge {
    font-size: 11px;
    font-weight: 700;
    color: var(--primary, #2563eb);
    padding: 0 4px;
    display: none;
  }
  .btn {
    padding: 5px 9px;
    border-radius: var(--radius, 7px);
    border: 1px solid var(--border, #cbd5e1);
    background: var(--background, #ffffff);
    color: var(--foreground, #171717);
    font-size: 11.5px;
    font-weight: 600;
    cursor: pointer;
    white-space: nowrap;
  }
  .btn:hover { background: var(--accent, #f1f5f9); color: var(--accent-foreground, #0f172a); }
  .btn-active {
    background: var(--secondary, #dbeafe);
    color: var(--secondary-foreground, #1e3a8a);
    border-color: var(--primary, #2563eb);
  }
  .btn-primary {
    background: var(--primary, #2563eb);
    color: var(--primary-foreground, #ffffff);
    border-color: transparent;
  }
  .btn-primary:hover { opacity: 0.92; background: var(--primary, #2563eb); color: var(--primary-foreground, #ffffff); }

  .subbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }
  .filters { display: flex; flex-wrap: wrap; gap: 5px; align-items: center; }
  .chip {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 3px 8px;
    border-radius: 999px;
    border: 1px solid var(--border, #cbd5e1);
    background: var(--card, #f8fafc);
    color: var(--foreground, #171717);
    font-size: 11px;
    font-weight: 600;
    cursor: pointer;
    user-select: none;
  }
  .chip.active {
    border-color: var(--primary, #2563eb);
    background: var(--accent, #dbeafe);
    color: var(--accent-foreground, #1e3a8a);
  }
  .dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }

  .breadcrumbs {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 5px;
    font-size: 11.5px;
    color: var(--muted-foreground, #64748b);
    padding: 4px 10px;
    background: var(--card, #f8fafc);
    border: 1px solid var(--border, #e2e8f0);
    border-radius: 8px;
  }
  .crumb {
    cursor: pointer;
    font-weight: 600;
    color: var(--foreground, #1e293b);
    padding: 1px 5px;
    border-radius: 4px;
  }
  .crumb:hover { background: var(--accent, #e2e8f0); }

  .stage {
    position: relative;
    width: 100%;
  }
  .canvas-wrap {
    position: relative;
    width: 100%;
    height: 660px;
    background: var(--card, #f8fafc);
    border: 1px solid var(--border, #e2e8f0);
    border-radius: var(--radius, 10px);
    overflow: hidden;
    cursor: grab;
  }
  .canvas-wrap:active { cursor: grabbing; }
  svg#mindmap { width: 100%; height: 100%; display: block; }

  .canvas-hint {
    position: absolute;
    left: 10px;
    bottom: 10px;
    font-size: 11px;
    color: var(--muted-foreground, #64748b);
    background: var(--background, rgba(255,255,255,0.92));
    border: 1px solid var(--border, #e2e8f0);
    padding: 4px 8px;
    border-radius: 6px;
    pointer-events: none;
  }
  .zoom-controls {
    position: absolute;
    right: 12px;
    bottom: 12px;
    display: flex;
    align-items: center;
    gap: 4px;
    background: var(--background, rgba(255,255,255,0.94));
    border: 1px solid var(--border, #cbd5e1);
    padding: 4px;
    border-radius: 8px;
    box-shadow: 0 2px 8px rgba(15,23,42,0.08);
  }
  .zoom-pct {
    font-family: var(--font-mono, monospace);
    font-size: 11px;
    font-weight: 700;
    min-width: 40px;
    text-align: center;
  }

  .table-wrap {
    display: none;
    width: 100%;
    height: 660px;
    overflow: auto;
    background: var(--card, #f8fafc);
    border: 1px solid var(--border, #e2e8f0);
    border-radius: var(--radius, 10px);
  }
  table.exp-table { width: 100%; border-collapse: collapse; font-size: 11.5px; }
  table.exp-table th {
    position: sticky; top: 0;
    background: var(--secondary, #e2e8f0);
    color: var(--secondary-foreground, #0f172a);
    text-align: left; padding: 8px 9px; font-weight: 700;
    border-bottom: 1px solid var(--border, #cbd5e1);
    cursor: pointer;
  }
  table.exp-table td { padding: 7px 9px; border-bottom: 1px solid var(--border, #e2e8f0); vertical-align: top; }
  table.exp-table tr { cursor: pointer; }
  table.exp-table tr:hover { background: var(--accent, #f1f5f9); }
  table.exp-table tr.selected { background: var(--accent, #dbeafe); }
  .st-pill { display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 10px; font-weight: 700; white-space: nowrap; }

  /* Slide-over Detail Drawer (keeps map 100% full width!) */
  .drawer {
    position: absolute;
    top: 0;
    right: 0;
    width: min(410px, 92vw);
    height: 100%;
    background: var(--popover, #ffffff);
    color: var(--popover-foreground, #171717);
    border-left: 1px solid var(--border, #cbd5e1);
    border-top-right-radius: var(--radius, 10px);
    border-bottom-right-radius: var(--radius, 10px);
    box-shadow: -8px 0 24px rgba(15, 23, 42, 0.14);
    padding: 16px;
    display: none;
    flex-direction: column;
    gap: 10px;
    overflow-y: auto;
    z-index: 30;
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
    font-size: 11px;
    font-weight: 600;
    background: var(--card, #f8fafc);
    border: 1px solid var(--border, #cbd5e1);
    border-radius: 6px;
    padding: 4px 8px;
  }
  .ev-link {
    font-family: var(--font-mono, monospace);
    font-size: 11px;
    color: var(--primary, #2563eb);
    text-decoration: none;
    word-break: break-all;
  }
  .ev-link:hover { text-decoration: underline; }
  .ins-actions { display: flex; flex-wrap: wrap; gap: 6px; margin-top: auto; padding-top: 10px; border-top: 1px solid var(--border, #e2e8f0); }

  .modal-backdrop {
    display: none; position: fixed; inset: 0;
    background: rgba(15, 23, 42, 0.48);
    align-items: center; justify-content: center; z-index: 50;
  }
  .modal-backdrop.open { display: flex; }
  .modal {
    width: min(500px, 92vw);
    background: var(--popover, #ffffff);
    color: var(--popover-foreground, #171717);
    border: 1px solid var(--border, #e2e8f0);
    border-radius: var(--radius, 12px);
    padding: 18px;
    display: flex; flex-direction: column; gap: 9px;
  }
  .modal h3 { margin: 0; font-size: 15px; }
  .field { display: flex; flex-direction: column; gap: 3px; }
  .field label { font-size: 11px; font-weight: 600; color: var(--muted-foreground, #475569); }
  .field input, .field select, .field textarea {
    padding: 6px 8px; border-radius: 6px;
    border: 1px solid var(--input, #cbd5e1);
    background: var(--background, #ffffff); color: var(--foreground, #171717);
    font-family: inherit; font-size: 12px;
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
<div class="workspace" id="workspaceRoot">
  <div class="kpi-strip" id="kpiStrip"></div>

  <div class="toolbar">
    <button class="btn btn-active" id="btnViewMap">Mapa Mental</button>
    <button class="btn" id="btnViewTable">Tabla + Cronología</button>
    <span class="sep"></span>
    <select class="select-input" id="focusBranch" title="Enfocar rama"></select>
    <span class="sep"></span>
    <span style="font-size:11px;font-weight:700;color:var(--muted-foreground,#64748b);">Profundidad:</span>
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
      <div class="canvas-hint">Arrastra para mover · Rueda o +/- para zoom · Pulsa "Detalle ↗" en cualquier tarjeta para ver el expediente completo · Tecla F ajusta vista</div>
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
            <th data-sort="phase">Fase ↕</th>
            <th data-sort="label">Experimento / Grupo ↕</th>
            <th data-sort="status">Estado ↕</th>
            <th>Resultados / Métricas</th>
            <th>Acción</th>
          </tr>
        </thead>
        <tbody id="tableBody"></tbody>
      </table>
    </div>

    <aside class="drawer" id="detailDrawer">
      <div class="drawer-top">
        <span class="ins-badge" id="insBadge">FROZEN</span>
        <span class="date-pill" id="insDate">2026-12-14</span>
        <button class="btn" id="btnCloseDrawer" title="Cerrar (Esc)">✕</button>
      </div>
      <h2 class="ins-title" id="insTitle">LTD-Attack</h2>
      <p class="ins-path" id="insPath"></p>

      <div class="ins-section">
        <div class="ins-label">Descripción Completa</div>
        <p class="ins-val" id="insDesc"></p>
      </div>
      <div class="ins-section">
        <div class="ins-label">Hipótesis / Pregunta Científica</div>
        <p class="ins-val" id="insHyp"></p>
      </div>
      <div class="ins-section">
        <div class="ins-label">Método, Algoritmo y Control</div>
        <p class="ins-val" id="insMethod"></p>
      </div>
      <div class="ins-section">
        <div class="ins-label">Métricas y Resultados Obtenidos</div>
        <div class="metric-pills" id="insMetricPills"></div>
      </div>
      <div class="ins-section">
        <div class="ins-label">Decisión Científica y Política de Datos</div>
        <p class="ins-val" id="insDec"></p>
      </div>
      <div class="ins-section">
        <div class="ins-label">Evidencia en GitHub</div>
        <a class="ev-link" id="insEvLink" href="#" target="_blank" rel="noopener"></a>
      </div>
      <div class="ins-actions">
        <button class="btn" id="btnFocusHere">Enfocar sub-árbol</button>
        <button class="btn" id="btnEditNode">Editar</button>
        <button class="btn btn-primary" id="btnAddChild">+ Sub-rama aquí</button>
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
    <div class="field"><label>Título</label><input id="mLabel" placeholder="ej. 16A · Memoria por frescura controlada"></div>
    <div class="field">
      <label>Estado</label>
      <select id="mStatus">
        <option value="NEXT">NEXT (Por explorar)</option>
        <option value="DIAGNOSTIC">DIAGNOSTIC</option>
        <option value="RETAINED">RETAINED</option>
        <option value="PROMOTED">PROMOTED</option>
        <option value="FROZEN">FROZEN</option>
        <option value="REJECTED">REJECTED</option>
        <option value="EXCLUDED">EXCLUDED</option>
      </select>
    </div>
    <div class="field"><label>Descripción / Hipótesis</label><textarea id="mHyp" rows="2"></textarea></div>
    <div class="field"><label>Métricas / Resultados (separa con | o ;)</label><input id="mMetrics" placeholder="09B: 97.6% | Future-B: 50.8%"></div>
    <div class="field"><label>Decisión</label><input id="mDec" placeholder="Pendiente de gate"></div>
    <div style="display:flex;justify-content:flex-end;gap:8px;margin-top:4px;">
      <button class="btn" id="btnCancelModal">Cancelar</button>
      <button class="btn btn-primary" id="btnSaveModal">Guardar</button>
    </div>
  </div>
</div>

<div class="toast" id="toast">Listo</div>

<script>
const TREE_DATA = __TREE_JSON__;
const REPO_BASE = TREE_DATA.meta.repo_url || "https://github.com/a52290451/ltd-attack/blob/feature/macro-v2-historical-only/";

const STATUS_META = {
  FROZEN:     { label: "Congelado",    color: "#2563eb", bg: "#dbeafe", fg: "#1e3a8a" },
  PROMOTED:   { label: "Promovido",    color: "#16a34a", bg: "#dcfce7", fg: "#14532d" },
  RETAINED:   { label: "Retenido",     color: "#0d9488", bg: "#ccfbf1", fg: "#134e4a" },
  DIAGNOSTIC: { label: "Diagnóstico",  color: "#7c3aed", bg: "#ede9fe", fg: "#4c1d95" },
  REJECTED:   { label: "Descartado",   color: "#dc2626", bg: "#fee2e2", fg: "#7f1d1d" },
  EXCLUDED:   { label: "Excluido",     color: "#ea580c", bg: "#ffedd5", fg: "#7c2d12" },
  LEGACY:     { label: "Histórico",    color: "#64748b", bg: "#e2e8f0", fg: "#334155" },
  NEXT:       { label: "Por explorar", color: "#d97706", bg: "#fef3c7", fg: "#78350f" }
};

let nodes = JSON.parse(JSON.stringify(TREE_DATA.nodes));
let collapsed = new Set();
let focusRootId = "LTD-ATTACK";
let selectedId = "LTD-ATTACK";
let activeStatus = "ALL";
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

// Auto-expand to full screen height when opened directly in standalone browser (outside Orca iframe)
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
function getChildren(id) { return nodes.filter(n => n.parent_id === id); }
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
    const kids = getChildren(n.id);
    if (kids.length && getDepth(n.id) >= maxDepth) collapsed.add(n.id);
  });
  ["btnDepth1","btnDepth2","btnDepth3","btnDepthAll"].forEach(b => document.getElementById(b).classList.remove("btn-active"));
  const activeBtn = maxDepth === 1 ? "btnDepth1" : maxDepth === 2 ? "btnDepth2" : maxDepth === 3 ? "btnDepth3" : "btnDepthAll";
  document.getElementById(activeBtn).classList.add("btn-active");
  renderAll();
  setTimeout(fitView, 30);
}

function buildKpis() {
  const expNodes = nodes.filter(n => n.parent_id !== null && !n.id.startsWith("G-") && !n.id.startsWith("SG-"));
  const subGroups = nodes.filter(n => n.id.startsWith("SG-")).length;
  const counts = {
    total: expNodes.length,
    win: expNodes.filter(n => n.status === "FROZEN" || n.status === "PROMOTED").length,
    ret: expNodes.filter(n => n.status === "RETAINED" || n.status === "DIAGNOSTIC").length,
    rej: expNodes.filter(n => n.status === "REJECTED" || n.status === "EXCLUDED").length,
    next: expNodes.filter(n => n.status === "NEXT").length
  };
  const items = [
    { num: counts.total, lbl: `Experimentos (${subGroups} subgrupos)`, color: "#0f172a", filter: "ALL" },
    { num: counts.win,   lbl: "Congelados / Promovidos", color: "#2563eb", filter: "FROZEN" },
    { num: counts.ret,   lbl: "Retenidos / Diagnóstico", color: "#0d9488", filter: "DIAGNOSTIC" },
    { num: counts.rej,   lbl: "Descartados / Excluidos", color: "#dc2626", filter: "REJECTED" },
    { num: counts.next,  lbl: "Pendientes / Por explorar", color: "#d97706", filter: "NEXT" }
  ];
  const el = document.getElementById("kpiStrip");
  el.innerHTML = "";
  items.forEach(it => {
    const d = document.createElement("div");
    d.className = "kpi";
    d.innerHTML = `<div class="kpi-num" style="color:${it.color}">${it.num}</div><div class="kpi-lbl">${it.lbl}</div>`;
    d.onclick = () => { activeStatus = activeStatus === it.filter ? "ALL" : it.filter; buildFilters(); renderAll(); };
    el.appendChild(d);
  });
}

function buildFocusDropdown() {
  const sel = document.getElementById("focusBranch");
  sel.innerHTML = "";
  const list = [nodes[0], ...getChildren("LTD-ATTACK"), ...nodes.filter(n => n.id.startsWith("SG-"))];
  list.forEach(n => {
    const opt = document.createElement("option");
    opt.value = n.id;
    opt.textContent = n.id === "LTD-ATTACK" ? "Árbol completo (4 niveles)" : (n.id.startsWith("SG-") ? "   ↳ " + n.label : n.label);
    if (n.id === focusRootId) opt.selected = true;
    sel.appendChild(opt);
  });
}

function buildFilters() {
  const container = document.getElementById("statusFilters");
  container.innerHTML = "";
  const allChip = document.createElement("div");
  allChip.className = "chip" + (activeStatus === "ALL" ? " active" : "");
  allChip.textContent = "Todos (" + nodes.length + ")";
  allChip.onclick = () => { activeStatus = "ALL"; buildFilters(); renderAll(); };
  container.appendChild(allChip);

  Object.entries(STATUS_META).forEach(([key, meta]) => {
    const count = nodes.filter(n => n.status === key).length;
    if (!count) return;
    const chip = document.createElement("div");
    chip.className = "chip" + (activeStatus === key ? " active" : "");
    chip.innerHTML = `<span class="dot" style="background:${meta.color}"></span>${meta.label} (${count})`;
    chip.onclick = () => { activeStatus = activeStatus === key ? "ALL" : key; buildFilters(); renderAll(); };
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
    sp.textContent = p.label.length > 30 ? p.label.slice(0, 29) + "…" : p.label;
    sp.onclick = () => {
      selectedId = p.id;
      if (idx === 0) focusRootId = "LTD-ATTACK";
      collapsed.delete(p.id);
      buildFocusDropdown();
      renderAll();
      centerOnNode(p.id);
    };
    bc.appendChild(sp);
    if (idx < path.length - 1) {
      const sep = document.createElement("span");
      sep.textContent = "›";
      bc.appendChild(sep);
    }
  });
}

function matchesFilter(node) {
  const stOk = activeStatus === "ALL" || node.status === activeStatus;
  if (!stOk) return false;
  if (!searchQuery) return true;
  const hay = (node.id + " " + (node.date||"") + " " + node.phase + " " + node.label + " " + node.subtitle + " " + node.metrics + " " + node.hypothesis + " " + node.decision).toLowerCase();
  return hay.includes(searchQuery.toLowerCase());
}

function computeLayout() {
  const NODE_W = 278;
  const NODE_H = 74;
  const H_GAP = 70;
  const V_GAP = 14;
  const visibleNodes = [];
  const edges = [];

  function measure(id, depth) {
    const node = getNode(id);
    if (!node) return { height: NODE_H, children: [] };
    const kids = (collapsed.has(id) && id !== focusRootId) ? [] : getChildren(id);
    if (!kids.length) return { node, depth, height: NODE_H, children: [] };
    const sub = kids.map(k => measure(k.id, depth + 1));
    const totalH = sub.reduce((acc, s) => acc + s.height, 0) + V_GAP * (sub.length - 1);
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
  if (rootTree.node) place(rootTree, 24, 24);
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
    const x1 = e.from.x + e.from.w;
    const y1 = e.from.y + e.from.h / 2;
    const x2 = e.to.x;
    const y2 = e.to.y + e.to.h / 2;
    const mx = (x1 + x2) / 2;
    const meta = STATUS_META[e.to.node.status] || STATUS_META.FROZEN;
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.setAttribute("d", `M ${x1} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${x2} ${y2}`);
    path.setAttribute("fill", "none");
    path.setAttribute("stroke", meta.color);
    path.setAttribute("stroke-width", e.to.node.status === "REJECTED" ? "1.4" : "2.1");
    path.setAttribute("stroke-opacity", matchesFilter(e.to.node) ? "0.68" : "0.14");
    if (e.to.node.status === "NEXT" || e.to.node.status === "REJECTED") {
      path.setAttribute("stroke-dasharray", "5,4");
    }
    g.appendChild(path);
  });

  visibleNodes.forEach(item => {
    const n = item.node;
    const meta = STATUS_META[n.status] || STATUS_META.FROZEN;
    const match = matchesFilter(n);
    const isSel = n.id === selectedId;
    const kids = getChildren(n.id);
    const isCol = collapsed.has(n.id) && n.id !== focusRootId;
    const isRoot = n.id === focusRootId;

    const ng = document.createElementNS("http://www.w3.org/2000/svg", "g");
    ng.setAttribute("transform", `translate(${item.x},${item.y})`);
    ng.setAttribute("opacity", match ? "1" : "0.2");
    ng.style.cursor = "pointer";

    const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    rect.setAttribute("width", item.w);
    rect.setAttribute("height", item.h);
    rect.setAttribute("rx", isRoot ? "13" : "9");
    rect.setAttribute("fill", isRoot ? meta.color : "var(--background, #ffffff)");
    rect.setAttribute("stroke", isSel ? "#0f172a" : meta.color);
    rect.setAttribute("stroke-width", isSel ? "2.8" : "1.6");
    ng.appendChild(rect);

    if (!isRoot) {
      const bar = document.createElementNS("http://www.w3.org/2000/svg", "rect");
      bar.setAttribute("x", "0"); bar.setAttribute("y", "0");
      bar.setAttribute("width", "6"); bar.setAttribute("height", item.h);
      bar.setAttribute("rx", "3"); bar.setAttribute("fill", meta.color);
      ng.appendChild(bar);
    }

    // Line 1: Title
    const title = document.createElementNS("http://www.w3.org/2000/svg", "text");
    title.setAttribute("x", "13"); title.setAttribute("y", "20");
    title.setAttribute("font-size", isRoot ? "13" : "11.5");
    title.setAttribute("font-weight", "700");
    title.setAttribute("fill", isRoot ? "#ffffff" : "var(--foreground, #171717)");
    title.textContent = n.label.length > 35 ? n.label.slice(0, 34) + "…" : n.label;
    ng.appendChild(title);

    // Line 2: Metric
    const metricLine = document.createElementNS("http://www.w3.org/2000/svg", "text");
    metricLine.setAttribute("x", "13"); metricLine.setAttribute("y", "38");
    metricLine.setAttribute("font-size", "10");
    metricLine.setAttribute("font-family", "ui-monospace, SFMono-Regular, Menlo, monospace");
    metricLine.setAttribute("fill", isRoot ? "#e0e7ff" : meta.fg);
    const mTxt = n.subtitle || n.metrics || "";
    metricLine.textContent = mTxt.length > 40 ? mTxt.slice(0, 39) + "…" : mTxt;
    ng.appendChild(metricLine);

    // Line 3: Date + Status
    const metaTxt = document.createElementNS("http://www.w3.org/2000/svg", "text");
    metaTxt.setAttribute("x", "13"); metaTxt.setAttribute("y", "59");
    metaTxt.setAttribute("font-size", "9.5");
    metaTxt.setAttribute("font-weight", "600");
    metaTxt.setAttribute("fill", isRoot ? "#c7d2fe" : "var(--muted-foreground, #64748b)");
    metaTxt.textContent = `${n.date || "—"} · ${meta.label}`;
    ng.appendChild(metaTxt);

    // "Detalle ↗" button directly inside EVERY card!
    const detG = document.createElementNS("http://www.w3.org/2000/svg", "g");
    detG.setAttribute("transform", `translate(${item.w - (kids.length && !isRoot ? 82 : 68)}, 46)`);
    detG.style.cursor = "pointer";
    const detBg = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    detBg.setAttribute("width", "60");
    detBg.setAttribute("height", "20");
    detBg.setAttribute("rx", "5");
    detBg.setAttribute("fill", isRoot ? "rgba(255,255,255,0.22)" : meta.bg);
    detBg.setAttribute("stroke", isRoot ? "#ffffff" : meta.color);
    detBg.setAttribute("stroke-width", "1");
    const detLbl = document.createElementNS("http://www.w3.org/2000/svg", "text");
    detLbl.setAttribute("x", "30");
    detLbl.setAttribute("y", "13.5");
    detLbl.setAttribute("text-anchor", "middle");
    detLbl.setAttribute("font-size", "9.5");
    detLbl.setAttribute("font-weight", "700");
    detLbl.setAttribute("fill", isRoot ? "#ffffff" : meta.fg);
    detLbl.textContent = "Detalle ↗";
    detG.appendChild(detBg);
    detG.appendChild(detLbl);
    detG.onclick = (ev) => {
      ev.stopPropagation();
      selectedId = n.id;
      openDetailDrawer(n.id);
      renderBreadcrumbs();
      renderMap();
    };
    ng.appendChild(detG);

    // Expand/Collapse badge
    if (kids.length > 0 && !isRoot) {
      const badgeG = document.createElementNS("http://www.w3.org/2000/svg", "g");
      badgeG.setAttribute("transform", `translate(${item.w}, ${item.h / 2})`);
      const c = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      c.setAttribute("r", "11");
      c.setAttribute("fill", isCol ? meta.color : "var(--card, #f8fafc)");
      c.setAttribute("stroke", meta.color);
      c.setAttribute("stroke-width", "1.7");
      const t = document.createElementNS("http://www.w3.org/2000/svg", "text");
      t.setAttribute("text-anchor", "middle");
      t.setAttribute("y", "3.5");
      t.setAttribute("font-size", "9.5");
      t.setAttribute("font-weight", "700");
      t.setAttribute("fill", isCol ? "#ffffff" : meta.color);
      t.textContent = isCol ? ("+" + kids.length) : "−";
      badgeG.appendChild(c); badgeG.appendChild(t);
      badgeG.onclick = (ev) => {
        ev.stopPropagation();
        if (collapsed.has(n.id)) collapsed.delete(n.id); else collapsed.add(n.id);
        renderMap();
      };
      ng.appendChild(badgeG);
    }

    ng.onclick = (ev) => {
      ev.stopPropagation();
      selectedId = n.id;
      renderBreadcrumbs();
      if (drawer.classList.contains("open")) openDetailDrawer(n.id);
      renderMap();
    };
    ng.ondblclick = (ev) => {
      ev.stopPropagation();
      if (kids.length && !isRoot) {
        if (collapsed.has(n.id)) collapsed.delete(n.id); else collapsed.add(n.id);
        renderMap();
      } else {
        openDetailDrawer(n.id);
      }
    };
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
    const meta = STATUS_META[n.status] || STATUS_META.FROZEN;
    const tr = document.createElement("tr");
    if (n.id === selectedId) tr.className = "selected";
    tr.innerHTML = `
      <td style="white-space:nowrap;font-family:var(--font-mono,monospace);font-size:11px;">${n.date || "—"}</td>
      <td style="font-family:var(--font-mono,monospace);font-weight:700;white-space:nowrap;">${n.id}</td>
      <td style="white-space:nowrap;color:var(--muted-foreground,#64748b);">${n.phase || ""}</td>
      <td><strong>${n.label}</strong></td>
      <td><span class="st-pill" style="background:${meta.bg};color:${meta.fg}">${meta.label}</span></td>
      <td style="font-family:var(--font-mono,monospace);font-size:11px;">${n.metrics || n.subtitle || ""}</td>
      <td><button class="btn" style="padding:2px 7px;font-size:10.5px;">Detalle ↗</button></td>
    `;
    tr.onclick = () => {
      selectedId = n.id;
      openDetailDrawer(n.id);
      renderBreadcrumbs();
      renderTable();
    };
    tbody.appendChild(tr);
  });
}

function openDetailDrawer(id) {
  const n = getNode(id) || nodes[0];
  const meta = STATUS_META[n.status] || STATUS_META.FROZEN;
  const badge = document.getElementById("insBadge");
  badge.textContent = meta.label.toUpperCase() + " · " + n.id;
  badge.style.background = meta.bg;
  badge.style.color = meta.fg;
  document.getElementById("insDate").textContent = "📅 " + (n.date || "Sin fecha");
  document.getElementById("insTitle").textContent = n.label;
  document.getElementById("insPath").textContent = getPath(n.id).map(x => x.id).join(" › ");
  document.getElementById("insDesc").textContent = n.description || n.hypothesis || "—";
  document.getElementById("insHyp").textContent = n.hypothesis || "—";
  document.getElementById("insMethod").textContent = n.method || "—";
  document.getElementById("insDec").textContent = n.decision || "—";

  const mp = document.getElementById("insMetricPills");
  mp.innerHTML = "";
  const rawM = n.metrics || n.subtitle || "—";
  rawM.split(/[|;]/).map(s => s.trim()).filter(Boolean).forEach(part => {
    const sp = document.createElement("span");
    sp.className = "metric-pill";
    sp.textContent = part;
    mp.appendChild(sp);
  });

  const evLink = document.getElementById("insEvLink");
  const ev = n.evidence || "";
  evLink.textContent = ev || "—";
  evLink.href = ev && !ev.startsWith("http") ? (REPO_BASE + ev) : (ev || "#");

  drawer.classList.add("open");
}

function renderAll() {
  buildKpis();
  renderBreadcrumbs();
  if (viewMode === "map") {
    wrap.style.display = "block";
    tableWrap.style.display = "none";
    renderMap();
  } else {
    wrap.style.display = "none";
    tableWrap.style.display = "block";
    renderTable();
  }
}

function fitView() {
  const { visibleNodes } = computeLayout();
  if (!visibleNodes.length) return;
  const minX = Math.min(...visibleNodes.map(v => v.x));
  const minY = Math.min(...visibleNodes.map(v => v.y));
  const maxX = Math.max(...visibleNodes.map(v => v.x + v.w));
  const maxY = Math.max(...visibleNodes.map(v => v.y + v.h));
  const bw = maxX - minX + 44;
  const bh = maxY - minY + 44;
  const rect = wrap.getBoundingClientRect();
  const scale = Math.min(1.0, Math.max(0.18, Math.min(rect.width / bw, rect.height / bh)));
  view.scale = scale;
  view.x = (rect.width - bw * scale) / 2 - minX * scale + 22 * scale;
  view.y = (rect.height - bh * scale) / 2 - minY * scale + 22 * scale;
  renderMap();
}

function centerOnNode(id) {
  // Expand ancestors so node is visible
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
  t.textContent = msg;
  t.classList.add("show");
  setTimeout(() => t.classList.remove("show"), 2400);
}

// Pan & Zoom
wrap.addEventListener("mousedown", e => { dragging = true; dragStart = { x: e.clientX - view.x, y: e.clientY - view.y }; });
window.addEventListener("mousemove", e => { if (!dragging) return; view.x = e.clientX - dragStart.x; view.y = e.clientY - dragStart.y; renderMap(); });
window.addEventListener("mouseup", () => { dragging = false; });
wrap.addEventListener("wheel", e => {
  e.preventDefault();
  const factor = e.deltaY < 0 ? 1.12 : 0.89;
  view.scale = Math.min(2.0, Math.max(0.15, view.scale * factor));
  renderMap();
}, { passive: false });

document.getElementById("zIn").onclick = () => { view.scale = Math.min(2.0, view.scale * 1.18); renderMap(); };
document.getElementById("zOut").onclick = () => { view.scale = Math.max(0.15, view.scale * 0.84); renderMap(); };
document.getElementById("zReset").onclick = () => { view.scale = 1.0; renderMap(); };
document.getElementById("zFit").onclick = fitView;
document.getElementById("zCenter").onclick = () => centerOnNode(selectedId);

// Views & Depth
document.getElementById("btnViewMap").onclick = () => {
  viewMode = "map";
  document.getElementById("btnViewMap").classList.add("btn-active");
  document.getElementById("btnViewTable").classList.remove("btn-active");
  renderAll(); setTimeout(fitView, 30);
};
document.getElementById("btnViewTable").onclick = () => {
  viewMode = "table";
  document.getElementById("btnViewTable").classList.add("btn-active");
  document.getElementById("btnViewMap").classList.remove("btn-active");
  renderAll();
};
document.getElementById("btnDepth1").onclick = () => setDepthLimit(1);
document.getElementById("btnDepth2").onclick = () => setDepthLimit(2);
document.getElementById("btnDepth3").onclick = () => setDepthLimit(3);
document.getElementById("btnDepthAll").onclick = () => setDepthLimit(99);

document.getElementById("focusBranch").onchange = e => {
  focusRootId = e.target.value;
  collapsed.delete(focusRootId);
  selectedId = focusRootId;
  renderAll();
  if (viewMode === "map") setTimeout(fitView, 30);
};

// Search with jump-to-match
document.getElementById("searchBox").addEventListener("input", e => {
  searchQuery = e.target.value.trim();
  searchMatches = searchQuery ? nodes.filter(matchesFilter) : [];
  searchIdx = 0;
  const mb = document.getElementById("matchBadge");
  const nb = document.getElementById("btnNextMatch");
  if (searchQuery) {
    mb.style.display = "inline";
    mb.textContent = searchMatches.length + " coinc.";
    nb.style.display = searchMatches.length ? "inline-block" : "none";
  } else {
    mb.style.display = "none";
    nb.style.display = "none";
  }
  renderAll();
});
document.getElementById("btnNextMatch").onclick = () => {
  if (!searchMatches.length) return;
  const target = searchMatches[searchIdx % searchMatches.length];
  searchIdx++;
  selectedId = target.id;
  focusRootId = "LTD-ATTACK";
  buildFocusDropdown();
  openDetailDrawer(target.id);
  renderBreadcrumbs();
  centerOnNode(target.id);
};

// Drawer actions
document.getElementById("btnCloseDrawer").onclick = () => drawer.classList.remove("open");
document.getElementById("btnFocusHere").onclick = () => {
  focusRootId = selectedId;
  collapsed.delete(focusRootId);
  buildFocusDropdown();
  renderAll();
  setTimeout(fitView, 30);
};

// Table sort
document.querySelectorAll("table.exp-table th[data-sort]").forEach(th => {
  th.onclick = () => {
    const k = th.getAttribute("data-sort");
    if (tableSort.key === k) tableSort.asc = !tableSort.asc;
    else { tableSort.key = k; tableSort.asc = true; }
    renderTable();
  };
});

// Modal Add/Edit
function openModal(mode) {
  modalMode = mode;
  const sel = document.getElementById("mParent");
  sel.innerHTML = "";
  nodes.forEach(n => {
    const opt = document.createElement("option");
    opt.value = n.id; opt.textContent = n.id + " — " + n.label;
    sel.appendChild(opt);
  });
  const cur = getNode(selectedId) || nodes[0];
  if (mode === "edit") {
    document.getElementById("modalTitle").textContent = "Editar nodo: " + cur.id;
    document.getElementById("parentField").style.display = "none";
    document.getElementById("mId").value = cur.id; document.getElementById("mId").disabled = true;
    document.getElementById("mDate").value = cur.date || "";
    document.getElementById("mLabel").value = cur.label;
    document.getElementById("mStatus").value = cur.status;
    document.getElementById("mHyp").value = cur.hypothesis || "";
    document.getElementById("mMetrics").value = cur.metrics || "";
    document.getElementById("mDec").value = cur.decision || "";
  } else {
    document.getElementById("modalTitle").textContent = "Nueva rama experimental";
    document.getElementById("parentField").style.display = "flex";
    sel.value = cur.id;
    document.getElementById("mId").disabled = false;
    document.getElementById("mId").value = "";
    document.getElementById("mDate").value = new Date().toISOString().slice(0, 10);
    document.getElementById("mLabel").value = "";
    document.getElementById("mStatus").value = "NEXT";
    document.getElementById("mHyp").value = "";
    document.getElementById("mMetrics").value = "";
    document.getElementById("mDec").value = "";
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
      cur.status = document.getElementById("mStatus").value;
      cur.hypothesis = document.getElementById("mHyp").value.trim();
      cur.description = cur.hypothesis;
      cur.metrics = document.getElementById("mMetrics").value.trim();
      cur.subtitle = cur.metrics;
      cur.decision = document.getElementById("mDec").value.trim();
    }
    showToast("Nodo actualizado. Exporta JSON para versionar.");
  } else {
    const id = document.getElementById("mId").value.trim() || ("EXP-" + (nodes.length + 1));
    const pid = document.getElementById("mParent").value;
    const parent = getNode(pid);
    const metrics = document.getElementById("mMetrics").value.trim() || "Pendiente";
    const hyp = document.getElementById("mHyp").value.trim() || "Por definir";
    nodes.push({
      id, parent_id: pid, group: parent ? parent.group : "future",
      phase: "NUEVA", date: document.getElementById("mDate").value.trim() || "Pendiente",
      label: document.getElementById("mLabel").value.trim() || id,
      subtitle: metrics, status: document.getElementById("mStatus").value,
      hypothesis: hyp, description: hyp, method: "Añadido desde el tablero v3",
      metrics, decision: document.getElementById("mDec").value.trim() || "Borrador",
      evidence: "docs/governance/research_tree.json"
    });
    collapsed.delete(pid);
    selectedId = id;
    showToast("Rama añadida. Exporta JSON para versionar.");
  }
  document.getElementById("modalBackdrop").classList.remove("open");
  buildFocusDropdown(); buildFilters(); openDetailDrawer(selectedId); renderAll();
};

// Exports: SVG, JSON, CSV
function downloadFile(content, filename, mime) {
  const blob = new Blob([content], { type: mime });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
}
document.getElementById("btnExportSvg").onclick = () => {
  const xml = new XMLSerializer().serializeToString(svg);
  downloadFile(xml, "ltd_attack_mindmap_v3.svg", "image/svg+xml;charset=utf-8");
  showToast("SVG vectorial descargado");
};
document.getElementById("btnExportJson").onclick = async () => {
  const payload = JSON.stringify({ meta: TREE_DATA.meta, nodes }, null, 2);
  downloadFile(payload, "research_tree.json", "application/json;charset=utf-8");
  try { await navigator.clipboard.writeText(payload); } catch {}
  showToast("research_tree.json descargado y copiado");
};
document.getElementById("btnExportCsv").onclick = () => {
  const cols = ["id","parent_id","phase","date","label","status","metrics","decision","evidence"];
  const esc = v => '"' + String(v ?? "").replace(/"/g, '""') + '"';
  const csv = [cols.join(","), ...nodes.map(n => cols.map(c => esc(n[c])).join(","))].join("\n");
  downloadFile(csv, "ltd_attack_research_tree.csv", "text/csv;charset=utf-8");
  showToast("CSV exportado");
};

// Keyboard shortcuts
window.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA" || e.target.tagName === "SELECT") {
    if (e.key === "Escape") e.target.blur();
    return;
  }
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
    print(f"Generated v3 {OUT_HTML} ({len(html)} bytes) and {OUT_MERMAID} ({len(mermaid_md)} bytes) for {len(data['nodes'])} nodes")


if __name__ == "__main__":
    main()
