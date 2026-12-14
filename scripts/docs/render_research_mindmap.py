#!/usr/bin/env python3
"""Generate v2 dynamic Mind-Map + Metrics Table research workspace HTML and
modular Mermaid docs from docs/governance/research_tree.json (stdlib only)."""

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
        "# LTD-Attack — Mapas Mermaid Modulares Completos (Auto-generados)",
        "",
        f"> Fuente única: `docs/governance/research_tree.json` ({len(nodes)} nodos · actualizado: {data['meta']['updated']}).  ",
        "> Para regenerar: `python3 scripts/docs/render_research_mindmap.py`.",
        "",
        "## 1. Mapa Maestro de Macro-Ramas",
        "",
        "```mermaid",
        "flowchart LR",
    ]

    top_nodes = [n for n in nodes if n["parent_id"] in (None, "LTD-ATTACK")]
    for n in top_nodes:
        lines.append(f'    {safe_id(n["id"])}["{safe_label(n["label"])} ({n["status"]})"]')
    for n in top_nodes:
        if n["parent_id"]:
            lines.append(f'    {safe_id(n["parent_id"])} --> {safe_id(n["id"])}')
    lines.extend(["```", ""])

    group_titles = [
        ("legacy", "2. Antecedentes y Auditoría"),
        ("macro_fe", "3. Ingeniería Macro Historical-Only (00–06B-R1)"),
        ("macro_ltd", "4. Macro Longitudinal y Fusión (06C–07G)"),
        ("hybrid", "5. Micro y Híbrido Base (08A–08G)"),
        ("holdout", "6. Holdout Confirmatorio y Concept Drift (09A–10C)"),
        ("robust_macro", "7. Robustez Macro — Fase 11 (11A–11L)"),
        ("robust_micro_hyb", "8. Robustez Micro/Hybrid y Hito P15 (12A–15D)"),
        ("sota", "9. Benchmark SOTA — 7 Baselines Adaptados (Zeus)"),
        ("future", "10. Qué Falta por Hacer y Explorar"),
    ]
    for gkey, gtitle in group_titles:
        gnodes = groups.get(gkey, [])
        if not gnodes:
            continue
        lines.extend([f"## {gtitle}", "", "```mermaid", "flowchart LR"])
        for n in gnodes:
            short_m = (n.get("subtitle") or "")[:45]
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
<title>LTD-Attack — Tablero Dinámico Completo de Investigación</title>
<style>
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background: var(--background, #ffffff);
    color: var(--foreground, #171717);
    font-family: var(--font-sans, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif);
    font-size: 13px;
    line-height: 1.4;
  }
  .workspace { display: flex; flex-direction: column; gap: 10px; }

  .kpi-strip {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(115px, 1fr));
    gap: 8px;
  }
  .kpi {
    background: var(--card, #f8fafc);
    border: 1px solid var(--border, #e2e8f0);
    border-radius: var(--radius, 10px);
    padding: 8px 10px;
    cursor: pointer;
    transition: border-color 0.15s;
  }
  .kpi:hover { border-color: var(--primary, #2563eb); }
  .kpi-num { font-size: 18px; font-weight: 800; line-height: 1.1; }
  .kpi-lbl { font-size: 10.5px; color: var(--muted-foreground, #64748b); font-weight: 600; margin-top: 2px; }

  .toolbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 7px;
    padding: 9px 11px;
    background: var(--card, #f8fafc);
    border: 1px solid var(--border, #e2e8f0);
    border-radius: var(--radius, 10px);
  }
  .search-input, .select-input {
    padding: 6px 9px;
    border-radius: var(--radius, 8px);
    border: 1px solid var(--input, #cbd5e1);
    background: var(--background, #ffffff);
    color: var(--foreground, #171717);
    font-size: 12px;
  }
  .search-input { width: 185px; }
  .select-input { max-width: 220px; }
  .btn {
    padding: 6px 9px;
    border-radius: var(--radius, 8px);
    border: 1px solid var(--border, #cbd5e1);
    background: var(--background, #ffffff);
    color: var(--foreground, #171717);
    font-size: 11.5px;
    font-weight: 600;
    cursor: pointer;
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

  .main-grid {
    display: grid;
    grid-template-columns: 1fr 315px;
    gap: 10px;
    align-items: stretch;
  }
  @media (max-width: 820px) { .main-grid { grid-template-columns: 1fr; } }

  .canvas-wrap {
    position: relative;
    height: 640px;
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
    background: var(--background, rgba(255,255,255,0.9));
    border: 1px solid var(--border, #e2e8f0);
    padding: 4px 8px;
    border-radius: 6px;
    pointer-events: none;
  }

  .table-wrap {
    display: none;
    height: 640px;
    overflow: auto;
    background: var(--card, #f8fafc);
    border: 1px solid var(--border, #e2e8f0);
    border-radius: var(--radius, 10px);
  }
  table.exp-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 11.5px;
  }
  table.exp-table th {
    position: sticky;
    top: 0;
    background: var(--secondary, #e2e8f0);
    color: var(--secondary-foreground, #0f172a);
    text-align: left;
    padding: 7px 8px;
    font-weight: 700;
    border-bottom: 1px solid var(--border, #cbd5e1);
  }
  table.exp-table td {
    padding: 6px 8px;
    border-bottom: 1px solid var(--border, #e2e8f0);
    vertical-align: top;
  }
  table.exp-table tr { cursor: pointer; }
  table.exp-table tr:hover { background: var(--accent, #f1f5f9); }
  table.exp-table tr.selected { background: var(--accent, #dbeafe); }
  .st-pill {
    display: inline-block;
    padding: 2px 6px;
    border-radius: 999px;
    font-size: 10px;
    font-weight: 700;
    white-space: nowrap;
  }

  .inspector {
    background: var(--card, #f8fafc);
    border: 1px solid var(--border, #e2e8f0);
    border-radius: var(--radius, 10px);
    padding: 16px;
    display: flex;
    flex-direction: column;
    gap: 9px;
    max-height: 640px;
    overflow-y: auto;
  }
  .ins-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 11px;
    font-weight: 700;
    padding: 3px 9px;
    border-radius: 999px;
    width: fit-content;
  }
  .ins-title { font-size: 14.5px; font-weight: 800; margin: 0; }
  .ins-sub { font-size: 11.5px; color: var(--muted-foreground, #64748b); margin: 0; }
  .ins-section { border-top: 1px solid var(--border, #e2e8f0); padding-top: 7px; }
  .ins-label {
    font-size: 10px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    font-weight: 700;
    color: var(--muted-foreground, #64748b);
    margin-bottom: 2px;
  }
  .ins-val { font-size: 12px; margin: 0; word-break: break-word; }
  .ins-metrics {
    font-family: var(--font-mono, ui-monospace, SFMono-Regular, Menlo, monospace);
    font-size: 11px;
    background: var(--background, #ffffff);
    border: 1px solid var(--border, #e2e8f0);
    border-radius: 6px;
    padding: 7px 9px;
  }
  .ins-actions { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 4px; }

  .modal-backdrop {
    display: none;
    position: fixed;
    inset: 0;
    background: rgba(15, 23, 42, 0.48);
    align-items: center;
    justify-content: center;
    z-index: 50;
  }
  .modal-backdrop.open { display: flex; }
  .modal {
    width: min(480px, 92vw);
    background: var(--popover, #ffffff);
    color: var(--popover-foreground, #171717);
    border: 1px solid var(--border, #e2e8f0);
    border-radius: var(--radius, 12px);
    padding: 18px;
    display: flex;
    flex-direction: column;
    gap: 9px;
  }
  .modal h3 { margin: 0; font-size: 15px; }
  .field { display: flex; flex-direction: column; gap: 3px; }
  .field label { font-size: 11px; font-weight: 600; color: var(--muted-foreground, #475569); }
  .field input, .field select, .field textarea {
    padding: 6px 8px;
    border-radius: 6px;
    border: 1px solid var(--input, #cbd5e1);
    background: var(--background, #ffffff);
    color: var(--foreground, #171717);
    font-family: inherit;
    font-size: 12px;
  }
  .toast {
    display: none;
    position: fixed;
    right: 16px;
    bottom: 16px;
    background: var(--primary, #2563eb);
    color: var(--primary-foreground, #ffffff);
    padding: 8px 12px;
    border-radius: 8px;
    font-size: 12px;
    font-weight: 600;
    z-index: 60;
  }
  .toast.show { display: block; }
</style>
</head>
<body>
<div class="workspace">
  <div class="kpi-strip" id="kpiStrip"></div>

  <div class="toolbar">
    <button class="btn btn-active" id="btnViewMap">Mapa Mental</button>
    <button class="btn" id="btnViewTable">Tabla de Métricas</button>
    <select class="select-input" id="focusBranch" title="Enfocar macro-rama"></select>
    <input type="text" class="search-input" id="searchBox" placeholder="Buscar ID, método o métrica...">
    <button class="btn" id="btnFit">Ajustar</button>
    <button class="btn" id="btnExpandAll">Expandir todo</button>
    <button class="btn" id="btnCollapseL2">Vista ejecutiva</button>
    <button class="btn btn-primary" id="btnAddBranch">+ Ramificar</button>
    <button class="btn" id="btnDownloadJson">Exportar JSON</button>
  </div>

  <div class="filters" id="statusFilters"></div>

  <div class="main-grid">
    <div class="canvas-wrap" id="canvasWrap">
      <svg id="mindmap" xmlns="http://www.w3.org/2000/svg"></svg>
      <div class="canvas-hint">Arrastra para mover · Rueda para zoom · Clic en nodo para ver detalle · Doble clic o círculo (+N) para plegar/desplegar</div>
    </div>

    <div class="table-wrap" id="tableWrap">
      <table class="exp-table">
        <thead>
          <tr>
            <th>ID</th>
            <th>Fase</th>
            <th>Experimento</th>
            <th>Estado</th>
            <th>Resultados / Métricas</th>
          </tr>
        </thead>
        <tbody id="tableBody"></tbody>
      </table>
    </div>

    <aside class="inspector" id="inspector">
      <div class="ins-badge" id="insBadge">FROZEN</div>
      <h2 class="ins-title" id="insTitle">LTD-Attack</h2>
      <p class="ins-sub" id="insSub"></p>
      <div class="ins-section">
        <div class="ins-label">Hipótesis / Pregunta</div>
        <p class="ins-val" id="insHyp"></p>
      </div>
      <div class="ins-section">
        <div class="ins-label">Método / Control</div>
        <p class="ins-val" id="insMethod"></p>
      </div>
      <div class="ins-section">
        <div class="ins-label">Resultados y Métricas</div>
        <div class="ins-metrics" id="insMetrics"></div>
      </div>
      <div class="ins-section">
        <div class="ins-label">Decisión Científica</div>
        <p class="ins-val" id="insDec"></p>
      </div>
      <div class="ins-section">
        <div class="ins-label">Evidencia en GitHub</div>
        <p class="ins-val" id="insEv" style="font-family:var(--font-mono,monospace);font-size:11px;"></p>
      </div>
      <div class="ins-actions">
        <button class="btn" id="btnToggleChildren">Plegar/Desplegar</button>
        <button class="btn" id="btnEditNode">Editar</button>
        <button class="btn btn-primary" id="btnAddChild">+ Sub-rama</button>
      </div>
    </aside>
  </div>
</div>

<div class="modal-backdrop" id="modalBackdrop">
  <div class="modal">
    <h3 id="modalTitle">Nueva rama experimental</h3>
    <div class="field" id="parentField">
      <label>Rama padre</label>
      <select id="mParent"></select>
    </div>
    <div class="field">
      <label>ID del experimento</label>
      <input id="mId" placeholder="ej. 16A">
    </div>
    <div class="field">
      <label>Título</label>
      <input id="mLabel" placeholder="ej. 16A · Memoria por frescura controlada">
    </div>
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
    <div class="field">
      <label>Hipótesis / Pregunta</label>
      <textarea id="mHyp" rows="2"></textarea>
    </div>
    <div class="field">
      <label>Métricas / Resultado clave (visible en la tarjeta)</label>
      <input id="mMetrics" placeholder="ej. FAR +0.85 pp | 09B 97.60%">
    </div>
    <div class="field">
      <label>Decisión</label>
      <input id="mDec" placeholder="ej. Pendiente de gate">
    </div>
    <div style="display:flex;justify-content:flex-end;gap:8px;margin-top:4px;">
      <button class="btn" id="btnCancelModal">Cancelar</button>
      <button class="btn btn-primary" id="btnSaveModal">Guardar</button>
    </div>
  </div>
</div>

<div class="toast" id="toast">Listo</div>

<script>
const TREE_DATA = __TREE_JSON__;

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
let collapsed = new Set(["G-LEGACY", "G-MACRO-V2", "G-MACRO-LTD", "G-HYBRID", "G-HOLDOUT"]);
let focusRootId = "LTD-ATTACK";
let selectedId = "LTD-ATTACK";
let activeStatus = "ALL";
let searchQuery = "";
let viewMode = "map";
let modalMode = "add";

let view = { x: 24, y: 20, scale: 0.78 };
let dragging = false;
let dragStart = { x: 0, y: 0 };

const svg = document.getElementById("mindmap");
const wrap = document.getElementById("canvasWrap");
const tableWrap = document.getElementById("tableWrap");

function getChildren(id) { return nodes.filter(n => n.parent_id === id); }

function getSubtreeIds(rootId) {
  const res = new Set();
  function walk(id) {
    res.add(id);
    getChildren(id).forEach(c => walk(c.id));
  }
  walk(rootId);
  return res;
}

function buildKpis() {
  const leafNodes = nodes.filter(n => n.parent_id !== null && !n.id.startsWith("G-"));
  const counts = {
    total: leafNodes.length,
    win: leafNodes.filter(n => n.status === "FROZEN" || n.status === "PROMOTED").length,
    ret: leafNodes.filter(n => n.status === "RETAINED" || n.status === "DIAGNOSTIC").length,
    rej: leafNodes.filter(n => n.status === "REJECTED" || n.status === "EXCLUDED").length,
    next: leafNodes.filter(n => n.status === "NEXT").length
  };
  const items = [
    { num: counts.total, lbl: "Experimentos / Ramas", color: "#0f172a", filter: "ALL" },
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
    d.onclick = () => {
      activeStatus = activeStatus === it.filter ? "ALL" : it.filter;
      buildFilters();
      renderAll();
    };
    el.appendChild(d);
  });
}

function buildFocusDropdown() {
  const sel = document.getElementById("focusBranch");
  sel.innerHTML = "";
  const macroBranches = [nodes[0], ...getChildren("LTD-ATTACK")];
  macroBranches.forEach(n => {
    const opt = document.createElement("option");
    opt.value = n.id;
    opt.textContent = n.id === "LTD-ATTACK" ? "Vista completa (todas las ramas)" : ("Enfocar: " + n.label);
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
    chip.onclick = () => {
      activeStatus = activeStatus === key ? "ALL" : key;
      buildFilters();
      renderAll();
    };
    container.appendChild(chip);
  });
}

function matchesFilter(node) {
  const stOk = activeStatus === "ALL" || node.status === activeStatus;
  if (!stOk) return false;
  if (!searchQuery) return true;
  const hay = (node.id + " " + node.phase + " " + node.label + " " + node.subtitle + " " + node.metrics + " " + node.hypothesis + " " + node.decision).toLowerCase();
  return hay.includes(searchQuery.toLowerCase());
}

function computeLayout() {
  const NODE_W = 258;
  const NODE_H = 62;
  const H_GAP = 68;
  const V_GAP = 14;
  const visibleNodes = [];
  const edges = [];

  function measure(id, depth) {
    const node = nodes.find(n => n.id === id);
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
  if (rootTree.node) place(rootTree, 20, 20);
  return { visibleNodes, edges };
}

function renderMap() {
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
    path.setAttribute("stroke-opacity", matchesFilter(e.to.node) ? "0.68" : "0.15");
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
    ng.setAttribute("opacity", match ? "1" : "0.22");
    ng.style.cursor = "pointer";

    const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    rect.setAttribute("width", item.w);
    rect.setAttribute("height", item.h);
    rect.setAttribute("rx", isRoot ? "13" : "9");
    rect.setAttribute("fill", isRoot ? meta.color : "var(--background, #ffffff)");
    rect.setAttribute("stroke", isSel ? "#0f172a" : meta.color);
    rect.setAttribute("stroke-width", isSel ? "2.8" : "1.7");
    ng.appendChild(rect);

    if (!isRoot) {
      const bar = document.createElementNS("http://www.w3.org/2000/svg", "rect");
      bar.setAttribute("x", "0"); bar.setAttribute("y", "0");
      bar.setAttribute("width", "6"); bar.setAttribute("height", item.h);
      bar.setAttribute("rx", "3"); bar.setAttribute("fill", meta.color);
      ng.appendChild(bar);
    }

    const title = document.createElementNS("http://www.w3.org/2000/svg", "text");
    title.setAttribute("x", "13"); title.setAttribute("y", "21");
    title.setAttribute("font-size", isRoot ? "13" : "11.5");
    title.setAttribute("font-weight", "700");
    title.setAttribute("fill", isRoot ? "#ffffff" : "var(--foreground, #171717)");
    title.textContent = n.label.length > 34 ? n.label.slice(0, 33) + "…" : n.label;
    ng.appendChild(title);

    const metricLine = document.createElementNS("http://www.w3.org/2000/svg", "text");
    metricLine.setAttribute("x", "13"); metricLine.setAttribute("y", "38");
    metricLine.setAttribute("font-size", "10");
    metricLine.setAttribute("font-family", "ui-monospace, SFMono-Regular, Menlo, monospace");
    metricLine.setAttribute("fill", isRoot ? "#e0e7ff" : meta.fg);
    const mTxt = n.subtitle || n.metrics || "";
    metricLine.textContent = mTxt.length > 38 ? mTxt.slice(0, 37) + "…" : mTxt;
    ng.appendChild(metricLine);

    const stTag = document.createElementNS("http://www.w3.org/2000/svg", "text");
    stTag.setAttribute("x", "13"); stTag.setAttribute("y", "53");
    stTag.setAttribute("font-size", "9.5");
    stTag.setAttribute("font-weight", "600");
    stTag.setAttribute("fill", isRoot ? "#c7d2fe" : "var(--muted-foreground, #64748b)");
    stTag.textContent = `${meta.label.toUpperCase()} · ${n.phase || ""}`;
    ng.appendChild(stTag);

    if (kids.length > 0 && !isRoot) {
      const badgeG = document.createElementNS("http://www.w3.org/2000/svg", "g");
      badgeG.setAttribute("transform", `translate(${item.w - 11}, ${item.h / 2})`);
      const c = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      c.setAttribute("r", "11");
      c.setAttribute("fill", isCol ? meta.color : "var(--card, #f8fafc)");
      c.setAttribute("stroke", meta.color);
      c.setAttribute("stroke-width", "1.6");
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
      updateInspector();
      renderMap();
    };
    ng.ondblclick = (ev) => {
      ev.stopPropagation();
      if (kids.length && !isRoot) {
        if (collapsed.has(n.id)) collapsed.delete(n.id); else collapsed.add(n.id);
        renderMap();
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
  rows.forEach(n => {
    const meta = STATUS_META[n.status] || STATUS_META.FROZEN;
    const tr = document.createElement("tr");
    if (n.id === selectedId) tr.className = "selected";
    tr.innerHTML = `
      <td style="font-family:var(--font-mono,monospace);font-weight:700;white-space:nowrap;">${n.id}</td>
      <td style="white-space:nowrap;color:var(--muted-foreground,#64748b);">${n.phase || ""}</td>
      <td><strong>${n.label}</strong></td>
      <td><span class="st-pill" style="background:${meta.bg};color:${meta.fg}">${meta.label}</span></td>
      <td style="font-family:var(--font-mono,monospace);font-size:11px;">${n.metrics || n.subtitle || ""}</td>
    `;
    tr.onclick = () => {
      selectedId = n.id;
      updateInspector();
      renderTable();
    };
    tbody.appendChild(tr);
  });
}

function renderAll() {
  buildKpis();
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

function updateInspector() {
  const n = nodes.find(x => x.id === selectedId) || nodes[0];
  const meta = STATUS_META[n.status] || STATUS_META.FROZEN;
  const badge = document.getElementById("insBadge");
  badge.textContent = meta.label.toUpperCase() + " · " + n.id;
  badge.style.background = meta.bg;
  badge.style.color = meta.fg;
  document.getElementById("insTitle").textContent = n.label;
  document.getElementById("insSub").textContent = (n.phase ? n.phase + " · " : "") + (n.subtitle || "");
  document.getElementById("insHyp").textContent = n.hypothesis || "—";
  document.getElementById("insMethod").textContent = n.method || "—";
  document.getElementById("insMetrics").textContent = n.metrics || "—";
  document.getElementById("insDec").textContent = n.decision || "—";
  document.getElementById("insEv").textContent = n.evidence || "—";
}

function fitView() {
  const { visibleNodes } = computeLayout();
  if (!visibleNodes.length) return;
  const minX = Math.min(...visibleNodes.map(v => v.x));
  const minY = Math.min(...visibleNodes.map(v => v.y));
  const maxX = Math.max(...visibleNodes.map(v => v.x + v.w));
  const maxY = Math.max(...visibleNodes.map(v => v.y + v.h));
  const bw = maxX - minX + 40;
  const bh = maxY - minY + 40;
  const rect = wrap.getBoundingClientRect();
  const scale = Math.min(1.0, Math.max(0.22, Math.min(rect.width / bw, rect.height / bh)));
  view.scale = scale;
  view.x = (rect.width - bw * scale) / 2 - minX * scale + 20 * scale;
  view.y = (rect.height - bh * scale) / 2 - minY * scale + 20 * scale;
  renderMap();
}

function showToast(msg) {
  const t = document.getElementById("toast");
  t.textContent = msg;
  t.classList.add("show");
  setTimeout(() => t.classList.remove("show"), 2400);
}

wrap.addEventListener("mousedown", e => {
  dragging = true;
  dragStart = { x: e.clientX - view.x, y: e.clientY - view.y };
});
window.addEventListener("mousemove", e => {
  if (!dragging) return;
  view.x = e.clientX - dragStart.x;
  view.y = e.clientY - dragStart.y;
  renderMap();
});
window.addEventListener("mouseup", () => { dragging = false; });
wrap.addEventListener("wheel", e => {
  e.preventDefault();
  const factor = e.deltaY < 0 ? 1.12 : 0.89;
  view.scale = Math.min(1.8, Math.max(0.18, view.scale * factor));
  renderMap();
}, { passive: false });

document.getElementById("btnViewMap").onclick = () => {
  viewMode = "map";
  document.getElementById("btnViewMap").classList.add("btn-active");
  document.getElementById("btnViewTable").classList.remove("btn-active");
  renderAll();
  setTimeout(fitView, 30);
};
document.getElementById("btnViewTable").onclick = () => {
  viewMode = "table";
  document.getElementById("btnViewTable").classList.add("btn-active");
  document.getElementById("btnViewMap").classList.remove("btn-active");
  renderAll();
};
document.getElementById("focusBranch").onchange = (e) => {
  focusRootId = e.target.value;
  collapsed.delete(focusRootId);
  selectedId = focusRootId;
  updateInspector();
  renderAll();
  if (viewMode === "map") setTimeout(fitView, 30);
};
document.getElementById("searchBox").addEventListener("input", e => {
  searchQuery = e.target.value.trim();
  renderAll();
});
document.getElementById("btnFit").onclick = fitView;
document.getElementById("btnExpandAll").onclick = () => { collapsed.clear(); fitView(); };
document.getElementById("btnCollapseL2").onclick = () => {
  focusRootId = "LTD-ATTACK";
  document.getElementById("focusBranch").value = "LTD-ATTACK";
  collapsed = new Set(getChildren("LTD-ATTACK").map(n => n.id));
  fitView();
};
document.getElementById("btnToggleChildren").onclick = () => {
  if (collapsed.has(selectedId)) collapsed.delete(selectedId); else collapsed.add(selectedId);
  renderMap();
};

function openModal(mode) {
  modalMode = mode;
  const sel = document.getElementById("mParent");
  sel.innerHTML = "";
  nodes.forEach(n => {
    const opt = document.createElement("option");
    opt.value = n.id;
    opt.textContent = n.id + " — " + n.label;
    sel.appendChild(opt);
  });
  const cur = nodes.find(x => x.id === selectedId) || nodes[0];
  if (mode === "edit") {
    document.getElementById("modalTitle").textContent = "Editar nodo: " + cur.id;
    document.getElementById("parentField").style.display = "none";
    document.getElementById("mId").value = cur.id;
    document.getElementById("mId").disabled = true;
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
    const cur = nodes.find(x => x.id === selectedId);
    if (cur) {
      cur.label = document.getElementById("mLabel").value.trim() || cur.label;
      cur.status = document.getElementById("mStatus").value;
      cur.hypothesis = document.getElementById("mHyp").value.trim();
      cur.metrics = document.getElementById("mMetrics").value.trim();
      cur.subtitle = cur.metrics;
      cur.decision = document.getElementById("mDec").value.trim();
    }
    showToast("Nodo actualizado. Usa 'Exportar JSON' para guardar en Git.");
  } else {
    const id = document.getElementById("mId").value.trim() || ("EXP-" + (nodes.length + 1));
    const pid = document.getElementById("mParent").value;
    const parent = nodes.find(x => x.id === pid);
    const metrics = document.getElementById("mMetrics").value.trim() || "Pendiente";
    nodes.push({
      id,
      parent_id: pid,
      group: parent ? parent.group : "future",
      phase: "NUEVA",
      label: document.getElementById("mLabel").value.trim() || id,
      subtitle: metrics,
      status: document.getElementById("mStatus").value,
      hypothesis: document.getElementById("mHyp").value.trim() || "Por definir",
      method: "Añadido desde el tablero dinámico",
      metrics,
      decision: document.getElementById("mDec").value.trim() || "Borrador",
      evidence: "docs/governance/research_tree.json"
    });
    collapsed.delete(pid);
    selectedId = id;
    showToast("Rama añadida. Usa 'Exportar JSON' para versionarla.");
  }
  document.getElementById("modalBackdrop").classList.remove("open");
  buildFocusDropdown();
  buildFilters();
  updateInspector();
  renderAll();
};

document.getElementById("btnDownloadJson").onclick = async () => {
  const payload = JSON.stringify({ meta: TREE_DATA.meta, nodes }, null, 2);
  try {
    await navigator.clipboard.writeText(payload);
    showToast("JSON copiado al portapapeles (listo para research_tree.json)");
  } catch {
    const blob = new Blob([payload], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "research_tree.json";
    a.click();
    showToast("Archivo research_tree.json descargado");
  }
};

buildFocusDropdown();
buildFilters();
updateInspector();
renderAll();
setTimeout(fitView, 60);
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
    print(f"Generated {OUT_HTML} ({len(html)} bytes) and {OUT_MERMAID} ({len(mermaid_md)} bytes) for {len(data['nodes'])} nodes")


if __name__ == "__main__":
    main()
