#!/usr/bin/env python3
"""Generate interactive mind-map workspace HTML and modular Mermaid docs
from docs/governance/research_tree.json (stdlib only)."""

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
    groups = {}
    for n in nodes:
        groups.setdefault(n["group"], []).append(n)

    def safe_id(nid: str) -> str:
        return "n_" + "".join(ch if ch.isalnum() else "_" for ch in nid)

    def safe_label(text: str) -> str:
        return text.replace('"', "'")

    lines = [
        "# LTD-Attack — Mapas Mermaid Modulares (Auto-generados)",
        "",
        f"> Fuente única: `docs/governance/research_tree.json` (actualizado: {data['meta']['updated']}).  ",
        "> Para editar o ramificar, modifica `research_tree.json` y ejecuta `python3 scripts/docs/render_research_mindmap.py`.",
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
        ("macro_fe", "3. Ingeniería Macro Historical-Only"),
        ("macro_ltd", "4. Macro Longitudinal (LTD)"),
        ("hybrid", "5. Micro y Híbrido Base"),
        ("holdout", "6. Holdout Confirmatorio y Concept Drift"),
        ("robustness", "7. Robustez Temporal (Fases 11–15)"),
        ("sota", "8. Benchmark SOTA (7 Baselines Adaptados)"),
        ("future", "9. Continuidad y Futuras Ramas"),
    ]
    for gkey, gtitle in group_titles:
        gnodes = groups.get(gkey, [])
        if not gnodes:
            continue
        lines.extend([f"## {gtitle}", "", "```mermaid", "flowchart LR"])
        for n in gnodes:
            lines.append(f'    {safe_id(n["id"])}["{safe_label(n["label"])} — {n["status"]}"]')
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
<title>LTD-Attack — Mapa Mental Vivo de Investigación</title>
<style>
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background: var(--background, #ffffff);
    color: var(--foreground, #171717);
    font-family: var(--font-sans, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif);
    font-size: 13px;
    line-height: 1.45;
  }
  .workspace {
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .toolbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    padding: 10px 12px;
    background: var(--card, #f8fafc);
    border: 1px solid var(--border, #e2e8f0);
    border-radius: var(--radius, 10px);
  }
  .toolbar-title {
    font-weight: 700;
    font-size: 14px;
    margin-right: auto;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .pill-count {
    font-size: 11px;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 999px;
    background: var(--secondary, #e2e8f0);
    color: var(--secondary-foreground, #1e293b);
  }
  .search-input {
    padding: 6px 10px;
    border-radius: var(--radius, 8px);
    border: 1px solid var(--input, #cbd5e1);
    background: var(--background, #ffffff);
    color: var(--foreground, #171717);
    font-size: 12px;
    width: 190px;
  }
  .btn {
    padding: 6px 10px;
    border-radius: var(--radius, 8px);
    border: 1px solid var(--border, #cbd5e1);
    background: var(--background, #ffffff);
    color: var(--foreground, #171717);
    font-size: 12px;
    font-weight: 500;
    cursor: pointer;
    transition: background 0.15s;
  }
  .btn:hover {
    background: var(--accent, #f1f5f9);
    color: var(--accent-foreground, #0f172a);
  }
  .btn-primary {
    background: var(--primary, #2563eb);
    color: var(--primary-foreground, #ffffff);
    border-color: transparent;
  }
  .btn-primary:hover { opacity: 0.92; background: var(--primary, #2563eb); color: var(--primary-foreground, #ffffff); }
  .filters {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    align-items: center;
  }
  .chip {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 4px 9px;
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
  .dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    display: inline-block;
  }
  .main-grid {
    display: grid;
    grid-template-columns: 1fr 310px;
    gap: 10px;
    align-items: stretch;
  }
  @media (max-width: 820px) {
    .main-grid { grid-template-columns: 1fr; }
  }
  .canvas-wrap {
    position: relative;
    height: 600px;
    background: var(--card, #f8fafc);
    border: 1px solid var(--border, #e2e8f0);
    border-radius: var(--radius, 10px);
    overflow: hidden;
    cursor: grab;
  }
  .canvas-wrap:active { cursor: grabbing; }
  svg#mindmap {
    width: 100%;
    height: 100%;
    display: block;
  }
  .canvas-hint {
    position: absolute;
    left: 10px;
    bottom: 10px;
    font-size: 11px;
    color: var(--muted-foreground, #64748b);
    background: var(--background, rgba(255,255,255,0.88));
    border: 1px solid var(--border, #e2e8f0);
    padding: 4px 8px;
    border-radius: 6px;
    pointer-events: none;
  }
  .inspector {
    background: var(--card, #f8fafc);
    border: 1px solid var(--border, #e2e8f0);
    border-radius: var(--radius, 10px);
    padding: 16px;
    display: flex;
    flex-direction: column;
    gap: 10px;
    max-height: 600px;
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
  .ins-title { font-size: 15px; font-weight: 700; margin: 0; }
  .ins-sub { font-size: 12px; color: var(--muted-foreground, #64748b); margin: 0; }
  .ins-section {
    border-top: 1px solid var(--border, #e2e8f0);
    padding-top: 8px;
  }
  .ins-label {
    font-size: 10px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    font-weight: 700;
    color: var(--muted-foreground, #64748b);
    margin-bottom: 3px;
  }
  .ins-val { font-size: 12.5px; margin: 0; word-break: break-word; }
  .ins-metrics {
    font-family: var(--font-mono, ui-monospace, SFMono-Regular, Menlo, monospace);
    font-size: 11.5px;
    background: var(--background, #ffffff);
    border: 1px solid var(--border, #e2e8f0);
    border-radius: 6px;
    padding: 7px 9px;
  }
  .ins-actions {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 4px;
  }
  .modal-backdrop {
    display: none;
    position: fixed;
    inset: 0;
    background: rgba(15, 23, 42, 0.45);
    align-items: center;
    justify-content: center;
    z-index: 50;
  }
  .modal-backdrop.open { display: flex; }
  .modal {
    width: min(460px, 92vw);
    background: var(--popover, #ffffff);
    color: var(--popover-foreground, #171717);
    border: 1px solid var(--border, #e2e8f0);
    border-radius: var(--radius, 12px);
    padding: 18px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .modal h3 { margin: 0; font-size: 15px; }
  .field { display: flex; flex-direction: column; gap: 4px; }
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
  <div class="toolbar">
    <div class="toolbar-title">
      <span>LTD-Attack · Mapa Mental de Investigación</span>
      <span class="pill-count" id="nodeCount">0 ramas</span>
    </div>
    <input type="text" class="search-input" id="searchBox" placeholder="Buscar rama, métrica o ID...">
    <button class="btn" id="btnFit">Ajustar vista</button>
    <button class="btn" id="btnExpandAll">Expandir todo</button>
    <button class="btn" id="btnCollapseL2">Vista ejecutiva</button>
    <button class="btn btn-primary" id="btnAddBranch">+ Ramificar</button>
    <button class="btn" id="btnExportJson">Copiar JSON</button>
  </div>

  <div class="filters" id="statusFilters"></div>

  <div class="main-grid">
    <div class="canvas-wrap" id="canvasWrap">
      <svg id="mindmap" xmlns="http://www.w3.org/2000/svg"></svg>
      <div class="canvas-hint">Arrastra para mover · Rueda para zoom · Clic en nodo para inspeccionar · Doble clic para plegar/desplegar rama</div>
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
        <div class="ins-label">Método / Protocolo</div>
        <p class="ins-val" id="insMethod"></p>
      </div>
      <div class="ins-section">
        <div class="ins-label">Resultados Clave</div>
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
        <button class="btn" id="btnToggleChildren">Plegar/Desplegar hijos</button>
        <button class="btn btn-primary" id="btnAddChild">+ Nueva sub-rama aquí</button>
      </div>
    </aside>
  </div>
</div>

<div class="modal-backdrop" id="modalBackdrop">
  <div class="modal">
    <h3>Nueva rama experimental (borrador)</h3>
    <div class="field">
      <label>Rama padre</label>
      <select id="newParent"></select>
    </div>
    <div class="field">
      <label>ID corto (ej. EXP-16A)</label>
      <input id="newId" placeholder="EXP-16A">
    </div>
    <div class="field">
      <label>Título del nodo</label>
      <input id="newLabel" placeholder="Nueva hipótesis de robustez">
    </div>
    <div class="field">
      <label>Estado</label>
      <select id="newStatus">
        <option value="NEXT">NEXT (Planificada)</option>
        <option value="DIAGNOSTIC">DIAGNOSTIC</option>
        <option value="RETAINED">RETAINED</option>
        <option value="PROMOTED">PROMOTED</option>
        <option value="REJECTED">REJECTED</option>
      </select>
    </div>
    <div class="field">
      <label>Hipótesis / Pregunta</label>
      <textarea id="newHyp" rows="2" placeholder="¿Qué queremos comprobar?"></textarea>
    </div>
    <div class="field">
      <label>Métricas esperadas o resultado</label>
      <input id="newMetrics" placeholder="Pendiente de ejecución">
    </div>
    <div style="display:flex;justify-content:flex-end;gap:8px;margin-top:4px;">
      <button class="btn" id="btnCancelModal">Cancelar</button>
      <button class="btn btn-primary" id="btnSaveModal">Añadir al mapa</button>
    </div>
  </div>
</div>

<div class="toast" id="toast">Copiado al portapapeles</div>

<script>
const TREE_DATA = __TREE_JSON__;

const STATUS_META = {
  FROZEN:     { label: "Congelado",   color: "#2563eb", bg: "#dbeafe", fg: "#1e3a8a" },
  PROMOTED:   { label: "Promovido",   color: "#16a34a", bg: "#dcfce7", fg: "#14532d" },
  RETAINED:   { label: "Retenido",    color: "#0d9488", bg: "#ccfbf1", fg: "#134e4a" },
  DIAGNOSTIC: { label: "Diagnóstico", color: "#7c3aed", bg: "#ede9fe", fg: "#4c1d95" },
  REJECTED:   { label: "Descartado",  color: "#dc2626", bg: "#fee2e2", fg: "#7f1d1d" },
  EXCLUDED:   { label: "Excluido",    color: "#ea580c", bg: "#ffedd5", fg: "#7c2d12" },
  LEGACY:     { label: "Histórico",   color: "#64748b", bg: "#e2e8f0", fg: "#334155" },
  NEXT:       { label: "Próxima rama",color: "#d97706", bg: "#fef3c7", fg: "#78350f" }
};

let nodes = JSON.parse(JSON.stringify(TREE_DATA.nodes));
let collapsed = new Set(["G-LEGACY", "G-MACRO-V2", "G-MACRO-LTD"]);
let selectedId = "LTD-ATTACK";
let activeStatus = "ALL";
let searchQuery = "";

let view = { x: 40, y: 20, scale: 0.85 };
let dragging = false;
let dragStart = { x: 0, y: 0 };

const svg = document.getElementById("mindmap");
const wrap = document.getElementById("canvasWrap");

function getChildren(id) {
  return nodes.filter(n => n.parent_id === id);
}

function buildFilters() {
  const container = document.getElementById("statusFilters");
  container.innerHTML = "";
  const allChip = document.createElement("div");
  allChip.className = "chip" + (activeStatus === "ALL" ? " active" : "");
  allChip.textContent = "Todos (" + nodes.length + ")";
  allChip.onclick = () => { activeStatus = "ALL"; buildFilters(); render(); };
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
      render();
    };
    container.appendChild(chip);
  });
}

function computeLayout() {
  const NODE_W = 218;
  const NODE_H = 54;
  const H_GAP = 72;
  const V_GAP = 16;

  const visibleNodes = [];
  const edges = [];

  function measure(id, depth) {
    const node = nodes.find(n => n.id === id);
    if (!node) return { height: NODE_H, sub: [] };
    const kids = collapsed.has(id) ? [] : getChildren(id);
    if (!kids.length) {
      return { node, depth, height: NODE_H, children: [] };
    }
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

  const rootTree = measure("LTD-ATTACK", 0);
  place(rootTree, 24, 24);
  return { visibleNodes, edges };
}

function matchesFilter(node) {
  const stOk = activeStatus === "ALL" || node.status === activeStatus;
  if (!stOk) return false;
  if (!searchQuery) return true;
  const hay = (node.id + " " + node.label + " " + node.subtitle + " " + node.metrics + " " + node.hypothesis).toLowerCase();
  return hay.includes(searchQuery.toLowerCase());
}

function render() {
  document.getElementById("nodeCount").textContent = nodes.length + " ramas";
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
    path.setAttribute("stroke-width", e.to.node.status === "REJECTED" ? "1.5" : "2.2");
    path.setAttribute("stroke-opacity", matchesFilter(e.to.node) ? "0.65" : "0.18");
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
    const isCol = collapsed.has(n.id);

    const ng = document.createElementNS("http://www.w3.org/2000/svg", "g");
    ng.setAttribute("transform", `translate(${item.x},${item.y})`);
    ng.setAttribute("opacity", match ? "1" : "0.24");
    ng.style.cursor = "pointer";

    const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    rect.setAttribute("width", item.w);
    rect.setAttribute("height", item.h);
    rect.setAttribute("rx", n.parent_id === null ? "14" : "10");
    rect.setAttribute("fill", n.parent_id === null ? meta.color : "var(--background, #ffffff)");
    rect.setAttribute("stroke", isSel ? "#0f172a" : meta.color);
    rect.setAttribute("stroke-width", isSel ? "2.8" : "1.8");
    ng.appendChild(rect);

    if (n.parent_id !== null) {
      const bar = document.createElementNS("http://www.w3.org/2000/svg", "rect");
      bar.setAttribute("x", "0");
      bar.setAttribute("y", "0");
      bar.setAttribute("width", "6");
      bar.setAttribute("height", item.h);
      bar.setAttribute("rx", "3");
      bar.setAttribute("fill", meta.color);
      ng.appendChild(bar);
    }

    const title = document.createElementNS("http://www.w3.org/2000/svg", "text");
    title.setAttribute("x", n.parent_id === null ? "14" : "14");
    title.setAttribute("y", "22");
    title.setAttribute("font-size", n.parent_id === null ? "14" : "12");
    title.setAttribute("font-weight", "700");
    title.setAttribute("fill", n.parent_id === null ? "#ffffff" : "var(--foreground, #171717)");
    title.textContent = n.label.length > 28 ? n.label.slice(0, 27) + "…" : n.label;
    ng.appendChild(title);

    const sub = document.createElementNS("http://www.w3.org/2000/svg", "text");
    sub.setAttribute("x", "14");
    sub.setAttribute("y", "40");
    sub.setAttribute("font-size", "10.5");
    sub.setAttribute("fill", n.parent_id === null ? "#e0e7ff" : "var(--muted-foreground, #64748b)");
    const subTxt = n.subtitle || n.status;
    sub.textContent = subTxt.length > 33 ? subTxt.slice(0, 32) + "…" : subTxt;
    ng.appendChild(sub);

    if (kids.length > 0) {
      const badgeG = document.createElementNS("http://www.w3.org/2000/svg", "g");
      badgeG.setAttribute("transform", `translate(${item.w - 10}, ${item.h / 2})`);
      const c = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      c.setAttribute("r", "10");
      c.setAttribute("fill", isCol ? meta.color : "var(--card, #f8fafc)");
      c.setAttribute("stroke", meta.color);
      c.setAttribute("stroke-width", "1.6");
      const t = document.createElementNS("http://www.w3.org/2000/svg", "text");
      t.setAttribute("text-anchor", "middle");
      t.setAttribute("y", "3.5");
      t.setAttribute("font-size", "10");
      t.setAttribute("font-weight", "700");
      t.setAttribute("fill", isCol ? "#ffffff" : meta.color);
      t.textContent = isCol ? ("+" + kids.length) : "−";
      badgeG.appendChild(c);
      badgeG.appendChild(t);
      badgeG.onclick = (ev) => {
        ev.stopPropagation();
        if (collapsed.has(n.id)) collapsed.delete(n.id); else collapsed.add(n.id);
        render();
      };
      ng.appendChild(badgeG);
    }

    ng.onclick = (ev) => {
      ev.stopPropagation();
      selectedId = n.id;
      updateInspector();
      render();
    };
    ng.ondblclick = (ev) => {
      ev.stopPropagation();
      if (kids.length) {
        if (collapsed.has(n.id)) collapsed.delete(n.id); else collapsed.add(n.id);
        render();
      }
    };

    g.appendChild(ng);
  });
}

function updateInspector() {
  const n = nodes.find(x => x.id === selectedId) || nodes[0];
  const meta = STATUS_META[n.status] || STATUS_META.FROZEN;
  const badge = document.getElementById("insBadge");
  badge.textContent = meta.label.toUpperCase() + " · " + n.id;
  badge.style.background = meta.bg;
  badge.style.color = meta.fg;
  document.getElementById("insTitle").textContent = n.label;
  document.getElementById("insSub").textContent = n.subtitle || "";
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
  const scale = Math.min(1.05, Math.max(0.35, Math.min(rect.width / bw, rect.height / bh)));
  view.scale = scale;
  view.x = (rect.width - bw * scale) / 2 - minX * scale + 20 * scale;
  view.y = (rect.height - bh * scale) / 2 - minY * scale + 20 * scale;
  render();
}

function showToast(msg) {
  const t = document.getElementById("toast");
  t.textContent = msg;
  t.classList.add("show");
  setTimeout(() => t.classList.remove("show"), 2200);
}

wrap.addEventListener("mousedown", e => {
  dragging = true;
  dragStart = { x: e.clientX - view.x, y: e.clientY - view.y };
});
window.addEventListener("mousemove", e => {
  if (!dragging) return;
  view.x = e.clientX - dragStart.x;
  view.y = e.clientY - dragStart.y;
  render();
});
window.addEventListener("mouseup", () => { dragging = false; });
wrap.addEventListener("wheel", e => {
  e.preventDefault();
  const factor = e.deltaY < 0 ? 1.1 : 0.9;
  view.scale = Math.min(1.8, Math.max(0.28, view.scale * factor));
  render();
}, { passive: false });

document.getElementById("searchBox").addEventListener("input", e => {
  searchQuery = e.target.value.trim();
  render();
});
document.getElementById("btnFit").onclick = fitView;
document.getElementById("btnExpandAll").onclick = () => { collapsed.clear(); fitView(); };
document.getElementById("btnCollapseL2").onclick = () => {
  collapsed = new Set(nodes.filter(n => n.parent_id === "LTD-ATTACK").map(n => n.id));
  fitView();
};
document.getElementById("btnToggleChildren").onclick = () => {
  if (collapsed.has(selectedId)) collapsed.delete(selectedId); else collapsed.add(selectedId);
  render();
};

function openModal(defaultParent) {
  const sel = document.getElementById("newParent");
  sel.innerHTML = "";
  nodes.forEach(n => {
    const opt = document.createElement("option");
    opt.value = n.id;
    opt.textContent = n.id + " — " + n.label;
    if (n.id === defaultParent) opt.selected = true;
    sel.appendChild(opt);
  });
  document.getElementById("modalBackdrop").classList.add("open");
}

document.getElementById("btnAddBranch").onclick = () => openModal(selectedId);
document.getElementById("btnAddChild").onclick = () => openModal(selectedId);
document.getElementById("btnCancelModal").onclick = () => document.getElementById("modalBackdrop").classList.remove("open");
document.getElementById("btnSaveModal").onclick = () => {
  const id = document.getElementById("newId").value.trim() || ("EXP-" + (nodes.length + 1));
  const label = document.getElementById("newLabel").value.trim() || "Nueva rama";
  const parent_id = document.getElementById("newParent").value;
  const parent = nodes.find(n => n.id === parent_id);
  const newNode = {
    id,
    parent_id,
    group: parent ? parent.group : "future",
    label,
    subtitle: "Borrador interactivo",
    status: document.getElementById("newStatus").value,
    hypothesis: document.getElementById("newHyp").value.trim() || "Por definir",
    method: "Borrador desde mapa mental",
    metrics: document.getElementById("newMetrics").value.trim() || "Pendiente",
    decision: "Borrador pendiente de versionar en GitHub",
    evidence: "docs/governance/research_tree.json"
  };
  nodes.push(newNode);
  collapsed.delete(parent_id);
  selectedId = id;
  document.getElementById("modalBackdrop").classList.remove("open");
  buildFilters();
  updateInspector();
  render();
  showToast("Rama añadida. Pulsa 'Copiar JSON' para versionarla.");
};

document.getElementById("btnExportJson").onclick = async () => {
  const payload = JSON.stringify({ meta: TREE_DATA.meta, nodes }, null, 2);
  try {
    await navigator.clipboard.writeText(payload);
    showToast("JSON actualizado copiado al portapapeles");
  } catch {
    showToast("No se pudo copiar automáticamente");
  }
};

buildFilters();
updateInspector();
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
    print(f"Generated {OUT_HTML} ({len(html)} bytes) and {OUT_MERMAID} ({len(mermaid_md)} bytes)")


if __name__ == "__main__":
    main()
