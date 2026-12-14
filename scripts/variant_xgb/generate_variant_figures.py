#!/usr/bin/env python3
"""Generate 5 publication-grade 300-DPI figures for the Variant Manuscript
(Micro + XGB-BASE128 & SOTA Plugin, zero LTDPairScorer) maintaining strict
visual fidelity with the original LTD-Attack manuscript figures:
  - Figure 1: Unified Hybrid Architecture (pastel-pill/dashed-box style of orig Fig 1,
              without LTDPairScorer or Historical Profile Bank; no separate Macro figure)
  - Figure 2: Dataset Composition & Chronological Protocol (copied verbatim from orig Fig 3)
  - Figure 3: 2x2 Historical vs Future Dumbbell Chart (exact replica of orig Fig 4 style)
  - Figure 4: 2-Panel Paired Inference Table-Forest vs 7 SOTA (exact replica of orig Fig 5)
  - Figure 5: 2-Panel Model-Agnostic Plugin Table-Forest 16/16 (same orig Fig 5 grammar)
Stdlib + Pillow only (2x supersampled LANCZOS antialiasing)."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE_JSON = ROOT / "paper" / "variant_hybrid_xgb" / "evidence" / "variant_xgb_zeus_results_20261214.json"
ORIG_DOCX = ROOT / "paper" / "manuscript_v0_1" / "LTD-Attack_Manuscript_20261208.docx"
OUT_DIR = ROOT / "paper" / "variant_hybrid_xgb" / "figures"

FONT_REG = "/System/Library/Fonts/Supplemental/Arial.ttf"
FONT_BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
FONT_ITAL = "/System/Library/Fonts/Supplemental/Arial Italic.ttf"

# Exact Original Manuscript Palette (Purple = Hybrid, Blue = Micro, Green = Tabular XGB, Gray = SOTA)
C_BG = "#FFFFFF"
C_TEXT = "#111827"
C_MUTED = "#6B7280"
C_BORDER = "#D1D5DB"
C_ROW_ALT = "#F8FAFC"
C_CRIMSON = "#991B1B"

C_PURP = "#7C3AED"
C_PURP_BG = "#EDE9FE"
C_PURP_BD = "#9333EA"

C_BLUE = "#1D4ED8"
C_BLUE_BG = "#EFF6FF"
C_BLUE_PILL = "#DBEAFE"

C_GREEN = "#15803D"
C_GREEN_BG = "#F0FDF4"
C_GREEN_PILL = "#DCFCE7"

C_GRAY = "#6B7280"
C_GRAY_BG = "#F3F4F6"

SHORT_NAME = {
    "LTD_Micro": "Micro",
    "VarCNN_dir": "VarCNN (dir.)",
    "RoFiRe_10x": "RoFiRe",
    "DF": "DF",
    "NetCLR": "NetCLR",
    "Swallow_v2": "Swallow v2",
    "TikTok": "Tik-Tok",
    "WFCAT": "WFCAT",
}

LONG_NAME = {
    "LTD_Micro": "Micro (CNN-Transformer)",
    "VarCNN_dir": "VarCNN (direction-only)",
    "RoFiRe_10x": "RoFiRe",
    "DF": "DF",
    "NetCLR": "NetCLR",
    "Swallow_v2": "Swallow v2",
    "TikTok": "Tik-Tok",
    "WFCAT": "WFCAT",
}


def fnt(size: int, bold: bool = False, italic: bool = False) -> ImageFont.FreeTypeFont:
    p = FONT_BOLD if bold else (FONT_ITAL if italic else FONT_REG)
    return ImageFont.truetype(p, size)


def make_canvas(w: int, h: int, scale: int = 2) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    im = Image.new("RGB", (w * scale, h * scale), C_BG)
    return im, ImageDraw.Draw(im)


def save_png(im: Image.Image, path: Path, w: int, h: int) -> None:
    im.resize((w, h), Image.Resampling.LANCZOS).save(path, format="PNG", dpi=(300, 300))
    print(f"Saved {path.name} ({w}x{h}, 300 DPI)")


def draw_dashed_rect(d: ImageDraw.ImageDraw, box: tuple[int, int, int, int], fill: str, outline: str, width: int = 4, radius: int = 36, dash: int = 22) -> None:
    x1, y1, x2, y2 = box
    d.rounded_rectangle(box, radius=radius, fill=fill, outline=None)
    # Dashed border segments along 4 sides (clean academic look matching orig Fig 1)
    for x in range(x1 + radius, x2 - radius, dash * 2):
        d.line([(x, y1), (min(x + dash, x2 - radius), y1)], fill=outline, width=width)
        d.line([(x, y2), (min(x + dash, x2 - radius), y2)], fill=outline, width=width)
    for y in range(y1 + radius, y2 - radius, dash * 2):
        d.line([(x1, y), (x1, min(y + dash, y2 - radius))], fill=outline, width=width)
        d.line([(x2, y), (x2, min(y + dash, y2 - radius))], fill=outline, width=width)
    # Rounded corners
    d.arc([x1, y1, x1 + 2 * radius, y1 + 2 * radius], 180, 270, fill=outline, width=width)
    d.arc([x2 - 2 * radius, y1, x2, y1 + 2 * radius], 270, 360, fill=outline, width=width)
    d.arc([x1, y2 - 2 * radius, x1 + 2 * radius, y2], 90, 180, fill=outline, width=width)
    d.arc([x2 - 2 * radius, y2 - 2 * radius, x2, y2], 0, 90, fill=outline, width=width)


def draw_pill(d: ImageDraw.ImageDraw, cx: int, cy: int, w: int, h: int, fill: str, outline: str, lines: list[tuple[str, int, bool, str]], width: int = 4, radius: int = 26) -> None:
    box = (cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2)
    d.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)
    total_h = sum(sz + 10 for _, sz, _, _ in lines) - 10
    cur_y = cy - total_h // 2
    for txt, sz, bld, col in lines:
        d.text((cx, cur_y + sz // 2), txt, fill=col, font=fnt(sz, bold=bld), anchor="mm")
        cur_y += sz + 10


def draw_arrow(d: ImageDraw.ImageDraw, x1: int, y1: int, x2: int, y2: int, color: str = "#111827", width: int = 5, head: int = 16) -> None:
    d.line([(x1, y1), (x2, y2)], fill=color, width=width)
    if x2 > x1:
        pts = [(x2, y2), (x2 - head, y2 - head // 2), (x2 - head, y2 + head // 2)]
    elif x2 < x1:
        pts = [(x2, y2), (x2 + head, y2 - head // 2), (x2 + head, y2 + head // 2)]
    elif y2 > y1:
        pts = [(x2, y2), (x2 - head // 2, y2 - head), (x2 + head // 2, y2 - head)]
    else:
        pts = [(x2, y2), (x2 - head // 2, y2 + head), (x2 + head // 2, y2 + head)]
    d.polygon(pts, fill=color)


def gen_fig1_architecture(out_path: Path) -> None:
    """Exact pastel-pill & dashed-box style of Original Fig 1 — unified single-trace model
    with LTDPairScorer and Historical Profile Bank removed."""
    W, H = 2200, 1020
    im, d = make_canvas(W, H, 2)

    # Top Purple Banner (exact style of original Fig 1 "LTD-Hybrid (fusion model)")
    draw_pill(
        d, 2200, 150, 1380, 165, C_PURP_BG, C_PURP_BG,
        [("Hybrid Model (Micro + XGB-BASE128)", 52, True, C_TEXT), ("single-trace fusion architecture — plugin compatible with SOTA", 32, False, "#374151")],
        width=0, radius=34
    )

    # Input pills (left)
    draw_pill(d, 250, 1040, 340, 150, "#F9FAFB", "#374151", [("Tor Query", 36, True, C_TEXT), ("Traffic", 36, True, C_TEXT)], width=5, radius=32)
    draw_arrow(d, 420, 1040, 520, 1040, "#111827", 5)
    draw_pill(d, 690, 1040, 340, 120, "#F9FAFB", "#374151", [("Preprocessing", 34, True, C_TEXT)], width=5, radius=28)

    # Split from Preprocessing to Micro (top) and Tabular XGB (bottom)
    d.line([(860, 1040), (930, 1040)], fill="#111827", width=5)
    d.line([(930, 650), (930, 1460)], fill="#111827", width=5)
    draw_arrow(d, 930, 650, 1010, 650, "#111827", 5)
    draw_arrow(d, 930, 1460, 1010, 1460, "#111827", 5)

    # --- TOP: BLUE MICRO BRANCH (exact pills from orig Fig 1) ---
    draw_pill(d, 1185, 650, 350, 105, "#FFFFFF", C_BLUE, [("Packet-sequence", 30, True, C_TEXT), ("Dir + Size (3k)", 24, False, C_MUTED)], width=4, radius=26)
    draw_arrow(d, 1360, 650, 1450, 650, "#111827", 5)

    draw_dashed_rect(d, (1450, 370, 3160, 930), C_BLUE_BG, C_BLUE, width=5, radius=40)
    draw_pill(d, 2305, 370, 620, 78, C_BLUE_PILL, C_BLUE, [("Micro Branch (or Any SOTA)", 32, True, C_TEXT)], width=4, radius=36)

    micro_blocks = [
        ("Concat +\nLinear", 1620),
        ("1D CNN", 1900),
        ("Positional\nEncoder", 2180),
        ("Transformer ×4\n(8 heads)", 2490),
        ("Mean/Max\npooling", 2800),
        ("MLP +\nSoftmax", 3035),
    ]
    for idx, (lbl, cx) in enumerate(micro_blocks):
        lines = [(l, 26, True, C_TEXT) for l in lbl.split("\n")]
        bw = 230 if idx != 3 else 270
        if idx == 5:
            bw = 200
        draw_pill(d, cx, 650, bw, 175, "#FFFFFF", C_BLUE, lines, width=4, radius=24)
        if idx < len(micro_blocks) - 1:
            nx = micro_blocks[idx + 1][1]
            nbw = 230 if (idx + 1) != 3 else 270
            if idx + 1 == 5:
                nbw = 200
            draw_arrow(d, cx + bw // 2, 650, nx - nbw // 2, 650, "#111827", 4, 13)

    draw_arrow(d, 3160, 650, 3260, 650, "#111827", 5)
    draw_pill(d, 3440, 650, 360, 105, "#FFFFFF", C_PURP_BD, [("Deep / Micro", 28, True, C_TEXT), ("probabilities", 28, False, C_TEXT)], width=4, radius=28)

    # --- BOTTOM: GREEN TABULAR XGB-BASE128 BRANCH (cleanly removing LTDPairScorer + Historical Bank) ---
    draw_pill(d, 1225, 1460, 430, 125, "#FFFFFF", C_GREEN, [("Traffic feature vector", 29, True, C_TEXT), ("BASE-128 (Historical-only)", 24, False, C_GREEN)], width=4, radius=26)
    draw_arrow(d, 1440, 1460, 1550, 1460, "#111827", 5)

    draw_dashed_rect(d, (1550, 1200, 3060, 1720), C_GREEN_BG, C_GREEN, width=5, radius=40)
    draw_pill(d, 2305, 1200, 640, 78, C_GREEN_PILL, C_GREEN, [("Tabular Robustness Branch", 32, True, C_TEXT)], width=4, radius=36)

    draw_pill(d, 1870, 1460, 480, 175, "#FFFFFF", C_GREEN, [("D / T / P Selected", 29, True, C_TEXT), ("128 Non-Redundant", 27, False, C_TEXT), ("Features (DEV-only)", 25, False, C_MUTED)], width=4, radius=26)
    draw_arrow(d, 2110, 1460, 2240, 1460, "#111827", 5)
    draw_pill(d, 2440, 1460, 400, 175, "#FFFFFF", C_GREEN, [("XGBoost", 34, True, C_TEXT), ("(Frozen DEV refit)", 25, False, C_MUTED)], width=4, radius=26)
    draw_arrow(d, 2640, 1460, 2750, 1460, "#111827", 5)
    draw_pill(d, 2895, 1460, 290, 175, "#FFFFFF", C_GREEN, [("XGB", 32, True, C_TEXT), ("Probabilities", 27, False, C_TEXT)], width=4, radius=26)

    draw_arrow(d, 3060, 1460, 3260, 1460, "#111827", 5)
    draw_pill(d, 3440, 1460, 360, 105, "#FFFFFF", C_PURP_BD, [("Tabular XGB", 28, True, C_TEXT), ("probabilities", 28, False, C_TEXT)], width=4, radius=28)

    # --- MERGE INTO PURPLE GEOMETRIC FUSION & FINAL RANKING ---
    d.line([(3620, 650), (3700, 650)], fill="#111827", width=5)
    d.line([(3620, 1460), (3700, 1460)], fill="#111827", width=5)
    d.line([(3700, 650), (3700, 1460)], fill="#111827", width=5)
    draw_arrow(d, 3700, 1055, 3780, 1055, "#111827", 5)

    draw_pill(d, 3960, 1055, 360, 210, C_PURP_BG, C_PURP_BD, [("Symmetric", 30, True, C_TEXT), ("geometric fusion", 30, True, C_TEXT), ("Deep 0.50 / XGB 0.50", 26, False, "#374151")], width=5, radius=30)
    draw_arrow(d, 4140, 1055, 4215, 1055, "#111827", 5)
    draw_pill(d, 4305, 1055, 165, 220, "#FFFFFF", C_PURP_BD, [("Final", 30, True, C_TEXT), ("Ranking", 30, True, C_TEXT), ("65 Sites", 25, False, C_MUTED)], width=5, radius=28)

    # Italic footnote matching original Fig 1
    d.text((2200, 1930), "Pretrained models and BASE-128 feature definitions remain frozen during inference; no historical profile bank or test-time adaptation is used.", fill="#374151", font=fnt(34, italic=True), anchor="mm")

    save_png(im, out_path, W, H)


def gen_fig3_dumbbell_2x2(data: dict, out_path: Path) -> None:
    """Exact 2x2 rounded-card dumbbell visual replica of Original Fig 4."""
    W, H = 2060, 1300
    im, d = make_canvas(W, H, 2)

    r09 = {r["model"]: r for r in data["plugin_results_16"] if r["cohort"] == "09B"}
    rfut = {r["model"]: r for r in data["plugin_results_16"] if r["cohort"] == "10B_DEV_FROZEN"}

    # 9 models with complete 4-metric verified scores (Micro+XGB, Micro, and 7 SOTA)
    models = [
        ("Micro+XGB", "hybrid", r09["LTD_Micro"]["fused"], rfut["LTD_Micro"]["fused"]),
        ("Micro", "micro", r09["LTD_Micro"]["base"], rfut["LTD_Micro"]["base"]),
    ]
    for mkey in ["VarCNN_dir", "RoFiRe_10x", "DF", "NetCLR", "Swallow_v2", "TikTok", "WFCAT"]:
        models.append((SHORT_NAME[mkey], "sota", r09[mkey]["base"], rfut[mkey]["base"]))

    panels = [
        ("(a) Top-1 Accuracy (%)", "acc", "Δ (F − H), pp", 36, 36),
        ("(b) Macro-F1 (%)", "macro_f1", "Δ (F − H), pp", 2080, 36),
        ("(c) Top-5 Accuracy (%)", "top5", "Δ (F − H), pp", 36, 1210),
        ("(d) Mean Reciprocal Rank (×100)", "mrr", "Δ (F − H) ×100", 2080, 1210),
    ]

    pw, ph = 2004, 1134
    for title, key, delta_hdr, px, py in panels:
        d.rounded_rectangle((px, py, px + pw, py + ph), radius=28, fill="#FFFFFF", outline=C_BORDER, width=3)
        d.text((px + 42, py + 38), title, fill=C_TEXT, font=fnt(44, bold=True))
        d.text((px + 42, py + 114), "Model", fill=C_TEXT, font=fnt(30, bold=True))
        d.text((px + 990, py + 114), "Performance", fill=C_TEXT, font=fnt(30, bold=True), anchor="ma")
        d.text((px + pw - 42, py + 114), delta_hdr, fill=C_TEXT, font=fnt(30, bold=True), anchor="ra")

        ranked = sorted(models, key=lambda m: m[3][key], reverse=True)
        x0, x1 = px + 490, px + 1500
        # Axis line & ticks
        ay = py + ph - 82
        d.line([(x0, ay), (x1, ay)], fill=C_BORDER, width=3)
        for t in [0, 20, 40, 60, 80, 100]:
            gx = int(x0 + (t / 100.0) * (x1 - x0))
            d.line([(gx, ay), (gx, ay + 12)], fill=C_MUTED, width=3)
            d.text((gx, ay + 24), str(t), fill=C_MUTED, font=fnt(27), anchor="ma")

        ry = py + 188
        for name, fam, h_dict, f_dict in ranked:
            hv = h_dict[key]
            fv = f_dict[key]
            diff = fv - hv

            # Pill badge matching orig Fig 4
            if fam == "hybrid":
                pbg, pfg, lcol = C_PURP, "#FFFFFF", C_PURP
            elif fam == "micro":
                pbg, pfg, lcol = C_BLUE, "#FFFFFF", C_BLUE
            else:
                pbg, pfg, lcol = "#E5E7EB", "#374151", "#6B7280"

            d.rounded_rectangle((px + 42, ry - 26, px + 360, ry + 26), radius=12, fill=pbg)
            d.text((px + 201, ry), name, fill=pfg, font=fnt(27, bold=(fam != "sota")), anchor="mm")

            # Faint row guide
            d.line([(x0, ry), (x1, ry)], fill="#F1F5F9", width=2)
            xh = int(x0 + (hv / 100.0) * (x1 - x0))
            xf = int(x0 + (fv / 100.0) * (x1 - x0))

            # Connecting dumbbell line
            d.line([(xf, ry), (xh, ry)], fill=lcol, width=5)
            # Solid circle = Historical
            d.ellipse((xh - 13, ry - 13, xh + 13, ry + 13), fill=lcol, outline=lcol, width=3)
            # Hollow circle = Future
            d.ellipse((xf - 13, ry - 13, xf + 13, ry + 13), fill="#FFFFFF", outline=lcol, width=5)

            # Value labels
            d.text((xf - 22, ry), f"{fv:.2f}", fill=C_TEXT, font=fnt(27, bold=True), anchor="rm")
            d.text((xh + 22, ry), f"{hv:.2f}", fill="#374151", font=fnt(26, bold=False), anchor="lm")
            # Crimson Delta column
            d.text((px + pw - 42, ry), f"{diff:+.2f}", fill=C_CRIMSON, font=fnt(28, bold=True), anchor="rm")

            ry += 96

    # Bottom Legend Card (exact style of original Fig 4!)
    ly1, ly2 = 2378, 2564
    d.rounded_rectangle((36, ly1, W * 2 - 36, ly2), radius=24, fill="#FFFFFF", outline=C_BORDER, width=3)
    d.text((80, ly1 + 44), "Model family:", fill=C_TEXT, font=fnt(30, bold=True))
    leg_items = [
        (360, C_PURP, "Micro+XGB (50/50)"),
        (760, C_BLUE, "Micro"),
        (980, C_GRAY, "Adapted SOTA"),
    ]
    for lx, lcol, ltxt in leg_items:
        d.rounded_rectangle((lx, ly1 + 44, lx + 34, ly1 + 78), radius=6, fill=lcol)
        d.text((lx + 48, ly1 + 45), ltxt, fill=C_TEXT, font=fnt(29))

    d.line([(1370, ly1 + 40), (1370, ly1 + 84)], fill=C_BORDER, width=3)
    d.ellipse((1420, ly1 + 48, 1446, ly1 + 74), fill=C_GRAY)
    d.text((1462, ly1 + 45), "Historical (09B)", fill=C_TEXT, font=fnt(29))
    d.ellipse((1780, ly1 + 48, 1806, ly1 + 74), fill="#FFFFFF", outline=C_GRAY, width=4)
    d.text((1822, ly1 + 45), "Future (Future-B)", fill=C_TEXT, font=fnt(29))
    d.text((W * 2 - 80, ly1 + 45), "Ranked by future performance (descending)", fill=C_TEXT, font=fnt(29, bold=True), anchor="ra")

    d.text((W, ly1 + 124), "Historical: 14,687 traces · Future: 18,543 traces  |  Same frozen DEV checkpoints  |  Standalone XGB-BASE128: 82.48% (09B), 23.33% (Future-B, Top-5 60.57%)", fill=C_MUTED, font=fnt(26), anchor="ma")

    save_png(im, out_path, W, H)


def draw_forest_table_figure(
    out_path: Path,
    panel_a_title: str,
    panel_a_meta: str,
    panel_a_rows: list[dict],
    panel_a_xmax: float,
    panel_a_ticks: list[int],
    panel_b_title: str,
    panel_b_meta: str,
    panel_b_rows: list[dict],
    panel_b_xmax: float,
    panel_b_ticks: list[int],
    col2_hdr: str,
    col3_hdr: str,
    col4_hdr: str,
    holm_hdr: str,
    xlabel: str,
    footer_lines: list[tuple[str, bool, str]],
    accent: str = C_PURP,
) -> None:
    """Exact two-panel table-forest visual replica of Original Fig 5."""
    W, H = 2200, 1240
    im, d = make_canvas(W, H, 2)

    panels = [
        (panel_a_title, panel_a_meta, panel_a_rows, panel_a_xmax, panel_a_ticks, 44),
        (panel_b_title, panel_b_meta, panel_b_rows, panel_b_xmax, panel_b_ticks, 1140),
    ]

    x_comp = 72
    fx0, fx1 = 820, 1900
    x_c3 = 2200
    x_c4 = 2620
    x_ci = 3200
    x_ep = 3740
    x_hp = 4160

    for ptitle, pmeta, rows, xmax, ticks, y_top in panels:
        d.text((x_comp, y_top), ptitle, fill=C_TEXT, font=fnt(46, bold=True))
        d.text((W * 2 - 72, y_top + 10), pmeta, fill=C_MUTED, font=fnt(30), anchor="ra")

        hy = y_top + 96
        d.text((x_comp, hy), "Comparator", fill=C_TEXT, font=fnt(30, bold=True))
        d.text(((fx0 + fx1) // 2, hy), col2_hdr, fill=C_TEXT, font=fnt(30, bold=True), anchor="ma")
        d.text((x_c3, hy), col3_hdr, fill=accent, font=fnt(30, bold=True), anchor="ma")
        d.text((x_c4, hy), col4_hdr, fill=C_TEXT, font=fnt(30, bold=True), anchor="ma")
        d.text((x_ci, hy), "Δ [95% CI] (pp)", fill=C_TEXT, font=fnt(30, bold=True), anchor="ma")
        d.text((x_ep, hy), "Exact p", fill=C_TEXT, font=fnt(30, bold=True), anchor="ma")
        d.text((x_hp, hy), holm_hdr, fill=accent, font=fnt(30, bold=True), anchor="ma")

        d.line([(x_comp, hy + 46), (W * 2 - 72, hy + 46)], fill=C_BORDER, width=3)

        row_h = 84 if len(rows) <= 7 else 74
        ry = hy + 94

        # Zero vertical dashed line
        y_end = ry + len(rows) * row_h - row_h // 2 + 12
        for dy in range(hy + 50, y_end, 18):
            d.line([(fx0, dy), (fx0, min(dy + 9, y_end))], fill="#9CA3AF", width=3)

        for idx, r in enumerate(rows):
            if idx % 2 == 0:
                d.rectangle((x_comp - 10, ry - row_h // 2, W * 2 - 62, ry + row_h // 2), fill=C_ROW_ALT)

            d.text((x_comp, ry), r["name"], fill=C_TEXT, font=fnt(30, bold=r.get("bold", False)), anchor="lm")

            # Whisker CI bar
            xl = int(fx0 + (r["lo"] / xmax) * (fx1 - fx0))
            xh = int(fx0 + (r["hi"] / xmax) * (fx1 - fx0))
            xp = int(fx0 + (r["delta"] / xmax) * (fx1 - fx0))
            d.line([(xl, ry), (xh, ry)], fill=accent, width=6)
            d.line([(xl, ry - 14), (xl, ry + 14)], fill=accent, width=5)
            d.line([(xh, ry - 14), (xh, ry + 14)], fill=accent, width=5)
            d.ellipse((xp - 13, ry - 13, xp + 13, ry + 13), fill=accent)

            d.text((x_c3, ry), f"{r['c3']:.2f}", fill=accent, font=fnt(30, bold=True), anchor="mm")
            d.text((x_c4, ry), f"{r['c4']:.2f}", fill=C_TEXT, font=fnt(30), anchor="mm")
            d.text((x_ci, ry), f"+{r['delta']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]", fill=C_TEXT, font=fnt(30), anchor="mm")
            d.text((x_ep, ry), f"{r['exact_p']:.6f}", fill=C_TEXT, font=fnt(29), anchor="mm")
            d.text((x_hp, ry), f"{r['holm_p']:.6f}", fill=accent, font=fnt(30, bold=True), anchor="mm")
            ry += row_h

        # X-axis under forest plot
        ax_y = ry - row_h // 2 + 12
        d.line([(fx0, ax_y), (fx1, ax_y)], fill=C_BORDER, width=3)
        for t in ticks:
            tx = int(fx0 + (t / xmax) * (fx1 - fx0))
            d.line([(tx, ax_y), (tx, ax_y + 10)], fill=C_MUTED, width=3)
            d.text((tx, ax_y + 20), str(t), fill=C_MUTED, font=fnt(26), anchor="ma")
        d.text(((fx0 + fx1) // 2, ax_y + 62), xlabel, fill=C_MUTED, font=fnt(26), anchor="ma")

    # Bottom footnotes matching Original Fig 5
    fy = 2285
    for ftxt, fbld, fcol in footer_lines:
        d.text((x_comp, fy), ftxt, fill=fcol, font=fnt(28, bold=fbld))
        fy += 48

    save_png(im, out_path, W, H)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Remove any old figure6 from earlier pass so directory stays clean with 5 canonical figures
    old_f6 = OUT_DIR / "figure6_paired_inference_14.png"
    old_f2 = OUT_DIR / "figure2_fe_and_dev_selection.png"
    for f in (old_f6, old_f2, OUT_DIR / "figure3_dataset_protocol.png", OUT_DIR / "figure4_main_performance.png"):
        if f.exists():
            f.unlink()

    data = json.loads(EVIDENCE_JSON.read_text(encoding="utf-8"))

    # Figure 1: Unified Single-Trace Hybrid Architecture (orig Fig 1 style, no LTDPairScorer)
    gen_fig1_architecture(OUT_DIR / "figure1_hybrid_architecture.png")

    # Figure 2: Dataset Composition & Chronological Protocol (copied verbatim from orig Fig 3)
    with zipfile.ZipFile(ORIG_DOCX, "r") as z:
        (OUT_DIR / "figure2_dataset_protocol.png").write_bytes(z.read("word/media/figure3.png"))
    print("Copied unchanged figure2_dataset_protocol.png from original Figure 3")

    # Figure 3: 2x2 Historical vs Future Dumbbell Chart (exact replica of orig Fig 4)
    gen_fig3_dumbbell_2x2(data, OUT_DIR / "figure3_main_performance.png")

    # Figure 4: 2-Panel Paired Inference Table-Forest (Micro+XGB vs 7 SOTA, exact replica of orig Fig 5)
    r09 = {r["model"]: r for r in data["plugin_results_16"] if r["cohort"] == "09B"}
    rfut = {r["model"]: r for r in data["plugin_results_16"] if r["cohort"] == "10B_DEV_FROZEN"}

    def build_vs_sota_rows(cohort: str, lookup: dict) -> list[dict]:
        sub = [r for r in data["micro_xgb_vs_7_sota_14"] if r["cohort"] == cohort]
        sub.sort(key=lambda x: x["delta_pp"])
        m_acc = lookup["LTD_Micro"]["fused"]["acc"]
        return [
            {
                "name": LONG_NAME.get(r["baseline"], r["baseline"]),
                "c3": m_acc,
                "c4": lookup[r["baseline"]]["base"]["acc"],
                "delta": r["delta_pp"],
                "lo": r["ci95_lo"],
                "hi": r["ci95_hi"],
                "exact_p": r["exact_p"],
                "holm_p": r["holm_14"],
            }
            for r in sub
        ]

    draw_forest_table_figure(
        OUT_DIR / "figure4_paired_inference_14.png",
        "(a) Historical evaluation (09B)", "14,687 traces · 11 capture days",
        build_vs_sota_rows("09B", r09), 7.0, [0, 1, 2, 3, 4, 5, 6, 7],
        "(b) Future evaluation (Future-B)", "18,543 traces · 16 capture days",
        build_vs_sota_rows("10B_DEV_FROZEN", rfut), 50.0, [0, 10, 20, 30, 40, 50],
        "Micro+XGB − comparator", "Micro+XGB (%)", "Comparator (%)", "Holm-14 p",
        "Accuracy difference (pp) — Positive values favor Micro + XGB (50/50)",
        [
            ("● Δ = Micro + XGB (50/50) − standalone SOTA comparator; pp = percentage points. Paired date-bootstrap 95% CIs (2,500 resamples).", False, C_MUTED),
            ("Holm-14 exact family: 14/14 adjusted p < 0.05 (all 7 internal p = 0.006836; all 7 future p ≤ 0.000488).", True, C_TEXT),
            ("Pointwise CIs; exact two-sided date-block sign-flip tests enumerate all 2^11 = 2,048 (09B) and 2^16 = 65,536 (Future-B) sign assignments.", False, C_MUTED),
        ],
        accent=C_PURP,
    )

    # Figure 5: 2-Panel Model-Agnostic Plugin Table-Forest (16/16 Deep + XGB minus Deep)
    def build_plugin_rows(cohort: str) -> list[dict]:
        sub = [r for r in data["plugin_results_16"] if r["cohort"] == cohort]
        return [
            {
                "name": LONG_NAME.get(r["model"], r["model"]),
                "bold": r["model"] == "LTD_Micro",
                "c3": r["fused"]["acc"],
                "c4": r["base"]["acc"],
                "delta": r["paired_gain"]["delta_pp"],
                "lo": r["paired_gain"]["ci95_lo"],
                "hi": r["paired_gain"]["ci95_hi"],
                "exact_p": r["paired_gain"]["exact_p"],
                "holm_p": r["paired_gain"]["holm_16"],
            }
            for r in sub
        ]

    draw_forest_table_figure(
        OUT_DIR / "figure5_plugin_robustness_16.png",
        "(a) Historical evaluation — Plugin gain (+XGB 50/50)", "14,687 traces · 11 capture days",
        build_plugin_rows("09B"), 4.0, [0, 1, 2, 3, 4],
        "(b) Future evaluation — Plugin gain (+XGB 50/50)", "18,543 traces · 16 capture days",
        build_plugin_rows("10B_DEV_FROZEN"), 15.0, [0, 3, 6, 9, 12, 15],
        "(Deep + XGB) − Deep", "+XGB (%)", "Base (%)", "Holm-16 p",
        "Plugin accuracy gain (pp) — Positive values favor Deep + XGB-BASE128 (50/50)",
        [
            ("● Δ = (Deep + XGB-BASE128 50/50) − standalone Deep; identical frozen weights applied across all 8 architectures with zero per-model tuning.", False, C_MUTED),
            ("Holm-16 exact family: 16/16 adjusted p < 0.01 (8/8 internal p = 0.007812; 8/8 future p = 0.000488, winning every capture day).", True, C_TEXT),
            ("Standalone XGB-BASE128 attains 82.48% (09B) and 23.33% (Future-B, Top-5 60.57%) yet boosts every deep model on both cohorts.", False, C_MUTED),
        ],
        accent=C_GREEN,
    )


if __name__ == "__main__":
    main()
