#!/usr/bin/env python3
"""Generate publication-grade 300-DPI figures for the Variant Manuscript
(Hybrid Micro+XGB & SOTA+XGB 50/50, zero LTDPairScorer) directly from
verified Zeus JSON evidence + reused chronological protocol Figure 3.
Uses Pillow (PIL) with 2x supersampled LANCZOS antialiasing + Arial TrueType."""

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

# Academic colorblind-safe IEEE/ACM palette
C_BG = "#FFFFFF"
C_TEXT = "#111827"
C_MUTED = "#4B5563"
C_GRID = "#E5E7EB"
C_AXIS = "#374151"
C_NAVY = "#1E3A8A"
C_BLUE = "#2563EB"
C_SKY = "#0284C7"
C_TEAL = "#0D9488"
C_GOLD = "#D97706"
C_GOLD_BG = "#FEF3C7"
C_BLUE_BG = "#EFF6FF"
C_TEAL_BG = "#F0FDFA"
C_SLATE = "#64748B"
C_SLATE_LT = "#CBD5E1"
C_ROSE = "#DC2626"

MODEL_LABELS = {
    "LTD_Micro": "Micro (CNN-Trans)",
    "VarCNN_dir": "Var-CNN (dir)",
    "RoFiRe_10x": "RoFiRe (10x)",
    "DF": "DF",
    "NetCLR": "NetCLR",
    "Swallow_v2": "Swallow (v2)",
    "TikTok": "Tik-Tok",
    "WFCAT": "WFCAT (IAT)",
}


def font(size: int, bold: bool = False, italic: bool = False) -> ImageFont.FreeTypeFont:
    path = FONT_BOLD if bold else (FONT_ITAL if italic else FONT_REG)
    return ImageFont.truetype(path, size)


def make_canvas(w: int, h: int, scale: int = 2) -> tuple[Image.Image, ImageDraw.ImageDraw, int]:
    im = Image.new("RGB", (w * scale, h * scale), C_BG)
    return im, ImageDraw.Draw(im), scale


def save_hi_dpi(im: Image.Image, out_path: Path, target_w: int, target_h: int) -> None:
    resized = im.resize((target_w, target_h), Image.Resampling.LANCZOS)
    resized.save(out_path, format="PNG", dpi=(300, 300))
    print(f"Saved {out_path.name} ({target_w}x{target_h}, 300 DPI)")


def draw_arrow(draw: ImageDraw.ImageDraw, x1: int, y1: int, x2: int, y2: int, color: str, width: int, head: int = 16) -> None:
    draw.line([(x1, y1), (x2, y2)], fill=color, width=width)
    if x2 > x1:
        pts = [(x2, y2), (x2 - head, y2 - head // 2), (x2 - head, y2 + head // 2)]
    elif x2 < x1:
        pts = [(x2, y2), (x2 + head, y2 - head // 2), (x2 + head, y2 + head // 2)]
    elif y2 > y1:
        pts = [(x2, y2), (x2 - head // 2, y2 - head), (x2 + head // 2, y2 - head)]
    else:
        pts = [(x2, y2), (x2 - head // 2, y2 + head), (x2 + head // 2, y2 + head)]
    draw.polygon(pts, fill=color)


def draw_box(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], fill: str, outline: str, width: int = 4, radius: int = 22) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def gen_fig1_architecture(out_path: Path) -> None:
    W, H = 2200, 1080
    im, d, S = make_canvas(W, H, 2)

    # Title banner
    d.text((80, 56), "Single-Trace Hybrid Inference Architecture (Frozen Deep Branch + Frozen XGB-BASE128)", fill=C_TEXT, font=font(56, bold=True))
    d.text((80, 132), "Zero test-time adaptation  |  Zero historical reference bank  |  Model-agnostic plugin across all 8 deep WF architectures", fill=C_MUTED, font=font(36))

    # Box 1: Input Trace
    draw_box(d, (80, 620, 740, 1140), "#F8FAFC", C_AXIS, width=5)
    d.text((130, 675), "Single Tor Visit Trace x_i", fill=C_TEXT, font=font(42, bold=True))
    d.text((130, 750), "Encrypted packet stream", fill=C_MUTED, font=font(34))
    d.text((130, 805), "(Client <-> Entry Guard)", fill=C_MUTED, font=font(34))
    d.line([(130, 880), (690, 880)], fill=C_GRID, width=3)
    d.text((130, 915), "Observed metadata:", fill=C_NAVY, font=font(33, bold=True))
    d.text((130, 968), "- Packet directions (+/-1)", fill=C_TEXT, font=font(31))
    d.text((130, 1018), "- Packet sizes & volume", fill=C_TEXT, font=font(31))
    d.text((130, 1068), "- Inter-packet timestamps", fill=C_TEXT, font=font(31))

    # Split arrows from Input to Top (Deep) and Bottom (Tabular)
    d.line([(740, 880), (880, 880)], fill=C_AXIS, width=6)
    d.line([(880, 540), (880, 1260)], fill=C_AXIS, width=6)
    draw_arrow(d, 880, 540, 1020, 540, C_BLUE, 6, 20)
    draw_arrow(d, 880, 1260, 1020, 1260, C_GOLD, 6, 20)

    # Top Branch: Deep Sequential Classifier
    draw_box(d, (1020, 290, 2460, 800), C_BLUE_BG, C_BLUE, width=6)
    d.rounded_rectangle((1060, 328, 1600, 396), radius=12, fill=C_BLUE)
    d.text((1095, 344), "BRANCH A: DEEP SEQUENCE", fill="#FFFFFF", font=font(30, bold=True))
    d.text((1065, 430), "Frozen Deep WF Backbone (Micro or Any SOTA)", fill=C_NAVY, font=font(40, bold=True))
    d.text((1065, 496), "Primary: Micro CNN+Transformer (3,000 dir + size cells)", fill=C_TEXT, font=font(33))
    d.text((1065, 550), "Plugin-compatible with 7 adapted SOTA baselines:", fill=C_MUTED, font=font(32))
    d.text((1065, 602), "Var-CNN  |  RoFiRe (10x)  |  DF  |  NetCLR  |  Swallow v2  |  Tik-Tok  |  WFCAT", fill=C_NAVY, font=font(31, bold=True))
    d.text((1065, 686), "Output: 65-class softmax probability vector  p_deep(y | x_i^seq)", fill=C_BLUE, font=font(33, bold=True))

    # Bottom Branch: Tabular XGB-BASE128
    draw_box(d, (1020, 990, 2460, 1520), C_GOLD_BG, C_GOLD, width=6)
    d.rounded_rectangle((1060, 1028, 1740, 1096), radius=12, fill=C_GOLD)
    d.text((1095, 1044), "BRANCH B: TABULAR ROBUSTNESS", fill="#FFFFFF", font=font(30, bold=True))
    d.text((1065, 1130), "Frozen XGBoost on Historical-Only BASE-128", fill="#78350F", font=font(40, bold=True))
    d.text((1065, 1196), "128 non-redundant descriptors selected strictly on 41-day DEV:", fill=C_TEXT, font=font(33))
    d.text((1065, 1250), "Discriminability (D)  +  Temporal Stability (T)  +  Site Persistence (P)", fill="#92400E", font=font(32, bold=True))
    d.text((1065, 1304), "Global volume, burst geometry, size histograms, n-grams & spectral energy", fill=C_MUTED, font=font(31))
    d.text((1065, 1388), "Output: 65-class probability vector  p_xgb(y | x_i^tab)  [0 GPU, <1 ms CPU]", fill="#B45309", font=font(33, bold=True))

    # Merge arrows to Fusion Box
    d.line([(2460, 540), (2610, 540)], fill=C_BLUE, width=6)
    d.line([(2460, 1260), (2610, 1260)], fill=C_GOLD, width=6)
    d.line([(2610, 540), (2610, 1260)], fill=C_TEAL, width=6)
    draw_arrow(d, 2610, 900, 2750, 900, C_TEAL, 6, 20)

    # Box 3: Symmetric Geometric Fusion
    draw_box(d, (2750, 560, 3620, 1240), C_TEAL_BG, C_TEAL, width=6)
    d.rounded_rectangle((2800, 600, 3570, 670), radius=12, fill=C_TEAL)
    d.text((2855, 616), "SYMMETRIC GEOMETRIC FUSION", fill="#FFFFFF", font=font(31, bold=True))
    d.text((2800, 710), "Selected leak-free on DEV Fold A", fill=C_TEXT, font=font(34, bold=True))
    d.text((2800, 762), "(Winner of 45 operator x weight rules)", fill=C_MUTED, font=font(31))
    draw_box(d, (2800, 835, 3570, 985), "#FFFFFF", C_TEAL, width=4, radius=14)
    d.text((2845, 870), "p_hyb(k)  ~  p_deep(k)^0.50  *  p_xgb(k)^0.50", fill=C_NAVY, font=font(33, bold=True))
    d.text((2890, 926), "Log-probability soft AND (0.50 / 0.50)", fill=C_MUTED, font=font(29))
    d.text((2800, 1040), "Identical frozen weights across all", fill=C_TEXT, font=font(32))
    d.text((2800, 1088), "8 deep models & both cohorts", fill=C_TEXT, font=font(32))
    d.text((2800, 1152), "Zero per-model tuning on 09B / Future-B", fill=C_TEAL, font=font(31, bold=True))

    # Arrow to Prediction Output
    draw_arrow(d, 3620, 900, 3760, 900, C_NAVY, 6, 20)

    # Box 4: Final Prediction & Verified Headline
    draw_box(d, (3760, 620, 4320, 1180), "#FFFBEB", C_GOLD, width=6)
    d.text((3815, 670), "Predicted Website", fill="#78350F", font=font(38, bold=True))
    d.text((3815, 725), "y_hat = argmax p_hyb", fill=C_NAVY, font=font(34, bold=True))
    d.line([(3815, 795), (4265, 795)], fill=C_GOLD, width=3)
    d.text((3815, 830), "Micro + XGB (50/50):", fill=C_TEXT, font=font(32, bold=True))
    d.text((3815, 882), "09B Acc: 97.10%", fill=C_NAVY, font=font(34, bold=True))
    d.text((3815, 936), "Fut Acc: 49.83%", fill="#B45309", font=font(36, bold=True))
    d.text((3815, 992), "Fut Top-5: 81.04%", fill=C_TEAL, font=font(33, bold=True))
    d.text((3815, 1068), "14/14 vs SOTA (Holm-14)", fill=C_MUTED, font=font(29, bold=True))
    d.text((3815, 1112), "16/16 Plugin (Holm-16)", fill=C_MUTED, font=font(29, bold=True))

    # Footer bar
    draw_box(d, (80, 1660, 4320, 2030), "#F8FAFC", C_SLATE_LT, width=3, radius=18)
    d.text((130, 1705), "Key Architectural Distinctions of This Variant:", fill=C_NAVY, font=font(36, bold=True))
    d.text((130, 1770), "1. Standard single-trace threat model: No deployment-time historical reference bank and no longitudinal pair scorer.", fill=C_TEXT, font=font(33))
    d.text((130, 1830), "2. Strictly historical-only feature engineering: BASE-128 selected exclusively within 41-day DEV (0 future-informed leakage).", fill=C_TEXT, font=font(33))
    d.text((130, 1890), "3. Universal plugin robustness: The same frozen XGB-BASE128 branch boosts all 8 deep models in 16/16 model-cohort pairs.", fill=C_TEXT, font=font(33))
    d.text((130, 1950), "4. Negligible inference overhead: Frozen tabular feature extraction and XGBoost scoring execute purely on CPU.", fill=C_TEXT, font=font(33))

    save_hi_dpi(im, out_path, W, H)


def gen_fig2_fe_and_dev(data: dict, out_path: Path) -> None:
    W, H = 2200, 1060
    im, d, S = make_canvas(W, H, 2)

    d.text((80, 52), "Historical-Only Feature Engineering (BASE-128) & Leak-Free DEV Fusion Selection", fill=C_TEXT, font=font(54, bold=True))
    d.text((80, 126), "Left: Four-stage chronological feature funnel (DEV-only, 57,916 traces)  |  Right: Top-5 of 45 fusion candidates on DEV Folds A & B", fill=C_MUTED, font=font(34))

    # --- LEFT PANEL: BASE-128 Funnel ---
    draw_box(d, (80, 220, 2060, 1980), "#F8FAFC", C_SLATE_LT, width=3, radius=20)
    d.text((140, 265), "(a) Historical-Only Feature Engineering Funnel", fill=C_NAVY, font=font(40, bold=True))

    stages = [
        ("Stage 01A: DEV Eligibility", "320 -> 311 features", "Remove 9 zero-variance descriptors on 41-day DEV", C_SLATE, "#F1F5F9"),
        ("Stages 02-04: Multi-Objective D / T / P", "311 scored across 3 axes", "Discriminability (MI/eta2/KW) + Stability (KS/Wass) + Persistence", C_SKY, "#E0F2FE"),
        ("Stages 05-06A: Dual-Space Clustering", "311 -> 148 clusters (-52.4%)", "Complete-linkage |rho| >= 0.95 (sample & longitudinal); max min(D,T,P)", C_TEAL, C_TEAL_BG),
        ("Stage 06B-R1: Parsimonious Selection", "148 -> BASE-128 (Frozen)", "Nested chronological DEV folds (LR/RF/XGB, 0 warnings); F1 = 68.83%", C_GOLD, C_GOLD_BG),
    ]
    y = 370
    for idx, (st_title, st_num, st_desc, col, bg) in enumerate(stages):
        inset = idx * 45
        draw_box(d, (150 + inset, y, 1990 - inset, y + 290), bg, col, width=5, radius=18)
        d.text((195 + inset, y + 32), st_title, fill=C_TEXT, font=font(36, bold=True))
        d.text((195 + inset, y + 100), st_num, fill=col, font=font(40, bold=True))
        d.text((195 + inset, y + 180), st_desc, fill=C_MUTED, font=font(30))
        if idx < len(stages) - 1:
            draw_arrow(d, 1070, y + 294, 1070, y + 372, col, 6, 18)
        y += 385

    # --- RIGHT PANEL: Top-5 DEV Fusion Selection (45 variants) ---
    draw_box(d, (2140, 220, 4320, 1980), "#FFFFFF", C_SLATE_LT, width=3, radius=20)
    d.text((2200, 265), "(b) Leak-Free DEV Fusion Selection (Top-5 of 45)", fill=C_NAVY, font=font(40, bold=True))
    d.text((2200, 326), "Selection criterion: DEV Fold A Macro-F1 (EARLY -> MIDDLE, n = 20,160)", fill=C_MUTED, font=font(30))

    # Legend
    d.rectangle((2200, 395, 2245, 430), fill=C_GOLD)
    d.text((2260, 394), "DEV Fold A Macro-F1 (Selection)", fill=C_TEXT, font=font(29, bold=True))
    d.rectangle((2940, 395, 2985, 430), fill=C_BLUE)
    d.text((3000, 394), "DEV Fold B Macro-F1 (Transfer)", fill=C_TEXT, font=font(29, bold=True))

    top5 = data["dev_top5"]
    x0, x1 = 2760, 4120
    xmin, xmax = 85.0, 92.5

    def sx(v: float) -> int:
        return int(x0 + (v - xmin) / (xmax - xmin) * (x1 - x0))

    # Grid lines
    for tick in [85, 86, 87, 88, 89, 90, 91, 92]:
        gx = sx(tick)
        d.line([(gx, 470), (gx, 1810)], fill=C_GRID, width=3)
        d.text((gx - 35, 1830), f"{tick}%", fill=C_MUTED, font=font(28))
    d.text((3220, 1895), "Macro-F1 (%)", fill=C_TEXT, font=font(32, bold=True))

    row_y = 510
    for idx, row in enumerate(top5):
        op = row["op"].capitalize()
        w_str = f"{row['w_deep']:.2f}/{row['w_xgb']:.2f}"
        lbl = f"{op} {w_str}"
        if idx == 0:
            draw_box(d, (2180, row_y - 24, 4270, row_y + 205), "#FFFBEB", C_GOLD, width=4, radius=14)
            d.text((2210, row_y + 18), lbl, fill="#78350F", font=font(34, bold=True))
            d.text((2210, row_y + 72), "SELECTED WINNER", fill=C_GOLD, font=font(26, bold=True))
        else:
            d.text((2210, row_y + 42), lbl, fill=C_TEXT, font=font(33, bold=False))

        fa = row["foldA"]["macro_f1"]
        fb = row["foldB"]["macro_f1"]
        # Fold A bar
        d.rounded_rectangle((x0, row_y + 18, sx(fa), row_y + 78), radius=8, fill=C_GOLD if idx == 0 else "#F59E0B")
        d.text((sx(fa) + 14, row_y + 28), f"{fa:.2f}%", fill="#92400E" if idx == 0 else C_TEXT, font=font(30, bold=(idx == 0)))
        # Fold B bar
        d.rounded_rectangle((x0, row_y + 94, sx(fb), row_y + 154), radius=8, fill=C_BLUE if idx == 0 else "#60A5FA")
        d.text((sx(fb) + 14, row_y + 104), f"{fb:.2f}%", fill=C_NAVY if idx == 0 else C_MUTED, font=font(30, bold=(idx == 0)))
        row_y += 260

    save_hi_dpi(im, out_path, W, H)


def gen_fig4_main_performance(data: dict, out_path: Path) -> None:
    W, H = 2200, 1220
    im, d, S = make_canvas(W, H, 2)

    d.text((80, 52), "Frozen Benchmark Performance: Micro + XGB (50/50) vs. Standalone Models & 7 SOTA Baselines", fill=C_TEXT, font=font(50, bold=True))
    d.text((80, 124), "Identical 65-class chronological DEV refit evaluated frozen on Internal 09B (11d) and Future-B (16d, 74-day gap)", fill=C_MUTED, font=font(33))

    # Build model list from verified JSON + standalone XGB-BASE128 (82.48% / 23.33%)
    res_09b = {r["model"]: r for r in data["plugin_results_16"] if r["cohort"] == "09B"}
    res_fut = {r["model"]: r for r in data["plugin_results_16"] if r["cohort"] == "10B_DEV_FROZEN"}

    models = [
        ("Micro + XGB (50/50)", res_09b["LTD_Micro"]["fused"]["acc"], res_fut["LTD_Micro"]["fused"]["acc"], res_fut["LTD_Micro"]["fused"]["top5"], True),
        ("Var-CNN (dir)", res_09b["VarCNN_dir"]["base"]["acc"], res_fut["VarCNN_dir"]["base"]["acc"], res_fut["VarCNN_dir"]["base"]["top5"], False),
        ("Micro (CNN-Trans)", res_09b["LTD_Micro"]["base"]["acc"], res_fut["LTD_Micro"]["base"]["acc"], res_fut["LTD_Micro"]["base"]["top5"], False),
        ("RoFiRe (10x)", res_09b["RoFiRe_10x"]["base"]["acc"], res_fut["RoFiRe_10x"]["base"]["acc"], res_fut["RoFiRe_10x"]["base"]["top5"], False),
        ("DF", res_09b["DF"]["base"]["acc"], res_fut["DF"]["base"]["acc"], res_fut["DF"]["base"]["top5"], False),
        ("NetCLR", res_09b["NetCLR"]["base"]["acc"], res_fut["NetCLR"]["base"]["acc"], res_fut["NetCLR"]["base"]["top5"], False),
        ("Swallow (v2)", res_09b["Swallow_v2"]["base"]["acc"], res_fut["Swallow_v2"]["base"]["acc"], res_fut["Swallow_v2"]["base"]["top5"], False),
        ("XGB-BASE128 (Tab.)", 82.48, 23.33, 60.57, False),
        ("Tik-Tok", res_09b["TikTok"]["base"]["acc"], res_fut["TikTok"]["base"]["acc"], res_fut["TikTok"]["base"]["top5"], False),
        ("WFCAT (IAT)", res_09b["WFCAT"]["base"]["acc"], res_fut["WFCAT"]["base"]["acc"], res_fut["WFCAT"]["base"]["top5"], False),
    ]

    # Two side-by-side panels
    panels = [
        ("(a) Internal Evaluation — 09B (n = 14,687, 11 days)", 1, 740, 2140, 75.0, 100.0, [75, 80, 85, 90, 95, 100], False),
        ("(b) Future Evaluation — Future-B (n = 18,543, 16 days, 74d gap)", 2, 2460, 4120, 0.0, 90.0, [0, 20, 40, 60, 80], True),
    ]

    for ptitle, col_idx, x0, x1, xmin, xmax, ticks, show_top5 in panels:
        d.text((x0 - 40, 220), ptitle, fill=C_NAVY, font=font(38, bold=True))
        for t in ticks:
            gx = int(x0 + (t - xmin) / (xmax - xmin) * (x1 - x0))
            d.line([(gx, 300), (gx, 2120)], fill=C_GRID, width=3)
            d.text((gx - 30, 2145), f"{t}%", fill=C_MUTED, font=font(28))

        row_y = 335
        for name, a09, afut, t5fut, is_win in models:
            val = a09 if col_idx == 1 else afut
            if col_idx == 1:
                d.text((710, row_y + 24), name, fill="#78350F" if is_win else C_TEXT, font=font(34, bold=is_win), anchor="ra")
            bw = int((val - xmin) / (xmax - xmin) * (x1 - x0))
            fill = C_GOLD if is_win else (C_TEAL if "Micro" in name or "XGB" in name else C_BLUE)
            d.rounded_rectangle((x0, row_y + 16, x0 + max(10, bw), row_y + 92), radius=10, fill=fill)
            d.text((x0 + bw + 16, row_y + 30), f"{val:.2f}%", fill="#92400E" if is_win else C_TEXT, font=font(32, bold=True))

            # On Future-B panel, also plot Top-5 diamond marker
            if show_top5:
                tx = int(x0 + (t5fut - xmin) / (xmax - xmin) * (x1 - x0))
                cy = row_y + 54
                r = 14
                d.polygon([(tx, cy - r), (tx + r, cy), (tx, cy + r), (tx - r, cy)], fill="#111827", outline="#FFFFFF")
                d.text((tx + 22, cy - 18), f"T5 {t5fut:.1f}%", fill=C_MUTED, font=font(26))

            row_y += 176

    # Legend at bottom
    d.rectangle((740, 2265, 790, 2305), fill=C_GOLD)
    d.text((808, 2265), "Micro + XGB (50/50) [Champion]", fill=C_TEXT, font=font(31, bold=True))
    d.rectangle((1580, 2265, 1630, 2305), fill=C_TEAL)
    d.text((1648, 2265), "Standalone Micro / XGB", fill=C_TEXT, font=font(31))
    d.rectangle((2260, 2265, 2310, 2305), fill=C_BLUE)
    d.text((2328, 2265), "Standalone SOTA Baseline", fill=C_TEXT, font=font(31))
    d.polygon([(3040, 2268), (3056, 2285), (3040, 2302), (3024, 2285)], fill="#111827")
    d.text((3076, 2265), "Future-B Top-5 Accuracy (%)", fill=C_TEXT, font=font(31))

    save_hi_dpi(im, out_path, W, H)


def gen_fig5_plugin_robustness(data: dict, out_path: Path) -> None:
    W, H = 2200, 1180
    im, d, S = make_canvas(W, H, 2)

    d.text((80, 52), "Model-Agnostic Plugin Robustness: Deep Base vs. Deep + XGB-BASE128 (50/50)", fill=C_TEXT, font=font(52, bold=True))
    d.text((80, 124), "16/16 statistically significant Top-1 accuracy gains across all 8 deep architectures and both cohorts (exact Holm-16 p <= 0.0078)", fill=C_MUTED, font=font(33))

    order = ["LTD_Micro", "VarCNN_dir", "RoFiRe_10x", "DF", "NetCLR", "Swallow_v2", "TikTok", "WFCAT"]
    r09 = {r["model"]: r for r in data["plugin_results_16"] if r["cohort"] == "09B"}
    rfut = {r["model"]: r for r in data["plugin_results_16"] if r["cohort"] == "10B_DEV_FROZEN"}

    panels = [
        ("(a) Internal 09B (8/8 significant, p_Holm16 = 0.0078)", r09, 720, 2140, 90.0, 99.0, [90, 92, 94, 96, 98]),
        ("(b) Future-B 74d Shift (8/8 significant, p_Holm16 = 0.0005)", rfut, 2480, 4120, 0.0, 56.0, [0, 10, 20, 30, 40, 50]),
    ]

    for ptitle, lookup, x0, x1, xmin, xmax, ticks in panels:
        d.text((x0 - 20, 220), ptitle, fill=C_NAVY, font=font(37, bold=True))
        for t in ticks:
            gx = int(x0 + (t - xmin) / (xmax - xmin) * (x1 - x0))
            d.line([(gx, 300), (gx, 2020)], fill=C_GRID, width=3)
            d.text((gx - 28, 2048), f"{t}%", fill=C_MUTED, font=font(28))

        row_y = 370
        for m in order:
            row = lookup[m]
            base = row["base"]["acc"]
            fused = row["fused"]["acc"]
            delta = row["paired_gain"]["delta_pp"]
            is_micro = m == "LTD_Micro"

            if lookup is r09:
                d.text((690, row_y - 18), MODEL_LABELS[m], fill="#78350F" if is_micro else C_TEXT, font=font(34, bold=is_micro), anchor="ra")

            xb = int(x0 + (base - xmin) / (xmax - xmin) * (x1 - x0))
            xf = int(x0 + (fused - xmin) / (xmax - xmin) * (x1 - x0))

            # Subtle horizontal guide
            d.line([(x0, row_y), (x1, row_y)], fill="#F1F5F9", width=3)
            # Connecting gain bar
            line_col = C_GOLD if is_micro else C_TEAL
            d.line([(xb, row_y), (xf, row_y)], fill=line_col, width=12)
            # Base circle (slate)
            d.ellipse((xb - 18, row_y - 18, xb + 18, row_y + 18), fill=C_SLATE, outline="#FFFFFF", width=4)
            # Fused circle (gold/teal)
            d.ellipse((xf - 21, row_y - 21, xf + 21, row_y + 21), fill=line_col, outline="#FFFFFF", width=4)
            # Delta callout label
            d.text((xf + 28, row_y - 20), f"{fused:.2f}% (+{delta:.2f} pp)", fill="#92400E" if is_micro else C_TEAL, font=font(30, bold=True))

            row_y += 210

    # Legend
    d.ellipse((740, 2170, 778, 2208), fill=C_SLATE)
    d.text((796, 2170), "Standalone Deep Model (Base)", fill=C_TEXT, font=font(32))
    d.ellipse((1580, 2170, 1618, 2208), fill=C_TEAL)
    d.text((1636, 2170), "SOTA + XGB-BASE128 (50/50)", fill=C_TEXT, font=font(32, bold=True))
    d.ellipse((2480, 2170, 2518, 2208), fill=C_GOLD)
    d.text((2536, 2170), "Micro + XGB-BASE128 (50/50) [Champion]", fill="#92400E", font=font(32, bold=True))

    save_hi_dpi(im, out_path, W, H)


def gen_fig6_paired_forest(data: dict, out_path: Path) -> None:
    W, H = 2200, 1140
    im, d, S = make_canvas(W, H, 2)

    d.text((80, 52), "Paired Top-1 Accuracy Contrasts: Micro + XGB (50/50) Minus Seven SOTA Baselines", fill=C_TEXT, font=font(50, bold=True))
    d.text((80, 124), "Point estimates & 95% day-block bootstrap CIs (2,500 resamples)  |  14/14 strictly positive & exact Holm-14 significant", fill=C_MUTED, font=font(33))

    c09 = [r for r in data["micro_xgb_vs_7_sota_14"] if r["cohort"] == "09B"]
    cfut = [r for r in data["micro_xgb_vs_7_sota_14"] if r["cohort"] == "10B_DEV_FROZEN"]
    c09.sort(key=lambda r: r["delta_pp"])
    cfut.sort(key=lambda r: r["delta_pp"])

    panels = [
        ("(a) Internal 09B (11 days, all p_Holm14 = 0.0068)", c09, 680, 1980, 0.0, 7.5, [0, 2, 4, 6]),
        ("(b) Future-B (16 days, all p_Holm14 <= 0.0005)", cfut, 2660, 4000, 0.0, 52.0, [0, 10, 20, 30, 40, 50]),
    ]

    for ptitle, rows, x0, x1, xmin, xmax, ticks in panels:
        d.text((x0 - 40, 220), ptitle, fill=C_NAVY, font=font(37, bold=True))
        for t in ticks:
            gx = int(x0 + (t - xmin) / (xmax - xmin) * (x1 - x0))
            d.line([(gx, 300), (gx, 1960)], fill=C_AXIS if t == 0 else C_GRID, width=4 if t == 0 else 3)
            d.text((gx - 28, 1990), f"+{t}" if t > 0 else "0", fill=C_MUTED, font=font(28))
        d.text(((x0 + x1) // 2 - 190, 2060), "Delta Top-1 Accuracy (pp)", fill=C_TEXT, font=font(31, bold=True))

        row_y = 390
        for r in rows:
            lbl = MODEL_LABELS.get(r["baseline"], r["baseline"])
            d.text((x0 - 28, row_y - 18), lbl, fill=C_TEXT, font=font(33, bold=True), anchor="ra")

            x_lo = int(x0 + (r["ci95_lo"] - xmin) / (xmax - xmin) * (x1 - x0))
            x_hi = int(x0 + (r["ci95_hi"] - xmin) / (xmax - xmin) * (x1 - x0))
            x_pt = int(x0 + (r["delta_pp"] - xmin) / (xmax - xmin) * (x1 - x0))

            d.line([(x0, row_y), (x1, row_y)], fill="#F8FAFC", width=3)
            # Error bar (95% CI)
            d.line([(x_lo, row_y), (x_hi, row_y)], fill=C_NAVY, width=9)
            d.line([(x_lo, row_y - 18), (x_lo, row_y + 18)], fill=C_NAVY, width=7)
            d.line([(x_hi, row_y - 18), (x_hi, row_y + 18)], fill=C_NAVY, width=7)
            # Point estimate
            d.ellipse((x_pt - 18, row_y - 18, x_pt + 18, row_y + 18), fill=C_GOLD, outline=C_NAVY, width=4)
            # Text annotation
            d.text((x_hi + 22, row_y - 20), f"+{r['delta_pp']:.2f} [{r['ci95_lo']:.2f}, {r['ci95_hi']:.2f}]", fill=C_TEXT, font=font(28, bold=True))

            row_y += 235

    save_hi_dpi(im, out_path, W, H)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(EVIDENCE_JSON.read_text(encoding="utf-8"))

    # Copy original Figure 3 (Dataset composition & chronological protocol — unchanged!)
    with zipfile.ZipFile(ORIG_DOCX, "r") as z:
        fig3_bytes = z.read("word/media/figure3.png")
    fig3_out = OUT_DIR / "figure3_dataset_protocol.png"
    fig3_out.write_bytes(fig3_bytes)
    print(f"Copied unchanged {fig3_out.name} from original manuscript ({len(fig3_bytes)} bytes)")

    gen_fig1_architecture(OUT_DIR / "figure1_hybrid_architecture.png")
    gen_fig2_fe_and_dev(data, OUT_DIR / "figure2_fe_and_dev_selection.png")
    gen_fig4_main_performance(data, OUT_DIR / "figure4_main_performance.png")
    gen_fig5_plugin_robustness(data, OUT_DIR / "figure5_plugin_robustness_16.png")
    gen_fig6_paired_forest(data, OUT_DIR / "figure6_paired_inference_14.png")


if __name__ == "__main__":
    main()
