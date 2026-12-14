#!/usr/bin/env python3
"""Generate publication-grade 300-DPI Figure 6: 9x9 Pairwise Cross-Fusion Accuracy
Matrix on Future-B (8 deep models + XGB-BASE128), highlighting that ONLY XGB-BASE128
improves 8/8 partners (16/16 across both cohorts) with zero regressions and boosts
28/28 (56/56 total) two-deep ensembles when added as a 3rd branch."""

from __future__ import annotations

import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
IN_JSON = ROOT / "paper" / "variant_hybrid_xgb" / "evidence" / "variant_xgb_pairwise_9x9_zeus_20261214.json"
OUT_PNG = ROOT / "paper" / "variant_hybrid_xgb" / "overleaf_acm" / "figures" / "figure6_pairwise_9x9_matrix.png"
OUT_PNG2 = ROOT / "paper" / "variant_hybrid_xgb" / "figures" / "figure6_pairwise_9x9_matrix.png"

FONT_REG = "/System/Library/Fonts/Supplemental/Arial.ttf"
FONT_BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
FONT_ITAL = "/System/Library/Fonts/Supplemental/Arial Italic.ttf"

KEYS = ["Micro", "VarCNN_dir", "RoFiRe_10x", "DF", "NetCLR", "Swallow_v2", "TikTok", "WFCAT", "XGB_BASE128"]
LABELS = ["Micro", "Var-CNN", "RoFiRe", "DF", "NetCLR", "Swallow v2", "Tik-Tok", "WFCAT", "XGB-128"]


def fnt(sz: int, bold: bool = False, italic: bool = False):
    return ImageFont.truetype(FONT_BOLD if bold else (FONT_ITAL if italic else FONT_REG), sz)


def heat_color(val: float, is_diag: bool, is_xgb: bool) -> tuple[str, str]:
    if is_diag:
        return ("#DCFCE7", "#14532D") if is_xgb else ("#F3F4F6", "#111827")
    if val >= 55.0:
        return ("#5B21B6", "#FFFFFF")
    if val >= 48.0:
        return ("#7C3AED", "#FFFFFF")
    if val >= 44.0:
        return ("#A78BFA", "#111827")
    if val >= 38.0:
        return ("#DDD6FE", "#111827")
    if val >= 28.0:
        return ("#EDE9FE", "#1F2937")
    return ("#FEE2E2", "#991B1B")


def main() -> None:
    data = json.loads(IN_JSON.read_text(encoding="utf-8"))
    mat = data["10B_DEV_FROZEN"]["matrix_9x9"]

    W, H = 2200, 1280
    im = Image.new("RGB", (W * 2, H * 2), "#FFFFFF")
    d = ImageDraw.Draw(im)

    d.text((80, 48), "Complete 9×9 Pairwise Geometric Fusion Matrix — Future-B (n = 18,543, 74-Day Gap)", fill="#111827", font=fnt(52, bold=True))
    d.text((80, 120), "Diagonal = standalone Top-1 Acc (%)  |  Off-diagonal = 50/50 geometric fusion  |  Green highlight = XGB-BASE128 (ONLY partner with 8/8 gains & 0 regressions)", fill="#4B5563", font=fnt(31))

    x0, y0 = 520, 310
    cw, ch = 305, 195

    # Column headers
    for j, lbl in enumerate(LABELS):
        cx = x0 + j * cw + cw // 2
        is_x = (j == 8)
        if is_x:
            d.rounded_rectangle((x0 + j * cw + 8, y0 - 95, x0 + (j + 1) * cw - 8, y0 - 16), radius=14, fill="#15803D")
            d.text((cx, y0 - 56), lbl, fill="#FFFFFF", font=fnt(31, bold=True), anchor="mm")
        else:
            d.text((cx, y0 - 52), lbl, fill="#111827", font=fnt(31, bold=True), anchor="mm")

    # Rows + cells
    for i, m1 in enumerate(KEYS):
        ry = y0 + i * ch
        is_rx = (i == 8)
        if is_rx:
            d.rounded_rectangle((90, ry + 48, x0 - 24, ry + ch - 48), radius=14, fill="#15803D")
            d.text((x0 - 255, ry + ch // 2), LABELS[i], fill="#FFFFFF", font=fnt(32, bold=True), anchor="mm")
        else:
            d.text((x0 - 30, ry + ch // 2), LABELS[i], fill="#111827", font=fnt(32, bold=True), anchor="rm")

        base_i = mat[m1][m1]
        for j, m2 in enumerate(KEYS):
            cx = x0 + j * cw
            val = mat[m1][m2]
            is_diag = (i == j)
            is_xgb = (i == 8 or j == 8)
            bg, fg = heat_color(val, is_diag, is_xgb)
            d.rectangle((cx + 4, ry + 4, cx + cw - 4, ry + ch - 4), fill=bg, outline="#FFFFFF", width=4)

            if is_xgb and not is_diag:
                # Green frame around XGB-BASE128 column/row
                d.rectangle((cx + 6, ry + 6, cx + cw - 6, ry + ch - 6), outline="#15803D", width=5)

            d.text((cx + cw // 2, ry + ch // 2 - (18 if not is_diag else 0)), f"{val:.2f}%", fill=fg, font=fnt(33, bold=(is_diag or is_xgb or val >= 50.0)), anchor="mm")

            if not is_diag:
                # Show delta vs row model (for row i < 8) or vs col model (for XGB row)
                ref = base_i if i < 8 else mat[m2][m2]
                delta = val - ref
                dcol = "#14532D" if (delta > 0 and fg != "#FFFFFF") else ("#BBF7D0" if (delta > 0 and fg == "#FFFFFF") else ("#991B1B" if fg != "#FFFFFF" else "#FECACA"))
                d.text((cx + cw // 2, ry + ch // 2 + 34), f"({delta:+.2f})", fill=dcol, font=fnt(25, bold=(is_xgb or delta < 0)), anchor="mm")

    # Right-side summary callout panel
    sx1, sy1, sx2, sy2 = x0 + 9 * cw + 60, y0, W * 2 - 70, y0 + 9 * ch
    d.rounded_rectangle((sx1, sy1, sx2, sy2), radius=24, fill="#F8FAFC", outline="#CBD5E1", width=4)
    d.text((sx1 + 42, sy1 + 48), "Key Matrix Findings", fill="#1E3A8A", font=fnt(40, bold=True))
    d.line([(sx1 + 42, sy1 + 110), (sx2 - 42, sy1 + 110)], fill="#CBD5E1", width=3)

    bullets = [
        ("1. Zero Regressions", "ONLY XGB-BASE128 improves 8/8 deep partners on Future-B (and 8/8 on 09B = 16/16).", "#15803D"),
        ("2. Deep-Deep Traps", "Pairing two deep models often HURTS accuracy: e.g. Micro+NetCLR (-2.64 pp), Micro+WFCAT (-13.25 pp), Var-CNN+NetCLR (-3.19 pp).", "#991B1B"),
        ("3. 56/56 3-Way Wins", "Adding frozen XGB-BASE128 on top of EVERY 2-deep pair improves 28/28 pairs on 09B (+0.69 pp avg) and 28/28 on Future-B (+5.16 pp avg, +2.05 to +15.21 pp).", "#7C3AED"),
        ("4. New Peak (3-Way)", "Micro + Var-CNN + XGB reaches 59.06% Top-1 (88.79% Top-5) on Future-B and 97.19% on 09B.", "#1E3A8A"),
    ]
    by = sy1 + 150
    for btitle, bbody, bcol in bullets:
        d.text((sx1 + 42, by), btitle, fill=bcol, font=fnt(34, bold=True))
        by += 52
        # simple word wrap
        words, line = bbody.split(), ""
        for w in words:
            if len(line + " " + w) > 34:
                d.text((sx1 + 42, by), line.strip(), fill="#374151", font=fnt(29))
                by += 40
                line = w
            else:
                line = (line + " " + w).strip()
        if line:
            d.text((sx1 + 42, by), line, fill="#374151", font=fnt(29))
            by += 72

    # Footnote
    d.text((80, y0 + 9 * ch + 68), "Parentheses show Δ (pp) relative to the row deep model (or column deep model on the XGB-128 row). All 9 models use identical frozen 57,916-trace DEV checkpoints.", fill="#4B5563", font=fnt(29, italic=True))

    resized = im.resize((W, H), Image.Resampling.LANCZOS)
    resized.save(OUT_PNG, format="PNG", dpi=(300, 300))
    resized.save(OUT_PNG2, format="PNG", dpi=(300, 300))
    print(f"Saved {OUT_PNG.name} ({W}x{H}, 300 DPI)")


if __name__ == "__main__":
    main()
