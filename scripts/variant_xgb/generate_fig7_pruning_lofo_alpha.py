#!/usr/bin/env python3
"""Generate Figure 7 (300 DPI, 3-panel publication figure):
(a) Feature-pruning & Stage 06A collinearity-deduplication curve (Future-B)
(b) Leave-One-Family-Out (LOFO) ablation on Future-B (All-311)
(c) Fusion-weight alpha sensitivity sweep on Future-B
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render(data: dict) -> bytes:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1), dpi=300)

    # --- Panel (a): Pruning & Stage 06A Deduplication Curve ---
    ax = axes[0]
    pc = data["pruning_curve"]
    labels = [r["subset"] for r in pc]
    x = np.arange(len(labels))
    sa_fut = [r["standalone_FutureB"]["top1"] for r in pc]
    mf_fut = [r["micro_fused_FutureB_top1"] for r in pc]
    vf_fut = [r["varcnn_fused_FutureB_top1"] for r in pc]

    ax.axvspan(3.7, 5.15, color="#fef3c7", alpha=0.55, zorder=0)
    ax.plot(x, mf_fut, "o-", color="#1d4ed8", lw=2.0, ms=5.5, label="Micro + XGB (50/50)")
    ax.plot(x, vf_fut, "s-", color="#059669", lw=1.9, ms=5.0, label="Var-CNN + XGB (50/50)")
    ax.plot(x, sa_fut, "^--", color="#b45309", lw=1.7, ms=5.0, label="Standalone XGB")

    for i in [3, 4, 5]:
        ax.annotate(f"{mf_fut[i]:.1f}%", (x[i], mf_fut[i]), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.2, color="#1d4ed8", fontweight="bold")
        ax.annotate(f"{sa_fut[i]:.1f}%", (x[i], sa_fut[i]), textcoords="offset points", xytext=(0, -11), ha="center", fontsize=7.2, color="#b45309", fontweight="bold")

    ax.annotate("Stage 06A dedup cliff\n(+9.1 pp standalone)", xy=(4.5, 27.2), xytext=(1.9, 34.5),
                arrowprops=dict(arrowstyle="->", color="#92400e", lw=1.0),
                fontsize=7.1, color="#92400e", fontweight="bold", ha="center",
                bbox=dict(boxstyle="round,pad=0.25", fc="#fffbeb", ec="#f59e0b", lw=0.8))

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=7.5)
    ax.set_ylabel("Future-B Top-1 Accuracy (%)")
    ax.set_ylim(14, 58)
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.legend(loc="lower right", fontsize=7.0, frameon=True, framealpha=0.92)
    ax.set_title("(a) Feature Pruning & Collinearity Cliff")

    # --- Panel (b): LOFO Feature-Family Ablation ---
    ax = axes[1]
    lofo = data["lofo_feature_families_all311"]
    fam_nice = {
        "Packet_Size_TCP_TLS": "Packet Size (TCP/TLS, 20)",
        "Directional_Ngrams": "Directional N-grams (57)",
        "IAT_Timing": "IAT / Timing (20)",
        "CUMUL": "CUMUL Curves (71)",
        "Global_Volume_Concentration": "Global Volume (29)",
        "Burst": "Burst Structure (50)",
        "PPS_Windows": "PPS Windows (24)",
        "TAM_2_5s": "TAM 2-5s (40)",
    }
    fams = [fam_nice.get(r["dropped_family"], r["dropped_family"]) for r in lofo]
    d_sa = [r["delta_standalone_pp"] for r in lofo]
    d_fu = [r["delta_fused_pp"] for r in lofo]
    y = np.arange(len(fams))
    h = 0.36
    ax.axvline(0, color="#334155", lw=0.9)
    ax.barh(y - h / 2, d_sa, height=h, color="#dc2626", alpha=0.85, label="Standalone XGB Δ")
    ax.barh(y + h / 2, d_fu, height=h, color="#2563eb", alpha=0.85, label="Micro+XGB Fused Δ")
    for idx in [0, 1]:
        ax.text(d_sa[idx] - 0.25, y[idx] - h / 2, f"{d_sa[idx]:+.2f}", va="center", ha="right", fontsize=7.0, color="#991b1b", fontweight="bold")
        ax.text(d_fu[idx] - 0.25, y[idx] + h / 2, f"{d_fu[idx]:+.2f}", va="center", ha="right", fontsize=7.0, color="#1e40af", fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(fams, fontsize=7.3)
    ax.invert_yaxis()
    ax.set_xlim(-12.5, 2.2)
    ax.set_xlabel("Future-B Top-1 Change When Dropped (pp)")
    ax.grid(axis="x", ls=":", alpha=0.45)
    ax.legend(loc="lower left", fontsize=7.0, frameon=True, framealpha=0.92)
    ax.set_title("(b) Leave-One-Family-Out (All-311)")

    # --- Panel (c): Fusion Weight Alpha Sensitivity Sweep ---
    ax = axes[2]
    sw = data["alpha_sensitivity_sweep"]
    a = [r["alpha_deep"] for r in sw]
    m311 = [r["Micro_All311_FutureB"] for r in sw]
    v311 = [r["VarCNN_All311_FutureB"] for r in sw]
    m128 = [r["Micro_BASE128_FutureB"] for r in sw]

    ax.axvspan(0.3, 0.7, color="#eff6ff", alpha=0.85, zorder=0, label="Robust plateau [0.3, 0.7]")
    ax.axvline(0.5, color="#475569", ls="--", lw=1.0, zorder=1)
    ax.plot(a, m311, "o-", color="#1d4ed8", lw=2.0, ms=4.5, label="Micro + All-311")
    ax.plot(a, v311, "s-", color="#059669", lw=1.9, ms=4.5, label="Var-CNN + All-311")
    ax.plot(a, m128, "^--", color="#7c3aed", lw=1.6, ms=4.2, label="Micro + BASE-128")

    ax.annotate("DEV-selected\n0.50/0.50\n(52.0%)", xy=(0.5, 52.01), xytext=(0.73, 54.0),
                arrowprops=dict(arrowstyle="->", color="#1e3a8a", lw=1.0),
                fontsize=7.2, color="#1e3a8a", fontweight="bold", ha="center")

    ax.set_xlabel(r"Deep Branch Weight $\alpha_{\mathrm{deep}}$ ($1-\alpha$ for XGB)")
    ax.set_ylabel("Future-B Top-1 Accuracy (%)")
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(22, 58)
    ax.grid(True, ls=":", alpha=0.45)
    ax.legend(loc="lower center", fontsize=6.8, frameon=True, framealpha=0.92, ncol=1)
    ax.set_title(r"(c) Fusion Weight $\alpha$ Sensitivity")

    fig.tight_layout(pad=1.2)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=300, bbox_inches="tight")
    return buf.getvalue()


def main() -> None:
    if "--stdin-json" in sys.argv:
        data = json.loads(sys.stdin.read())
        sys.stdout.buffer.write(render(data))
        return
    root = Path(__file__).resolve().parents[2]
    data = json.loads((root / "paper/variant_hybrid_xgb/evidence/variant_xgb_q2_comprehensive_zeus_20261214.json").read_text())
    out = root / "paper/variant_hybrid_xgb/overleaf_acm/figures/figure7_pruning_lofo_alpha.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(render(data))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
