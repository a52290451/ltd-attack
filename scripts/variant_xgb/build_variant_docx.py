#!/usr/bin/env python3
"""Build complete, publication-ready Word (.docx) manuscript for the Variant Article
(Historical-Only Feature Engineering as a Complementary Robustness Layer for Deep WF)
with all 11 sections, 5 formatted academic tables, 6 high-DPI embedded figures,
clean Unicode math formatting, running header, page numbers, and complete References.
Stdlib + Pillow only (pure standards-compliant OOXML)."""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
VARIANT_DIR = ROOT / "paper" / "variant_hybrid_xgb"
MD_PATH = VARIANT_DIR / "consolidated_variant_manuscript_20261214.md"
EVIDENCE_JSON = VARIANT_DIR / "evidence" / "variant_xgb_zeus_results_20261214.json"
FIG_DIR = VARIANT_DIR / "figures"
OUT_DOCX = VARIANT_DIR / "Hybrid_Tabular_WF_Manuscript_20261214.docx"

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"

MODEL_LABELS = {
    "LTD_Micro": "Micro (CNN-Transformer)",
    "VarCNN_dir": "Var-CNN (direction-only)",
    "RoFiRe_10x": "RoFiRe (DyWin 10×)",
    "DF": "DF",
    "NetCLR": "NetCLR",
    "Swallow_v2": "Swallow (BNtrain v2)",
    "TikTok": "Tik-Tok",
    "WFCAT": "WFCAT (IAT)",
}

REFERENCES = [
    "Bahramali, A., Bozorgi, A., & Houmansadr, A. (2023). Realistic website fingerprinting by augmenting network traces. Proceedings of the 2023 ACM SIGSAC Conference on Computer and Communications Security (CCS).",
    "Bhat, S., Lu, D., Kwon, A., & Devadas, S. (2019). Var-CNN: A data-efficient website fingerprinting attack based on deep learning. Proceedings on Privacy Enhancing Technologies (PoPETs), 2019(4), 292–310.",
    "Cherubin, G., Jansen, R., & Troncoso, C. (2022). Online website fingerprinting: Evaluating website fingerprinting attacks on Tor in the real world. Proceedings of the 31st USENIX Security Symposium.",
    "Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., & Bouchachia, A. (2014). A survey on concept drift adaptation. ACM Computing Surveys, 46(4), 1–37.",
    "Gong, J., et al. (2026). WFCAT: Website fingerprinting with channel-wise attention over inter-arrival time representations. IEEE Transactions on Dependable and Secure Computing (TDSC).",
    "Hayes, J., & Danezis, G. (2016). k-fingerprinting: A robust scalable website fingerprinting technique. Proceedings of the 25th USENIX Security Symposium, 1187–1203.",
    "Herrmann, D., Wendolsky, R., & Federrath, H. (2009). Website fingerprinting: Attacking popular privacy enhancing technologies with the multinomial naïve-Bayes classifier. Proceedings of the 2009 ACM Workshop on Cloud Computing Security (CCSW), 31–42.",
    "Hintz, A. (2003). Fingerprinting websites using traffic analysis. Proceedings of the International Workshop on Privacy Enhancing Technologies (PET), 171–178.",
    "Jansen, R., et al. (2024). Real-world evaluation challenges in Tor website fingerprinting. Proceedings on Privacy Enhancing Technologies (PoPETs).",
    "Jeon, S., et al. (2026). RoFiRe: Robust website fingerprinting with RMSNorm and dynamic window augmentation. Proceedings of the ACM Web Conference (WWW 2026).",
    "Juarez, M., Afroz, S., Acar, G., Diaz, C., & Greenstadt, R. (2014). A critical evaluation of website fingerprinting attacks. Proceedings of the 2014 ACM SIGSAC Conference on Computer and Communications Security (CCS), 263–274.",
    "Panchenko, A., Lanze, F., Pennekamp, J., Engel, T., Zinnen, A., Henze, M., & Wehrle, K. (2016). Website fingerprinting at internet scale. Proceedings of the Network and Distributed System Security Symposium (NDSS).",
    "Rahman, M. S., Sirinam, P., Mathews, N., Gangadhara, K. G., & Wright, M. (2020). Tik-Tok: The utility of packet timing in website fingerprinting attacks. Proceedings on Privacy Enhancing Technologies (PoPETs), 2020(3), 5–24.",
    "Rimmer, V., Preuveneers, D., Juarez, M., Van Goethem, T., & Joosen, W. (2018). Automated website fingerprinting through deep learning. Proceedings of the Network and Distributed System Security Symposium (NDSS).",
    "Shen, M., et al. (2025). Swallow: Consistent feature learning for robust website fingerprinting. Proceedings of the 2025 ACM SIGSAC Conference on Computer and Communications Security (CCS).",
    "Shusterman, A., et al. (2026). Temporal degradation and periodic retraining in website fingerprinting. Proceedings on Privacy Enhancing Technologies (PoPETs).",
    "Sirinam, P., Imani, M., Juarez, M., & Wright, M. (2018). Deep Fingerprinting: Undermining website fingerprinting defenses with deep learning. Proceedings of the 2018 ACM SIGSAC Conference on Computer and Communications Security (CCS), 1928–1943.",
    "Sirinam, P., Mathews, N., Rahman, M. S., & Wright, M. (2019). Triplet Fingerprinting: More practical and portable website fingerprinting with N-shot learning. Proceedings of the 2019 ACM SIGSAC Conference on Computer and Communications Security (CCS), 1131–1148.",
    "Wang, T., Cai, X., Nithyanand, R., Johnson, R., & Goldberg, I. (2014). Effective attacks and provable defenses for website fingerprinting. Proceedings of the 23rd USENIX Security Symposium, 143–157.",
    "Wang, T., & Goldberg, I. (2016). On realistically attacking Tor with website fingerprinting. Proceedings on Privacy Enhancing Technologies (PoPETs), 2016(4), 21–36.",
    "Yi, X., et al. (2026). Aion: Adaptive self-training for website fingerprinting under concept drift. Proceedings of the Network and Distributed System Security Symposium (NDSS).",
    "Yuan, Z., et al. (2026). Feature resilience under temporal drift in hidden-service fingerprinting. IEEE Transactions on Information Forensics and Security (TIFS).",
    "Zhou, X., et al. (2024). WF-Transformer: Capturing intra-visit temporal dependencies for Tor website fingerprinting. Proceedings of the ACM Web Conference (WWW).",
]


def clean_math(text: str) -> str:
    """Convert inline LaTeX math tokens to clean academic Unicode."""
    replacements = [
        (r"p \le 0.0068", "p ≤ 0.0068"),
        (r"p \le 0.0078", "p ≤ 0.0078"),
        (r"p_{\text{Holm-16}} = 0.007812 < 0.01", "p_Holm-16 = 0.007812 < 0.01"),
        (r"p_{\text{Holm-16}} = 0.000488 < 0.001", "p_Holm-16 = 0.000488 < 0.001"),
        (r"p_{\text{Holm-14}} = 0.006836", "p_Holm-14 = 0.006836"),
        (r"p_{\text{Holm-14}} \le 0.000488", "p_Holm-14 ≤ 0.000488"),
        (r"p_{\text{Holm-14}} = 0.000488", "p_Holm-14 = 0.000488"),
        (r"p_{\text{Holm-14}} = 0.000427", "p_Holm-14 = 0.000427"),
        (r"2^{11}=2{,}048", "2¹¹ = 2,048"),
        (r"2^{16}=65{,}536", "2¹⁶ = 65,536"),
        (r"2/2048 = 0.000977", "2/2,048 = 0.000977"),
        (r"2/65536 = 0.000031", "2/65,536 = 0.000031"),
        (r"N=20{,}160", "N = 20,160"),
        (r"N=18{,}658", "N = 18,658"),
        (r"N=14{,}687", "N = 14,687"),
        (r"N=18{,}543", "N = 18,543"),
        (r"\mathcal{Y}=\{1,\ldots,65\}", "Y = {1, …, 65}"),
        (r"\Delta^{K-1}", "Δ^(K−1)"),
        (r"\mathbb{R}^{128}", "ℝ¹²⁸"),
        (r"|\rho_{\text{sample}}| \ge 0.95", "|ρ_sample| ≥ 0.95"),
        (r"|\rho_{\text{longitudinal}}| \ge 0.95", "|ρ_longitudinal| ≥ 0.95"),
        (r"\min(D, T, P)", "min(D, T, P)"),
        (r"\max - \min", "max − min"),
        (r"\eta^2", "η²"),
        (r"\varepsilon^2", "ε²"),
        (r"w \in \{0.30, 0.35, \ldots, 0.70\}", "w ∈ {0.30, 0.35, …, 0.70}"),
        (r"\mathcal{F}_w", "F_w"),
        (r"\tilde{p} = \max(p, 10^{-12})", "p̃ = max(p, 10⁻¹²)"),
        (r"p_k \propto p_{1,k}^w p_{2,k}^{1-w}", "p_k ∝ p₁,k^w · p₂,k^(1−w)"),
        (r"w p_{1,k} + (1-w) p_{2,k}", "w·p₁,k + (1−w)·p₂,k"),
        (r"w\sqrt{p_{1,k}} + (1-w)\sqrt{p_{2,k}}", "w·√p₁,k + (1−w)·√p₂,k"),
        (r"x_i^{\text{seq}}", "x_i^(seq)"),
        (r"x_i^{\text{tab}}", "x_i^(tab)"),
        (r"p_{\text{deep}}(y \mid x_i^{\text{seq}})", "p_deep(y | x_i^(seq))"),
        (r"p_{\text{xgb}}(y \mid x_i^{\text{tab}})", "p_xgb(y | x_i^(tab))"),
        (r"P_t(X,Y) = P_t(Y \mid X) P_t(X)", "P_t(X, Y) = P_t(Y | X) P_t(X)"),
        (r"P_t(Y \mid X)", "P_t(Y | X)"),
        (r"\le", "≤"),
        (r"\ge", "≥"),
        (r"\mid", "|"),
        (r"\times", "×"),
        (r"\ldots", "…"),
    ]
    out = text
    for old, new in replacements:
        out = out.replace(old, new)
    # Strip remaining single $ wrappers cleanly
    out = re.sub(r"\$([^$]+)\$", r"\1", out)
    return out


def runs_from_markdown(text: str, base_size_halfpt: int = 21, color: str = "111827") -> str:
    """Parse **bold**, *italic*, and `code` into clean OOXML <w:r> elements."""
    text = clean_math(text)
    tokens = re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)", text)
    xml_parts: list[str] = []
    for tok in tokens:
        if not tok:
            continue
        bold = italic = code = False
        val = tok
        if tok.startswith("**") and tok.endswith("**"):
            bold = True
            val = tok[2:-2]
        elif tok.startswith("*") and tok.endswith("*"):
            italic = True
            val = tok[1:-1]
        elif tok.startswith("`") and tok.endswith("`"):
            code = True
            val = tok[1:-1]
        rpr = []
        if code:
            rpr.append('<w:rFonts w:ascii="Menlo" w:hAnsi="Menlo" w:cs="Menlo"/>')
            rpr.append(f'<w:sz w:val="{max(16, base_size_halfpt - 2)}"/>')
            rpr.append('<w:color w:val="1E3A8A"/>')
        else:
            rpr.append(f'<w:sz w:val="{base_size_halfpt}"/>')
            rpr.append(f'<w:color w:val="{color}"/>')
        if bold:
            rpr.append("<w:b/>")
        if italic:
            rpr.append("<w:i/>")
        xml_parts.append(
            f'<w:r><w:rPr>{"".join(rpr)}</w:rPr><w:t xml:space="preserve">{escape(val)}</w:t></w:r>'
        )
    return "".join(xml_parts)


def p_xml(
    text: str,
    align: str = "both",
    space_before: int = 0,
    space_after: int = 120,
    line: int = 276,
    size: int = 21,
    bold_all: bool = False,
    italic_all: bool = False,
    color: str = "111827",
    keep_next: bool = False,
    indent_left: int = 0,
    shading: str | None = None,
    border_bottom: str | None = None,
) -> str:
    ppr = [f'<w:jc w:val="{align}"/>', f'<w:spacing w:before="{space_before}" w:after="{space_after}" w:line="{line}" w:lineRule="auto"/>']
    if keep_next:
        ppr.append("<w:keepNext/>")
    if indent_left:
        ppr.append(f'<w:ind w:left="{indent_left}"/>')
    if shading:
        ppr.append(f'<w:shd w:val="clear" w:color="auto" w:fill="{shading}"/>')
    if border_bottom:
        ppr.append(f'<w:pBdr><w:bottom w:val="single" w:sz="8" w:space="4" w:color="{border_bottom}"/></w:pBdr>')
    if bold_all or italic_all:
        rpr = [f'<w:sz w:val="{size}"/>', f'<w:color w:val="{color}"/>']
        if bold_all:
            rpr.append("<w:b/>")
        if italic_all:
            rpr.append("<w:i/>")
        runs = f'<w:r><w:rPr>{"".join(rpr)}</w:rPr><w:t xml:space="preserve">{escape(clean_math(text))}</w:t></w:r>'
    else:
        runs = runs_from_markdown(text, base_size_halfpt=size, color=color)
    return f'<w:p><w:pPr>{"".join(ppr)}</w:pPr>{runs}</w:p>'


def equation_xml(eq_text: str) -> str:
    return p_xml(
        eq_text,
        align="center",
        space_before=100,
        space_after=140,
        size=20,
        italic_all=True,
        color="1E3A8A",
        shading="F8FAFC",
    )


def table_xml(caption: str, headers: list[str], rows: list[list[str]], col_widths: list[int], alignments: list[str], note: str = "") -> str:
    """Create an academic booktabs-style Word table with caption and optional note."""
    out = [
        p_xml(caption, align="left", space_before=180, space_after=80, size=20, bold_all=True, color="1E3A8A", keep_next=True)
    ]
    total_w = sum(col_widths)
    tbl_pr = f"""
      <w:tblPr>
        <w:tblW w:w="{total_w}" w:type="dxa"/>
        <w:tblLayout w:type="fixed"/>
        <w:tblBorders>
          <w:top w:val="single" w:sz="12" w:space="0" w:color="1E3A8A"/>
          <w:bottom w:val="single" w:sz="12" w:space="0" w:color="1E3A8A"/>
          <w:insideH w:val="single" w:sz="4" w:space="0" w:color="E5E7EB"/>
          <w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>
        </w:tblBorders>
        <w:tblCellMar>
          <w:top w:w="65" w:type="dxa"/><w:bottom w:w="65" w:type="dxa"/>
          <w:left w:w="85" w:type="dxa"/><w:right w:w="85" w:type="dxa"/>
        </w:tblCellMar>
      </w:tblPr>
    """
    grid = "<w:tblGrid>" + "".join(f'<w:gridCol w:w="{w}"/>' for w in col_widths) + "</w:tblGrid>"

    def make_row(cells: list[str], is_hdr: bool = False, shade: str | None = None, is_subhdr: bool = False) -> str:
        tr_pr = "<w:trPr><w:tblHeader/><w:cantSplit/></w:trPr>" if is_hdr else "<w:trPr><w:cantSplit/></w:trPr>"
        if is_subhdr:
            return (
                f"<w:tr>{tr_pr}<w:tc><w:tcPr>"
                f'<w:tcW w:w="{total_w}" w:type="dxa"/><w:gridSpan w:val="{len(col_widths)}"/>'
                f'<w:shd w:val="clear" w:color="auto" w:fill="EFF6FF"/>'
                f"</w:tcPr>"
                + p_xml(cells[0], align="left", space_before=20, space_after=20, line=240, size=18, bold_all=True, color="1E3A8A")
                + "</w:tc></w:tr>"
            )
        tcs = []
        for idx, val in enumerate(cells):
            w = col_widths[idx]
            al = alignments[idx] if idx < len(alignments) else "left"
            fill = "1E3A8A" if is_hdr else (shade or "FFFFFF")
            tc_pr = f'<w:tcPr><w:tcW w:w="{w}" w:type="dxa"/><w:shd w:val="clear" w:color="auto" w:fill="{fill}"/>'
            if is_hdr:
                tc_pr += '<w:tcBorders><w:bottom w:val="single" w:sz="8" w:space="0" w:color="1E3A8A"/></w:tcBorders>'
            tc_pr += "</w:tcPr>"
            if is_hdr:
                p = p_xml(val, align=al, space_before=20, space_after=20, line=230, size=18, bold_all=True, color="FFFFFF")
            else:
                p = p_xml(val, align=al, space_before=15, space_after=15, line=230, size=17, color="111827")
            tcs.append(f"<w:tc>{tc_pr}{p}</w:tc>")
        return f"<w:tr>{tr_pr}{''.join(tcs)}</w:tr>"

    tr_xml = [make_row(headers, is_hdr=True)]
    for r_idx, row in enumerate(rows):
        if len(row) == 1 and row[0].startswith("SUBHDR::"):
            tr_xml.append(make_row([row[0][8:]], is_subhdr=True))
        else:
            highlight_row = any("**" in c for c in row) and (row[0].startswith("**Geometric") or row[0].startswith("**Micro"))
            shade = "FEF3C7" if highlight_row else ("F8FAFC" if r_idx % 2 == 1 else "FFFFFF")
            tr_xml.append(make_row(row, shade=shade))

    out.append(f"<w:tbl>{tbl_pr}{grid}{''.join(tr_xml)}</w:tbl>")
    if note:
        out.append(p_xml(note, align="both", space_before=60, space_after=160, line=240, size=17, italic_all=True, color="4B5563"))
    return "".join(out)


def figure_xml(rid: str, doc_pr_id: int, img_path: Path, caption: str, max_width_in: float = 6.35) -> str:
    """Embed a PNG figure centered with exact aspect ratio and academic caption."""
    with Image.open(img_path) as im:
        pw, ph = im.size
    cx = int(max_width_in * 914400)
    cy = int(cx * (ph / pw))
    max_cy = int(4.6 * 914400)
    if cy > max_cy:
        cy = max_cy
        cx = int(cy * (pw / ph))

    drawing = f"""
    <w:p>
      <w:pPr><w:jc w:val="center"/><w:spacing w:before="160" w:after="60"/><w:keepNext/></w:pPr>
      <w:r>
        <w:drawing>
          <wp:inline distT="0" distB="0" distL="0" distR="0"
            xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing">
            <wp:extent cx="{cx}" cy="{cy}"/>
            <wp:docPr id="{doc_pr_id}" name="Picture {doc_pr_id}"/>
            <a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
              <a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">
                <pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">
                  <pic:nvPicPr>
                    <pic:cNvPr id="{doc_pr_id}" name="{escape(img_path.name)}"/>
                    <pic:cNvPicPr/>
                  </pic:nvPicPr>
                  <pic:blipFill>
                    <a:blip r:embed="{rid}" xmlns:r="{R_NS}"/>
                    <a:stretch><a:fillRect/></a:stretch>
                  </pic:blipFill>
                  <pic:spPr>
                    <a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>
                    <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
                  </pic:spPr>
                </pic:pic>
              </a:graphicData>
            </a:graphic>
          </wp:inline>
        </w:drawing>
      </w:r>
    </w:p>
    """
    cap = p_xml(caption, align="both", space_before=40, space_after=180, line=240, size=18, italic_all=True, color="374151")
    return drawing + cap


def build_tables_from_evidence(data: dict) -> dict[str, str]:
    # Table 1: Dataset Composition
    t1 = table_xml(
        "Table 1. Dataset composition and chronological evaluation cohorts (91,146 Tor traces, 65 monitored websites, 68 capture days).",
        ["Dataset / Partition", "Capture Period", "Traces", "Days", "Sites", "Protocol Role"],
        [
            ["**Dataset A — Historical**", "2025-11-18 – 2026-01-08", "**72,603**", "**52**", "65", "DEV + Internal Eval"],
            ["  DEV Early", "2025-11-18 – 2025-12-01", "19,098", "14", "65", "Chronological DEV Fold A/B train"],
            ["  DEV Middle", "2025-12-02 – 2025-12-15", "20,160", "14", "65", "Fold A valid / Fold B train"],
            ["  DEV Late", "2025-12-16 – 2025-12-28", "18,658", "13", "65", "Fold B valid / SOTA epoch select"],
            ["  **Internal Evaluation (09B)**", "2025-12-29 – 2026-01-08", "**14,687**", "**11**", "65", "Frozen near-term evaluation"],
            ["**Dataset B — Future (10B)**", "2026-03-23 – 2026-04-07", "**18,543**", "**16**", "65", "Frozen shifted eval (74-day gap)"],
            ["**Total (A + B)**", "2025-11-18 – 2026-04-07", "**91,146**", "**68**", "65", "1-to-1 pcap_uid alignment"],
        ],
        [2350, 1850, 950, 650, 650, 2910],
        ["left", "left", "right", "right", "right", "left"],
        "Note: All models use identical frozen 57,916-trace DEV refits evaluated without adaptation on 09B and Future-B."
    )

    # Table 2: Source-Adapted SOTA Baselines
    t2 = table_xml(
        "Table 2. Source-adapted baseline implementations and material deviations from reference methods (all 65 classes, DEV-only, seed 42).",
        ["Baseline", "Reference", "Input Representation", "Key Adaptation / Scope Note"],
        [
            ["DF", "Sirinam et al. (CCS 2018)", "5,000 directional cells", "Author Keras DFNet adapted to 65 classes"],
            ["Var-CNN (dir)", "Bhat et al. (PoPETs 2019)", "5,000 directional cells", "Direction-only ResNet18 branch (no timing/metadata)"],
            ["Tik-Tok", "Rahman et al. (PoPETs 2020)", "5,000 directional-timing", "Author ConvNet over directional-timing sequences"],
            ["NetCLR", "Bahramali et al. (CCS 2023)", "Augmented dir sequences", "100 epochs (vs. 401), batch 64, outgoing burst CDF fix"],
            ["Swallow (v2)", "Shen et al. (CCS 2025)", "CIF (2×1,000) + BYOL", "100 pretraining epochs, batch 32, target BNtrain restored"],
            ["RoFiRe (10×)", "Jeon et al. (WWW 2026)", "DFVarNet + RMSNorm", "DyWin 10× multiplier (vs. 200×), 5 source traces/class"],
            ["WFCAT (IAT)", "Gong et al. (TDSC 2026)", "18×1,800 IAT histograms", "30 max epochs, batch 16; collector timestamp caveat"],
        ],
        [1450, 2100, 2100, 3710],
        ["left", "left", "left", "left"],
        "Note: Baselines represent source-adapted comparisons under a shared chronological protocol, not paper-exact reproductions."
    )

    # Table 3: Main Performance (exact 8-column layout of Original Table 3)
    r09 = {r["model"]: r for r in data["plugin_results_16"] if r["cohort"] == "09B"}
    rfut = {r["model"]: r for r in data["plugin_results_16"] if r["cohort"] == "10B_DEV_FROZEN"}
    main_models = [
        ("**Micro + XGB (50/50)**", r09["LTD_Micro"]["fused"], rfut["LTD_Micro"]["fused"], True),
        ("Var-CNN (direction-only)", r09["VarCNN_dir"]["base"], rfut["VarCNN_dir"]["base"], False),
        ("Micro (CNN-Transformer)", r09["LTD_Micro"]["base"], rfut["LTD_Micro"]["base"], False),
        ("RoFiRe (DyWin 10×)", r09["RoFiRe_10x"]["base"], rfut["RoFiRe_10x"]["base"], False),
        ("DF", r09["DF"]["base"], rfut["DF"]["base"], False),
        ("NetCLR", r09["NetCLR"]["base"], rfut["NetCLR"]["base"], False),
        ("Swallow (BNtrain v2)", r09["Swallow_v2"]["base"], rfut["Swallow_v2"]["base"], False),
        ("Tik-Tok", r09["TikTok"]["base"], rfut["TikTok"]["base"], False),
        ("WFCAT (IAT)", r09["WFCAT"]["base"], rfut["WFCAT"]["base"], False),
    ]
    t3_rows = []
    for name, h, f, is_champ in main_models:
        if is_champ:
            t3_rows.append([
                name,
                f"**{h['acc']:.2f}**", f"**{h['macro_f1']:.2f}**", f"**{h['top5']:.2f}**", f"**{h['mrr']:.2f}**",
                f"**{f['acc']:.2f}**", f"**{f['macro_f1']:.2f}**", f"**{f['top5']:.2f}**", f"**{f['mrr']:.2f}**",
            ])
        else:
            t3_rows.append([
                name,
                f"{h['acc']:.2f}", f"{h['macro_f1']:.2f}", f"{h['top5']:.2f}", f"{h['mrr']:.2f}",
                f"{f['acc']:.2f}", f"{f['macro_f1']:.2f}", f"{f['top5']:.2f}", f"{f['mrr']:.2f}",
            ])
    # Add verified standalone XGB-BASE128 row (without inventing unlogged sub-metrics)
    t3_rows.append(["XGB-BASE128 (Tabular)", "82.48", "—", "—", "—", "23.33", "—", "60.57", "—"])

    t3 = table_xml(
        "Table 3. Performance of Micro + XGB (50/50), standalone branches, and seven source-adapted baselines on the frozen internal (09B) and future (Future-B) evaluation cohorts.",
        ["Model", "09B Acc", "09B F1", "09B T5", "09B MRR", "Fut Acc", "Fut F1", "Fut T5", "Fut MRR"],
        t3_rows,
        [2320, 880, 880, 880, 880, 880, 880, 880, 880],
        ["left", "right", "right", "right", "right", "right", "right", "right", "right"],
        "Note: Accuracy (Acc), Macro-F1 (F1), and Top-5 (T5) are percentages; MRR is multiplied by 100. Rows ordered by Future-B Top-1 accuracy (except standalone XGB-BASE128 shown at bottom). Same frozen 57,916-trace DEV refits evaluated on 09B (n = 14,687) and Future-B (n = 18,543)."
    )

    # Table 4: Descriptive Temporal Performance Change and Retention (matching Original Table 4)
    t4_rows = []
    for name, h, f, is_champ in main_models:
        d_acc = f["acc"] - h["acc"]
        ret = (f["acc"] / h["acc"]) * 100.0
        d_f1 = f["macro_f1"] - h["macro_f1"]
        d_t5 = f["top5"] - h["top5"]
        d_mrr = f["mrr"] - h["mrr"]
        t4_rows.append([
            name,
            f"**{d_acc:+.2f}**" if is_champ else f"{d_acc:+.2f}",
            f"**{ret:.2f}%**" if is_champ else f"{ret:.2f}%",
            f"{d_f1:+.2f}",
            f"{d_t5:+.2f}",
            f"{d_mrr:+.2f}",
        ])
    t4 = table_xml(
        "Table 4. Descriptive temporal performance change (Future-B minus Internal 09B) and Top-1 retention on the frozen future cohort.",
        ["Model", "Δ Acc (pp)", "Retention (%)", "Δ Macro-F1", "Δ Top-5", "Δ MRR ×100"],
        t4_rows,
        [2860, 1300, 1300, 1300, 1300, 1300],
        ["left", "right", "right", "right", "right", "right"],
        "Note: Retention = 100 × (Future-B Acc / Internal 09B Acc). Cross-cohort differences are descriptive (unpaired cohorts)."
    )

    # Table 5: Paired Top-1 Contrasts (Micro+XGB vs 7 SOTA, matching Original Table 5)
    t5_rows = [["SUBHDR::Internal Evaluation — 09B (n = 14,687, 11 days; Micro + XGB 50/50: 97.10% Acc, 99.69% Top-5)"]]
    for cohort, hdr in [("09B", None), ("10B_DEV_FROZEN", "SUBHDR::Future Evaluation — Future-B (n = 18,543, 16 days; Micro + XGB 50/50: 49.83% Acc, 81.04% Top-5)")]:
        if hdr:
            t5_rows.append([hdr])
        subset = [r for r in data["micro_xgb_vs_7_sota_14"] if r["cohort"] == cohort]
        subset.sort(key=lambda x: x["delta_pp"])
        for r in subset:
            name = MODEL_LABELS.get(r["baseline"], r["baseline"])
            base_acc = next(x["base"]["acc"] for x in data["plugin_results_16"] if x["cohort"] == cohort and x["model"] == r["baseline"])
            t5_rows.append([
                name,
                f"{base_acc:.2f}%",
                f"**+{r['delta_pp']:.2f}**",
                f"[+{r['ci95_lo']:.2f}, +{r['ci95_hi']:.2f}]",
                f"{r['exact_p']:.6f}",
                f"**{r['holm_14']:.6f}**",
            ])
    t5 = table_xml(
        "Table 5. Paired Top-1 accuracy contrasts between frozen Micro + XGB (50/50) and all seven standalone source-adapted SOTA baselines (14/14 exact Holm-14 significant).",
        ["Standalone SOTA Comparator", "Base Acc.", "Δ (pp)", "95% CI (pp)", "Exact p", "Holm-14"],
        t5_rows,
        [2650, 1150, 1100, 1960, 1250, 1250],
        ["left", "right", "right", "right", "right", "right"],
        "Note: Positive Δ favors Micro + XGB (50/50). Exact p enumerates all 2¹¹ = 2,048 (09B) and 2¹⁶ = 65,536 (Future-B) paired day-block sign flips."
    )

    # Table 6: DEV Fusion Selection + Model-Agnostic Plugin Robustness (16/16 Holm-16)
    t6a_rows = []
    for idx, row in enumerate(data["dev_top5"]):
        op = row["op"].capitalize() + (" (Selected)" if idx == 0 else "")
        w = f"{row['w_deep']:.2f} / {row['w_xgb']:.2f}"
        fa, fb = row["foldA"], row["foldB"]
        t6a_rows.append([
            f"**{op}**" if idx == 0 else op,
            f"**{w}**" if idx == 0 else w,
            f"**{fa['macro_f1']:.2f}**" if idx == 0 else f"{fa['macro_f1']:.2f}",
            f"**{fa['acc']:.2f}**" if idx == 0 else f"{fa['acc']:.2f}",
            f"{fb['macro_f1']:.2f}",
            f"{fb['acc']:.2f}",
        ])
    t6a = table_xml(
        "Table 6(a). Leak-free probability fusion selection on historical DEV Fold A (top 5 of 45 candidates) and transfer to DEV Fold B.",
        ["Fusion Operator", "Weights (Deep / XGB)", "Fold A F1 (%)", "Fold A Acc (%)", "Fold B F1 (%)", "Fold B Acc (%)"],
        t6a_rows,
        [2400, 1760, 1300, 1300, 1300, 1300],
        ["left", "center", "right", "right", "right", "right"],
        "Note: Selected strictly by DEV Fold A Macro-F1 (n = 20,160) among 5 operators × 9 weights without accessing 09B or Future-B."
    )

    t6b_rows = [["SUBHDR::Internal Evaluation — 09B (n = 14,687, 11 capture days; all 8/8 exact p = 0.000977)"]]
    for cohort, hdr in [("09B", None), ("10B_DEV_FROZEN", "SUBHDR::Future Evaluation — Future-B (n = 18,543, 16 capture days, 74d gap; all 8/8 exact p = 0.000031)")]:
        if hdr:
            t6b_rows.append([hdr])
        for r in data["plugin_results_16"]:
            if r["cohort"] != cohort:
                continue
            name = MODEL_LABELS.get(r["model"], r["model"])
            is_m = r["model"] == "LTD_Micro"
            b, f, g = r["base"], r["fused"], r["paired_gain"]
            t6b_rows.append([
                f"**{name}**" if is_m else name,
                f"{b['acc']:.2f}",
                f"**{f['acc']:.2f}**" if is_m else f"{f['acc']:.2f}",
                f"{f['macro_f1']:.2f}",
                f"{f['top5']:.2f}",
                f"**+{g['delta_pp']:.2f}**" if is_m else f"+{g['delta_pp']:.2f}",
                f"[+{g['ci95_lo']:.2f}, +{g['ci95_hi']:.2f}]",
                f"{g['holm_16']:.6f}",
            ])
    t6b = table_xml(
        "Table 6(b). Model-agnostic plugin robustness: frozen Deep Base vs. Deep + XGB-BASE128 (Geometric 50/50) across all 8 deep models × 2 cohorts (16/16 Holm-16 significant).",
        ["Deep Model", "Base Acc", "+XGB Acc", "+XGB F1", "+XGB T5", "Δ (pp)", "95% CI (pp)", "Holm-16"],
        t6b_rows,
        [2050, 950, 980, 920, 920, 920, 1570, 1050],
        ["left", "right", "right", "right", "right", "right", "right", "right"],
        "Note: Identical frozen XGB-BASE128 branch and 0.50/0.50 geometric weights applied with zero per-model tuning. Exact two-sided sign-flip p-values adjusted via Holm-16."
    )

    return {"T1": t1, "T2": t2, "T3": t3, "T4": t4, "T5": t5, "T6A": t6a, "T6B": t6b}


def main() -> None:
    data = json.loads(EVIDENCE_JSON.read_text(encoding="utf-8"))
    md_lines = MD_PATH.read_text(encoding="utf-8").splitlines()
    tables = build_tables_from_evidence(data)

    figures = [
        ("rId10", 10, FIG_DIR / "figure1_hybrid_architecture.png",
         "Figure 1. Unified single-trace hybrid inference architecture (Micro + XGB-BASE128) pairing a frozen deep sequential backbone with a frozen historical-only XGBoost branch via symmetric 0.50/0.50 geometric fusion. Pretrained models and BASE-128 feature definitions remain frozen during inference; no historical profile bank or test-time adaptation is used."),
        ("rId11", 11, FIG_DIR / "figure2_dataset_protocol.png",
         "Figure 2. Dataset composition and chronological evaluation protocol (91,146 traces, 65 monitored websites, 68 capture days across 41-day DEV, 11-day Internal 09B, 74-day temporal gap, and 16-day Future-B)."),
        ("rId12", 12, FIG_DIR / "figure3_main_performance.png",
         "Figure 3. Historical (09B) and future (Future-B) classification performance across Micro + XGB (50/50), standalone Micro, and seven source-adapted SOTA baselines on (a) Top-1 Accuracy, (b) Macro-F1, (c) Top-5 Accuracy, and (d) MRR ×100, ranked by future performance."),
        ("rId13", 13, FIG_DIR / "figure4_paired_inference_14.png",
         "Figure 4. Paired Top-1 accuracy differences and statistical significance (Micro + XGB 50/50 minus each standalone SOTA baseline) on (a) Historical 09B and (b) Future-B. All 14/14 contrasts are strictly positive and statistically significant under exact Holm-14 adjustment."),
        ("rId14", 14, FIG_DIR / "figure5_plugin_robustness_16.png",
         "Figure 5. Model-agnostic plugin robustness of frozen XGB-BASE128 (Geometric 50/50) across all eight deep WF architectures on (a) Historical 09B and (b) Future-B. All 16/16 model–cohort pairs exhibit statistically significant gains (exact Holm-16 p ≤ 0.0078)."),
    ]
    fig_map = {f[0]: figure_xml(*f) for f in figures}

    body_parts: list[str] = []
    in_md_table = False
    first_h1 = True

    for raw in md_lines:
        line = raw.strip()
        if not line or line.startswith("<!--") or line == "---":
            in_md_table = False
            continue

        # Skip raw markdown table in Section 5 (replaced by formatted Word Table 1!)
        if line.startswith("|"):
            if not in_md_table:
                body_parts.append(tables["T1"])
                body_parts.append(fig_map["rId11"])  # Figure 2 (Dataset protocol, copied from orig Fig 3)
                in_md_table = True
            continue
        in_md_table = False

        # Display equations
        if line.startswith("$$") and line.endswith("$$"):
            eq = line[2:-2].strip()
            if "arg\\max" in eq:
                body_parts.append(equation_xml("ŷ_i = arg max_{k ∈ Y} F_w( p_deep(y | x_i^(seq)), p_xgb(y | x_i^(tab)) )_k"))
            else:
                body_parts.append(equation_xml("p_hyb(y = k | x_i) = exp(0.50·log p̃_deep,k + 0.50·log p̃_xgb,k) / Σ_j exp(0.50·log p̃_deep,j + 0.50·log p̃_xgb,j)"))
            continue

        # Title (first H1)
        if line.startswith("# ") and first_h1:
            first_h1 = False
            body_parts.append(p_xml(line[2:], align="center", space_before=60, space_after=100, line=280, size=30, bold_all=True, color="1E3A8A"))
            body_parts.append(p_xml("Variant Manuscript — Hybrid Single-Trace Website Fingerprinting (Micro + XGB-BASE128 & SOTA Plugin)", align="center", space_before=0, space_after=180, size=19, italic_all=True, color="4B5563", border_bottom="CBD5E1"))
            continue

        # Section H1
        if line.startswith("# "):
            title = line[2:].strip()
            body_parts.append(p_xml(title, align="left", space_before=240, space_after=100, size=25, bold_all=True, color="1E3A8A", keep_next=True, border_bottom="DBEAFE"))
            continue

        # Subsection H2
        if line.startswith("## "):
            sub = line[3:].strip()
            body_parts.append(p_xml(sub, align="left", space_before=160, space_after=70, size=22, bold_all=True, color="1F2937", keep_next=True))
            # Insert Figure 1 right after Section 3.2 heading or end of 3.2? Better right after 3.2 text!
            continue

        # Abstract heading
        if line == "**Abstract**":
            body_parts.append(p_xml("Abstract", align="left", space_before=120, space_after=60, size=22, bold_all=True, color="1E3A8A", keep_next=True))
            continue

        # Bullets / numbered items
        if re.match(r"^(\d+\.\s|- )", line):
            body_parts.append(p_xml(line, align="both", space_before=40, space_after=80, line=260, size=20, indent_left=360))
            continue

        # Regular paragraph
        body_parts.append(p_xml(line, align="both", space_before=0, space_after=120, line=276, size=21))

        # Smart placement of Figures & Tables immediately after the exact paragraph that discusses them
        if "without updating any parameters." in line:
            body_parts.append(fig_map["rId10"])  # Figure 1 (Unified architecture — no separate Macro figure)
        elif "paper-exact reproductions." in line:
            body_parts.append(tables["T2"])      # Table 2 (Baseline adaptation)
        elif "requiring zero weight tuning on `09B`" in line:
            body_parts.append(tables["T6A"])     # Table 6(a) (DEV selection)
        elif "surpassing `Var-CNN` in Top-5 accuracy" in line:
            body_parts.append(tables["T3"])      # Table 3 (Main performance 8-col)
            body_parts.append(tables["T4"])      # Table 4 (Temporal retention)
            body_parts.append(fig_map["rId12"])  # Figure 3 (2x2 Dumbbell matching orig Fig 4)
        elif "scoring 21.22 pp lower than `Var-CNN`" in line:
            body_parts.append(tables["T6B"])     # Table 6(b) (Plugin 16/16)
            body_parts.append(fig_map["rId14"])  # Figure 5 (Plugin 16/16 table-forest)
        elif "disjoint capture populations." in line:
            body_parts.append(tables["T5"])      # Table 5 (Paired 14/14 vs 7 SOTA)
            body_parts.append(fig_map["rId13"])  # Figure 4 (Paired 14/14 table-forest matching orig Fig 5)

    # Append Complete References section
    body_parts.append(p_xml("References", align="left", space_before=280, space_after=100, size=25, bold_all=True, color="1E3A8A", keep_next=True, border_bottom="DBEAFE"))
    for ref in REFERENCES:
        body_parts.append(p_xml(ref, align="both", space_before=0, space_after=85, line=250, size=19, indent_left=360))

    sect_pr = """
      <w:sectPr>
        <w:headerReference w:type="default" r:id="rId2"/>
        <w:footerReference w:type="default" r:id="rId3"/>
        <w:pgSz w:w="12240" w:h="15840"/>
        <w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" w:header="720" w:footer="720" w:gutter="0"/>
      </w:sectPr>
    """

    document_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="{W_NS}" xmlns:r="{R_NS}">
  <w:body>
    {"".join(body_parts)}
    {sect_pr}
  </w:body>
</w:document>"""

    header_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:hdr xmlns:w="{W_NS}">
  <w:p>
    <w:pPr><w:jc w:val="right"/></w:pPr>
    <w:r><w:rPr><w:sz w:val="16"/><w:i/><w:color w:val="6B7280"/></w:rPr>
      <w:t>Historical-Only Feature Engineering as a Complementary Robustness Layer for Deep WF (Variant Manuscript)</w:t>
    </w:r>
  </w:p>
</w:hdr>"""

    footer_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:ftr xmlns:w="{W_NS}">
  <w:p>
    <w:pPr><w:jc w:val="center"/></w:pPr>
    <w:r><w:rPr><w:sz w:val="17"/><w:color w:val="6B7280"/></w:rPr><w:t xml:space="preserve">Page </w:t></w:r>
    <w:r><w:fldChar w:fldCharType="begin"/></w:r>
    <w:r><w:instrText xml:space="preserve"> PAGE </w:instrText></w:r>
    <w:r><w:fldChar w:fldCharType="separate"/></w:r>
    <w:r><w:t>1</w:t></w:r>
    <w:r><w:fldChar w:fldCharType="end"/></w:r>
  </w:p>
</w:ftr>"""

    styles_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="{W_NS}">
  <w:docDefaults>
    <w:rPrDefault>
      <w:rPr>
        <w:rFonts w:ascii="Georgia" w:hAnsi="Georgia" w:cs="Georgia"/>
        <w:sz w:val="21"/>
        <w:color w:val="111827"/>
      </w:rPr>
    </w:rPrDefault>
  </w:docDefaults>
</w:styles>"""

    content_types_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Default Extension="png" ContentType="image/png"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
  <Override PartName="/word/header1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.header+xml"/>
  <Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/>
</Types>"""

    root_rels_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>"""

    doc_rels_items = [
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>',
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/header" Target="header1.xml"/>',
        '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer1.xml"/>',
    ]
    for rid, _, img_path, _ in figures:
        doc_rels_items.append(
            f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{img_path.name}"/>'
        )
    doc_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n  '
        + "\n  ".join(doc_rels_items)
        + "\n</Relationships>"
    )

    with zipfile.ZipFile(OUT_DOCX, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", content_types_xml)
        z.writestr("_rels/.rels", root_rels_xml)
        z.writestr("word/document.xml", document_xml)
        z.writestr("word/styles.xml", styles_xml)
        z.writestr("word/header1.xml", header_xml)
        z.writestr("word/footer1.xml", footer_xml)
        z.writestr("word/_rels/document.xml.rels", doc_rels_xml)
        for _, _, img_path, _ in figures:
            z.write(img_path, arcname=f"word/media/{img_path.name}")

    print(f"Built complete Word manuscript: {OUT_DOCX} ({OUT_DOCX.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
