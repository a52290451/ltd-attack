#!/usr/bin/env python3
"""Render clean two-column ACM print HTML from main.tex + references.bib
with full-width span-all figures/tables so zero tables ever cross text."""

from __future__ import annotations

import html
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "paper" / "variant_hybrid_xgb" / "overleaf_acm"
TEX = (BASE / "main.tex").read_text(encoding="utf-8")
BIB = (BASE / "references.bib").read_text(encoding="utf-8")

entries = []
for m in re.finditer(r"@(\w+)\{([^,]+),([\s\S]*?)\n\}", BIB):
    key, body = m.group(2).strip(), m.group(3)
    fields = {}
    for fm in re.finditer(r"(\w+)\s*=\s*\{([^}]*)\}", body):
        val = (
            fm.group(2)
            .replace('{\\"i}', "ï")
            .replace("{\\~a}", "ã")
            .replace("{\\v{Z}}", "Ž")
            .replace("{\\.e}", "ė")
            .replace("--", "–")
        )
        fields[fm.group(1).lower()] = val.strip()
    venue = fields.get("booktitle", fields.get("journal", ""))
    pages = fields.get("pages", "")
    ref_str = f"{fields.get('author','')}. {fields.get('year','')}. {fields.get('title','')}. <em>{html.escape(venue)}</em>" + (f", {pages}" if pages else "") + "."
    entries.append((key, ref_str))
entries.sort(key=lambda x: x[1].lower())
cite_num = {k: i + 1 for i, (k, _) in enumerate(entries)}

ref_map = {
    "fig:arch": "1", "fig:dataset": "2", "fig:main_perf": "3", "fig:paired_14": "4", "fig:plugin_16": "5", "fig:matrix9x9": "6",
    "tab:base128_tax": "1", "tab:dataset": "2", "tab:baselines": "3", "tab:main_perf": "4",
    "tab:retention": "5", "tab:paired_14": "6", "tab:dev_plugin": "7", "tab:neural_ctrl": "8",
    "tab:ablation311": "9", "tab:mech": "10",
}


def ti(s: str) -> str:
    s = s.replace("~", " ").replace("---", "—").replace("--", "–").replace(r"\%", "%").replace(r"\_", "_").replace(r"\$", "$").replace(r"\&", "&")
    s = re.sub(r"\\cite\{([^}]+)\}", lambda m: "[" + ", ".join(str(cite_num[k.strip()]) for k in m.group(1).split(",") if k.strip() in cite_num) + "]", s)
    s = re.sub(r"\\ref\{([^}]+)\}", lambda m: ref_map.get(m.group(1), m.group(1)), s)
    s = re.sub(r"\\textbf\{([^}]*)\}", r"<strong>\1</strong>", s)
    s = re.sub(r"\\emph\{([^}]*)\}", r"<em>\1</em>", s)
    s = re.sub(r"\\texttt\{([^}]*)\}", r"<code>\1</code>", s)
    for a, b in [
        (r"\le", "&le;"), (r"\ge", "&ge;"), (r"\times", "&times;"), (r"\to", "&rarr;"), (r"\Delta", "&Delta;"),
        (r"\uparrow", "&uarr;"), (r"\mu\text{s}", "&mu;s"), (r"p_{\text{Holm-14}}", "p<sub>Holm-14</sub>"),
        (r"p_{\text{Holm-16}}", "p<sub>Holm-16</sub>"), (r"2^{11}=2{,}048", "2<sup>11</sup>=2,048"),
        (r"2^{16}=65{,}536", "2<sup>16</sup>=65,536"), (r"|\rho_{\text{sample}}|", "|&rho;<sub>sample</sub>|"),
        (r"|\rho_{\text{longitudinal}}|", "|&rho;<sub>longitudinal</sub>|"), (r"\min(D,T,P)", "min(D,T,P)"),
        (r"\Delta^{K-1}", "&Delta;<sup>K-1</sup>"), (r"\mathbb{R}^{128}", "R<sup>128</sup>"),
        (r"\mathcal{Y}=\{1,\dots,65\}", "Y={1,...,65}"), (r"\mathcal{T}", "T"), (r"\mathcal{F}_w", "F<sub>w</sub>"),
        (r"x_i^{\text{seq}}", "x<sub>i</sub><sup>seq</sup>"), (r"x_i^{\text{tab}}", "x<sub>i</sub><sup>tab</sup>"),
        (r"p_{\text{deep}}", "p<sub>deep</sub>"), (r"p_{\text{xgb}}", "p<sub>xgb</sub>"), (r"n_{\text{eff}}", "n<sub>eff</sub>"),
        (r"d_{\text{model}}", "d<sub>model</sub>"), (r"T_{\text{micro}}", "T<sub>micro</sub>"), (r"T_{\text{xgb}}", "T<sub>xgb</sub>"),
        (r"\mid", "|"), (r"\dots", "..."), (r"$-$", "&minus;"), (r"$-", "&minus;"), (r"\ ", " "),
    ]:
        s = s.replace(a, b)
    s = re.sub(r"\$([^$]+)\$", r"<em>\1</em>", s)
    return s


def parse_tab(ts: str) -> str:
    rows, head = [], True
    for ln in [l.strip() for l in ts.splitlines() if l.strip()]:
        if ln.startswith(("\\toprule", "\\cmidrule", "\\bottomrule", "\\begin{tabular", "\\end{tabular")):
            continue
        if ln.startswith("\\midrule"):
            head = False
            continue
        ln = re.sub(r"\\\\\s*$", "", ln).strip()
        if not ln:
            continue
        mc = re.match(r"\\multicolumn\{(\d+)\}\{[^}]+\}\{(.*)\}$", ln)
        if mc:
            rows.append(f'<tr class="subhdr"><td colspan="{mc.group(1)}">{ti(mc.group(2))}</td></tr>')
            continue
        cells = [c.strip() for c in ln.split("&")]
        tag = "th" if head else "td"
        tds = []
        for idx, c in enumerate(cells):
            hmc = re.match(r"\\multicolumn\{(\d+)\}\{[^}]+\}\{(.*)\}$", c)
            if hmc:
                tds.append(f'<th colspan="{hmc.group(1)}" style="text-align:center;">{ti(hmc.group(2))}</th>')
            else:
                cls = "l" if idx == 0 else "r"
                tds.append(f'<{tag} class="{cls}">{ti(c)}</{tag}>')
        rows.append("<tr>" + "".join(tds) + "</tr>")
    return "<table>" + "".join(rows) + "</table>"


def main() -> None:
    title = re.search(r"\\title\[[^\]]*\]\{([^}]+)\}", TEX).group(1)
    abs_src = re.search(r"\\begin\{abstract\}([\s\S]*?)\\end\{abstract\}", TEX).group(1).strip()
    abs_ps = [ti(p.strip()) for p in abs_src.split("\n\n") if p.strip()]
    kw = re.search(r"\\keywords\{([^}]+)\}", TEX).group(1)

    body = TEX.split("\\maketitle", 1)[1].split("\\bibliographystyle", 1)[0]
    body = "\n".join(l for l in body.splitlines() if not l.strip().startswith("%"))

    tok_re = re.compile(
        r"(\\section\{[^}]+\}(?:\s*\\label\{[^}]+\})?|\\subsection\{[^}]+\}|\\paragraph\{[^}]+\}"
        r"|\\begin\{figure\*?\}[\s\S]*?\\end\{figure\*?\}|\\begin\{table\*?\}[\s\S]*?\\end\{table\*?\}"
        r"|\\begin\{equation\}[\s\S]*?\\end\{equation\}|\\begin\{align\}[\s\S]*?\\end\{align\}"
        r"|\\begin\{enumerate\}[\s\S]*?\\end\{enumerate\}|\\begin\{itemize\}[\s\S]*?\\end\{itemize\})"
    )
    parts, sn, sbn, fn, tn, pos = [], 0, 0, 0, 0, 0
    for m in tok_re.finditer(body):
        pre = body[pos:m.start()].strip()
        if pre:
            for para in re.split(r"\n\s*\n", pre):
                p = " ".join(para.split())
                if p:
                    parts.append(f"<p>{ti(p)}</p>")
        tok = m.group(0)
        pos = m.end()
        if tok.startswith("\\section{"):
            sn += 1
            sbn = 0
            parts.append(f"<h2>{sn}&emsp;{ti(re.search(r'\\section\{([^}]+)\}', tok).group(1))}</h2>")
        elif tok.startswith("\\subsection{"):
            sbn += 1
            parts.append(f"<h3>{sn}.{sbn}&emsp;{ti(re.search(r'\\subsection\{([^}]+)\}', tok).group(1))}</h3>")
        elif tok.startswith("\\paragraph{"):
            parts.append(f'<p class="para-lead"><strong>{ti(re.search(r"\\paragraph\{([^}]+)\}", tok).group(1))}</strong></p>')
        elif tok.startswith("\\begin{align}"):
            parts.append('<div class="eq">D(f) = min<sub>t</sub> &frac13;(pct(MI<sub>t</sub>)+pct(&eta;&sup2;<sub>t</sub>)+pct(&varepsilon;&sup2;<sub>KW,t</sub>))<br/>T(f) = 1 &minus; max<sub>t&lt;t&prime;</sub> &frac13;(pct(KS)+pct(W<sub>1</sub>)+pct(&Delta;med))<br/>P(f) = min<sub>t&lt;t&prime;</sub> &frac13;(pct(&rho;<sub>site</sub>)+pct(SNR)+pct(MRR))</div>')
        elif tok.startswith("\\begin{equation}"):
            if "arg\\max" in tok:
                parts.append('<div class="eq"><em>y&#770;<sub>i</sub></em> = arg max<sub><em>k</em></sub> F<sub>w</sub>(p<sub>deep</sub>(y|x<sub>i</sub><sup>seq</sup>), p<sub>xgb</sub>(y|x<sub>i</sub><sup>tab</sup>))<sub>k</sub></div>')
            else:
                parts.append('<div class="eq">p<sub>hyb</sub>(k|x<sub>i</sub>) = exp(0.50 log p&#771;<sub>deep,k</sub> + 0.50 log p&#771;<sub>xgb,k</sub>) / &Sigma;<sub>j</sub> exp(&hellip;)</div>')
        elif tok.startswith(("\\begin{enumerate}", "\\begin{itemize}")):
            tag = "ol" if "enumerate" in tok[:20] else "ul"
            items = [it.strip() for it in re.split(r"\\item\s+", tok)[1:]]
            items[-1] = re.sub(r"\\end\{(enumerate|itemize)\}\s*$", "", items[-1]).strip()
            parts.append(f"<{tag}>" + "".join(f"<li>{ti(' '.join(it.split()))}</li>" for it in items) + f"</{tag}>")
        elif tok.startswith("\\begin{figure"):
            fn += 1
            img = re.search(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tok).group(1)
            cap = re.search(r"\\caption\{([\s\S]*?)\}\s*\\label", tok).group(1)
            parts.append(f'<figure class="span-all"><img src="{img}"/><figcaption><strong>Figure {fn}:</strong> {ti(" ".join(cap.split()))}</figcaption></figure>')
        elif tok.startswith("\\begin{table"):
            tn += 1
            cap = re.search(r"\\caption\{([\s\S]*?)\}\s*\\label", tok).group(1)
            tabs = re.findall(r"\\begin\{tabular\}[\s\S]*?\\end\{tabular\}", tok)
            sts = re.findall(r"\\textbf\{(\([ab]\)[^}]+)\}", tok)
            inner = "".join((f'<div class="subtab-title">{ti(sts[i])}</div>' if i < len(sts) else "") + parse_tab(tb) for i, tb in enumerate(tabs))
            # Always span-all so ZERO tables ever cross adjacent column text!
            parts.append(f'<div class="tbl-box span-all"><div class="tbl-cap"><strong>Table {tn}:</strong> {ti(" ".join(cap.split()))}</div>{inner}</div>')

    tail = body[pos:].strip()
    if tail:
        for para in re.split(r"\n\s*\n", tail):
            p = " ".join(para.split())
            if p:
                parts.append(f"<p>{ti(p)}</p>")

    refs_html = "".join(f'<li class="ref-item"><span class="ref-n">[{i+1}]</span> {r}</li>' for i, (_, r) in enumerate(entries))
    doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title><style>
@page {{ size: letter; margin: 0.65in 0.62in 0.68in 0.62in; @bottom-center {{ content: counter(page); font-family: Georgia, serif; font-size: 8.5pt; color: #4b5563; }} }}
* {{ box-sizing: border-box; }}
body {{ margin:0; padding:0; font-family: "Linux Libertine", Georgia, serif; font-size: 8.8pt; line-height: 1.26; color: #111827; text-align: justify; hyphens: auto; }}
.title-block {{ text-align: center; margin-bottom: 12pt; padding-bottom: 8pt; border-bottom: 0.8pt solid #d1d5db; }}
h1 {{ font-family: -apple-system, Helvetica, Arial, sans-serif; font-size: 14.8pt; line-height: 1.2; font-weight: 700; margin: 0 0 6pt 0; }}
.authors {{ font-size: 9.5pt; color: #374151; margin: 0; }} .affil {{ font-size: 8.2pt; color: #6b7280; margin: 2pt 0 0 0; font-style: italic; }}
.two-col {{ column-count: 2; column-gap: 0.25in; }}
.span-all {{ column-span: all; break-inside: avoid; page-break-inside: avoid; width: 100%; max-width: 100%; overflow: hidden; }}
.abstract-box {{ margin-bottom: 8pt; }} .abstract-box h2 {{ margin: 0 0 3pt 0; font-size: 9.2pt; }} .abstract-box p {{ font-size: 8.3pt; margin: 0 0 4pt 0; }}
.kw {{ font-size: 8pt; margin: 5pt 0 8pt 0; color: #374151; }}
h2 {{ font-family: -apple-system, Helvetica, Arial, sans-serif; font-size: 10pt; font-weight: 700; text-transform: uppercase; margin: 10pt 0 3.5pt 0; break-after: avoid; }}
h3 {{ font-family: -apple-system, Helvetica, Arial, sans-serif; font-size: 9pt; font-weight: 700; margin: 7pt 0 2.5pt 0; color: #1f2937; break-after: avoid; }}
p {{ margin: 0 0 5pt 0; }} .para-lead {{ margin: 5pt 0 1.5pt 0; }}
ul, ol {{ margin: 2pt 0 5pt 0; padding-left: 13pt; }} li {{ margin-bottom: 2.5pt; }}
code {{ font-family: Menlo, monospace; font-size: 7.6pt; color: #1e3a8a; }}
.eq {{ text-align: center; margin: 5pt 0; padding: 4pt; font-size: 8pt; background: #f9fafb; border-radius: 3pt; }}
figure {{ margin: 9pt 0 11pt 0; text-align: center; break-inside: avoid; }} figure img {{ max-width: 100%; height: auto; display: block; margin: 0 auto; }}
figcaption {{ font-size: 7.8pt; line-height: 1.22; color: #374151; text-align: justify; margin-top: 3pt; }}
.tbl-box {{ margin: 9pt 0 11pt 0; break-inside: avoid; }} .tbl-cap {{ font-size: 8pt; line-height: 1.2; margin-bottom: 3.5pt; text-align: left; }}
.subtab-title {{ font-family: -apple-system, Helvetica, Arial, sans-serif; font-size: 7.8pt; font-weight: 700; margin: 5pt 0 2pt 0; color: #1e3a8a; }}
table {{ width: 100%; border-collapse: collapse; font-size: 7.3pt; line-height: 1.18; font-family: -apple-system, Helvetica, Arial, sans-serif; border-top: 1.1pt solid #111827; border-bottom: 1.1pt solid #111827; }}
th {{ font-weight: 700; padding: 2.6pt 3.5pt; border-bottom: 0.7pt solid #374151; background: #f8fafc; }}
td {{ padding: 2.1pt 3.5pt; border-bottom: 0.3pt solid #e5e7eb; }} .l {{ text-align: left; }} .r {{ text-align: right; font-variant-numeric: tabular-nums; }}
tr.subhdr td {{ background: #eff6ff; color: #1e3a8a; font-weight: 700; text-align: left; padding: 2.5pt 3.5pt; }}
.refs {{ list-style: none; padding: 0; margin: 3pt 0 0 0; font-size: 7.5pt; line-height: 1.2; }} .ref-item {{ margin-bottom: 3pt; padding-left: 17pt; text-indent: -17pt; }} .ref-n {{ font-weight: 700; color: #1e3a8a; }}
</style></head><body>
<div class="title-block"><h1>{html.escape(title)}</h1><p class="authors">Anonymous Author(s)</p><p class="affil">ACM Conference Proceedings Two-Column Edition — Final Audited Revision (6 Figures, 10 Tables)</p></div>
<div class="two-col"><div class="abstract-box"><h2>Abstract</h2>{"".join(f"<p>{p}</p>" for p in abs_ps)}<div class="kw"><strong>Keywords:</strong> {html.escape(kw)}</div></div>
{"".join(parts)}<h2>References</h2><ol class="refs">{refs_html}</ol></div></body></html>"""
    out = BASE / "_preview_final.html"
    out.write_text(doc, encoding="utf-8")
    print(f"Wrote clean zero-overlap HTML: {out} ({len(doc):,} bytes, Figs={fn}, Tables={tn})")


if __name__ == "__main__":
    main()
