# Variante de Artículo: Híbrido Secuencial + Ingeniería de Características *Historical-Only* (Sin `LTDPairScorer`)

- **Estado:** Borrador inicial + Evidencia CPU verificada en Zeus (2026-12-14)
- **Aislamiento:** Esta carpeta (`paper/variant_hybrid_xgb/`) y la rama `paper/variant-hybrid-xgb` son **independientes** del manuscrito bloqueado de LTD-Attack (`paper/approved_sections/` y `LTD-Attack_Manuscript_20261208.docx`), que permanece intacto.
- **Alcance aprobado:** **Alcance B** — evaluar (1) nuestro híbrido `Micro + XGB (BASE-128)` frente a los 7 baselines SOTA adaptados, y (2) `XGB (BASE-128)` como **capa complementaria agnóstica al modelo** fusionada con los 8 modelos profundos del benchmark (`LTD-Micro` + 7 SOTA). **0 horas de GPU** (100 % CPU sobre NPZ congelados alineados por `pcap_uid`).

## 1. Selección libre de fuga en Historical DEV (45 variantes)
Se evaluaron **45 configuraciones** (5 operadores: `geometric`, `arithmetic`, `power_sqrt`, `harmonic`, `rrf` × 9 pesos `w_deep ∈ [0.30..0.70]`) **exclusivamente sobre DEV Fold A (`EARLY → MIDDLE`, N=20,160)** y validadas en **DEV Fold B (`EARLY+MIDDLE → LATE`, N=18,658)**, sin tocar `09B` ni `Future-B`:

| Ranking DEV | Operador | Pesos (Deep / XGB) | Fold A Macro-F1 / Acc | Fold B Macro-F1 / Acc |
|---:|---|---|---:|---:|
| **1 (Ganador)** | **Geometric** | **0.50 / 0.50** | **87.73 % / 88.23 %** | **91.01 % / 91.44 %** |
| 2 | Geometric | 0.45 / 0.55 | 87.71 % / 88.23 % | 91.14 % / 91.55 % |
| 3 | Geometric | 0.40 / 0.60 | 87.33 % / 87.90 % | 90.95 % / 91.38 % |
| 4 | Geometric | 0.55 / 0.45 | 87.32 % / 87.84 % | 90.65 % / 91.08 % |
| 5 | Harmonic | 0.40 / 0.60 | 86.89 % / 87.52 % | 91.07 % / 91.40 % |

**Decisión congelada:** fusión geométrica simétrica **`0.50 / 0.50`** (`0.50·log(P_deep) + 0.50·log(P_xgb)`).

## 2. Hallazgo principal 1 — `XGB (BASE-128)` mejora **16/16** modelos del benchmark (`p_Holm16 < 0.01`)
Usando la regla fija `Geometric 50/50` (2,500 bootstrap diario pareado + prueba exacta bilateral de $2^{11}/2^{16}$ inversiones de signo + ajuste Holm-16):

| Modelo Profundo | 09B Base → +XGB | Δ 09B [IC 95 %] | $p_{\text{Holm-16}}$ | Future-B Base → +XGB | Δ Future-B [IC 95 %] | $p_{\text{Holm-16}}$ |
|---|---:|---:|---:|---:|---:|---:|
| **LTD-Micro** | 95.00 → **97.10 %** | **+2.10 pp** [+1.78, +2.40] | 0.007812 | 43.12 → **49.83 %** | **+6.71 pp** [+6.46, +7.01] | 0.000488 |
| **Var-CNN (dir)** | 91.37 → **94.40 %** | **+3.02 pp** [+2.74, +3.24] | 0.007812 | 44.55 → **48.45 %** | **+3.90 pp** [+3.53, +4.29] | 0.000488 |
| **RoFiRe (10×)** | 94.21 → **95.67 %** | **+1.46 pp** [+1.08, +1.87] | 0.007812 | 40.57 → **45.18 %** | **+4.62 pp** [+3.96, +5.25] | 0.000488 |
| **DF** | 93.65 → **95.41 %** | **+1.76 pp** [+1.56, +1.96] | 0.007812 | 39.23 → **44.11 %** | **+4.88 pp** [+4.34, +5.47] | 0.000488 |
| **NetCLR** | 93.03 → **94.84 %** | **+1.81 pp** [+1.51, +2.15] | 0.007812 | 28.65 → **33.71 %** | **+5.06 pp** [+4.51, +5.57] | 0.000488 |
| **Swallow v2** | 92.61 → **95.88 %** | **+3.27 pp** [+2.86, +3.64] | 0.007812 | 26.62 → **39.35 %** | **+12.73 pp** [+12.27, +13.20] | 0.000488 |
| **Tik-Tok** | 93.99 → **95.40 %** | **+1.41 pp** [+1.05, +1.73] | 0.007812 | 17.68 → **25.64 %** | **+7.95 pp** [+7.48, +8.38] | 0.000488 |
| **WFCAT (IAT)** | 94.08 → **97.51 %** | **+3.42 pp** [+3.23, +3.63] | 0.007812 | 3.72 → **17.67 %** | **+13.95 pp** [+13.47, +14.38] | 0.000488 |

## 3. Hallazgo principal 2 — `Micro + XGB (50/50)` supera **14/14** baselines SOTA (`p_Holm14 < 0.01`)
- **Internal 09B vs. mejor SOTA (RoFiRe):** `+2.89 pp`, IC 95 % `[+2.55, +3.19]`, `exact_p = 0.000977`, `p_Holm14 = 0.006836`.
- **Future-B vs. mejor SOTA (Var-CNN dir):** **`+5.28 pp`**, IC 95 % `[+4.05, +6.40]`, `exact_p = 0.000061`, **`p_Holm14 = 0.000488`** (Top-5: **81.04 %**, superando también a Var-CNN Top-5 80.98 %).
- **Sin banco histórico en despliegue:** elimina por completo `LTDPairScorer`, `DAY-128` y el supuesto operativo $\mathcal{H}_{<d_i}$.

## Artefactos reproducibles
- Script: `scripts/variant_xgb/eval_micro_xgb_and_sota_plugin_v1.py`
- JSON completo verificado: `paper/variant_hybrid_xgb/evidence/variant_xgb_zeus_results_20261214.json`
- Arquitectura editorial y borrador de Título/Abstract/Secciones: `paper/variant_hybrid_xgb/00_manuscript_proposal_and_outline.md`
