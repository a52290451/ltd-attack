# LTD-Attack — Suplementos Estadísticos S1 y S2 (Verificados desde Zeus)

- **Fecha de extracción y verificación independiente:** 2026-12-14
- **Origen verificado en Zeus:** `/data/datasets_brayan/ltd-sota-2026/audits/`
  - `SOTA_ARTICLE_FINAL_20261113T172826Z/`
  - `SOTA_STATISTICAL_FINAL_20261113T175918Z/`
  - `SOTA_SCIENTIFIC_CLOSURE_20261113T181719Z/`
- **Alcance:** Reproducibilidad estadística retrospectiva para el manuscrito canónico `LTD-Attack_Manuscript_20261208.docx` y sus Tablas 3–5 aprobadas. Ningún valor fue editado ni recalculado sobre las fuentes congeladas.

## Reconciliación independiente de la Tabla 5 (Caveat cerrado)
La comparación directa de `S2_focused_14_exact_tests/focused_14_exact_p_and_ci95.csv` contra `paper/approved_tables/table_05_paired_inference.tex` confirma **coincidencia exacta (14/14 contrastes)** al sexto decimal:
- **Internal 09B (7 contrastes, $2^{11}=2{,}048$ asignaciones):** `exact_p = 2/2048 = 0.0009765625` (`0.000977`), `exact_holm_14 = 0.0068359375` (`0.006836`).
- **Future-B vs. Var-CNN direction-only ($2^{16}=65{,}536$ asignaciones):** `exact_p = 14/65536 = 0.000213623046875` (`0.000214`), `exact_holm_14 = 0.001708984375` (`0.001709`).
- **Future-B vs. los otros 6 baselines ($2^{16}=65{,}536$):** `exact_p = 2/65536 = 0.000030517578125` (`0.000031`), `exact_holm_14 = 0.00042724609375` (`0.000427`).
- **Familia exploratoria Holm-168 MC:** `0/14` significativos al nivel $\alpha=0.05$ (`min p = 0.067173`).

## Contenido y hashes SHA-256 verificados

### S1 — `S1_statistical_168_contrasts/`
| Archivo | SHA-256 verificado |
|---|---|
| `all_168_p_values_and_ci95.csv` | `f47031ab89feae7f6cd86e42f6198e4481cde0e9856227ab3af67e6d5760e7fd` |
| `article_metrics_10models.csv` | `460efb0bdff674c8436f9148071bafb65b3156c6c95ac00d5944186c2cf76485` |
| `temporal_changes_10_models.csv` | `f33be9b6585898cb6bbaaffe3dffc323f1d55d02745b75846515876ae87c90d9` |
| `article_certificate.json` | `5365ebf8170b5b4ee0240ec0493f1e10acead6b5609f6d93422342c2a7a92dc1` |
| `statistical_certificate.json` | `a95027eae6f54459dc94859bb521b70d767dfa7e704feedabc19e9f79e0d63ec` |

### S2 — `S2_focused_14_exact_tests/`
| Archivo | SHA-256 verificado |
|---|---|
| `focused_14_exact_p_and_ci95.csv` | `0d7c31d97e30a071e02f9c583c6e0126cca0243d9bf5810fda1f8c8f34d653f5` |
| `scientific_closeout_certificate.json` | `57f8903082b4fd39528ced8ac94fd21164914c808339193323f86a323d48d72b` |
| `scientific_closeout.md` | `29b4c38e435e44dc59369144cc44720a5c7c30d1eb91cdccd4dab9b85ef5c593` |
