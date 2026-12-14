# Propuesta Editorial — Manuscrito Variante (Micro + XGBoost `BASE-128` y Complementariedad sobre el Benchmark)

> **Estado:** BORRADOR PROPUESTO (no aprobado). Completamente independiente del manuscrito bloqueado de LTD-Attack.

## Título propuesto
**Historical-Only Feature Engineering as a Complementary Robustness Layer for Deep Website Fingerprinting on Tor under Temporal Distribution Shift**

*(Alternativa más corta:)* **Combining Historical-Only Feature Engineering with Deep Website Fingerprinting Models under Temporal Distribution Shift**

## Abstract propuesto (borrador EN)
Website fingerprinting (WF) threatens the privacy guarantees of anonymous communication networks such as Tor, yet deep learning classifiers trained on packet-level sequences suffer severe accuracy degradation as website content, browser behavior, and network conditions evolve over time. While recent efforts pursue specialized neural architectures, self-supervised pretraining, or test-time adaptation, the role of leak-free tabular feature engineering as a complementary robustness layer for frozen deep classifiers remains underexplored.

In this work, we introduce a strictly historical-only, multi-objective feature selection methodology that jointly optimizes inter-site discriminability, temporal stability, site-level persistence, and dual-space redundancy reduction, yielding a compact 128-feature representation (`BASE-128`) paired with a frozen gradient-boosted decision tree classifier (XGBoost). Using a retrospective closed-world benchmark of 91,146 Tor traces across 65 websites and 68 capture days, we evaluate probability-level geometric fusion (`0.50 / 0.50`, selected exclusively on chronological development folds) without adaptation to either the internal (11-day) or future (16-day, 74-day gap) evaluation cohorts.

First, fusing our sequential CNN–Transformer classifier with `XGB-BASE128` achieves top-1 accuracies of **97.10%** and **49.83%** (81.04% top-5) on the internal and future cohorts, outperforming all seven source-adapted WF baselines in **14/14** paired contrasts (exact Holm-14 $p \le 0.0068$), including gains of **+2.89 pp** over RoFiRe (internal) and **+5.28 pp** over Var-CNN (future). Second, and more broadly, fusing the same frozen `XGB-BASE128` branch with *every* evaluated deep baseline produces statistically significant accuracy improvements in **16/16** model–cohort combinations (exact Holm-16 $p \le 0.0078$), raising future accuracy by **+3.90 pp to +13.95 pp** across convolutional, residual, self-supervised, and timing-attention architectures. These results show that leak-free tabular feature engineering provides a lightweight, model-agnostic, single-trace robustness layer that systematically mitigates temporal distribution shift without requiring test-time adaptation or historical reference banks.

**Keywords:** Website fingerprinting; Tor; temporal distribution shift; feature engineering; hybrid classification; gradient boosting; temporal generalization.

## Estructura completa de secciones (sin ninguna referencia a `LTDPairScorer` ni banco histórico)
1. **Introduction:** Problema de degradación temporal en WF profundo; brecha entre representaciones secuenciales profundas y descriptores agregados libres de fuga; hipótesis de complementariedad agnóstica al modelo; 4 contribuciones.
2. **Related Work:** Evolución WF clásico (CUMUL, k-FP) vs. profundo (DF, Var-CNN, Tik-Tok, NetCLR, Swallow, RoFiRe, WFCAT); evaluación realista y *temporal distribution shift*; enfoques híbridos.
3. **Problem Setting and Threat Model:** Adversario pasivo local estándar de **traza única** (sin banco histórico $\mathcal{H}_{<d_i}$ en despliegue), mundo cerrado ($K=65$), definición de *temporal distribution shift* y alcance retrospectivo.
4. **Methodology:**
   - 4.1 Selección de características *Historical-only* libre de fuga (`320 → 311 DEV-eligible → D/T/P → clustering dual-space |Spearman| >= 0.95 → 148 representantes → TOP-128`).
   - 4.2 Rama Tabular (`XGBoost` sobre `BASE-128`).
   - 4.3 Rama Secuencial (`CNN + Transformer` sobre dirección+tamaño) y los 7 modelos profundos del benchmark.
   - 4.4 Fusión Probabilística Geométrica (selección libre de fuga en DEV Fold A entre 45 variantes → ganador simétrico `0.50 / 0.50`).
5. **Datasets and Chronological Protocol:** Dataset A (72,603 / 52 días = DEV 57,916 + Internal 09B 14,687) y Dataset B (18,543 / 16 días, brecha 74 días).
6. **Experimental Setup and Baseline Adaptations:** Tabla de adaptaciones de los 7 baselines SOTA y protocolo estadístico (2,500 bootstrap diario + pruebas exactas $2^{11}/2^{16}$ + Holm-14 y Holm-16).
7. **Results:**
   - 7.1 Selección de operador y peso de fusión en DEV (45 variantes).
   - 7.2 Comparativa `Micro + XGB (50/50)` vs. los 7 baselines SOTA (Tabla principal).
   - 7.3 Efecto *plugin* de `XGB-BASE128` sobre los 8 modelos profundos (16/16 ganancias).
   - 7.4 Retención temporal relativa y análisis Top-5 / MRR.
8. **Statistical Analysis:** Inferencia pareada exacta (14 contrastes Holm-14 y 16 contrastes Holm-16) y consistencia por día/sitio.
9. **Discussion and Mechanistic Insights:** Por qué representaciones tabulares multiobjetivo (`BASE-128`) rescatan errores de modelos profundos incluso cuando `XGB` standalone es más débil (23.33 % en Future-B) — ortogonalidad de errores y calibración geométrica.
10. **Threats to Validity and Ethics:** Alcance retrospectivo, adaptaciones de baselines, 1 seed SOTA, procedencia temporal de WFCAT, privacidad y divulgación responsable.
11. **Conclusion and Future Work:** Síntesis y líneas futuras (validación prospectiva Dataset C, open-world, defensas WF).
