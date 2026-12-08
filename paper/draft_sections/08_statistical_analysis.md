<!-- LTD-ATTACK | Section 8 | DRAFT / UNDER REVIEW | 2026-12-08. Not editorially locked. Derived from approved Table 5 and source scripts; original exact-test certificates not independently retrieved. -->
# 8. Statistical Analysis

The performance differences reported in Section 7 characterize the relative behavior of the evaluated classifiers under temporal distribution shift. To examine their statistical uncertainty, we conduct paired comparisons within each evaluation cohort, using the predictions produced by the primary historical training configuration (D). Pairing is defined at the individual-trace level, since all evaluated methods classify the same observations within a cohort, while resampling and randomization are performed at the capture-date level to preserve dependencies among observations acquired on the same day. The analysis comprises 168 contrasts between the three LTD-Attack configurations and the seven source-adapted baselines across four metrics and two cohorts, with a focused post hoc examination of the fourteen LTD-Hybrid accuracy contrasts.

## 8.1 Paired Estimation and Confidence Intervals

Let $A$ and $B$ denote two evaluated classifiers, and let $m$ be one of the performance metrics defined in Section 6. Their observed difference within an evaluation cohort is $\Delta_m=m(A)-m(B)$. For top-1 accuracy, define the paired difference for observation $i$ as

$$e_i=\mathbf{1}(\hat y_i^A=y_i)-\mathbf{1}(\hat y_i^B=y_i).$$

Each observation therefore contributes a value of $1$, $0$, or $-1$, according to whether the prediction of $A$ is exclusively correct, both methods have the same correctness outcome, or the prediction of $B$ is exclusively correct. If $J$ denotes the number of capture dates, $I_j$ the observations acquired on date $j$, and $N$ the total number of observations in the cohort, the accuracy difference is

$$d_j=\sum_{i\in I_j}e_i,\qquad \Delta_{\mathrm{Acc}}=\frac{1}{N}\sum_{j=1}^{J}d_j.$$

Uncertainty is estimated using a paired cluster bootstrap (Field and Welsh, 2007). For each of 2,500 replicates, $J$ capture dates are sampled with replacement from the corresponding cohort, retaining all observations from each selected date and the paired predictions of both classifiers. Performance differences are recomputed over the resulting resampled population, including macro-F1 calculated from the pooled class-specific counts rather than from an average of daily F1 values. The 2.5th and 97.5th percentiles of the bootstrap differences define pointwise 95% confidence intervals. This procedure retains the capture-level weighting of the original metrics and accounts for within-date grouping, but does not explicitly model dependence between successive dates.

## 8.2 Date-Block Randomization and Multiple Comparisons

The hypothesis tests use paired date-block randomization, under a null hypothesis of invariance of the joint prediction outcomes to exchanges of the two classifiers within any subset of capture dates. Rather than exchanging individual predictions independently, the complete prediction outcomes associated with a date are exchanged jointly. For accuracy, this operation is equivalent to reversing the sign of the corresponding daily difference $d_j$. The two-sided exact randomization p-value is obtained by enumerating every possible sign configuration:

$$p_{\mathrm{exact}}=\frac{1}{2^J}\sum_{\mathbf{s}\in\{-1,+1\}^J}\mathbf{1}\left(\left|\sum_{j=1}^{J}s_jd_j\right|\geq\left|\sum_{j=1}^{J}d_j\right|\right).$$

The internal and future cohorts contain 11 and 16 capture dates, respectively, corresponding to 2,048 and 65,536 possible sign configurations. Exact enumeration is applied to the fourteen focused accuracy contrasts. The broader family of 168 contrasts is evaluated using 2,500 Monte Carlo date-block swaps per contrast, recomputing each metric under the exchanged predictions, including the nonlinear macro-F1 statistic. If $b$ denotes the number of sampled statistics at least as extreme as the observed statistic in absolute value, the Monte Carlo p-value is calculated as $p_{\mathrm{MC}}=(b+1)/(R+1)$, where $R=2,500$ (Phipson and Smyth, 2010).

Multiple comparisons are addressed using Holm's sequential correction (Holm, 1979), with a family-wise error threshold of 0.05. Two distinct families are considered: the broad exploratory family of 168 Monte Carlo tests and the focused family of fourteen exact accuracy tests, identified post hoc during the investigation. The corrections are applied separately to their respective p-values; the focused analysis is neither a prospective confirmatory test nor an exact recalculation of the entire exploratory family.

The Monte Carlo resolution imposes an additional constraint on the broader analysis. Its minimum attainable p-value is $1/2501\approx0.000400$, which exceeds Holm's initial rejection threshold of $0.05/168\approx0.000298$. Consequently, no hypothesis in this family can be rejected at the 0.05 level with the adopted number of draws, irrespective of the observed effect size. The absence of global rejections must therefore be interpreted in light of both the multiplicity correction and the finite randomization budget; it cannot establish equivalence between classifiers or determine the outcome of an exact test over the broader family.

## 8.3 Statistical Evidence for the Classification Advantage

Table 5 and Figure 5 present the paired top-1 accuracy differences between LTD-Hybrid and the seven adapted baselines. All fourteen observed differences are positive, and their pointwise 95% bootstrap confidence intervals exclude zero. Relative to the strongest adapted comparator in each cohort, LTD-Hybrid improves internal accuracy over RoFiRe by 3.23 percentage points (95% CI: 2.83–3.57) and future accuracy over directional Var-CNN by 4.90 percentage points (95% CI: 3.47–6.24). The confidence intervals characterize the uncertainty of the within-cohort differences and do not establish that the increase in the observed advantage between cohorts is statistically significant.

*[Insert Table 5 — Paired top-1 accuracy contrasts between LTD-Hybrid and the seven source-adapted baselines]*

*[Insert Figure 5 — Paired accuracy differences and statistical significance]*

Under the focused exact-test family, all fourteen contrasts meet the Holm-adjusted significance threshold, with adjusted p-values ranging from 0.000427 to 0.006836. For the strongest adapted comparator in the internal cohort, the exact two-sided p-value is 0.000977 and the Holm-adjusted value is 0.006836; the corresponding values for the strongest future comparator are 0.000214 and 0.001709. The original Monte Carlo analysis also rejects all fourteen hypotheses when Holm correction is restricted to that focused family. None of the fourteen contrasts meets the significance threshold under the separately corrected 168-test Monte Carlo family, for which the finite p-value resolution precludes any rejection at the chosen threshold. These findings provide evidence of positive paired accuracy differences under the focused post hoc procedure, subject to its exchangeability assumption, rather than a family-wide confirmatory conclusion across all evaluated metrics and configurations.

## 8.4 Scope of Statistical Inference

The inferential results are conditional on the retrospective closed-world benchmark, the evaluated trained model instances, and the observed capture-date clusters. The limited number of date clusters and possible serial dependence between consecutive acquisition dates constrain the interpretation of both bootstrap intervals and randomization p-values. Exact enumeration eliminates Monte Carlo sampling error from the focused tests, but does not establish the validity of their exchangeability assumption. The reported intervals are pointwise rather than simultaneous, and date-level resampling does not quantify variability across training seeds, independently selected websites, or alternative acquisition environments.

Accordingly, the statistical evidence supports the observed classification advantage of LTD-Hybrid within the evaluated setting, while the temporal deterioration described in Section 7 remains a descriptive comparison between distinct observation populations. Neither the focused statistical results nor the broader exploratory analysis identify the mechanism of concept drift or establish prospective superiority. The contribution of longitudinal information to the observed advantage requires the separate component-level analysis developed in Section 9.

---

# Traducción española para revisión

## 8. Análisis estadístico

Las diferencias de rendimiento presentadas en la Sección 7 caracterizan el comportamiento relativo de los clasificadores evaluados ante cambios temporales en la distribución. Para examinar su incertidumbre estadística, realizamos comparaciones pareadas dentro de cada cohorte de evaluación, utilizando las predicciones correspondientes a la configuración principal de entrenamiento histórico (D). El emparejamiento se establece a nivel de traza individual, puesto que todos los métodos evaluados clasifican las mismas observaciones dentro de una cohorte, mientras que el remuestreo y la aleatorización se realizan a nivel de fecha de captura para preservar las dependencias entre las observaciones adquiridas durante un mismo día. El análisis comprende 168 contrastes entre las tres configuraciones de LTD-Attack y los siete comparadores adaptados, considerando cuatro métricas y dos cohortes, junto con un análisis post hoc focalizado en los catorce contrastes de exactitud de LTD-Hybrid.

### 8.1 Estimación pareada e intervalos de confianza

Sean $A$ y $B$ dos clasificadores evaluados y $m$ una de las métricas de rendimiento definidas en la Sección 6. Su diferencia observada dentro de una cohorte es $\Delta_m=m(A)-m(B)$. Para la exactitud top-1, definimos la diferencia pareada correspondiente a la observación $i$ como

$$e_i=\mathbf{1}(\hat y_i^A=y_i)-\mathbf{1}(\hat y_i^B=y_i).$$

Cada observación aporta, por tanto, un valor de $1$, $0$ o $-1$, según únicamente sea correcta la predicción de $A$, ambos métodos coincidan en el resultado de acierto o error, o únicamente sea correcta la predicción de $B$. Si $J$ denota el número de fechas de captura, $I_j$ las observaciones adquiridas en la fecha $j$ y $N$ el número total de observaciones de la cohorte, la diferencia de exactitud se expresa como

$$d_j=\sum_{i\in I_j}e_i,\qquad \Delta_{\mathrm{Acc}}=\frac{1}{N}\sum_{j=1}^{J}d_j.$$

La incertidumbre se estima mediante bootstrap pareado por conglomerados (Field y Welsh, 2007). En cada una de las 2.500 réplicas se seleccionan $J$ fechas de captura con reemplazo dentro de la cohorte correspondiente, conservando todas las observaciones de cada fecha seleccionada y las predicciones pareadas de ambos clasificadores. Las diferencias de rendimiento se recalculan sobre la población remuestreada resultante, incluyendo Macro-F1 a partir de los recuentos agregados por clase, en lugar de promediar valores diarios de F1. Los percentiles 2,5 y 97,5 de las diferencias obtenidas definen intervalos de confianza individuales del 95 %. Este procedimiento conserva la ponderación por captura de las métricas originales y tiene en cuenta la agrupación de observaciones dentro de cada fecha, pero no modela explícitamente la dependencia entre fechas sucesivas.

### 8.2 Aleatorización por bloques de fecha y comparaciones múltiples

Los contrastes de hipótesis utilizan aleatorización pareada por bloques de fecha, bajo una hipótesis nula de invariancia de los resultados conjuntos de predicción ante intercambios de los dos clasificadores en cualquier subconjunto de fechas de captura. En lugar de intercambiar las predicciones individuales de manera independiente, los resultados completos de predicción asociados a una fecha se intercambian conjuntamente. Para la exactitud, esta operación equivale a invertir el signo de la diferencia diaria correspondiente $d_j$. El valor p exacto bilateral se obtiene enumerando todas las configuraciones posibles de signos:

$$p_{\mathrm{exact}}=\frac{1}{2^J}\sum_{\mathbf{s}\in\{-1,+1\}^J}\mathbf{1}\left(\left|\sum_{j=1}^{J}s_jd_j\right|\geq\left|\sum_{j=1}^{J}d_j\right|\right).$$

Las cohortes interna y futura contienen 11 y 16 fechas de captura, respectivamente, correspondientes a 2.048 y 65.536 configuraciones posibles de signos. La enumeración exacta se aplica a los catorce contrastes focalizados de exactitud. La familia más amplia de 168 contrastes se evalúa mediante 2.500 intercambios Monte Carlo por bloques de fecha para cada contraste, recalculando cada métrica bajo las predicciones intercambiadas, incluyendo el estadístico no lineal Macro-F1. Si $b$ denota el número de estadísticos muestreados cuyo valor absoluto es igual o superior al del estadístico observado, el valor p Monte Carlo se calcula como $p_{\mathrm{MC}}=(b+1)/(R+1)$, donde $R=2.500$ (Phipson y Smyth, 2010).

Las comparaciones múltiples se abordan mediante la corrección secuencial de Holm (Holm, 1979), con un nivel de error de tipo I por familia del 5 %. Se consideran dos familias diferenciadas: la familia exploratoria amplia de 168 pruebas Monte Carlo y la familia focalizada de catorce contrastes exactos de exactitud top-1, identificada post hoc durante la investigación. Las correcciones se aplican por separado a sus respectivos valores p; el análisis focalizado no constituye una prueba confirmatoria prospectiva ni un recálculo exacto de toda la familia exploratoria.

La resolución del procedimiento Monte Carlo impone una restricción adicional al análisis amplio. Su menor valor p alcanzable es $1/2501\approx0,000400$, superior al umbral inicial de rechazo de Holm, $0,05/168\approx0,000298$. En consecuencia, ninguna hipótesis de esta familia puede rechazarse al nivel del 5 % con el número de intercambios adoptado, independientemente de la magnitud del efecto observado. La ausencia de rechazos globales debe interpretarse considerando tanto la corrección por multiplicidad como el presupuesto finito de aleatorización; no permite establecer equivalencia entre los clasificadores ni determinar el resultado de una prueba exacta sobre la familia más amplia.

### 8.3 Evidencia estadística de la ventaja de clasificación

La Tabla 5 y la Figura 5 presentan las diferencias pareadas de exactitud top-1 entre LTD-Hybrid y los siete comparadores adaptados. Las catorce diferencias observadas son positivas y sus intervalos de confianza individuales del 95 % obtenidos mediante bootstrap excluyen el cero. Respecto al comparador adaptado con mayor exactitud en cada cohorte, LTD-Hybrid mejora la exactitud interna frente a RoFiRe en 3,23 puntos porcentuales (IC del 95 %: 2,83–3,57) y la exactitud futura frente a Var-CNN direccional en 4,90 puntos porcentuales (IC del 95 %: 3,47–6,24). Los intervalos de confianza caracterizan la incertidumbre de las diferencias dentro de cada cohorte y no establecen que el aumento de la ventaja observada entre cohortes sea estadísticamente significativo.

*[Insertar Tabla 5 — Contrastes pareados de exactitud top-1 entre LTD-Hybrid y los siete comparadores adaptados]*

*[Insertar Figura 5 — Diferencias pareadas de exactitud y significancia estadística]*

Bajo la familia focalizada de pruebas exactas, los catorce contrastes satisfacen el umbral de significancia después de aplicar la corrección de Holm, con valores p ajustados comprendidos entre 0,000427 y 0,006836. Para el mejor comparador adaptado de la cohorte interna, el valor p exacto bilateral es 0,000977 y el valor ajustado mediante Holm es 0,006836; los correspondientes valores para el mejor comparador futuro son 0,000214 y 0,001709. El análisis Monte Carlo original también permite rechazar las catorce hipótesis cuando la corrección de Holm se restringe a esa familia focalizada. Ninguno de los catorce contrastes satisface el umbral de significancia bajo la corrección independiente de la familia de 168 pruebas Monte Carlo, cuya resolución finita impide cualquier rechazo al nivel seleccionado. Estos hallazgos aportan evidencia de diferencias pareadas positivas de exactitud bajo el procedimiento post hoc focalizado, condicionada a su supuesto de intercambiabilidad, en lugar de constituir una conclusión confirmatoria conjunta sobre todas las métricas y configuraciones evaluadas.

### 8.4 Alcance de la inferencia estadística

Los resultados inferenciales están condicionados al benchmark retrospectivo de mundo cerrado, a las instancias entrenadas de los modelos evaluados y a los conglomerados de fechas de captura observados. El número limitado de fechas y la posible dependencia serial entre fechas de adquisición consecutivas restringen la interpretación tanto de los intervalos bootstrap como de los valores p obtenidos mediante aleatorización. La enumeración exacta elimina el error de muestreo Monte Carlo de las pruebas focalizadas, pero no establece la validez de su supuesto de intercambiabilidad. Los intervalos presentados son individuales y no simultáneos, y el remuestreo por fechas no cuantifica la variabilidad entre semillas de entrenamiento, sitios web seleccionados independientemente o entornos alternativos de adquisición.

En consecuencia, la evidencia estadística respalda la ventaja de clasificación observada de LTD-Hybrid dentro del escenario evaluado, mientras que el deterioro temporal descrito en la Sección 7 continúa siendo una comparación descriptiva entre poblaciones de observaciones distintas. Ni los resultados estadísticos focalizados ni el análisis exploratorio amplio permiten identificar el mecanismo de concept drift o establecer superioridad prospectiva. La contribución de la información longitudinal a la ventaja observada requiere el análisis independiente de componentes desarrollado en la Sección 9.

---

# Reference and evidence register (not manuscript prose)

- Field, C. A., & Welsh, A. H. (2007). Bootstrapping clustered data. Journal of the Royal Statistical Society: Series B, 69(3), 369–390. https://doi.org/10.1111/j.1467-9868.2007.00593.x
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics, 6(2), 65–70.
- Phipson, B., & Smyth, G. K. (2010). Permutation P-values should never be zero: calculating exact P-values when permutations are randomly drawn. Statistical Applications in Genetics and Molecular Biology, 9(1). https://doi.org/10.2202/1544-6115.1585
- paper/approved_tables/table_05_paired_inference.tex
- scripts/sota/original_sota_paired_date_stats_v1.py
- scripts/sota/final_168_paired_date_randomization_pvalues_v1.py
- scripts/sota/scientific_closeout_seven_sota_v1.py
- docs/research/sota_2026/SCIENTIFIC_CLOSEOUT_20261113.md
- docs/research/sota_2026/PUBLICATION_RELEASE_REVIEW_20261113.md
- Exact source certificate and full 168-row supplement remain on Zeus; independent readback of original data not performed in this review. Monte Carlo resolution limitation is an algebraic consequence of the documented procedure, not a new experiment.
