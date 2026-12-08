<!-- LTD-ATTACK | Section 4 | APPROVED / EDITORIALLY LOCKED | 2026-12-08. Researcher-approved refined version. English master and Spanish review translation. Source-code and manifest audit; no independent checkpoint rerun. -->
# 4. LTD-Attack Methodology

## 4.1 Methodological Overview

LTD-Attack is based on the hypothesis that traffic characteristics observed during an individual website visit and those obtained from repeated historical observations provide complementary discriminative information. The framework therefore distinguishes two temporal scales: packet-level dynamics within individual visits and longitudinal traffic characteristics across repeated visits to the same website.

As illustrated in Figure 1, LTD-Attack comprises two complementary classification branches. LTD-Micro analyzes packet sequences associated with individual website visits, whereas LTD-Macro combines aggregate traffic characteristics with historical information associated with candidate websites. LTD-Hybrid integrates the class-probability distributions produced by both branches into a unified classification estimate.

Historical observations are organized into website-specific daily traffic profiles and stored in a reference bank before evaluation. When a new traffic trace is presented, the longitudinal branch uses these previously constructed profiles to assess its compatibility with each monitored website candidate. The reference bank is not reconstructed or updated using evaluation traffic, and the learned model parameters remain unchanged throughout the corresponding evaluation.

This architecture enables the complementary roles of sequential traffic representations, aggregate traffic characteristics, and longitudinal information to be examined under a shared classification framework.

*[Insert Figure 1 — LTD-Attack inference architecture]*

## 4.2 Traffic Representation and Feature Selection

LTD-Attack uses two complementary representations of the same traffic trace: a packet-level sequential representation and an aggregate feature representation.

The sequential representation consists of two aligned vectors describing packet direction and packet size. Packet direction is encoded as +1 for outgoing packets and −1 for incoming packets relative to the identified communication originator. Both vectors are represented using a fixed length of 3,000 positions. Longer sequences are truncated, while shorter sequences are right-padded with zeros. Packet sizes are normalized using minimum and maximum values estimated from the corresponding training corpus.

The aggregate representation summarizes statistical and structural properties of the traffic trace. Candidate descriptors characterize traffic direction, packet-size distributions, inter-arrival times, burst structure, cumulative traffic behavior, packet rates, and directional sequence patterns.

To identify a suitable representation for longitudinal modeling, we conduct a historical feature-selection procedure based on four complementary criteria: discriminability, temporal stability, site-specific persistence, and redundancy.

Discriminability assesses the ability of individual features to distinguish website classes using measures including normalized mutual information and statistical effect sizes. Temporal stability characterizes changes in feature distributions across historical observation periods using distributional distances and normalized median shifts. Site-specific persistence assesses whether the characteristics associated with individual websites retain their relative discriminative relevance across these periods.

Redundancy is examined through feature correlations at both the individual-trace level and the level of website-specific historical representations. Strongly correlated features are grouped using complete-linkage clustering, requiring consistent correlation behavior across both representations. A representative feature is selected from each cluster by prioritizing its weakest performance across the discriminability, stability, and persistence criteria.

From an initial set of 320 structurally eligible candidate descriptors, 311 non-constant features are retained. Redundancy analysis and representative selection reduce this set to 148 features.

Nine feature-subset sizes are subsequently evaluated using logistic regression, Random Forest, and XGBoost across two chronological development partitions. Selection prioritizes the average of each classifier's worst temporal-fold macro-F1, followed by mean macro-F1 across classifiers and partitions and a preference for smaller representations within predefined performance tolerances.

The resulting 128-dimensional representation, referred to as BASE-128, is used throughout LTD-Macro. Its feature definitions are shared between individual traffic queries and historical daily profiles, establishing a common feature space for their comparison.

Feature selection is conducted within the historical development corpus, without using the internal or future evaluation cohorts.

## 4.3 LTD-Micro: Packet-Level Sequential Modeling

LTD-Micro is designed to learn discriminative patterns from the ordered sequence of packets associated with an individual website visit. Its architecture combines convolutional processing, which captures relationships among nearby packet positions, with attention-based sequence modeling, which captures dependencies across the traffic trace.

Each packet direction is mapped to a trainable 256-dimensional embedding. Independently, the scalar packet-size value is transformed into a 256-dimensional vector through a linear projection. The resulting direction and size representations are concatenated, producing a 512-dimensional vector for each sequence position, and subsequently projected into a unified 256-dimensional representation.

A one-dimensional convolutional layer with a kernel size of seven, a stride of two, and padding of three processes neighboring sequence positions. This operation reduces the sequence length from 3,000 to 1,500 positions while preserving a 256-dimensional representation.

Sinusoidal positional encoding is then added to represent the ordering of the resulting sequence. A Transformer encoder comprising four layers, eight attention heads per layer, and a feed-forward dimension of 1,024 processes the sequence representations (Vaswani et al., 2017).

The encoded sequence is aggregated using mean and maximum pooling. Their concatenation produces a 512-dimensional traffic representation, which is normalized and processed by a multilayer classifier.

The implementation processes the fixed-length packet sequence without an explicit padding mask in the Transformer or pooling operations.

The classifier produces K logits, which are transformed through softmax into a class-probability distribution, p_Micro(xᵢ), over the monitored website classes.

LTD-Micro therefore estimates the website class using information contained in the current traffic trace, independently of the historical reference bank.

## 4.4 Historical Profile Construction

The longitudinal component uses previously collected labeled traffic observations to characterize website-specific traffic behavior across multiple acquisition dates.

Each historical trace is represented using the BASE-128 feature definition. Let zⱼ ∈ ℝ¹²⁸ denote the aggregate feature vector associated with historical observation j.

For website class k and acquisition date t, we define:

Sₖ,ₜ = {zⱼ : yⱼ = k, dⱼ = t}.

A daily website profile hₖ,ₜ is obtained by computing the median of each feature across all available capture-level observations belonging to that website and date:

hₖ,ₜ[m] = median{zⱼ[m] : zⱼ ∈ Sₖ,ₜ}.

Here, m indexes the 128 feature dimensions.

This aggregation directly summarizes capture-level features without introducing an intermediate hourly representation. The median provides a robust measure of central tendency that limits the influence of extreme observations.

The resulting profiles are subsequently processed using feature-wise median imputation and standardization, with transformation parameters estimated from the corresponding historical training data. The same transformation is applied to individual query vectors entering the longitudinal scoring mechanism.

For each historical training configuration r, the resulting standardized profiles constitute a historical reference bank H⁽ʳ⁾.

Given a query acquired on date dᵢ, the admissible historical context for candidate website k is constructed from its most recent observed daily profiles satisfying t < dᵢ. Only profiles belonging to the historical reference bank permitted by configuration r are considered.

The selected profiles are arranged in chronological order. The context contains a maximum of five observed daily profiles per candidate, rather than five consecutive calendar days. When fewer than five profiles are available, the sequence is left-padded and a padding mask identifies valid historical positions. A valid context requires at least one preceding profile for every monitored candidate.

Historical context is constructed for all candidate website classes without using the true label of the query.

## 4.5 LTD-Macro: Longitudinal Candidate-Conditioned Scoring

LTD-Macro integrates classification evidence derived from the aggregate characteristics of an individual traffic trace with evidence obtained from its relationship to historical website profiles.

As illustrated in Figure 2, this component comprises an aggregate-feature classifier and a longitudinal candidate-conditioned scoring mechanism.

*[Insert Figure 2 — LTD-Macro architecture and longitudinal candidate-conditioned scoring]*

### 4.5.1 Aggregate Traffic Classification

The first branch performs multiclass classification on the BASE-128 representation of the current trace.

An XGBoost classifier is trained using historical aggregate traffic features following feature-wise median imputation (Chen and Guestrin, 2016). The classifier learns discriminative relationships between the aggregate characteristics of traffic and the monitored website classes.

Its output, p_XGB(xᵢ), is a probability distribution over the monitored website classes.

Although this classifier is trained on historical data, its prediction does not explicitly depend on the sequence of historical profiles associated with each candidate. Instead, it provides classification evidence based on the aggregate properties of the current observation.

### 4.5.2 Candidate-Conditioned Longitudinal Encoding

The second branch introduces LTDPairScorer, a neural scoring mechanism designed to evaluate the compatibility of a query trace with the historical traffic characteristics of each candidate website.

Unlike a conventional classifier that directly maps a query representation to website-specific logits, LTDPairScorer generates candidate scores by jointly considering the query and the historical representation of each candidate.

The standardized BASE-128 query vector is transformed into a 64-dimensional latent representation through a query encoder comprising a linear projection, a nonlinear activation, normalization, and dropout.

Independently, each candidate's historical profiles are projected from 128 to 64 dimensions and processed by a temporal encoder comprising two Transformer layers, four attention heads, and a feed-forward dimension of 128.

Sinusoidal positional encoding represents the ordinal positions of the historical profiles, while a padding mask distinguishes actual observations from padded positions. The encoded profiles are aggregated using masked mean pooling to obtain a 64-dimensional historical representation for each candidate.

Let qᵢ denote the encoded query and cᵢ,ₖ the encoded historical context associated with candidate website k.

The temporal encoder models the ordering of the historical profiles rather than explicitly encoding the elapsed calendar time between observations.

### 4.5.3 Query–Candidate Compatibility Scoring

LTDPairScorer constructs a joint representation of each query–candidate pair:

vᵢ,ₖ = [qᵢ ; cᵢ,ₖ ; |qᵢ − cᵢ,ₖ| ; qᵢ ⊙ cᵢ,ₖ].

The operation concatenates four complementary vectors: the query representation, the candidate's historical representation, their element-wise absolute differences, and their element-wise products.

Each vector contains 64 dimensions, resulting in a 256-dimensional joint representation.

The original representations preserve information about the query and its historical context, while absolute differences and element-wise products provide explicit features describing their relationships. A shared multilayer perceptron with an intermediate dimension of 128 maps the joint representation to a scalar compatibility score.

The same scoring parameters are applied to all monitored website candidates. No explicit candidate identity embedding is introduced.

The resulting K compatibility scores constitute class logits. Applying softmax across candidates produces a class-probability distribution conditioned on the current query and the corresponding historical reference information.

The scoring function learns which relationships between current traffic and historical observations are informative for website classification. It does not impose a predefined distance metric or attempt to forecast the future evolution of website traffic.

### 4.5.4 Longitudinal Ensemble

The longitudinal branch comprises three instances of LTDPairScorer trained independently using the same architecture and training configuration, but different random seeds.

The final longitudinal prediction is obtained through the arithmetic mean of their class-probability distributions:

p_LTD = (1/3) Σₛ p_LTD⁽ˢ⁾.

This ensemble is intended to reduce dependence on a single training realization. It does not introduce additional historical observations or require adaptation to evaluation traffic.

### 4.5.5 Macro Probability Integration

The aggregate classifier and the longitudinal ensemble produce probability distributions over the same monitored website classes.

LTD-Macro integrates both distributions using normalized weighted geometric fusion. The aggregate classifier receives an exponent of 0.625, and the longitudinal ensemble receives an exponent of 0.375.

The resulting distribution combines evidence from the aggregate characteristics of the current trace and its compatibility with previously observed website-specific traffic profiles.

The fusion weights are determined empirically during historical development, as described in Section 4.7.

## 4.6 LTD-Hybrid: Probability-Level Fusion

LTD-Hybrid integrates the complementary predictions produced by LTD-Micro and LTD-Macro.

For two class-probability distributions a and b, normalized weighted geometric fusion is defined as:

F_w(a, b)ₖ = aₖ^(1−w) bₖ^w / Σⱼ[aⱼ^(1−w) bⱼ^w],

where w ∈ [0,1] determines the weighting of the second distribution.

The two successive fusion stages are expressed as:

p_Macro = F₀.₃₇₅(p_XGB, p_LTD),

p_Hybrid = F₀.₅₅(p_Micro, p_Macro).

In practice, the operation is implemented in the logarithmic domain with probability clipping for numerical stability, followed by softmax normalization.

Unlike feature-level fusion, this operation preserves the independent classification mechanisms of the constituent branches and integrates their predictions over a shared website-label space.

The final predicted website corresponds to the candidate with the highest fused probability. The complete distribution also provides a ranking of the monitored website classes.

LTD-Hybrid does not introduce an additional trainable classification network. Its predictions are obtained through probability-level integration of the trained constituent branches.

## 4.7 Model Training and Configuration Selection

The trainable components are fitted independently using labeled historical traffic observations. LTD-Micro and LTDPairScorer are optimized through supervised multiclass cross-entropy objectives, with label smoothing applied to LTD-Micro. The aggregate classification branch is fitted independently through its multiclass boosting objective.

During longitudinal model training, each eligible query is paired with candidate-specific contexts containing only profiles acquired strictly before its acquisition date. Queries for which the required historical contexts cannot be constructed are excluded from longitudinal training.

Configuration selection is conducted within the historical development corpus using chronological partitions. The first partition trains models on the earliest observations and evaluates them on the subsequent development period. The second uses the first two development periods for training and the latest development period for evaluation.

These partitions support model development and configuration selection rather than providing independent final estimates of generalization performance.

The BASE-128 feature representation is selected through the feature-analysis and temporal validation procedure described in Section 4.2.

The Macro fusion weight is selected by evaluating 41 candidate values from 0 to 1 in increments of 0.025. Selection prioritizes macro-F1 on the first chronological development partition, followed by accuracy and a preference for smaller weights in the event of ties. The resulting longitudinal weight of 0.375 is subsequently evaluated on the second development partition.

With the fusion weight fixed, historical context lengths of one, three, five, and seven observed daily profiles are evaluated. A context of five profiles is selected according to the fused Macro performance on the first partition and subsequently assessed on the second partition.

The Hybrid fusion weight is selected independently using the same 41-value search grid. The resulting Macro weight of 0.55 is retained after development-stage evaluation.

Additional development experiments examine alternative context representations and fusion strategies. The final architecture retains ordinal temporal encoding and fixed probability-level fusion.

Following configuration selection, the trainable components are fitted using the corresponding permitted historical corpus. Separate historical training configurations use the historical development corpus and the full historical corpus, respectively, while preserving the selected architecture and hyperparameters.

During evaluation, learned model parameters, preprocessing transformations, and the underlying historical reference bank remain unchanged. No observations from the cohort being evaluated are incorporated into model training, reference-bank construction, or configuration selection.

The chronological organization of the datasets and their respective experimental roles is presented in Section 5. Section 6 provides the training configurations and comparative evaluation procedures.

---

# Traducción española para revisión

## 4. Metodología de LTD-Attack

### 4.1 Visión general de la metodología

LTD-Attack se fundamenta en la hipótesis de que las características del tráfico observadas durante una visita individual a un sitio web y aquellas obtenidas mediante observaciones históricas repetidas proporcionan información discriminativa complementaria. Por tanto, el marco distingue dos escalas temporales: la dinámica de los paquetes dentro de visitas individuales y las características longitudinales del tráfico a través de visitas repetidas a un mismo sitio web.

Como se ilustra en la Figura 1, LTD-Attack comprende dos ramas de clasificación complementarias. LTD-Micro analiza las secuencias de paquetes asociadas a visitas individuales, mientras que LTD-Macro combina características agregadas del tráfico con información histórica asociada a los sitios web candidatos. LTD-Hybrid integra las distribuciones de probabilidad por clase producidas por ambas ramas en una estimación de clasificación unificada.

Las observaciones históricas se organizan en perfiles diarios específicos de cada sitio web y se almacenan en un banco de referencia antes de la evaluación. Cuando se presenta una nueva traza de tráfico, la rama longitudinal utiliza estos perfiles previamente construidos para evaluar su compatibilidad con cada uno de los sitios web candidatos. El banco de referencia no se reconstruye ni actualiza utilizando el tráfico de evaluación, y los parámetros aprendidos permanecen invariables durante la evaluación correspondiente.

Esta arquitectura permite examinar las funciones complementarias de las representaciones secuenciales, las características agregadas y la información longitudinal dentro de un marco de clasificación común.

*[Insertar Figura 1 — Arquitectura de inferencia de LTD-Attack]*

### 4.2 Representación del tráfico y selección de características

LTD-Attack utiliza dos representaciones complementarias de una misma traza de tráfico: una representación secuencial a nivel de paquete y una representación mediante características agregadas.

La representación secuencial está compuesta por dos vectores alineados que describen la dirección y el tamaño de los paquetes. La dirección se codifica mediante el valor +1 para paquetes salientes y −1 para paquetes entrantes respecto al originador identificado de la comunicación. Ambos vectores se representan mediante una longitud fija de 3.000 posiciones. Las secuencias más largas se truncan, mientras que las más cortas se completan con ceros a la derecha. Los tamaños de los paquetes se normalizan utilizando los valores mínimo y máximo estimados a partir del corpus de entrenamiento correspondiente.

La representación agregada resume las propiedades estadísticas y estructurales de la traza de tráfico. Las características candidatas describen la dirección del tráfico, las distribuciones de tamaños de paquetes, los tiempos entre llegadas, la estructura de las ráfagas, el comportamiento acumulativo del tráfico, las tasas de paquetes y los patrones secuenciales direccionales.

Para identificar una representación adecuada para el modelado longitudinal, realizamos un procedimiento de selección de características históricas fundamentado en cuatro criterios complementarios: capacidad discriminativa, estabilidad temporal, persistencia específica por sitio y redundancia.

La capacidad discriminativa evalúa la posibilidad de distinguir clases de sitios web utilizando características individuales, mediante medidas como la información mutua normalizada y los tamaños del efecto estadístico. La estabilidad temporal caracteriza los cambios en las distribuciones de las características entre periodos históricos de observación mediante distancias distribucionales y desplazamientos normalizados de la mediana. La persistencia específica por sitio evalúa si las características asociadas a sitios web individuales conservan su relevancia discriminativa relativa a través de estos periodos.

La redundancia se examina mediante correlaciones entre características, tanto a nivel de trazas individuales como de representaciones históricas específicas por sitio. Las características fuertemente correlacionadas se agrupan mediante clustering jerárquico de enlace completo, exigiendo un comportamiento consistente de las correlaciones en ambas representaciones. Se selecciona una característica representativa de cada agrupación priorizando su menor puntuación entre los criterios de discriminación, estabilidad y persistencia.

De un conjunto inicial de 320 características numéricas estructuralmente candidatas, se conservan 311 características no constantes. El análisis de redundancia y la selección de representantes reducen este conjunto a 148 características.

Posteriormente, se evalúan nueve tamaños de representación mediante regresión logística, Random Forest y XGBoost sobre dos particiones cronológicas de desarrollo. La selección prioriza la media del peor Macro-F1 temporal de cada clasificador, seguida del Macro-F1 medio entre clasificadores y particiones, y de una preferencia por representaciones más compactas dentro de tolerancias de rendimiento predefinidas.

La representación resultante de 128 dimensiones, denominada BASE-128, se utiliza en LTD-Macro. Su definición de características es compartida por las consultas individuales y los perfiles históricos diarios, estableciendo un espacio común para su comparación.

La selección de características se realiza dentro del corpus histórico de desarrollo, sin utilizar las cohortes de evaluación interna o futura.

### 4.3 LTD-Micro: Modelado secuencial a nivel de paquete

LTD-Micro está diseñado para aprender patrones discriminativos a partir de la secuencia ordenada de paquetes asociada a una visita individual. Su arquitectura combina procesamiento convolucional, que captura relaciones entre posiciones próximas de la secuencia, con mecanismos de atención, que permiten representar dependencias entre diferentes posiciones de la traza.

Cada valor de dirección se transforma en un vector entrenable de 256 dimensiones mediante una capa de embedding. De manera independiente, cada valor escalar de tamaño de paquete se transforma en un vector de 256 dimensiones mediante una proyección lineal. Ambas representaciones se concatenan, produciendo un vector de 512 dimensiones por posición, que posteriormente se proyecta en una representación unificada de 256 dimensiones.

Una capa convolucional unidimensional, con un tamaño de kernel de siete, un desplazamiento de dos y un padding de tres, procesa posiciones próximas de la secuencia. Esta operación reduce la longitud de 3.000 a 1.500 posiciones, manteniendo una representación de 256 dimensiones.

Posteriormente, se incorpora una codificación posicional sinusoidal para representar el orden de las posiciones resultantes. Un codificador Transformer compuesto por cuatro capas, ocho cabezas de atención por capa y una dimensión interna de 1.024 procesa las representaciones secuenciales (Vaswani et al., 2017).

La secuencia codificada se agrega mediante operaciones de agrupamiento por media y máximo. Su concatenación genera una representación del tráfico de 512 dimensiones, que se normaliza y procesa mediante un clasificador multicapa.

La implementación procesa la secuencia de longitud fija sin aplicar una máscara explícita de relleno en el Transformer ni en las operaciones de agrupamiento.

El clasificador produce K logits, que se transforman mediante softmax en una distribución de probabilidad por clase, p_Micro(xᵢ), sobre los sitios web monitorizados.

LTD-Micro estima, por tanto, la clase del sitio web utilizando la información contenida en la traza actual, independientemente del banco de referencia histórico.

### 4.4 Construcción de perfiles históricos

El componente longitudinal utiliza observaciones etiquetadas del tráfico, recopiladas previamente, para caracterizar el comportamiento específico de los sitios web a través de múltiples fechas de adquisición.

Cada traza histórica se representa utilizando la definición de características BASE-128. Sea zⱼ ∈ ℝ¹²⁸ el vector de características agregadas asociado a la observación histórica j.

Para una clase de sitio web k y una fecha de adquisición t, definimos:

Sₖ,ₜ = {zⱼ : yⱼ = k, dⱼ = t}.

Un perfil diario del sitio web hₖ,ₜ se obtiene calculando la mediana de cada característica entre todas las capturas disponibles que pertenecen a ese sitio y fecha:

hₖ,ₜ[m] = mediana{zⱼ[m] : zⱼ ∈ Sₖ,ₜ}.

Aquí, m identifica cada una de las 128 dimensiones.

Esta agregación resume directamente las características de las capturas individuales, sin introducir una representación horaria intermedia. La mediana proporciona una medida robusta de tendencia central que limita la influencia de valores extremos.

Los perfiles resultantes se procesan posteriormente mediante imputación por mediana y estandarización por característica, utilizando parámetros de transformación estimados a partir de los datos históricos de entrenamiento correspondientes. La misma transformación se aplica a los vectores de consultas individuales que ingresan al mecanismo longitudinal.

Para cada configuración de entrenamiento histórico r, los perfiles estandarizados resultantes constituyen un banco de referencia histórico H⁽ʳ⁾.

Dada una consulta adquirida en la fecha dᵢ, el contexto histórico admisible del sitio candidato k se construye a partir de sus perfiles diarios observados más recientes que satisfacen t < dᵢ. Únicamente se consideran perfiles pertenecientes al banco histórico permitido por la configuración r.

Los perfiles seleccionados se organizan cronológicamente. El contexto contiene un máximo de cinco perfiles diarios observados por candidato, en lugar de cinco días naturales consecutivos. Cuando existen menos de cinco perfiles disponibles, la secuencia se completa a la izquierda y se utiliza una máscara para identificar las posiciones históricas válidas. La construcción de un contexto válido requiere al menos un perfil anterior para cada candidato monitorizado.

El contexto histórico se construye para todas las clases de sitios web candidatos sin utilizar la etiqueta real de la consulta.

### 4.5 LTD-Macro: Puntuación longitudinal condicionada por candidato

LTD-Macro integra evidencia de clasificación derivada de las características agregadas de una traza individual con evidencia obtenida de su relación con los perfiles históricos de los sitios web.

Como se ilustra en la Figura 2, este componente comprende un clasificador basado en características agregadas y un mecanismo longitudinal de puntuación condicionada por candidato.

*[Insertar Figura 2 — Arquitectura LTD-Macro y puntuación longitudinal condicionada por candidato]*

#### 4.5.1 Clasificación mediante características agregadas

La primera rama realiza clasificación multiclase sobre la representación BASE-128 de la traza actual.

Se entrena un clasificador XGBoost utilizando características históricas agregadas del tráfico, después de aplicar imputación por mediana a cada característica (Chen y Guestrin, 2016). El clasificador aprende relaciones discriminativas entre las características agregadas y las clases de sitios web monitorizados.

Su salida, p_XGB(xᵢ), constituye una distribución de probabilidad sobre las clases monitorizadas.

Aunque este clasificador se entrena con datos históricos, su predicción no depende explícitamente de la secuencia de perfiles históricos asociada a cada candidato. En su lugar, proporciona evidencia de clasificación basada en las propiedades agregadas de la observación actual.

#### 4.5.2 Codificación longitudinal condicionada por candidato

La segunda rama introduce LTDPairScorer, un mecanismo neuronal de puntuación diseñado para evaluar la compatibilidad de una traza de consulta con las características históricas del tráfico de cada sitio web candidato.

A diferencia de un clasificador convencional, que transforma directamente una representación de la consulta en logits específicos de cada sitio, LTDPairScorer genera puntuaciones considerando conjuntamente la consulta y la representación histórica de cada candidato.

El vector BASE-128 estandarizado de la consulta se transforma en una representación latente de 64 dimensiones mediante un codificador compuesto por una proyección lineal, una activación no lineal, normalización y dropout.

De manera independiente, los perfiles históricos de cada candidato se proyectan de 128 a 64 dimensiones y se procesan mediante un codificador temporal compuesto por dos capas Transformer, cuatro cabezas de atención y una dimensión interna de 128.

La codificación posicional sinusoidal representa las posiciones ordinales de los perfiles históricos, mientras que una máscara distingue las observaciones reales de las posiciones de relleno. Los perfiles codificados se agregan mediante una media enmascarada para obtener una representación histórica de 64 dimensiones por candidato.

Sea qᵢ la consulta codificada y cᵢ,ₖ el contexto histórico codificado asociado al sitio candidato k.

El codificador temporal modela el orden de los perfiles históricos, en lugar de representar explícitamente el tiempo natural transcurrido entre observaciones.

#### 4.5.3 Puntuación de compatibilidad consulta–candidato

LTDPairScorer construye una representación conjunta para cada pareja consulta–candidato:

vᵢ,ₖ = [qᵢ ; cᵢ,ₖ ; |qᵢ − cᵢ,ₖ| ; qᵢ ⊙ cᵢ,ₖ].

La operación concatena cuatro vectores complementarios: la representación de la consulta, la representación histórica del candidato, sus diferencias absolutas elemento a elemento y sus productos elemento a elemento.

Cada vector contiene 64 dimensiones, dando lugar a una representación conjunta de 256 dimensiones.

Las representaciones originales conservan información de la consulta y de su contexto histórico, mientras que las diferencias absolutas y los productos proporcionan características explícitas de sus relaciones. Un perceptrón multicapa compartido, con una dimensión intermedia de 128, transforma la representación conjunta en una puntuación escalar de compatibilidad.

Se aplican los mismos parámetros de puntuación a todos los sitios web candidatos. No se introduce un embedding explícito de identidad del candidato.

Las K puntuaciones de compatibilidad constituyen los logits por clase. La aplicación de softmax entre candidatos produce una distribución de probabilidad condicionada por la consulta actual y la información histórica de referencia correspondiente.

La función de puntuación aprende qué relaciones entre el tráfico actual y las observaciones históricas resultan informativas para la clasificación. No impone una métrica de distancia predefinida ni pretende predecir la evolución futura del tráfico de los sitios web.

#### 4.5.4 Ensamble longitudinal

La rama longitudinal comprende tres instancias de LTDPairScorer entrenadas independientemente utilizando la misma arquitectura y configuración de entrenamiento, pero diferentes semillas aleatorias.

La predicción longitudinal final se obtiene mediante la media aritmética de sus distribuciones de probabilidad por clase:

p_LTD = (1/3) Σₛ p_LTD⁽ˢ⁾.

El ensamble busca reducir la dependencia respecto a una única realización del entrenamiento. No introduce observaciones históricas adicionales ni requiere adaptación al tráfico de evaluación.

#### 4.5.5 Integración de probabilidades Macro

El clasificador agregado y el ensamble longitudinal producen distribuciones de probabilidad sobre las mismas clases de sitios web monitorizados.

LTD-Macro integra ambas distribuciones mediante una fusión geométrica ponderada y normalizada. El clasificador agregado recibe un exponente de 0,625 y el ensamble longitudinal un exponente de 0,375.

La distribución resultante combina evidencia procedente de las características agregadas de la traza actual y de su compatibilidad con perfiles históricos del tráfico específicos de cada sitio web.

Los pesos de fusión se determinan empíricamente durante el desarrollo histórico, como se describe en la Sección 4.7.

### 4.6 LTD-Hybrid: Fusión a nivel de probabilidades

LTD-Hybrid integra las predicciones complementarias producidas por LTD-Micro y LTD-Macro.

Para dos distribuciones de probabilidad por clase a y b, definimos la fusión geométrica ponderada y normalizada como:

F_w(a, b)ₖ = aₖ^(1−w) bₖ^w / Σⱼ[aⱼ^(1−w) bⱼ^w],

donde w ∈ [0,1] determina la ponderación de la segunda distribución.

Las dos etapas sucesivas de fusión se expresan como:

p_Macro = F₀.₃₇₅(p_XGB, p_LTD),

p_Hybrid = F₀.₅₅(p_Micro, p_Macro).

En la implementación, la operación se calcula en el dominio logarítmico, limitando los valores extremos de probabilidad para garantizar estabilidad numérica, seguida de normalización mediante softmax.

A diferencia de la fusión a nivel de características, esta operación conserva los mecanismos de clasificación independientes de las ramas constituyentes e integra sus predicciones sobre un espacio común de etiquetas de sitios web.

El sitio web predicho corresponde al candidato con la mayor probabilidad fusionada. La distribución completa también proporciona un ordenamiento de los sitios web monitorizados.

LTD-Hybrid no introduce una red de clasificación entrenable adicional. Sus predicciones se obtienen mediante la integración de las distribuciones de probabilidad de las ramas previamente entrenadas.

### 4.7 Entrenamiento y selección de configuraciones

Los componentes entrenables se ajustan independientemente utilizando observaciones históricas etiquetadas. LTD-Micro y LTDPairScorer se optimizan mediante funciones objetivo de entropía cruzada multiclase supervisada, aplicando suavizado de etiquetas en LTD-Micro. La rama de clasificación agregada se ajusta independientemente mediante su función objetivo de boosting multiclase.

Durante el entrenamiento longitudinal, cada consulta elegible se asocia a contextos específicos de los candidatos que contienen únicamente perfiles adquiridos estrictamente antes de su fecha de adquisición. Las consultas para las cuales no pueden construirse los contextos históricos requeridos se excluyen del entrenamiento longitudinal.

La selección de configuraciones se realiza dentro del corpus histórico de desarrollo utilizando particiones cronológicas. En la primera partición, los modelos se entrenan con las observaciones más antiguas y se evalúan sobre el periodo de desarrollo posterior. La segunda utiliza los dos primeros periodos de desarrollo para el entrenamiento y el último periodo para la evaluación.

Estas particiones permiten el desarrollo y la selección de configuraciones, en lugar de proporcionar estimaciones finales independientes de generalización.

La representación BASE-128 se selecciona mediante el procedimiento de análisis de características y validación temporal descrito en la Sección 4.2.

El peso de fusión Macro se selecciona evaluando 41 valores candidatos desde 0 hasta 1, con incrementos de 0,025. La selección prioriza Macro-F1 en la primera partición cronológica de desarrollo, seguido de Accuracy y una preferencia por pesos menores en caso de empate. El peso longitudinal resultante de 0,375 se evalúa posteriormente en la segunda partición de desarrollo.

Manteniendo fijo el peso de fusión, se evalúan contextos históricos de uno, tres, cinco y siete perfiles diarios observados. Se selecciona un contexto de cinco perfiles según el rendimiento de Macro fusionado en la primera partición y se examina posteriormente en la segunda.

El peso de fusión Hybrid se selecciona independientemente utilizando la misma búsqueda de 41 valores. El peso Macro resultante de 0,55 se conserva después de la evaluación durante el desarrollo histórico.

Los experimentos adicionales de desarrollo examinan representaciones alternativas del contexto y estrategias de fusión. La arquitectura definitiva conserva la codificación temporal ordinal y la fusión fija a nivel de probabilidades.

Una vez seleccionadas las configuraciones, los componentes entrenables se ajustan utilizando el corpus histórico permitido correspondiente. Dos configuraciones de entrenamiento histórico independientes utilizan el corpus histórico de desarrollo y el corpus histórico completo, respectivamente, conservando la arquitectura y los hiperparámetros seleccionados.

Durante la evaluación, los parámetros aprendidos, las transformaciones de preprocesamiento y el banco de referencia histórico subyacente permanecen invariables. Ninguna observación perteneciente a la cohorte evaluada se incorpora al entrenamiento, la construcción del banco histórico o la selección de configuraciones.

La organización cronológica de los datasets y sus respectivos roles experimentales se presenta en la Sección 5. La Sección 6 desarrolla las configuraciones de entrenamiento y los procedimientos de evaluación comparativa.

---

# References and evidence register

- Vaswani et al. (2017). Attention Is All You Need. NeurIPS. https://arxiv.org/abs/1706.03762
- Chen, T., Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. KDD. https://doi.org/10.1145/2939672.2939785
- configs/models/MICRO-FINAL.yaml
- configs/models/MACRO-LTD-FINAL.yaml
- configs/models/LTD-HYBRID-FINAL.yaml
- configs/features/MACRO-V2-BASE-128.txt
- src/data/01_preprocesamiento.py
- src/features/macro_v2/06C_daily_base_profiles.py
- src/features/macro_v2/07A_candidate_conditioned_temporal_encoder.py
- src/models/micro/08B_clean_temporal_micro_baseline.py
- src/models/final/09A_refit_final_dev_models.py
- src/models/final/09B_evaluate_internal_test.py
- src/models/final/10A_refit_full_historical.py
- docs/evidence/MACRO-V2-HIST/06A_manifest_representatives_pareto.json
- docs/evidence/MACRO-V2-HIST/06B_R1_manifest_dev_model_selection.json
- docs/evidence/MACRO-V2-HIST/06B_R1_subset_summary.csv
- docs/evidence/MACRO-V2-HIST/06C_manifest_daily_base_profiles.json
- docs/evidence/MACRO-V2-HIST/07B_02_manifest_geometric_fusion.json
- docs/evidence/MACRO-V2-HIST/07D_01_manifest_context_ablation.json
- docs/evidence/LTD-HYBRID-DEV/08D_manifest.json

Editorial lock preserves the approved wording and figure insertion markers. Mathematical typography and bibliography normalization are deferred to final manuscript integration. Didactic diagrams and study exercises are not part of the article. Full feature provenance and independent checkpoint verification remain pending.
