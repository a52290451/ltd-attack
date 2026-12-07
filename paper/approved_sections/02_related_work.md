<!-- LTD-ATTACK | Section 2 | APPROVED / EDITORIALLY LOCKED | 2026-12-07. Researcher approved structure and delegated final refinements. English master and Spanish review translation. Narrative literature review, not systematic review. -->
# 2. Related Work

Research on website fingerprinting (WF) encompasses traffic representation, classification, experimental validity, and generalization under changing acquisition conditions. We organize the literature around these developments, emphasizing temporal generalization and the role of historical traffic observations.

## 2.1 Evolution of Website Fingerprinting Attacks

Early studies established that encrypted traffic can disclose information about visited websites (Hintz, 2003, PET 2002; Herrmann et al., 2009). Classical approaches relied on engineered descriptors of traffic direction, volume, ordering, and burst structure. Wang et al. (2014) investigated nearest-neighbor classification, while Panchenko et al. (2016) introduced CUMUL, based on cumulative traffic characteristics. Hayes and Danezis (2016) proposed k-fingerprinting, combining tree-based learning with similarity-based decisions. These studies established the discriminative value of traffic metadata without requiring access to communication contents. However, the utility of such representations depends on their relevance to the conditions under which subsequent traffic is observed.

## 2.2 Deep Learning and Traffic Representations

Deep learning shifted WF toward automated representation learning. Rimmer et al. (2018) systematically examined neural approaches to feature extraction, and Deep Fingerprinting (DF) demonstrated the effectiveness of convolutional classification of Tor traces (Sirinam et al., 2018). Var-CNN investigated data-efficient learning using complementary representations (Bhat et al., 2019). Oh et al. (2019) also examined learned low-dimensional traffic representations and site-level characteristics associated with fingerprintability.

Temporal information has received particular attention. Tik-Tok investigates the discriminative utility of packet timing (Rahman et al., 2020); WF-Transformer learns temporal dependencies within traffic traces (Zhou et al., 2024); and WFCAT uses timing distributions and channel-wise attention (Gong et al., 2026). These methods principally model the characteristics of individual visits. This form of temporal modeling should be distinguished from explicit modeling of historical observations across visits.

## 2.3 Realistic Evaluation and Generalization

Juarez et al. (2014) critically evaluated assumptions underlying WF experiments, and Wang and Goldberg (2016) studied practical constraints on traffic acquisition, segmentation, and the availability of current reference data. Cherubin et al. (2022) evaluated WF using genuine Tor traffic in an open-world setting, while Jansen et al. (2024) investigated how observation and acquisition conditions affect estimates of real-world fingerprintability.

Complementary methodological developments seek to improve representation transferability. Triplet Fingerprinting addresses limited labeled data through metric learning (Sirinam et al., 2019). NetCLR combines augmentation and self-supervised learning to generalize across acquisition conditions (Bahramali et al., 2023). Swallow addresses transfer robustness through consistent feature learning (Shen et al., 2025), while RoFiRe investigates augmentation and normalization for real-world Tor traffic (Jeon et al., 2026). TraVerse extends this direction through language-model-based representation learning under dynamic traffic conditions (Zhao et al., 2026). The latter is discussed as related literature, not an experimentally evaluated comparator.

These studies show why performance within a controlled benchmark must be distinguished from generalization under changes in the conditions represented by the training and evaluation data.

## 2.4 Concept Drift and Temporal Distribution Shift

Website content, browser implementations, resource-loading behavior, and network conditions may change over time, altering the observable characteristics of a website visit. In machine learning, changes in the input distribution need not imply changes in the conditional relationship between inputs and class labels (Gama et al., 2014). We therefore distinguish observed temporal performance deterioration from a demonstrated causal mechanism of concept drift.

Shusterman et al. (2026) quantify temporal deterioration in network-based and cache-based WF and investigate adaptation using recent observations. Yi et al. (2026) propose Aion, combining self-training with limited labeled target-domain supervision to address traffic drift. Yuan et al. (2026) investigate feature resilience in Tor hidden-service fingerprinting, a related but distinct scenario. Recent preliminary work also examines drift-resistant time-series representations using longitudinally collected traces (Cui et al., 2026, NDSS poster).

Taken together, these directions address the changing conditions of WF through representation robustness, feature stability, or adaptation to newer traffic. Their experimental settings and access assumptions differ, preventing direct comparison of reported performance across publications.

## 2.5 Longitudinal Perspectives in Website Fingerprinting

Historical observations are already central to WF as labeled training examples or reference instances. NetCLR explicitly motivates augmentation from a longitudinal perspective, exposing models to a broader range of possible acquisition conditions (Bahramali et al., 2023). Earlier work on fingerprintability also establishes the relevance of characteristics at the website level (Oh et al., 2019).

A useful distinction is between learning a representation that transfers across conditions and representing the chronological organization of previous observations as an explicit source of context. Within-visit representations characterize an individual trace; across-visit representations describe historical observations of the same website. The latter can complement information derived from the current trace, but its discriminative value may diminish as traffic evolves. Whether such context remains useful without access to updated evaluation data is an empirical question.

## 2.6 Research Positioning

LTD-Attack investigates the integration of within-visit representations with candidate-specific longitudinal context derived from previously collected traffic. The contribution examined here is not the first use of historical traffic or temporal modeling in WF, but the explicit role of site-specific, chronologically organized historical information in a complementary classification framework.

In contrast to methods whose evaluation relies on adaptation using target-period observations, our chronological protocol assesses generalization without updating model parameters or historical profiles using the evaluation cohorts. This comparison concerns experimental assumptions, not a claim of superiority over adaptive approaches. We examine the contribution of longitudinal context alongside conventional traffic representations and assess its benefits and limitations through comparative and component-level analyses.

---

# Traducción española para revisión

## 2. Estado del arte

La investigación sobre fingerprinting de sitios web (WF) abarca la representación del tráfico, la clasificación, la validez experimental y la generalización ante cambios en las condiciones de adquisición. Organizamos la literatura en torno a estos desarrollos, con énfasis en la generalización temporal y el papel de las observaciones históricas del tráfico.

### 2.1 Evolución de los ataques de website fingerprinting

Los primeros estudios establecieron que el tráfico cifrado puede revelar información sobre los sitios visitados (Hintz, 2003, PET 2002; Herrmann et al., 2009). Los enfoques clásicos se basaron en descriptores diseñados manualmente de la dirección, el volumen, el orden y la estructura de las ráfagas. Wang et al. (2014) investigaron la clasificación por vecinos más próximos, mientras que Panchenko et al. (2016) introdujeron CUMUL, basado en características acumulativas del tráfico. Hayes y Danezis (2016) propusieron k-fingerprinting, combinando aprendizaje basado en árboles y decisiones por similitud. Estos estudios establecieron el valor discriminativo de los metadatos del tráfico sin acceder al contenido de las comunicaciones. Sin embargo, la utilidad de tales representaciones depende de su relevancia para las condiciones en las que se observa el tráfico posterior.

### 2.2 Aprendizaje profundo y representaciones del tráfico

El aprendizaje profundo orientó el WF hacia el aprendizaje automático de representaciones. Rimmer et al. (2018) examinaron sistemáticamente enfoques neuronales de extracción de características, y Deep Fingerprinting (DF) demostró la efectividad de la clasificación convolucional de trazas Tor (Sirinam et al., 2018). Var-CNN investigó el aprendizaje eficiente en datos mediante representaciones complementarias (Bhat et al., 2019). Oh et al. (2019) también examinaron representaciones aprendidas de baja dimensionalidad y características de los sitios asociadas a su susceptibilidad al fingerprinting.

La información temporal ha recibido especial atención. Tik-Tok investiga la utilidad discriminativa de la temporización de paquetes (Rahman et al., 2020); WF-Transformer aprende dependencias temporales dentro de las trazas (Zhou et al., 2024); y WFCAT utiliza distribuciones temporales y atención por canales (Gong et al., 2026). Estos métodos modelan principalmente las características de visitas individuales. Esta forma de modelado temporal debe distinguirse del modelado explícito de observaciones históricas entre visitas.

### 2.3 Evaluación realista y generalización

Juarez et al. (2014) evaluaron críticamente los supuestos de los experimentos de WF, y Wang y Goldberg (2016) estudiaron las restricciones prácticas de la adquisición, segmentación y disponibilidad de datos de referencia actualizados. Cherubin et al. (2022) evaluaron WF utilizando tráfico genuino de Tor en mundo abierto, mientras que Jansen et al. (2024) investigaron cómo las condiciones de observación y adquisición afectan las estimaciones de susceptibilidad al fingerprinting en condiciones reales.

Otros desarrollos metodológicos buscan mejorar la transferibilidad de las representaciones. Triplet Fingerprinting aborda la disponibilidad limitada de datos etiquetados mediante aprendizaje métrico (Sirinam et al., 2019). NetCLR combina aumentación de datos y aprendizaje autosupervisado para generalizar entre condiciones de adquisición (Bahramali et al., 2023). Swallow aborda la robustez en transferencia mediante aprendizaje de características consistentes (Shen et al., 2025), mientras que RoFiRe investiga la aumentación y normalización del tráfico Tor en condiciones reales (Jeon et al., 2026). TraVerse amplía esta dirección mediante aprendizaje de representaciones basado en modelos de lenguaje bajo condiciones dinámicas del tráfico (Zhao et al., 2026). Este último se discute como trabajo relacionado, no como comparador evaluado experimentalmente.

Estos estudios muestran por qué debe distinguirse el rendimiento dentro de un benchmark controlado de la generalización ante cambios en las condiciones representadas por los datos de entrenamiento y evaluación.

### 2.4 Concept drift y cambios temporales en la distribución

El contenido de los sitios web, las implementaciones de los navegadores, el comportamiento de carga de recursos y las condiciones de red pueden cambiar a lo largo del tiempo, alterando las características observables de una visita. En aprendizaje automático, los cambios en la distribución de las entradas no implican necesariamente cambios en la relación condicional entre entradas y etiquetas de clase (Gama et al., 2014). Por tanto, distinguimos el deterioro temporal observado del rendimiento de un mecanismo causal demostrado de concept drift.

Shusterman et al. (2026) cuantifican el deterioro temporal del WF basado en tráfico de red y en caché, e investigan la adaptación utilizando observaciones recientes. Yi et al. (2026) proponen Aion, que combina autoentrenamiento con supervisión limitada mediante datos etiquetados del dominio objetivo para abordar cambios en el tráfico. Yuan et al. (2026) investigan la resiliencia de características en fingerprinting de servicios onion de Tor, un escenario relacionado pero distinto. Trabajos preliminares recientes también examinan representaciones de series temporales resistentes al deterioro mediante trazas recopiladas longitudinalmente (Cui et al., 2026, póster NDSS).

En conjunto, estas direcciones abordan las condiciones cambiantes del WF mediante robustez de las representaciones, estabilidad de características o adaptación a tráfico más reciente. Sus escenarios experimentales y supuestos de acceso difieren, lo que impide comparar directamente el rendimiento publicado entre trabajos.

### 2.5 Perspectivas longitudinales en website fingerprinting

Las observaciones históricas ya son fundamentales para el WF como ejemplos etiquetados de entrenamiento o instancias de referencia. NetCLR motiva explícitamente la aumentación desde una perspectiva longitudinal, exponiendo los modelos a una mayor variedad de posibles condiciones de adquisición (Bahramali et al., 2023). Trabajos anteriores sobre la susceptibilidad al fingerprinting también establecen la relevancia de características propias de los sitios (Oh et al., 2019).

Una distinción útil es la que existe entre aprender una representación transferible entre condiciones y representar la organización cronológica de las observaciones previas como una fuente explícita de contexto. Las representaciones dentro de una visita caracterizan una traza individual; las representaciones entre visitas describen observaciones históricas del mismo sitio. Esta última perspectiva puede complementar la información de la traza actual, pero su valor discriminativo puede disminuir conforme evoluciona el tráfico. Determinar si dicho contexto conserva utilidad sin acceso a datos de evaluación actualizados es una cuestión empírica.

### 2.6 Posicionamiento de la investigación

LTD-Attack investiga la integración de representaciones de visitas individuales con contexto longitudinal específico de cada sitio candidato derivado de tráfico previamente recopilado. La contribución que se examina no es el primer uso de tráfico histórico ni de modelado temporal en WF, sino el papel explícito de información histórica específica por sitio y organizada cronológicamente en un marco de clasificación complementario.

A diferencia de los métodos cuya evaluación depende de la adaptación mediante observaciones del periodo objetivo, nuestro protocolo cronológico analiza la generalización sin actualizar los parámetros ni los perfiles históricos utilizando las cohortes de evaluación. Esta comparación concierne a los supuestos experimentales, no a una afirmación de superioridad frente a los enfoques adaptativos. Examinamos la contribución del contexto longitudinal junto con las representaciones convencionales del tráfico y evaluamos sus beneficios y limitaciones mediante análisis comparativos y de componentes.

---

# Reference register — Section 2

Stable identifiers and authoritative records checked 2026-12-07. Conference year vs publication year standardized for Hintz (PET 2002 proceedings, Springer 2003); the locked introduction B retains its original provisional author-year citation until bibliography harmonization. Records below include title, author citation, venue/year and DOI or stable URL. Full-text availability varies. This is a narrative review, not an exhaustive systematic novelty certificate.

- Hintz, A. (2003). Fingerprinting Websites Using Traffic Analysis. PET 2002 revised papers, Springer, pp. 171–178. https://doi.org/10.1007/3-540-36467-6_13
- Herrmann, D., Wendolsky, R., Federrath, H. (2009). Website Fingerprinting: Attacking Popular Privacy Enhancing Technologies with the Multinomial Naïve-Bayes Classifier. CCSW. https://doi.org/10.1145/1655008.1655013
- Wang, T., Cai, X., Nithyanand, R., Johnson, R., Goldberg, I. (2014). Effective Attacks and Provable Defenses for Website Fingerprinting. USENIX Security. https://www.usenix.org/conference/usenixsecurity14/technical-sessions/presentation/wang_tao
- Panchenko et al. (2016). Website Fingerprinting at Internet Scale. NDSS. https://doi.org/10.14722/ndss.2016.23477
- Hayes, J., Danezis, G. (2016). k-fingerprinting: A Robust Scalable Website Fingerprinting Technique. USENIX Security. https://www.usenix.org/conference/usenixsecurity16/technical-sessions/presentation/hayes
- Rimmer, V., Preuveneers, D., Juarez, M., van Goethem, T., Joosen, W. (2018). Automated Website Fingerprinting through Deep Learning. NDSS. https://dblp.org/rec/conf/ndss/RimmerPJGJ18
- Sirinam, P., Imani, M., Juarez, M., Wright, M. (2018). Deep Fingerprinting: Undermining Website Fingerprinting Defenses with Deep Learning. CCS. https://doi.org/10.1145/3243734.3243768
- Bhat, S., Lu, D., Kwon, A., Devadas, S. (2019). Var-CNN: A Data-Efficient Website Fingerprinting Attack Based on Deep Learning. PoPETs 2019(4), 292–310. https://doi.org/10.2478/popets-2019-0070
- Oh, S. E., Sunkam, S., Hopper, N. (2019). p1-FP: Extraction, Classification, and Prediction of Website Fingerprints with Deep Learning. PoPETs 2019(3), 191–209. https://doi.org/10.2478/popets-2019-0043
- Rahman, M. S., Sirinam, P., Mathews, N., Gangadhara, K. G., Wright, M. (2020). Tik-Tok: The Utility of Packet Timing in Website Fingerprinting Attacks. PoPETs. https://doi.org/10.2478/popets-2020-0043
- Zhou, Q., Wang, L., Zhu, H., Lu, T., Sheng, V. S. (2024). WF-Transformer: Learning Temporal Features for Accurate Anonymous Traffic Identification by Using Transformer Networks. IEEE TIFS 19. https://doi.org/10.1109/TIFS.2023.3318966
- Gong et al. (2026). WFCAT: Augmenting Website Fingerprinting With Channel-Wise Attention on Timing Features. IEEE TDSC 23(1), 149–163 (online 2025). https://doi.org/10.1109/TDSC.2025.3605197
- Juarez, M., Afroz, S., Acar, G., Diaz, C., Greenstadt, R. (2014). A Critical Evaluation of Website Fingerprinting Attacks. CCS. https://doi.org/10.1145/2660267.2660368
- Wang, T., Goldberg, I. (2016). On Realistically Attacking Tor with Website Fingerprinting. PoPETs. https://doi.org/10.1515/popets-2016-0027
- Cherubin, G., Jansen, R., Troncoso, C. (2022). Online Website Fingerprinting: Evaluating Website Fingerprinting Attacks on Tor in the Real World. USENIX Security. https://www.usenix.org/conference/usenixsecurity22/presentation/cherubin
- Jansen, R., Wails, R., Johnson, A. (2024). Repositioning Real-World Website Fingerprinting on Tor. WPES. https://doi.org/10.1145/3689943.3695047
- Sirinam, P., Mathews, N., Rahman, M. S., Wright, M. (2019). Triplet Fingerprinting: More Practical and Portable Website Fingerprinting with N-shot Learning. CCS. https://dblp.org/rec/conf/ccs/SirinamMR019
- Bahramali, A., Bozorgi, A., Houmansadr, A. (2023). Realistic Website Fingerprinting By Augmenting Network Traces. CCS. https://doi.org/10.1145/3576915.3616639
- Shen, M., Wu, J., Ai, J., Li, Q., Ren, C., Xu, K., Zhu, L. (2025). Swallow: A Transfer-Robust Website Fingerprinting Attack via Consistent Feature Learning. CCS. https://doi.org/10.1145/3719027.3744795
- Jeon, H., Kim, S., Mathews, N., Kang, H., Oh, S. E. (2026). RoFiRe: Robust Website Fingerprinting on Real-World Tor Traffic via Improved Augmentation and Normalization. WWW, 3335–3346. Official program: https://www2026.thewebconf.org/program/full-schedule.html ; bibliographic index: https://dblp.org/db/conf/www/www2026.html (DOI not independently resolved in this pass).
- Zhao, X., Deng, X., Cui, T., Zhang, Y., Xu, K., Li, Q. (2026). Robust LLM-Based Website Fingerprinting under Dynamic Real-World Conditions. WWW, 2800–2811. https://doi.org/10.1145/3774904.3792288
- Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., Bouchachia, A. (2014). A Survey on Concept Drift Adaptation. ACM Computing Surveys 46(4), article 44. https://doi.org/10.1145/2523813
- Shusterman, A., David, R., Oren, Y. (2026). Understanding and Addressing Concept Drift in Website Fingerprinting. Computer Networks 275, 111811. https://doi.org/10.1016/j.comnet.2025.111811
- Yi, Z., Li, T., Zhang, J., Meng, Y., Luo, X. (2026). Drift-Aware Adaptive Website Fingerprinting. IEEE TDSC. https://doi.org/10.1109/TDSC.2026.3723526
- Yuan, X., Yi, Z., Zhang, J., Zhang, H. (2026). On the Resilience of Traffic Features under Concept Drift in Hidden Service Fingerprinting. CMC 88(3). https://doi.org/10.32604/cmc.2026.072275
- Cui, Y., Wei, K., Shen, K., Wang, G. (2026). Poster: Towards Model Drift Resistant Website Fingerprinting with Time-Series LLMs. NDSS poster (preliminary, not a full paper). https://www.ndss-symposium.org/wp-content/uploads/ndss26-poster-18.pdf

## Editorial audit
- Preserve the seven experimental baselines and six approved tables; no new experiments or comparisons implied.
- Metadata for the classical works and core baseline publications reconciled with official records and earlier repository audit; not every full text was independently accessible. Complete BibTeX metadata (including RoFiRe DOI and abbreviated author lists) to be normalized before submission.
- Historical context is an explicit access assumption; do not claim prospective or causal drift validation.
- Literature search targeted website fingerprinting, longitudinal context, concept drift, and recent adaptation; absence of a close prior method in this search is not proof of novelty.
