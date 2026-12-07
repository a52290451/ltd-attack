<!-- LTD-ATTACK | Section 3 | APPROVED / EDITORIALLY LOCKED | 2026-12-07. English master and Spanish review translation. Editorial approval, not independent binary or operational audit. -->
# 3. Problem Setting and Threat Model

We formulate website fingerprinting (WF) as a classification problem in which an observer attempts to infer the website associated with an encrypted traffic trace. We extend this formulation by considering historical website observations as an additional source of information and examining their utility under temporal distribution shift.

## 3.1 Threat Model

We consider a local passive adversary capable of observing encrypted traffic associated with a Tor client, but not its plaintext contents. This assumption follows the conventional network-based WF setting (Wang et al., 2014; Bhat et al., 2019). Observable information includes traffic direction, packet size, timing, and the acquisition date. The adversary seeks to infer the website associated with a query trace using observable metadata and previously collected reference information. We do not assume access to the true website label of the query, decrypted payloads, or active manipulation of communications.

We consider a closed-world scenario: the visited website belongs to a predefined set of monitored website classes. Individual traffic traces are assumed to have already been delimited. Identifying visit boundaries in continuous traffic, separating concurrent browsing activities, and detecting unknown websites are outside the scope of this investigation.

## 3.2 Problem Formulation

Let $\mathcal{Y}=\{1,\ldots,K\}$ denote the monitored website classes. In our benchmark, $K=65$. Each observation is represented as $(x_i,y_i,d_i)$, where $x_i$ is the observed traffic trace, $y_i\in\mathcal{Y}$ is its reference label, and $d_i$ is its acquisition date. The label is available for supervised development and evaluation, but not for prediction of the query class.

A conventional classifier estimates a class-probability distribution $p_\theta(y\mid x_i)$, where $\theta$ denotes learned parameters, and predicts

$$\hat y_i=\arg\max_{k\in\mathcal{Y}}p_\theta(y=k\mid x_i).$$

We introduce a historical reference bank $\mathcal{H}^{(r)}$, where $r$ identifies the historical development or full historical refit configuration. Let $\mathcal{H}^{(r)}_{<d_i}$ denote the admissible portion of that bank for query date $d_i$. The generalized decision rule is

$$\hat y_i=\arg\max_{k\in\mathcal{Y}}f_{\theta^{(r)}}(x_i,\mathcal{H}^{(r)}_{<d_i})_k.$$

Here $f$ denotes the model output over monitored classes. Historical information is an additional conditioning source, not a replacement for the information contained in the current trace. The specific representations and probability integration are described in Section 4.

## 3.3 Historical Information and Availability Assumptions

We assume that a labeled historical reference corpus is available prior to classification. This corpus provides information about previously observed traffic characteristics associated with the monitored websites. For a query acquired on date $d_i$, admissible historical context consists only of reference profiles whose acquisition dates $d_h$ satisfy $d_h<d_i$ and which belong to the bank permitted by configuration $r$.

Historical context is associated with candidate website classes, rather than selected using the true label of the query. The query label is therefore not needed to determine which reference information is considered during classification.

During each evaluation, model parameters and the underlying historical reference bank remain unchanged; admissible context is selected from this fixed bank according to the query date. In the primary same-checkpoint comparison, neither the internal nor future evaluation observations update the development configuration. The separate full historical refit incorporates the internal evaluation period into its historical training and reference corpus before evaluation on the future cohort. No future-cohort observations update either configuration. Section 5 specifies these distinct chronological roles.

The availability of a labeled historical reference corpus is an explicit assumption of the framework. Its acquisition cost, maintenance requirements, and availability under operational adversarial conditions are not established by classification performance alone.

## 3.4 Temporal Distribution Shift and Generalization

Website content, browser implementations, resource-loading behavior, and network conditions may evolve over time, altering the observable characteristics of traffic associated with monitored websites.

Let $P_t(X,Y)$ denote the joint distribution of traffic observations and website labels in period $t$. Temporal distribution shift refers to changes in these distributions across periods. The factorization

$$P_t(X,Y)=P_t(Y\mid X)P_t(X)$$

distinguishes changes in the input marginal from changes in the conditional relationship between observations and labels. These changes may coexist. Temporal performance deterioration alone is not sufficient evidence of a particular mechanism of concept drift (Gama et al., 2014).

Our objective is to investigate temporal generalization: the ability of models developed using historical observations to retain discriminative performance on subsequently acquired traffic. We examine whether historical website information retains complementary discriminative value under these conditions, without adaptation to the cohort being evaluated.

## 3.5 Experimental Scope

Our retrospective closed-world benchmark comprises 65 monitored website classes shared across the evaluated cohorts. The construction of this set may have been influenced by website availability in the later collection period. Consequently, the evaluation should not be interpreted as a prospectively blind assessment.

The investigation does not establish open-world detection capability, performance against specific WF defenses, or effectiveness under unrestricted browsing conditions. It also does not establish the operational availability of the assumed historical reference bank. Our objective is to characterize the contribution of complementary traffic representations under explicitly defined observation, class, and historical-information assumptions.

---

# Traducción española para revisión

## 3. Planteamiento del problema y modelo de amenaza

Formulamos el fingerprinting de sitios web (WF) como un problema de clasificación en el que un observador intenta inferir el sitio asociado a una traza de tráfico cifrado. Ampliamos esta formulación considerando las observaciones históricas como fuente adicional de información y examinando su utilidad ante cambios temporales en la distribución.

### 3.1 Modelo de amenaza

Consideramos un adversario local y pasivo capaz de observar tráfico cifrado asociado a un cliente Tor, pero no su contenido en texto claro. Este supuesto sigue el escenario convencional de WF basado en tráfico de red (Wang et al., 2014; Bhat et al., 2019). La información observable comprende dirección, tamaño y temporización de paquetes y fecha de adquisición. El adversario busca inferir el sitio asociado a una traza de consulta utilizando metadatos observables e información de referencia recopilada previamente. No asumimos acceso a la etiqueta real de la consulta, contenido descifrado ni manipulación activa de las comunicaciones.

Consideramos un escenario de mundo cerrado: el sitio visitado pertenece a un conjunto predefinido de clases monitorizadas. Se supone que las trazas individuales ya están delimitadas. La identificación de límites de visitas en tráfico continuo, la separación de actividades concurrentes y la detección de sitios desconocidos quedan fuera del alcance.

### 3.2 Formulación del problema

Sea $\mathcal{Y}=\{1,\ldots,K\}$ el conjunto de clases monitorizadas. En nuestro benchmark, $K=65$. Cada observación se representa mediante $(x_i,y_i,d_i)$, donde $x_i$ es la traza observada, $y_i\in\mathcal{Y}$ su etiqueta de referencia y $d_i$ su fecha de adquisición. La etiqueta está disponible para el desarrollo supervisado y la evaluación, pero no para predecir la clase de la consulta.

Un clasificador convencional estima la distribución de probabilidad por clase $p_\theta(y\mid x_i)$, donde $\theta$ representa los parámetros aprendidos, y predice

$$\hat y_i=\arg\max_{k\in\mathcal{Y}}p_\theta(y=k\mid x_i).$$

Introducimos un banco de referencia histórico $\mathcal{H}^{(r)}$, donde $r$ identifica la configuración de desarrollo histórico o de reentrenamiento histórico completo. Sea $\mathcal{H}^{(r)}_{<d_i}$ la parte admisible de dicho banco para la fecha de consulta $d_i$. La regla de decisión generalizada es

$$\hat y_i=\arg\max_{k\in\mathcal{Y}}f_{\theta^{(r)}}(x_i,\mathcal{H}^{(r)}_{<d_i})_k.$$

Aquí $f$ denota la salida del modelo sobre las clases monitorizadas. La información histórica es una fuente adicional de condicionamiento, no un sustituto de la información de la traza actual. Las representaciones específicas y la integración de probabilidades se describen en la Sección 4.

### 3.3 Información histórica y supuestos de disponibilidad

Asumimos que existe un corpus histórico de referencia etiquetado antes de la clasificación. Este corpus proporciona información sobre características del tráfico previamente observadas y asociadas a los sitios monitorizados. Para una consulta adquirida en la fecha $d_i$, el contexto admisible comprende únicamente perfiles de referencia cuyas fechas de adquisición $d_h$ satisfacen $d_h<d_i$ y que pertenecen al banco permitido por la configuración $r$.

El contexto histórico se asocia a las clases candidatas, no se selecciona utilizando la etiqueta real de la consulta. Por tanto, no es necesario conocer dicha etiqueta para determinar la información de referencia considerada durante la clasificación.

Durante cada evaluación, los parámetros del modelo y el banco de referencia subyacente permanecen invariables; el contexto admisible se selecciona de dicho banco fijo según la fecha de la consulta. En la comparación principal con los mismos modelos entrenados, ni las observaciones internas ni las futuras actualizan la configuración de desarrollo. El reentrenamiento histórico completo, realizado por separado, incorpora el periodo de evaluación interna a su corpus histórico de entrenamiento y referencia antes de la evaluación futura. Ninguna observación de la cohorte futura actualiza las dos configuraciones. La Sección 5 especifica estos roles cronológicos diferenciados.

La disponibilidad de un corpus histórico de referencia etiquetado constituye un supuesto explícito. Su coste de adquisición, mantenimiento y disponibilidad operacional bajo condiciones adversariales no quedan establecidos únicamente por el rendimiento de clasificación.

### 3.4 Cambios temporales en la distribución y generalización

El contenido de los sitios, las implementaciones de los navegadores, la carga de recursos y las condiciones de red pueden evolucionar, alterando las características observables del tráfico asociado a los sitios monitorizados.

Sea $P_t(X,Y)$ la distribución conjunta de observaciones de tráfico y etiquetas de sitios en el periodo $t$. El cambio temporal en la distribución se refiere a cambios en estas distribuciones entre periodos. La factorización

$$P_t(X,Y)=P_t(Y\mid X)P_t(X)$$

distingue cambios en la distribución marginal de entrada de cambios en la relación condicional entre observaciones y etiquetas. Ambos pueden coexistir. El deterioro temporal del rendimiento por sí solo no constituye evidencia suficiente de un mecanismo específico de concept drift (Gama et al., 2014).

Nuestro objetivo es investigar la generalización temporal: la capacidad de los modelos desarrollados con observaciones históricas para conservar rendimiento discriminativo sobre tráfico adquirido posteriormente. Examinamos si la información histórica conserva valor discriminativo complementario bajo estas condiciones, sin adaptación a la cohorte evaluada.

### 3.5 Alcance experimental

Nuestro benchmark retrospectivo de mundo cerrado comprende 65 clases monitorizadas compartidas entre las cohortes evaluadas. La construcción del conjunto pudo estar condicionada por la disponibilidad de los sitios durante el periodo posterior. Por tanto, no debe interpretarse como evaluación prospectiva ciega.

La investigación no establece capacidad de detección en mundo abierto, rendimiento frente a defensas específicas de WF ni efectividad en navegación no restringida. Tampoco establece la disponibilidad operacional del banco de referencia asumido. Nuestro objetivo consiste en caracterizar la contribución de representaciones complementarias bajo supuestos explícitos de observación, clases e información histórica.

---

# Editorial audit and references

- Wang et al. (2014), Effective Attacks and Provable Defenses for Website Fingerprinting, USENIX Security: https://www.usenix.org/conference/usenixsecurity14/technical-sessions/presentation/wang_tao
- Bhat et al. (2019), Var-CNN, PoPETs: https://doi.org/10.2478/popets-2019-0070
- Gama et al. (2014), A Survey on Concept Drift Adaptation: https://doi.org/10.1145/2523813
- Reconciled with approved introductions A/B, approved Section 2, architecture audit, 09A/09B manifests and 10B future manifest. The same-checkpoint and full historical refit histories are explicitly distinguished. No claim of independent binary or prospective validation.