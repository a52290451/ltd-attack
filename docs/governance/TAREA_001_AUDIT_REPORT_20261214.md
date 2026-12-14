# Tarea 001 — Informe de Auditoría Integral y Toma de Control (2026-12-14)

- **Repositorio:** `https://github.com/a52290451/ltd-attack`
- **Rama activa auditada:** `feature/macro-v2-historical-only` (`aeff02f9d6d73e7289e8affb62e69446bbece093`, 698 commits, 806 archivos)
- **Alcance:** Auditoría integral de solo lectura del repositorio Git, manuscrito Word, tablas/figuras, suite de pruebas locales, servidores remotos **Zeus** y **Perseo** (SSH solo lectura) y archivo maestro de **Figma**.

## 1. Resumen ejecutivo
LTD-Attack cuenta con un cierre experimental retrospectivo sólido (91,146 trazas Tor, 65 sitios, 10 configuraciones: 3 LTD + 7 baselines SOTA adaptados) y un manuscrito Word íntegro con 10 de 11 secciones aprobadas y bloqueadas. Sin embargo, para alcanzar estado *submission-ready* y reproducibilidad auditada, existen brechas concretas: (a) emergencia de disco en `/` de Zeus (100 %, 1.4 GB libres) y desajuste NVML (`595.112`) en Zeus y Perseo; (b) extracción y verificación de los certificados exactos de Zeus (168 contrastes MC + 14 pruebas exactas de Tabla 5) para los suplementos S1/S2; (c) cierre de Sección 10, normalización de las 31+ referencias bibliográficas y exportación/versionado de las 7 figuras desde Figma; y (d) sincronización de clones Git y metadatos desactualizados.

## 2. Verificaciones directas realizadas (2026-12-14)
1. **Repositorio y pruebas locales `[VERIFICADO EN GIT]`:**
   - `83/83` pruebas unitarias (`tests/test_*.py`) y `8/8` contratos estáticos SOTA (`scripts/sota/test_original_sota_contract_v1.py` + `bash -n`) PASS.
   - `LTD-Attack_Manuscript_20261208.docx`: 2,091,727 bytes, SHA-256 `f43224afd029ee1b0ef33ebc2a6a88f72f2ccb584909e60a5ead1a46ba7832c2`, CRC32 `1421959411`, ZIP íntegro (14 partes, 7 PNGs, 7 bloques de tabla nativos = 6 tablas aprobadas, 15,217 palabras totales).
2. **Servidor Zeus `[VERIFICADO POR SSH SOLO LECTURA]`:**
   - `~/ltd-attack` en rama `feature/macro-v2-historical-only`, commit `4b82523` (desactualizado frente a `aeff02f`).
   - Disco `/` al **100 % (1.4 GB libres de 823 GB)**; `/data` al **89 % (99 GB libres de 916 GB)**.
   - `nvidia-smi`: `Failed to initialize NVML: Driver/library version mismatch (595.112)`.
   - Los 3 directorios canónicos de auditoría bajo `/data/datasets_brayan/ltd-sota-2026/audits/` (`SOTA_ARTICLE_FINAL_20261113T172826Z`, `SOTA_STATISTICAL_FINAL_20261113T175918Z`, `SOTA_SCIENTIFIC_CLOSURE_20261113T181719Z`) están físicamente intactos con todos sus CSV, JSON y TeX.
3. **Servidor Perseo `[VERIFICADO POR SSH SOLO LECTURA]`:**
   - `~/ltd-attack` en rama `feature/macro-v2-historical-only`, commit `78af109` (desactualizado frente a `aeff02f`).
   - Disco `/` al **95 % (41 GB libres de 824 GB)**; `/data` al **89 % (300 GB libres de 2.7 TB)**.
   - `~/ltd-storage` sigue en `/` (cutover pendiente); `/data/ltd-attack/storage`, `~/ltd-venv` y `/data/ltd-sota-bsierra/venv-cu128` intactos.
   - `timedatectl`: `System clock synchronized: no`, reloj ~49 min adelantado respecto a CET; `crontab -l` sin tareas activas de Dataset C.
   - `nvidia-smi`: `Failed to initialize NVML: Driver/library version mismatch (595.112)`.
4. **Figma `[VERIFICADO VÍA MCP]`:**
   - Acceso autenticado confirmado al archivo `gVoDKr5ImuCkvD99nL8NzZ`, que contiene las **7 páginas editables** correspondientes a las Figuras 1 a 7 del manuscrito (`18:2`, `25:2`, `107:2`, `122:2`, `134:2`, `140:2`, `141:2`).

## 3. Estructura de entregables versionados en `docs/governance/`
- [Estado vivo del proyecto](PROJECT_STATE.md)
- [Registro unificado de decisiones](DECISION_LOG.md)
- [Matriz de tareas pendientes](TASK_MATRIX.md)
- [Registro de riesgos e inconsistencias](RISK_REGISTER.md)
- [Registro de aprobaciones y bloqueos](APPROVALS_LOG.md)
- [Puntos de recuperación y continuidad](RECOVERY_POINTS.md)

## 4. Hoja de ruta recomendada
1. **Inmediato (P0 Infra + Evidencia):** auditar ocupación de `/` en Zeus (1.4 GB libres) sin acciones destructivas; extraer y verificar los 3 paquetes de auditoría de Zeus para cerrar Tabla 5 y versionar Suplementos S1/S2.
2. **Paralelo (P0–P1 Editorial):** normalizar bibliografía completa (31+ referencias), exportar y versionar las 7 figuras desde Figma, y recopilar documentación factual de adquisición y ética para aprobar Sección 10.
3. **Cierre (P1):** sincronizar Markdown → LaTeX/Word para el venue seleccionado, actualizar metadatos obsoletos y sincronizar los clones de Zeus/Perseo.
