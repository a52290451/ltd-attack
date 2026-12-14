# LTD-Attack — Estado Vivo del Proyecto (Fuente Única de Gobierno)

- **Última verificación:** 2026-12-14
- **Repositorio oficial:** `https://github.com/a52290451/ltd-attack`
- **Rama activa canónica:** `feature/macro-v2-historical-only`
- **Commit base verificado:** `aeff02f9d6d73e7289e8affb62e69446bbece093`
- **Nota de precedencia:** Este documento sintetiza el estado vigente y apunta a las fuentes canónicas sin duplicar prosa científica ni editorial. Para reglas de continuidad ver `docs/research/ORCA_HANDOFF_20261214.md` y `paper/approved_sections/README.md`.

## 1. Estado científico `[VERIFICADO EN GIT]`
- **Benchmark:** Retrospectivo *closed-world*, 65 sitios, 91,146 trazas Tor, 68 días (Dataset A Histórico: 72,603 / 52 días = DEV 57,916 / 41 días + Internal 09B 14,687 / 11 días; Dataset B Futuro: 18,543 / 16 días; brecha de 74 días).
- **Arquitectura congelada (`LTD-HYBRID-FINAL`):** fusión geométrica `0.45·log(P_micro) + 0.55·log(P_macro)` sin adaptación en evaluación.
- **Resultado principal (refit DEV congelado):** LTD-Hybrid alcanza **97.44 %** Top-1 en 09B (**+3.23 pp** vs. RoFiRe DyWin 10×) y **49.45 %** Top-1 en Future-B (**+4.90 pp** vs. Var-CNN *direction-only*; Top-5 **80.56 %** vs. Var-CNN **80.98 %**; retención relativa **50.75 %**).
- **Límites inferenciales:** 14/14 contrastes focalizados de accuracy significativos bajo **Holm-14 exacto (*post hoc*)** (`p < 0.05`); 0/14 bajo **Holm-168 Monte Carlo exploratorio**. En ablación 10C (refit D), XGBoost explica la mayor parte de la robustez Macro (`-4.79 pp` al retirarlo) frente a LTD (`+0.29 pp`, IC95 `[-0.16, +0.71]`).
- **Dataset C:** Operativamente aislado en estado `QA_ONLY` (`SCIENTIFIC_CAPTURE=NOT_AUTHORIZED`).

## 2. Estado editorial `[VERIFICADO EN GIT Y FIGMA]`
- **Texto canónico:** `paper/approved_sections/consolidated_01_11_20261208.md` (blob `90e971abffbd6b989adb3868e9940ea3bed082ea`).
- **Manuscrito Word:** `paper/manuscript_v0_1/LTD-Attack_Manuscript_20261208.docx` (2,091,727 bytes, SHA-256 `f43224afd029ee1b0ef33ebc2a6a88f72f2ccb584909e60a5ead1a46ba7832c2`, CRC32 `1421959411`, ZIP íntegro, 7 PNGs, 7 tablas nativas = 6 tablas aprobadas).
- **Bloqueo editorial:** Título, Abstract, Keywords y **Secciones 1–9 y 11** aprobadas y bloqueadas. **Sección 10** en borrador (`paper/draft_sections/10_threats_validity_ethics.md`). Introducción A integrada; Introducción B conservada como alternativa.
- **Figuras editables en Figma `[VERIFICADO EN FIGMA 2026-12-14]`:** Acceso verificado al archivo maestro `gVoDKr5ImuCkvD99nL8NzZ` con las **7 páginas editables** (`18:2` Figura 1 a `141:2` Figura 7). Pendiente exportar y versionar fuentes vectoriales en Git.
- **Brechas editoriales abiertas:** Sección 10, bibliografía normalizada (31+ citas vs. 5 entradas en `manuscript_v0_1/references.bib`), sincronización LaTeX/Word y suplementos S1/S2.

## 3. Estado técnico e infraestructura `[VERIFICADO EN SERVIDORES 2026-12-14]`
- **Suite local de pruebas (`feature/macro-v2-historical-only`):** `83/83` tests en `tests/` + `8/8` contratos estáticos SOTA (`scripts/sota/test_original_sota_contract_v1.py`) PASS.
- **Zeus (inspección solo lectura 2026-12-14):**
  - Git `~/ltd-attack`: rama `feature/macro-v2-historical-only`, commit `4b82523` (**desactualizado** respecto a `origin` `aeff02f`).
  - Disco: `/` al **100 % (1.4 GB libres / 823 GB — RIESGO CRÍTICO)**; `/data` al **89 % (99 GB libres / 916 GB)**.
  - GPU: `Failed to initialize NVML: Driver/library version mismatch (595.112)`.
  - Evidencias SOTA verificadas físicamente bajo `/data/datasets_brayan/ltd-sota-2026/audits/`: los 3 directorios canónicos (`SOTA_ARTICLE_FINAL_20261113T172826Z`, `SOTA_STATISTICAL_FINAL_20261113T175918Z`, `SOTA_SCIENTIFIC_CLOSURE_20261113T181719Z`) y todos sus CSV/JSON/TeX están intactos.
- **Perseo (inspección solo lectura 2026-12-14):**
  - Git `~/ltd-attack`: rama `feature/macro-v2-historical-only`, commit `78af109` (**desactualizado** respecto a `origin` `aeff02f`).
  - Disco: `/` al **95 % (41 GB libres / 824 GB)**; `/data` al **89 % (300 GB libres / 2.7 TB)**.
  - Almacenamiento y venvs: `~/ltd-storage` sigue como carpeta real en `/` (cutover pendiente); `/data/ltd-attack/storage`, `~/ltd-venv` y `/data/ltd-sota-bsierra/venv-cu128` existen intactos.
  - Reloj/NTP: `System clock synchronized: no`, `NTP service: active`, reloj adelantado ~49 min respecto a hora real CET.
  - Cron Dataset C: sin entradas activas en `crontab -l` para `LTD_C`/`direct120`.
  - GPU: `Failed to initialize NVML: Driver/library version mismatch (595.112)`.
