# LTD-Attack — Puntos de Recuperación y Continuidad

Última verificación: 2026-12-14.

## 1. Puntos de recuperación en GitHub
- **Rama activa canónica:** `feature/macro-v2-historical-only`
  - `aeff02f9d6d73e7289e8affb62e69446bbece093` (2026-12-14): enlace de handoff Orca desde `README.md`.
  - `b72765a` (2026-12-14): creación de `docs/research/ORCA_HANDOFF_20261214.md`.
  - `3479b8214bd39dd50d593c11e7da440061e29785` (2026-12-08): integración del manuscrito Word `LTD-Attack_Manuscript_20261208.docx`.
  - `639273dee12d8524cabc4f97553ef0a53fd654ee` (2026-12-08): bloqueo de Sección 11 y snapshot consolidado 1–11.
- **Checkpoint histórico congelado:** `origin/checkpoint/frozen-evidence-2026-10-30` (conservar inmutable).
- **Rama predeterminada histórica (NO usar como estado actual):** `origin/refactor/config-driven-paths` (`24bcb16a2fd719ef95b3a4cc590da15aa0b8eb61`, 2026-09-17).

## 2. Ubicación verificada de artefactos externos (2026-12-14)
- **Zeus (evidencia SOTA definitiva — verificada físicamente):**
  - Repositorio local: `/home/bsierra/ltd-attack` (en `4b82523`, detrás de `origin`).
  - Métricas y 168 IC: `/data/datasets_brayan/ltd-sota-2026/audits/SOTA_ARTICLE_FINAL_20261113T172826Z/`
  - Valores p de 168 contrastes: `/data/datasets_brayan/ltd-sota-2026/audits/SOTA_STATISTICAL_FINAL_20261113T175918Z/`
  - Cierre científico y 14 pruebas exactas: `/data/datasets_brayan/ltd-sota-2026/audits/SOTA_SCIENTIFIC_CLOSURE_20261113T181719Z/`
- **Perseo (datos históricos, staging y Dataset C — verificados físicamente):**
  - Repositorio local: `/home/bsierra/ltd-attack` (en `78af109`, detrás de `origin`).
  - Almacenamiento histórico original: `/home/bsierra/ltd-storage` (27 GB, partición `/`).
  - Copia staging verificada por checksum: `/data/ltd-attack/storage`.
  - Entornos Python: `/home/bsierra/ltd-venv` (167 MB, sin PyTorch) y `/data/ltd-sota-bsierra/venv-cu128` (6.7 GB, CUDA temporal).
- **Figma (fuentes editables de las 7 figuras — verificado):**
  - Archivo `gVoDKr5ImuCkvD99nL8NzZ`: páginas `18:2` (Fig. 1), `25:2` (Fig. 2), `107:2` (Fig. 3), `122:2` (Fig. 4), `134:2` (Fig. 5), `140:2` (Fig. 6), `141:2` (Fig. 7).

## 3. Reglas de continuidad ante interrupciones
1. Leer siempre `docs/governance/PROJECT_STATE.md`, `docs/research/ORCA_HANDOFF_20261214.md` y `paper/approved_sections/README.md` antes de cualquier cambio.
2. Nunca reescribir contenido bloqueado ni ejecutar entrenamientos/limpiezas destructivas sin aprobación explícita.
3. Verificar la persistencia real en GitHub (`git rev-parse`, `gh pr view`) tras cada cambio documental.
