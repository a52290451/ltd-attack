# LTD-Attack — editorial continuity and Orca handoff
Audit date: 2026-12-14. Scope: repository and manuscript integrity, not a new experimental or publication certification.

## Canonical branch and baseline
- Active branch for editorial continuity: `feature/macro-v2-historical-only`.
- Pre-audit HEAD: `3479b8214bd39dd50d593c11e7da440061e29785` (2026-12-08, Word integration).
- Repository default `refactor/config-driven-paths` is older (2026-09-17, `24bcb16a2fd719ef95b3a4cc590da15aa0b8eb61`); historical checkpoint `checkpoint/frozen-evidence-2026-10-30` is retained. Neither is the current editorial source. No branch setting or history was changed in this audit.

## Canonical editorial assets
- [Editorial index](../../paper/approved_sections/README.md).
- [Canonical bilingual consolidated text](../../paper/approved_sections/consolidated_01_11_20261208.md), Git blob `90e971abffbd6b989adb3868e9940ea3bed082ea`.
- [Word manuscript](../../paper/manuscript_v0_1/LTD-Attack_Manuscript_20261208.docx), Git blob `60d85567da96878108a278f7b6d1f329be390bbd`; SHA-256 `f43224afd029ee1b0ef33ebc2a6a88f72f2ccb584909e60a5ead1a46ba7832c2`; 2,091,727 bytes; CRC32 1421959411. Both recovered Library copies match the Git blob exactly. ZIP integrity test passed; seven embedded PNG assets.
- [Word integration record](../../paper/manuscript_v0_1/editorial/WORD_INTEGRATION_20261208.md): 11 sections, seven figures, six approved tables, 31 source-register references; Introduction A integrated, B retained as alternative.
- Title/abstract/keywords and sections 1–9 and 11 are author-approved and editorially locked. Section 10 is a draft included for integration, not approved. Approval does not mean branch protection or independent scientific certification.

## Documentation precedence and discrepancies
- The manuscript_v0_1 directory name is historical; the December Word file and approved Markdown supersede its November LaTeX skeleton for current editorial content. The legacy README and first-deliverable tracker still contain old status statements (e.g. NetCLR pending) and should not govern current scientific or editorial status.
- [November scientific closeout](sota_2026/SCIENTIFIC_CLOSEOUT_20261113.md) and [publication review](sota_2026/PUBLICATION_RELEASE_REVIEW_20261113.md) describe their own dated evidence and scope. Preserve the historical record rather than retroactively rewriting it.
- Approved table source files are in `paper/approved_tables/`. Seven figures exist in the Word binary; standalone editable master/export assets for the full set were not found in the Git tree. The Word integration record identifies five figures as coming from Figma. Their full independent archival status remains unverified.
- The separate November v0.2 LaTeX package referenced by the publication review was not located as a versioned directory in the audited branch. Final December Word-to-LaTeX synchronization is unverified.
- Pending: Section 10 approval, complete bibliography normalization, acquisition/timing provenance, ethics documentation, statistical supplements S1/S2, independent certificate/checkpoint verification, and visual pagination review. External server files and local working trees were not inspected in this audit. No new experiment, training, collection, or deployment is authorized by this handoff.

## Continuity rules
1. Read this record and the canonical editorial index before editing; consult dated source records for any factual change.
2. Do not silently rewrite approved text, figures, tables or claims. Separate proposals from locked versions; require author approval before promoting changes.
3. Preserve historical snapshots, evidence, and Git history. Do not change branches, data, environments, or experimental artifacts as part of editorial cleanup.
4. Record each approved editorial change with its source, date, commit, and verification; fetch committed files again. Report uncertainty explicitly.
5. First Orca phase should be documentation reconciliation, publication readiness, reproducibility record inventory, and privacy/ethics review, not new experimentation.
