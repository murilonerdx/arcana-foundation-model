# Errors & issues log

| Date | Where | Issue | Action |
|---|---|---|---|
| 2026-12-24 | inventory (local) | MuPDF `FT_New_Memory_Face(...TimesNewRomanPSMT): broken table` on some PDFs | Font warning only; page text still extracted. Monitor files with `errors` in catalog |
| 2026-12-24 | local disk | D: has ~73 GB free (97% used) | Do not save rendered page images locally; OCR images only on Colab/Drive with `--save-images` |
| 2026-12-24 | rag build | First version indexed private docs | Fixed: build filters `private` (unknown docs treated as private) |
| 2026-12-24 | environment | Tesseract binary not installed locally | Not needed locally; install via apt on Colab if comparison wanted |
| 2026-12-24 | Colab nb 00 | First `drive.mount` → `ValueError: mount failed` (multiple Google accounts in browser) | Re-ran cell after user approval; mounted OK |
| 2026-12-24 | Colab nb 00 | `!python -m arcana.envcheck` → `No module named 'arcana'` (subprocess ignores sys.path) | Fixed in commit 11b0dd4: setup exports PYTHONPATH and ROOT |
| 2026-12-24 | Drive | Astaron account Drive = 15 GB (13 GB free) | Plan storage: corpus 7.8 GB + private HF repo for large artifacts |

## E-OCR-HEBREW — PaddleOCR-VL drops non-Latin script (2026-12-24, found after a user report)

- Symptom: "letras Chaf ( ) e Chet ( )" — Hebrew glyphs vanish, leaving empty brackets/quotes.
- Measured over the corpus: PaddleOCR-VL pages 21,803 with 0 containing Hebrew, 9,573 empty "( )";
  Chandra 2 pages 2,175 with 269 containing Hebrew, 1 empty "( )". The bake-off (Latin-script reference pages) missed it.
- Fix (d465a80): Chandra 2 redoes every Paddle page of a document that shows gaps or whose path names a
  Hebrew/sigil-heavy subject. 17,554 pages, ~6 h on A100. Lesson: bake-off sets must include non-Latin script pages.

## E-PRIVACY-ASTRAL — private personal-readings folder was not flagged (2026-12-24, caught before any use)

- The rule checked only a top-level `Astral/` prefix; the corpus has `Cursos/Astral/<person>/`. 29 files of
  6 real people had `private=False`. Extraction and the Chandra re-OCR processed some of them on Colab
  (owner's own Drive/runtime). They were NOT in the OCR bake-off, RAG index, datasets or any training:
  12_RAG and 07_DATASETS were still empty when found.
- Fix (c26addc): private at any depth; rag/datasets/reocr re-check the path; `pipeline run` corrects the
  catalog (backup kept) and moves derived text to 00_ADMIN/private_quarantine (26 docs moved; nothing deleted).
- Rule update (2026-12-25, owner decision): `Astral/` stays private at any depth, with ONE exception that is
  **off by default**: `Astral/Rituais/` (the owner's own ritual examples) may be used as ritual-STRUCTURE reference,
  on the condition that no person's name is kept. Code: `taxonomy.is_ritual_template` + `taxonomy.excluded`
  (single gate). The catalog keeps `private=True` for that folder; only an explicit `--allow-ritual-templates`
  (extract, datasets cpt, rag build, sftgen) lifts it, and datasets/rag then admit only pages marked
  `names_scrubbed` (written by `arcana.ritual_templates`), tagged `license=private_ritual_template`. Every other
  `Astral/` path stays excluded even with the flag, and a file inside `Rituais/` whose name looks like a personal
  reading (`mapa natal`...) stays private. Templates live only in `data/ritual_templates/` (gitignored; the
  builder refuses a non-ignored output path) and never enter a public dataset. Test:
  `tests/test_privacy_ritual_templates.py`. Plan: `docs/RITUAL_TEMPLATES.md`.
