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
