# Errors & issues log

| Date | Where | Issue | Action |
|---|---|---|---|
| 2026-12-24 | inventory (local) | MuPDF `FT_New_Memory_Face(...TimesNewRomanPSMT): broken table` on some PDFs | Font warning only; page text still extracted. Monitor files with `errors` in catalog |
| 2026-12-24 | local disk | D: has ~73 GB free (97% used) | Do not save rendered page images locally; OCR images only on Colab/Drive with `--save-images` |
| 2026-12-24 | rag build | First version indexed private docs | Fixed: build filters `private` (unknown docs treated as private) |
| 2026-12-24 | environment | Tesseract binary not installed locally | Not needed locally; install via apt on Colab if comparison wanted |
