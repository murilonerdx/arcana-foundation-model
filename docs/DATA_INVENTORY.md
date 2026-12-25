# Data inventory (aggregates only — the detailed catalog is private)

Run: 2026-12-24, `python -m arcana.inventory --root D:/Espiritualidade` (local, read-only, 1507 s).
Detailed catalog: `data/inventory/catalog.{jsonl,csv}` locally and `ASTARON_NEXUS/02_INVENTORY/` on Drive — never in git
(titles/paths of copyrighted works and names of private individuals).

| Metric | Value |
|---|---|
| Files | 1712 (10.42 GB) |
| PDF / PNG / MD / DOCX / JPG / TXT | 1451 / 55 / 44 / 43 / 38 / 26 |
| PDF pages total | 117,771 |
| PDFs with text layer / needing OCR | 1265 / 183 |
| Language (documents, heuristic) | pt 1203, en 142, es 10, fr 3, la 1, unknown 219 |
| Private files (personal readings of real people) | 71 — excluded from upload, RAG, datasets |
| Exact duplicate groups / extra copies | 301 / 531 (linked, not deleted) |
| Near-duplicate pairs (possible other edition) | 180 — pending review |
| Unreadable files | 3 (2 empty PDFs, 1 broken PDF) |
| Mean text-quality heuristic (PDF text layer) | 0.979 |
| **Unique, non-private, readable (staged for Drive)** | **1113 files, 7.77 GB, 93,274 PDF pages, 122 PDFs / 9,391 pages need OCR** |

Top auto-categories (multi-label, pending review): ENOCHIANO 689, MAGIA_CERIMONIAL 592, GOETIA 262, CABALA 251,
THELEMA 242, SIGILOS_ALFABETOS 231, JOHN_DEE 219, GREAT_TABLE 214, NAO_CLASSIFICADO 197, GRIMORIOS 171,
AETHYRS 144, ENOCHIAN_CALLS 136, GOLDEN_DAWN 118, HERMETISMO 99, ALQUIMIA 70, HEPTARCHIA 58, TEURGIA 36,
LIBER_LOAGAETH 14.

Gaps visible already: few primary sources on theurgy/Neoplatonism (36) and Liber Loagaeth (14); Hermeticism (99).

Upload staging: `tools/stage_upload.py` → `D:\ASTARON_UPLOAD\01_RAW_DOCUMENTS` (NTFS hardlinks = no extra disk;
**editing a staged file edits the original** — treat as read-only).

## Coverage check — Enochian course folder (2026-12-25)

Measured with `python -m arcana.coverage --prefix "Cursos/Enochiano/"` (counts only; file names stay private).

| Stage | Result |
|---|---|
| Files in folder | 404 (386 PDF, 8 MP3, 1 MP4, 2 ZIP, images/design files); all 404 inventoried |
| Unique text documents (duplicates removed by hash) | 251 (12,597 pages) |
| Pages extracted (text layer or OCR) | 12,599 of 12,597 (one PDF is corrupt: "Invalid number of pages") |
| Pages usable for training (quality >= 0.6, >= 200 chars) | 10,809 (86%) |
| OCR audit | good 10,418 · suspect 1,060 · empty 686 · garbage 435 |
| Documents in the RAG index | 242 of 251 (23,931 chunks) |
| Documents in CPT v2 | 214 of 251 |

Why 37 documents were not in CPT v2:
- 22 have no usable text (posters, printable tables, altar prints, scanned images whose OCR is empty);
- 9 fell in the held-out val/test split (whole documents, 980 usable pages, including one 838-page book);
- 5 small documents (72 pages) whose pages duplicate other copies already in the data.

Fix (round 6, `cpt_v3`): every document now trains; only the pages behind the grounded-test questions
(gold page ±1) are held out, and they form the validation set. Audio (course/mentoring recordings) is not
transcribed yet — a candidate for a later round (speech-to-text on Colab).
