# Decisions

| ID | Date | Decision | Why | Status |
|---|---|---|---|---|
| D-001 | 2026-12-24 | Base model **Qwen3-8B** (Unsloth 4-bit build for training) | User request; Apache-2.0; strong PT/EN; 32K native context; supported by Unsloth/Transformers/llama.cpp | adopted |
| D-002 | 2026-12-24 | Heavy compute runs on **Colab**, not the user's PC | User instruction. Local PC used only for code and a read-only file inventory | adopted |
| D-003 | 2026-12-24 | First method **QLoRA** (r=32, all linear layers) | Est. ~6 GB VRAM for 8B → fits T4/L4/A100 | adopted, pending smoke test |
| D-004 | 2026-12-24 | **Full fine-tuning 8B not feasible** on single Colab GPU | Est. ~131 GB (bf16 + AdamW fp32 states), ~66 GB with 8-bit Adam — over A100 40GB; 80GB only with offload, untested. Alternatives: LoRA bf16 (~18 GB, L4/A100), or full FT on a ≤1.7B model as a controlled comparison | adopted |
| D-005 | 2026-12-24 | Continued pretraining before instruction tuning, as separate runs | Prompt §9.4/9.5: do not mix CPT with SFT; measure val loss/perplexity + general-skill regression | adopted |
| D-006 | — | One model vs per-domain adapters | Must be compared on benchmark by category | open |
| D-007 | 2026-12-24 | OCR baseline **RapidOCR** (local, free) + PyMuPDF text layer | Installed and free; Tesseract binary not installed; Docling/MinerU/vision LLMs to be tested on Colab GPU with same bench | provisional — pending ocr_bench results |
| D-008 | 2026-12-24 | RAG = BM25 + multilingual-e5-small, RRF fusion, page-level chunks | No external services; citation = exact page | adopted |
| D-009 | 2026-12-24 | Corpus/datasets/models stay private (Drive + private HF repos) | Copyright + personal data; public GitHub holds code only | adopted |
| D-010 | 2026-12-24 | Web harvester with 4 roles (orchestrator/search/validation/sink), SQLite state, never trains | Continuous growth of the corpus without per-document retraining; datasets stay versioned and gated by the benchmark | adopted |
| D-011 | 2026-12-24 | Wikipedia/Wikisource via `api.wikimedia.org` search + `/wiki/` HTML, **not** `<lang>.wikipedia.org/w/api.php` | robots.txt Disallows `/w/` and `/api/` for generic agents; we never make robots exceptions | adopted |
| D-012 | 2026-12-24 | Rights classes public_domain / cc_by_sa / copyrighted_unknown; only the first two are train-eligible; Internet Archive PD only by publication year (≤ current year − 96), uploader PD marks are not trusted; sacred-texts.com is not PD by default (it also hosts modern authors) | Avoid training on copyrighted text; uploader license claims on archive.org are frequently wrong | adopted |
| D-013 | 2026-12-24 | PDF capture: Playwright Chromium `page.pdf()` for HTML (installed, faithful to the page); PyMuPDF Story render for plain-text sources and as fallback; original bytes when the source is a PDF | weasyprint needs GTK on Windows, pdfkit needs wkhtmltopdf (unmaintained); Playwright already installed locally and installable on Colab | adopted |
| D-014 | 2026-12-24 | User-designated priority sites (esotericarchives, enochian.org, daemons.com.br) are deep-crawled without relevance/spam/quality gates but stay `copyrighted_unknown` → RAG only, not train-eligible | The user curated them; esotericarchives editions are © J. H. Peterson and the others are modern sites. Using them for training is a user decision that would need an explicit `relicense`, not a default | adopted (training use pending user decision) |
| D-015 | 2026-12-24 | Old books/manuscripts from Wellcome (Public Domain Mark items) and Internet Archive (pre-cutoff) keep the original scan PDF | User wants the original old documents; scans are the faithful record, OCR text is for RAG/datasets | adopted |
