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
