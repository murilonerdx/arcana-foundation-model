# Decisions

| ID | Date | Decision | Why | Status |
|---|---|---|---|---|
| D-001 | 2026-12-24 | Base model **Qwen3-8B** (Unsloth 4-bit build for training) | User request; Apache-2.0; strong PT/EN; 32K native context; supported by Unsloth/Transformers/llama.cpp | adopted |
| D-002 | 2026-12-24 | Heavy compute runs on **Colab**, not the user's PC | User instruction. Local PC used only for code and a read-only file inventory | adopted |
| D-003 | 2026-12-24 | First method **QLoRA** (r=32, all linear layers) | Est. ~6 GB VRAM for 8B → fits T4/L4/A100 | **superseded by D-012** |
| D-004 | 2026-12-24 | **Full fine-tuning 8B not feasible** on single Colab GPU | Est. ~131 GB (bf16 + AdamW fp32 states), ~66 GB with 8-bit Adam — over A100 40GB; 80GB only with offload, untested. Alternatives: LoRA bf16 (~18 GB, L4/A100), or full FT on a ≤1.7B model as a controlled comparison | adopted |
| D-005 | 2026-12-24 | Continued pretraining before instruction tuning, as separate runs | Prompt §9.4/9.5: do not mix CPT with SFT; measure val loss/perplexity + general-skill regression | adopted |
| D-006 | — | One model vs per-domain adapters | Must be compared on benchmark by category | open |
| D-007 | 2026-12-24 | OCR baseline **RapidOCR** (local, free) + PyMuPDF text layer | Installed and free; Tesseract binary not installed; Docling/MinerU/vision LLMs to be tested on Colab GPU with same bench | **superseded by D-010** — measured: 0.835 char-sim on clean pages, garbage on red/italic scans |
| D-008 | 2026-12-24 | RAG = BM25 + multilingual-e5-small, RRF fusion, page-level chunks | No external services; citation = exact page | adopted |
| D-009 | 2026-12-24 | Corpus/datasets/models stay private (Drive + private HF repos) | Copyright + personal data; public GitHub holds code only | adopted |
| D-010 | 2026-12-24 | OCR = **vision-language OCR via vLLM**, model chosen by an **on-corpus bake-off** (Chandra OCR 2, PaddleOCR-VL, Qwen3-VL-8B, RapidOCR baseline); score = 0.7·char-sim vs native text layer + 0.3·corpus-vocab hit on scans | User: RapidOCR fails often. Public leaderboards (olmOCR-Bench) are modern English PDFs; corpus is PT/LA/old prints. olmOCR 2 excluded (English-only). Page audit flags garbage; VLM/previous-text disagreement flagged as possible hallucination; old text versioned, never discarded | adopted, bake-off pending GPU |
| D-011 | 2026-12-24 | **SFT data generated on Colab with vLLM** (teacher Qwen3-14B-AWQ), RAFT format (gold + 3 distractors, cite [n]; 12% gold removed → explicit abstention), 35% closed-book, 5% OCR-fix; verified by lexical support ≥0.55 + LLM-judge + dedupe | Old path used Ollama on the user's PC (contradicts D-002) and had no verification | adopted |
| D-012 | 2026-12-24 | Training v2: **LoRA bf16 r=64, seq 4096 on A100**; CPT then SFT continuing the same adapter; eval-loss early stopping; full run **blocked until the user approves the smoke-test cost estimate** | Better capacity than QLoRA r=32; A100 fits ~18–24 GB; cost control per user ("não gaste meu dinheiro atoa") | adopted |
| D-013 | 2026-12-24 | Evaluation v2: bench v1 (closed-book) + **held-out grounded set from test-split docs** judged by teacher LLM (correctness, faithfulness, hallucination, abstention) + retrieval recall@k; gate needs gain AND no regression | Keyword scoring alone is too coarse; v0 missed hallucinations | adopted |
| D-014 | 2026-12-24 | Single orchestrator `arcana.pipeline` (idempotent stages, state in Drive); GPU stages refuse to run off-Colab | Visible, resumable progress; never uses the user's PC for compute | adopted |

## D-015 — Owner delegates all decisions; web harvest enters private training; budgeted auto-approval (2026-12-24)

- Owner: "você escolhe e toma as melhores decisões possíveis ... você treina vê e avalia". Training approval is delegated.
- Web-harvested pages (`ASTARON_RAW/02_WEB_HARVEST`, incl. `copyrighted_unknown`) are merged into RAG and CPT data,
  on the same basis as the owner's copyrighted books: the model is private and never released openly. Every CPT record
  carries `source` and `license`, so a public variant can drop them.
- `pipeline run --auto-approve-hours H` approves `train_cpt` only when the measured smoke-test estimate is ≤ H GPU
  hours; `train_sft` follows a finished CPT. Above budget the run stops for a decision. Chosen H = 14 (A100).
- The gate still rests on measurement: smoke test first, then promotion only if `final_eval` beats `base_eval`.
