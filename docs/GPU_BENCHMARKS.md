# GPU benchmarks

Estimates (`arcana.envcheck.estimate_memory_gb`, Qwen3-8B, seq 2048, batch 1, grad checkpointing) — **not measurements**:

| Method | Est. VRAM | T4 16GB | L4 24GB | A100 40GB | A100 80GB |
|---|---|---|---|---|---|
| QLoRA 4-bit | ~6 GB | yes | yes | yes | yes |
| LoRA bf16 | ~18 GB | no | tight | yes | yes |
| Full FT bf16 + Adam 8-bit | ~66 GB | no | no | no | tight/untested |
| Full FT bf16 + AdamW | ~131 GB | no | no | no | no |

## Colab sessions (measured)

| Date | Account plan | GPU | VRAM | RAM | CPUs | Disk | Python / torch / CUDA | transformers | Units available | Rate |
|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-24 | Colab Pro+ (Astaron Eremita) | Tesla T4 (cc 7.5) | 14.56 GB | 12.67 GB | 2 | 236 GB | 3.13.18 / 2.14.1+cu130 / 13.0 | 5.24.1 (peft 0.22.0; trl, unsloth, bitsandbytes not preinstalled) | 599.96 | ~1.32 units/h (T4) |

| 2026-12-24 | Colab Pro+ (Astaron Eremita) | NVIDIA L4 | 22.03 GB | ~53 GB (high-RAM) | 12 | 236 GB | 3.13 / 2.14.1+cu130 / 13.0 | 5.18.0 via Unsloth 2026.12.16 | — | — |

Measured on L4: Qwen3-8B 4-bit loaded = **5.97 GB VRAM** (estimate 5.6); greedy generation ≤450 tokens ≈ 13 s/answer
(32-item benchmark ≈ 7 min). Unsloth install ~40 s.

Available accelerators on this account: CPU, T4, L4, A100, H100, G4, TPU v6e-1/v5e-1.
T4 has no native bf16 (torch reports emulated support) → training uses fp16 on T4.

Smoke-test measurements (peak VRAM, s/step, tokens/s) will be appended here.

Local PC (not used for training, per user): RTX 3070 8 GB, Python 3.11, torch 2.11+cu128.

## OCR bake-off on the corpus (2026-12-24, Colab L4 24 GB, vLLM, 150 dpi, batch 16)

40 pages with a native text layer (ground truth) + 30 scanned pages. Measured, not vendor numbers.

| Model | char-sim vs text layer | corpus-vocab hit on scans | s/page | score |
|---|---|---|---|---|
| Chandra OCR 2 (`datalab-to/chandra-ocr-2`) | 0.967 | **0.731** | 3.91 | **0.896** (winner) |
| PaddleOCR-VL (`PaddlePaddle/PaddleOCR-VL`) | **0.977** | 0.665 | **0.94** | 0.883 |
| RapidOCR (baseline, CPU) | 0.968 | 0.676 | 1.63 (CPU) | 0.880 |
| Qwen3-VL-8B | — | — | — | failed: KV cache does not fit L4 |

Findings:
- Chandra captions pictures ("The diagram is a complex symbolic composition...") inside `data-label="Image"` blocks.
  Those captions are generated prose and are now dropped by `clean_markup`; raw output kept for audit.
- Manual check (Claude, on Colab): Chandra reads 1710 German Fraktur (Catalogus Rariorum Manuscriptorum) correctly with minor letter errors.
- Corpus audit: 93,737 pages / 1,023 docs; 13,397 scanned pages without text; 331 docs need re-OCR.
- Projection for re-OCR of ~15k pages on L4: Chandra ≈ 16–17 h, PaddleOCR-VL ≈ 4 h (from s/page above; not yet run).
