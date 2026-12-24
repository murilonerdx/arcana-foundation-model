# GPU benchmarks

Estimates (`arcana.envcheck.estimate_memory_gb`, Qwen3-8B, seq 2048, batch 1, grad checkpointing) — **not measurements**:

| Method | Est. VRAM | T4 16GB | L4 24GB | A100 40GB | A100 80GB |
|---|---|---|---|---|---|
| QLoRA 4-bit | ~6 GB | yes | yes | yes | yes |
| LoRA bf16 | ~18 GB | no | tight | yes | yes |
| Full FT bf16 + Adam 8-bit | ~66 GB | no | no | no | tight/untested |
| Full FT bf16 + AdamW | ~131 GB | no | no | no | no |

Measured results (from smoke tests) will be appended here: GPU, peak VRAM, s/step, tokens/s.

Local PC (not used for training, per user): RTX 3070 8 GB, Python 3.11, torch 2.11+cu128.
