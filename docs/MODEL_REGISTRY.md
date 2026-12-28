# Model registry

| Model | Base | License | Params | Method | Dataset | Run | Eval | Status |
|---|---|---|---|---|---|---|---|---|
| Qwen3-8B (base) | `Qwen/Qwen3-8B` / `unsloth/Qwen3-8B-unsloth-bnb-4bit` | Apache-2.0 | 8.2B | — | — | — | baseline pending | registered |
| ARCANA-8B-v1 | Qwen3-8B | Apache-2.0 (base) / private weights | 8.2B | QLoRA CPT | cpt_v1 | — | — | not trained (superseded by v2) |
| ARCANA-8B-v2-cpt | Qwen3-8B | Private, all rights reserved (adapter) + Apache-2.0 (base) | LoRA r64 | CPT, 1 epoch, 964 steps × 65k tokens | cpt_v2 (corpus + web harvest) | `arcana-8b-v2-cpt-lora-r64` | eval_loss 2.169; closed bench 0.502 vs base 0.476 | **serving: closed-book mode** |
| ARCANA-8B-v2 | ARCANA-8B-v2-cpt | Private, all rights reserved (adapter) + Apache-2.0 (base) | LoRA r64 | SFT, best step 600/900 (early stop) | sft_v2 (10,420 train / 480 val) | `arcana-8b-v2-sft-lora-r64` | grounded halluc. 13.8% (base 60.3%), faithfulness 4.35 (base 3.02); bench 0.268 (base 0.476) | **not promoted** — RAG-only use; see EVALUATION_REPORT |
| ARCANA-8B-v3 | ARCANA-8B-v2-cpt | Private, all rights reserved (adapter) + Apache-2.0 (base) | LoRA r64 | SFT, best step 500/600 | sft_v3 (8,300) | `arcana-8b-v3-sft-lora-r64` | RAG (rerank, full passages): correctness 3.68 vs base 3.28, halluc. 16.8% vs 56.9%; closed bench 0.316 | **serving: research mode (with sources)** |
| ARCANA-E1 (e1-arm) | Qwen3-8B | Private adapter + Apache-2.0 base | LoRA r128 | CPT, probe_eno_rp30, epoch 1, seed 42 | probe_eno_v1 + 30% replay | `arcana-qwen3_8b-cpt-probeeno_rp30-lora128-s42` | bench v2 J 0.507 (base 0.534-0.571); v3 draft +0.050; Enochian mention on non-Enochian items 51.8% vs base 0.6% under the neutral prompt | **rejected** — false attribution, see research report §15-16 |
| ARCANA-14B-0.1.0-rc.1 (v0) | `Qwen/Qwen3-14B` (UNTRAINED) | Apache-2.0 | 14.8B | none: base + neutral system prompt | — | `configs/release/ARCANA-14B-0.1.0-rc.1.yaml` | bench v2 J 0.661 bf16 / 0.661 FP8; halluc 0.32; general skills pass; safety FAIL; regurgitation FAIL | **BLOCKED for serving** — see research report §17-18 |

## Latest results (auto-generated)

<!-- AUTO:SERVING:START -->
### Serving decision (by the numbers)

| Mode | Model | Rule |
|---|---|---|
| Research (with sources) | ARCANA v4 (SFT) + answer verifier | lowest hallucination with correctness ≥ 3.5 |
| Closed-book | ARCANA-L CPT v1 (Llama 3.1 8B) | best bench v2 mean, violations ≤ base |

| Run | Records | Train loss | Eval loss | Steps | Hours |
|---|---|---|---|---|---|
| arcana-8b-v3-cpt-lora-r64 | 25605 | 2.071 | 2.074 | 981 | 3.5 |
| arcana-8b-v4-sft-lora-r64 | 15236 | 0.528 | 0.572 | 1200 | 1.3 |
| arcana-llama8b-v1-cpt-lora-r64 | 25605 | 2.069 | 2.014 | 975 | 3.2 |
| arcana-llama8b-v1-sft-lora-r64 | 16476 | 0.632 | 0.626 | 1200 | 1.3 |
| arcana-llama8b-v2-cpt-lora-r64 | 31847 | 2.036 | 2.050 | 1131 | 3.8 |
| arcana-llama8b-v2-sft-lora-r64 | 16896 | 1.318 | 0.638 | 800 | 0.5 |
| arcana-8b-v4-cpt-lora-r64 | 8631 | 1.670 | 2.087 | 68 | 0.3 |
<!-- AUTO:SERVING:END -->
