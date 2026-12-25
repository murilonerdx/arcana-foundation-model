# Model registry

| Model | Base | License | Params | Method | Dataset | Run | Eval | Status |
|---|---|---|---|---|---|---|---|---|
| Qwen3-8B (base) | `Qwen/Qwen3-8B` / `unsloth/Qwen3-8B-unsloth-bnb-4bit` | Apache-2.0 | 8.2B | — | — | — | baseline pending | registered |
| ARCANA-8B-v1 | Qwen3-8B | Apache-2.0 (base) / private weights | 8.2B | QLoRA CPT | cpt_v1 | — | — | not trained (superseded by v2) |
| ARCANA-8B-v2-cpt | Qwen3-8B | MIT (adapter) + Apache-2.0 (base) | LoRA r64 | CPT, 1 epoch, 964 steps × 65k tokens | cpt_v2 (corpus + web harvest) | `arcana-8b-v2-cpt-lora-r64` | eval_loss 2.169 | intermediate |
| ARCANA-8B-v2 | ARCANA-8B-v2-cpt | MIT (adapter) + Apache-2.0 (base) | LoRA r64 | SFT, best step 600/900 (early stop) | sft_v2 (10,420 train / 480 val) | `arcana-8b-v2-sft-lora-r64` | grounded halluc. 13.8% (base 60.3%), faithfulness 4.35 (base 3.02); bench 0.268 (base 0.476) | **not promoted** — RAG-only use; see EVALUATION_REPORT |
