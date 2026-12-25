---
license: mit
base_model: Qwen/Qwen3-8B
library_name: peft
pipeline_tag: text-generation
language:
- pt
- en
tags:
- lora
- peft
- qwen3
- continued-pretraining
- esotericism
- history-of-religion
---

# ARCANA-8B-v2-cpt — CPT LoRA (closed-book mode, no sources)

**PT** — Adaptador LoRA de pré-treino continuado (CPT) do projeto ARCANA sobre Qwen3-8B, com corpus de esoterismo
ocidental (hermetismo, alquimia, teurgia, magia cerimonial, grimórios, Cabala, Golden Dawn, sistema enoquiano).
Usado no modo **sem fontes** (closed-book).

**EN** — ARCANA continued-pre-training LoRA adapter on Qwen3-8B, trained on a Western-esotericism corpus.
Used in **closed-book mode** (questions answered without retrieved sources).

> ⚠️ Private research release. Not for public redistribution until the owner authorizes it.

## Model details

| | |
|---|---|
| Base | `Qwen/Qwen3-8B` (trained from `unsloth/Qwen3-8B`, same weights, bf16) |
| Method | LoRA r=64, alpha=64, dropout 0, targets `q,k,v,o,gate,up,down_proj`, no embedding training |
| Training | CPT, 1 epoch, 964 steps × ~65k tokens (packing, max_seq 4096), lr 1e-4; eval_loss 2.169 |
| Data | `cpt_v2`: domain corpus + web harvest (not distributed) |
| Run id | `arcana-8b-v2-cpt-lora-r64` |

## Evaluation (measured)

`arcana_bench_v1`, 32 closed-book items, keyword-group scoring with forbidden-claim checks (2026-12-25):

| Metric | Base Qwen3-8B | **ARCANA-8B-v2-cpt** |
|---|---|---|
| Bench mean | 0.476 | **0.502** |
| Violation rate | 0.031 | 0.031 |
| Trap items (fabrication bait) | 0.889 | 0.889 |
| General items (n=4) | 1.00 | 0.75 |

By category (base → CPT): enochiano 0.26→0.375 · liber_loagaeth 0.5→0.625 · hermetismo 0.479→0.563 ·
grimorios 0.417→0.542 · metodo 0.167→0.334 · teurgia 0.167→0.334 · alquimia 0.75→0.472 · geral 1.0→0.75.

The gain (+0.026) is **below** the project's +0.05 promotion margin and within bench noise; it is served because
it is the best closed-book option measured and keeps the base's violation rate and trap behaviour. The SFT adapters
built on top of it score lower closed-book (v2 0.268, v3 0.316).

## Serving scheme: one base, two adapters

| Mode | Adapter | Why |
|---|---|---|
| Research (with retrieved sources) | arcana-8b-v3-sft-lora | grounded correctness 3.68 vs base 3.28, hallucination 16.8% vs 56.9% |
| Closed-book (no sources) | **arcana-8b-v2-cpt-lora** (this repo) | bench 0.502 vs base 0.476, same violation rate |

## How to use (PEFT)

Requires access to this private repo (`huggingface-cli login` or `HF_TOKEN`).

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

tok = AutoTokenizer.from_pretrained("arcana-foundation/arcana-8b-v2-cpt-lora")
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base, "arcana-foundation/arcana-8b-v2-cpt-lora")

SYSTEM = ("Você é ARCANA, pesquisador de hermetismo, magia enoquiana e tradições esotéricas. "
          "Responda em português. Diferencie fato histórico, interpretação e hipótese. "
          "Se não souber ou não houver evidência, diga isso. Nunca invente citações ou páginas.")
msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Quem foram John Dee e Edward Kelley?"}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, return_tensors="pt").to(model.device)
out = model.generate(ids, max_new_tokens=768, do_sample=False)
print(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
```

This is the bench prompt (thinking off, greedy). The adapter was trained on raw text (CPT), so it relies on the base
model's chat ability; it can be loaded next to the research adapter with `model.load_adapter(..., adapter_name=...)`
and switched per request with `model.set_adapter(...)`.

## Limitations

- Small, noisy evaluation: **32 bench items, keyword scoring** (expansion to 149 items pending); the general-ability
  check has 4 items and dropped one. No LLM-judge or human review of closed-book answers yet.
- Alquimia items dropped (0.75 → 0.47). Closed-book answers can still confabulate; prefer research mode with sources
  for anything that needs a citation.
- Research aid on the history and doctrines of esoteric traditions; not religious, medical, legal or financial advice.
- Training data includes third-party documents; the data is **not** distributed and is not covered by this license.

## License and attribution

- Adapter weights: **MIT**, © 2026 Astaron Eremita. Attribution required: credit **"ARCANA by Astaron Eremita"**
  and keep the license notice when you use, modify or redistribute.
- Base model Qwen3-8B: **Apache-2.0** (Qwen team). Its license and notices must be kept with any redistribution.
- Training data, documents and OCR transcriptions are not part of this release and are not licensed here.
