---
license: other
license_name: arcana-private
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
- rag
- esotericism
- history-of-religion
---

# ARCANA-8B-v3 — SFT LoRA (research mode, with sources)

ARCANA research LoRA adapter for Western esotericism, on top of Qwen3-8B. Built to answer **with sources**:
it receives retrieved passages (RAG) and answers in Portuguese, citing them as `[n]`.

> ⚠️ Private research release. Not for public redistribution until the owner authorizes it.

> **Archived.** The weights of this adapter were lost in a storage incident during round 5; this card keeps its
> measured results as a reference. The serving research adapter is now `arcana-8b-v4-sft-lora`.

## Model details

| | |
|---|---|
| Base | `Qwen/Qwen3-8B` (trained from `unsloth/Qwen3-8B`, same weights, bf16) |
| Method | LoRA r=64, alpha=64, dropout 0, targets `q,k,v,o,gate,up,down_proj`, bf16 on A100 |
| Training | Stage 1: continued pre-training (CPT) on the domain corpus = [`arcana-8b-v2-cpt-lora`](https://huggingface.co/arcana-foundation/arcana-8b-v2-cpt-lora); stage 2: SFT of the **same adapter** on `sft_v3` (8,300 records), lr 5e-5, best step 500 of 600 (SFT eval_loss 0.566 → 0.528) |
| `sft_v3` mix | RAFT-style answers with passages 3,524 · closed-book (no source attribution) 2,087 · general Portuguese instructions 1,413 · abstain 475 · OCR fix 402 · false premise 266 |
| Run id | `arcana-8b-v3-sft-lora-r64` |
| Languages | Portuguese (answers); sources in Portuguese, English and Latin |

## Evaluation (measured)

594 held-out questions from **test-split documents never seen in training**, answered with RAG
(BM25 + e5 fusion, cross-encoder rerank `BAAI/bge-reranker-v2-m3` over top-30, full passages ≤1,600 chars),
judged 0–5 by **Qwen3-14B-AWQ** (round 5, 2026-12-25).

| Grounded (RAG) | Base Qwen3-8B | **ARCANA-8B-v3** |
|---|---|---|
| Correctness (0–5) | 3.281 | **3.682** (+0.40) |
| Faithfulness to sources (0–5) | 3.258 | **4.249** (+0.99) |
| Hallucination rate | 56.9% | **16.8%** (−40 pp) |
| Abstain rate | 0.5% | 10.8% |

Retrieval recall with rerank: doc@1 0.581 · doc@4 0.778 · page@4 0.715.

Closed-book (no sources) this adapter is **worse** than the base: bench mean 0.316 vs 0.476
(`arcana_bench_v1`, n=32). For questions without sources use the closed-book adapter
[`arcana-8b-v2-cpt-lora`](https://huggingface.co/arcana-foundation/arcana-8b-v2-cpt-lora).

## Serving scheme: one base, two adapters

| Mode | Adapter | Why |
|---|---|---|
| Research (with retrieved sources) | **arcana-8b-v3-sft-lora** (this repo) | correctness +0.40, hallucination −40 pp vs base |
| Closed-book (no sources) | arcana-8b-v2-cpt-lora | bench 0.502 vs base 0.476, same violation rate |

## How to use (PEFT)

Requires access to this private repo (`huggingface-cli login` or `HF_TOKEN`).

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE = "Qwen/Qwen3-8B"
tok = AutoTokenizer.from_pretrained("arcana-foundation/arcana-8b-v3-sft-lora")
base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base, "arcana-foundation/arcana-8b-v3-sft-lora", adapter_name="research")
# optional: closed-book adapter on the same base, switch per request
model.load_adapter("arcana-foundation/arcana-8b-v2-cpt-lora", adapter_name="closed")
model.set_adapter("research")

# English translation of the training prompt. The adapter was trained and evaluated with the Portuguese original
# (see src/arcana/sftgen.py, SYSTEM_RAG); for best results use that original text and its labels.
SYSTEM_RAG = ("You are ARCANA, a researcher of esoteric traditions (Hermeticism, alchemy, theurgy, ceremonial magic, "
              "Qabalah, Golden Dawn, the Enochian system). Answer in Portuguese using ONLY the sources provided, "
              "cite them as [n] and distinguish historical fact, doctrine of the tradition and interpretation. "
              "If the sources are not enough, say so clearly.")
passages = [("Source title", 12, "text of the retrieved passage ...")]
src = "\n\n".join(f"[{i+1}] {t}, p. {p}\n{x}" for i, (t, p, x) in enumerate(passages))
msgs = [{"role": "system", "content": SYSTEM_RAG},
        {"role": "user", "content": f"Sources:\n{src}\n\nQuestion: What does the source say about ...?"}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, return_tensors="pt").to(model.device)
out = model.generate(ids, max_new_tokens=768, do_sample=False)
print(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
```

This is the prompt format used in training and evaluation (a sources block with `[n] title, p. page`, then the question),
shown here in English translation; the model was trained with the Portuguese prompt. Thinking mode off, greedy decoding. Retrieval code: `src/arcana/rag.py` in the project repository.

## Limitations

- Evaluated with an **LLM judge** (Qwen3-14B-AWQ), not human review; scores are a proxy.
- The closed-book bench has only **32 items with keyword scoring** (expansion to 149 items pending); differences under ~0.05 are noise. The general-ability check has only 4 items.
- The SFT stopped early at step 600 of 1,056 (an early-stopping bug, since fixed); a full run may differ.
- Still hallucinates on ~17% of grounded answers and abstains on ~11%. Always check the cited passages.
- Covers the history and doctrines of esoteric traditions as a research aid. It is not a source of religious,
  medical, legal or financial advice.
- Training data includes third-party documents; the data is **not** distributed and is not covered by this license.

## License and attribution

- Adapter weights: **private, all rights reserved**, © 2026 Astaron Eremita. Not licensed for use or redistribution;
  trained partly on protected books, so the weights are kept private.
- Base model Qwen3-8B: **Apache-2.0** (Qwen team). Its license and notices must be kept with any redistribution.
- Training data, documents and OCR transcriptions are not part of this release and are not licensed here.
