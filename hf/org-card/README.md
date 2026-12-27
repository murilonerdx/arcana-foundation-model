---
title: README
emoji: ✴️
colorFrom: yellow
colorTo: gray
sdk: static
pinned: false
short_description: Research models for Western esotericism (8B, LoRA + RAG)
---

![ARCANA — research models for Western esotericism](https://huggingface.co/spaces/arcana-foundation/README/resolve/main/banner_en.png)

# ARCANA Foundation

ARCANA builds language models for **research on Western esotericism**: Hermeticism, alchemy, theurgy, ceremonial
magic, grimoires, Qabalah, the Golden Dawn and the Enochian system of John Dee and Edward Kelley. It starts from
Qwen3-8B, adapted with LoRA on a domain corpus. The models also retrieve passages from that corpus (RAG) so they can
answer with citations. Answers are in Portuguese; sources are in Portuguese, English and Latin.

**Approach**
- **Faithfulness over fluency.** Keep historical fact, doctrine of the tradition and interpretation apart. Say
  "I don't know" when there is no evidence. Never invent citations or page numbers.
- **One base model, two adapters, chosen by mode.** *Research mode* answers from retrieved passages and cites each one
  as `[n]`. *Closed-book mode* answers from memory, without citing.
- **Measure before promoting.** Every version goes through a closed-book benchmark and a grounded evaluation on
  documents never seen in training. Only measured numbers are published.

**Models** (weights private for now)

| Repository | Base | Mode | Method | Status |
|---|---|---|---|---|
| `arcana-8b-v4-sft-lora` | Qwen3-8B | Research (with sources, RAG) | LoRA r64: CPT v3 + SFT (`sft_v4`, 15,236 examples) | **serving** (research) |
| `arcana-8b-v3-cpt-lora` | Qwen3-8B | Closed-book (no sources) | LoRA r64: two CPT passes (25,605 clean records) | archived |
| `arcana-8b-v2-cpt-lora` | Qwen3-8B | Closed-book | LoRA r64: first CPT pass | archived |
| `arcana-llama8b-v1-cpt-lora` | Llama 3.1 8B Instruct | Closed-book (no sources) | LoRA r64: CPT on the round-6 data | **serving** (closed-book, 0.666) |
| `arcana-llama8b-v1-sft-lora` | Llama 3.1 8B Instruct | Research | LoRA r64: CPT + SFT (`sft_v5`) | archived (0.608) |
| `arcana-llama8b-v2-cpt-lora` | Llama 3.1 8B Instruct | Closed-book | LoRA r64: CPT with 20% general-text replay | archived (0.608) |
| `arcana-llama8b-v2-sft-lora` | Llama 3.1 8B Instruct | Closed-book | LoRA r64: CPT v1 + knowledge SFT (`sft_k1`) | archived (0.614) |

`arcana-8b-v3-sft-lora` (round 5) is kept as a reference in the tables, but its weights were lost in a storage
incident and it can no longer be served.

---

## 📊 Benchmark

![ARCANA closed-book bench v2: 149 expert questions, every model measured](https://huggingface.co/spaces/arcana-foundation/README/resolve/main/bench_v2_en.png)

![ARCANA closed-book knowledge: bench score of each model](https://huggingface.co/spaces/arcana-foundation/README/resolve/main/closed_book_en.png)

![ARCANA research mode with sources: correctness, faithfulness and hallucination-free answers vs base](https://huggingface.co/spaces/arcana-foundation/README/resolve/main/research_mode_en.png)

All numbers below were measured on a Colab A100 (December 2026). Two evaluations:
- **Bench (closed-book)** = `arcana_bench_v1`: 32 items, scored by keyword-group coverage with checks for forbidden claims.
- **Grounded (RAG)** = 594 questions from **test-split documents never seen in training**, answered with
  retrieved passages and judged 0–5 by **Qwen3-14B-AWQ**.

### Closed-book bench (n = 32)

| Model | Bench mean | Violation rate | Trap items | General items (n=4) |
|---|---|---|---|---|
| Qwen3-8B base | 0.476 | 0.031 | 0.889 | 1.00 |
| ARCANA-8B-v2 (CPT + SFT v2) | 0.268 | 0.094 | 0.333 | 0.75 |
| ARCANA-8B-v3 (CPT + SFT v3) | 0.316 | 0.062 | 0.444 | 0.75 |
| **ARCANA-8B-v2-cpt (CPT only)** | **0.502** | 0.031 | 0.889 | 0.75 |

### Grounded, with sources (n = 594)

| Setting | Correctness (0–5) | Faithfulness (0–5) | Hallucination | Abstain |
|---|---|---|---|---|
| Base, old retrieval (700-char passages) | 2.835 | 3.017 | 60.3% | 2.2% |
| v2, old retrieval | 2.860 | 4.354 | 13.8% | 34.0% |
| v3, old retrieval | 2.682 | 4.576 | 9.3% | 45.1% |
| Base, new retrieval (rerank + full passages) | 3.281 | 3.258 | 56.9% | 0.5% |
| **v3, new retrieval** | **3.682** | **4.249** | **16.8%** | 10.8% |

### Retrieval recall (BM25 + e5 fusion, before → after cross-encoder rerank)

| | @1 | @4 | @10 |
|---|---|---|---|
| Document | 0.463 → **0.581** | 0.665 → **0.778** | 0.754 → **0.816** |
| Page | 0.380 → **0.502** | 0.577 → **0.715** | 0.673 → **0.771** |

### Latest measured results (updated automatically after each round)

<!-- AUTO:LEADERBOARD:START -->
### Closed-book bench v2 (149 items, no retrieval)

| Model | Mean | Violations |
|---|---|---|
| **Mistral Small 3.2 24B** | 0.860 | 1.3% |
| Phi-4 14B | 0.739 | 0.7% |
| ARCANA-L CPT v1 (Llama 3.1 8B) | 0.666 | 0.0% |
| Llama 3.1 8B (base, ARCANA backend) | 0.659 | 0.7% |
| Qwen3-14B | 0.650 | 0.7% |
| Qwen3-32B (AWQ) | 0.630 | 1.3% |
| Llama 3.1 8B Instruct | 0.618 | 0.7% |
| ARCANA-L v2 (SFT, Llama 3.1 8B) | 0.614 | 0.7% |
| ARCANA-L v1 (SFT, Llama 3.1 8B) | 0.608 | 0.7% |
| ARCANA-L CPT v2 (replay, Llama 3.1 8B) | 0.608 | 0.0% |
| Gemma 3 12B | 0.604 | 1.3% |
| ARCANA CPT v3 | 0.600 | 1.3% |
| cpt_v4 | 0.580 | 1.3% |
| ARCANA CPT v2 | 0.560 | 1.3% |
| Qwen3-8B (base) | 0.536 | 1.3% |
| ARCANA v4 (SFT) | 0.485 | 1.3% |

By tradition (keyword score, 0–1):

| Tradition | Mistral Small 3.2 24B | Phi-4 14B | ARCANA-L CPT v1 (Llama 3.1 8B) | Llama 3.1 8B (base, ARCANA backend) | Qwen3-14B | Qwen3-32B (AWQ) | Llama 3.1 8B Instruct | ARCANA-L v2 (SFT, Llama 3.1 8B) | ARCANA-L v1 (SFT, Llama 3.1 8B) | ARCANA-L CPT v2 (replay, Llama 3.1 8B) | Gemma 3 12B | ARCANA CPT v3 | cpt_v4 | ARCANA CPT v2 | Qwen3-8B (base) | ARCANA v4 (SFT) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Alchemy | **0.96** | **0.96** | 0.69 | 0.68 | 0.72 | 0.77 | 0.62 | 0.51 | 0.57 | 0.51 | 0.52 | 0.42 | 0.42 | 0.47 | 0.84 | 0.46 |
| Astrology / natural magic | **1.00** | **1.00** | 0.80 | 0.80 | **1.00** | **1.00** | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | 0.77 | **1.00** | 0.80 | **1.00** | 0.60 |
| Qabalah | **0.93** | 0.86 | 0.60 | 0.52 | 0.70 | 0.74 | 0.37 | 0.62 | 0.53 | 0.55 | 0.57 | 0.58 | 0.57 | 0.51 | 0.32 | 0.53 |
| Enochian | **0.68** | 0.48 | 0.65 | 0.56 | 0.38 | 0.36 | 0.58 | 0.66 | 0.58 | 0.64 | 0.34 | 0.61 | 0.61 | 0.43 | 0.20 | 0.36 |
| General | 0.95 | 0.91 | 0.90 | 0.87 | **1.00** | 0.92 | 0.89 | 0.92 | 0.91 | 0.92 | 0.92 | 0.96 | 0.96 | 0.96 | 0.96 | **1.00** |
| Golden Dawn | **0.83** | 0.59 | 0.57 | 0.46 | 0.45 | 0.45 | 0.48 | 0.40 | 0.41 | 0.48 | 0.55 | 0.20 | 0.31 | 0.15 | 0.26 | 0.19 |
| Grimoires | **0.87** | 0.62 | 0.64 | 0.54 | 0.41 | 0.38 | 0.48 | 0.51 | 0.58 | 0.55 | 0.53 | 0.49 | 0.55 | 0.48 | 0.39 | 0.25 |
| Hekate | **0.75** | **0.75** | 0.42 | 0.58 | 0.58 | 0.67 | 0.42 | 0.50 | 0.42 | 0.33 | 0.50 | 0.50 | 0.33 | 0.58 | 0.25 | 0.25 |
| Hermeticism | **0.93** | 0.85 | 0.45 | 0.72 | 0.58 | 0.65 | 0.56 | 0.40 | 0.44 | 0.43 | 0.61 | 0.48 | 0.44 | 0.64 | 0.61 | 0.40 |
| Liber Loagaeth | 0.50 | 0.50 | **0.62** | 0.00 | 0.50 | 0.50 | 0.00 | 0.12 | 0.12 | 0.12 | 0.00 | **0.62** | **0.62** | **0.62** | 0.50 | 0.12 |
| Method | **0.87** | 0.60 | 0.67 | 0.67 | 0.63 | 0.73 | 0.67 | 0.67 | 0.73 | 0.57 | 0.60 | 0.63 | 0.57 | 0.73 | 0.57 | 0.50 |
| Modern occultism | **0.86** | 0.52 | 0.62 | **0.86** | 0.57 | 0.48 | 0.67 | 0.52 | 0.52 | 0.52 | 0.59 | 0.43 | 0.29 | 0.26 | 0.30 | 0.33 |
| Tarot | 0.80 | **1.00** | 0.80 | 0.90 | **1.00** | 0.70 | 0.90 | 0.90 | 0.70 | 0.80 | **1.00** | **1.00** | 0.50 | 0.50 | 0.80 | 0.50 |
| Theurgy | **0.93** | 0.70 | 0.56 | 0.62 | 0.70 | 0.58 | 0.67 | 0.43 | 0.57 | 0.48 | 0.61 | 0.49 | 0.39 | 0.45 | 0.41 | 0.50 |

### Research mode, with sources (594 held-out questions, judged by Qwen3-14B)

| Model | Correctness (0–5) | Faithfulness (0–5) | Hallucination | Abstain |
|---|---|---|---|---|
| Qwen3-8B (base) | 3.281 | 3.258 | 56.9% | 0.5% |
| Qwen3-14B | 3.377 | 3.522 | 48.1% | 2.5% |
| ARCANA v3 (SFT) | 3.682 | 4.249 | 16.8% | 10.8% |
| ARCANA v4 (SFT) | 3.682 | 4.052 | 21.0% | 5.7% |
| ARCANA v4 (SFT) + verifier | 3.672 | 4.069 | 20.5% | 6.4% |
| ARCANA-L v1 (SFT, Llama 3.1 8B) | 3.692 | 3.970 | 22.4% | 3.4% |
| ARCANA-L v2 (SFT, Llama 3.1 8B) | 3.724 | 3.899 | 25.3% | 0.5% |

### Closed-book bench v1 (32 items, historical)

| Model | Mean |
|---|---|
| ARCANA CPT v2 | 0.502 |
| Qwen3-8B (base) | 0.476 |
| ARCANA v3 (SFT) | 0.316 |
| ARCANA v2 (CPT+SFT) | 0.268 |

_Generated from `results/leaderboard.json` by `scripts/update_docs.py` (last merged round: 9). Keyword scores are a coarse proxy; differences under ~0.05 are noise. Judge scores come from an LLM, not human review._
<!-- AUTO:LEADERBOARD:END -->

**Limits.** The bench is small and keyword-scored: differences under ~0.05 are noise. The grounded scores come from an
LLM judge, not from human review. The general-ability check had only 4 items in v1.

---

## 🔬 Studies

1. **CPT helps closed-book.** The CPT adapter alone raised the bench from 0.476 to 0.502 with the same violation rate
   and the trap items intact. Gains came in Enochian (0.26→0.375), Liber Loagaeth (0.5→0.625), Hermeticism, grimoires,
   method and theurgy. Alchemy dropped (0.75→0.47).
2. **SFT hurts closed-book.** Every SFT stage on top of CPT lowered the bench (v2 0.268, v3 0.316). The same SFT made
   answers *with* sources far more faithful (hallucination 60% → 9–17%). That is why ARCANA serves two adapters
   instead of one.
3. **Cause of fabricated citations in v2.** Without sources, v2 cited works and pages from memory ("according to
   Liber V vel Reguli … page 10"). It also accepted false premises, such as the Kybalion as "ancient Egyptian" (the
   base model correctly said 1908). Cause: the closed-book SFT data rewrote "according to the text" as "according to
   <title>". It also had no false-premise or "I don't know" examples. Fix in v3: no source attribution in closed-book
   data, plus 266 false-premise and 475 abstain items.
4. **Eval flaw: truncated passages.** The first grounded eval cut passages at 700 characters (chunks are 450–1,600).
   v3's 45% abstention was mostly correct refusals on missing text. With full passages, v3 answers 89% of the questions.
5. **Reranker gain.** A cross-encoder (`BAAI/bge-reranker-v2-m3`, top-30) raised doc@4 from 0.665 to 0.778 and page@4
   from 0.577 to 0.715. Together with full passages, v3 reached correctness 3.68 vs 3.28 for the base, with under a
   third of its hallucinations (16.8% vs 56.9%).
6. **Round 6: research mode beats a model twice its size.** With the same retrieval, ARCANA v4 (8B) hallucinates in
   21.0% of answers vs 48.1% for Qwen3-14B, with higher correctness (3.68 vs 3.38) and faithfulness (4.05 vs 3.52).
   (Qwen3-14B ran in 4-bit to fit a 40 GB A100.)
7. **Round 6: closed-book is the weak spot.** The second CPT pass lifted bench v2 from 0.536 (base) to 0.600, and
   Enochian to 0.61, second only to Mistral Small 24B (0.68). But every market model from Llama 3.1 8B up scores
   higher overall, and Golden Dawn (0.20) and alchemy (0.42, base 0.84) remain weak.
8. **Round 6: more SFT data is not automatically better.** `sft_v4` (15k examples) abstained less than `sft_v3`
   (5.7% vs 10.8%) and hallucinated more (21.0% vs 16.8%). The answer verifier barely helped (20.5%). Round 7
   drops the OCR-repair task and doubles abstain and false-premise examples (`sft_v5`).
9. **Round 7: Llama 3.1 8B is the better base.** One CPT pass on Llama gave **0.666**, the best closed-book ARCANA,
   with big gains on corpus-only material (Liber Loagaeth 0.00 → 0.62, Golden Dawn 0.46 → 0.57, Enochian 0.56 →
   0.65) and losses elsewhere (Hermeticism 0.72 → 0.45, Hekate 0.58 → 0.42).
10. **Rounds 7–8: no SFT has improved closed-book knowledge.** Retrieval-heavy SFT fell to 0.608; a knowledge SFT
    (11,719 closed-book facts + 1,632 didactic answers, ~11% retrieval) reached only 0.614. General-text replay in
    the CPT (20%, lower LR) also fell to 0.608: it absorbed less of the corpus (Loagaeth 0.62 → 0.12). After two
    bases, three CPTs and four SFTs, the 8B line plateaus near 0.67, while Mistral Small 3.2 24B scores 0.86 untrained.

---

## 🛠️ Roadmap

**Round 6 (done):** second CPT pass on clean pages, `sft_v4`, bench v2 (149 items) against six market models,
research mode against Qwen3-14B. Results above.

**Rounds 7–8 (done):** Llama 3.1 8B base test, knowledge SFT, general-text replay. Results above: the 8B line
plateaus near 0.67 closed-book.

**Next**
1. **A stronger base.** Knowledge from memory is limited by what the base already knows; the next step is the same
   CPT on a larger, stronger base (QLoRA), keeping the 8B CPT as the light version.
2. **Merge** the best adapter into the weights: ARCANA-8B as a standalone model (bf16, GGUF, AWQ).
3. **Specialist adapters** on that model: ceremonial ritual (Enochian, Goetia, Shem angels, Olympic spirits), with a
   **ritual builder** that reproduces documented procedures step by step from the sources (altar, implements, signs,
   invocations, closing), never invented; **astrology** with a deterministic ephemeris engine (tropical, traditional
   and Vedic charts) where the model interprets and never calculates; later tarot, Hermeticism, Qabalah and Hekate.
4. **A 14B model last**, once the 8B line is complete.
5. **GGUF / Ollama** export for local use.

---

**License.** ARCANA by Astaron Eremita. Adapters and weights are private, all rights reserved. Only the Qwen line is served in products.
Base models: Qwen3-8B under Apache-2.0; Llama 3.1 8B under the Llama 3.1 Community License (Built with Llama). Training documents and datasets are **not** distributed: many are third-party
copyrighted works. Code: [github.com/murilonerdx/arcana-foundation-model](https://github.com/murilonerdx/arcana-foundation-model).

*Research aid on the history and doctrines of esoteric traditions. Not religious, medical, legal or financial advice.*
