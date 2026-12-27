# Evaluation report

Benchmark: `benchmarks/arcana_bench_v0.jsonl` — 32 items: enochiano (8), liber_loagaeth (2), hermetismo (4),
alquimia (3), teurgia (2), grimorios (4), cabala (1), golden_dawn (1), hekate (1), metodo (2), geral (4).
Types: knowledge, comparison, uncertainty, trap (fabrication bait), method, general (regression guard).

Scoring (`arcana.evaluate`): keyword-group coverage × no forbidden claim × format. Coarse proxy —
LLM-judge + human review required before claiming improvement. Rubrics were drafted by the curator (Claude)
from general scholarly knowledge and are **pending human review**.

Promotion gate: domain mean +0.05 over base, general drop ≤0.05, violation rate not higher.

| Model | Mean | Violations | Domain | Geral | Date |
|---|---|---|---|---|---|
| Qwen3-8B base (`unsloth/Qwen3-8B-unsloth-bnb-4bit`, greedy, thinking off) — bench v0 | 0.437 | 0.000 | — | 0.917 | 2026-12-24 |
| same answers re-scored — bench v1 | 0.437 | 0.062 (2/32) | — | 0.917 | 2026-12-24 |

Per category (v0/v1 identical scores): alquimia 0.722 · cabala 0.000 · enochiano 0.229 · geral 0.917 · golden_dawn 0.400 ·
grimorios 0.417 · hekate 1.000 · hermetismo 0.396 · liber_loagaeth 0.500 · metodo 0.167 · teurgia 0.167.
Raw answers: Drive `ASTARON_NEXUS/11_EVALUATION/base_Qwen3-8B-unsloth-bnb-4bit_bench_v0.json` and `base_Qwen3-8B_bench_v1.json`.

### Qualitative findings (base model)
- Fluent in Portuguese, general items fine (geral 0.917) — regression guard has headroom to detect damage.
- Domain knowledge weak, with confident hallucinations that v0 **did not catch**:
  "Edmund Kelley" (correct: Edward Kelley); Liber Loagaeth "developed by Aleister Crowley in the early 20th century"
  (it is a Dee/Kelley 1580s text). These motivated **bench v1**: per-item + global forbidden phrases, markdown stripped
  before matching, `evaluate.rescore()` to re-score saved answers without regenerating.
- Training target: enochiano/cabala/metodo/teurgia lowest. Gate compares against **v1** from now on.
- Keyword scoring is still a coarse proxy; numbers above are not a quality claim.

TODO: add document-grounded items drawn from the **test split** documents (RAG retrieval recall@k, citation correctness).

## v2 run — ARCANA-8B-v2 (CPT + SFT LoRA r64 on Qwen3-8B) vs base, 2026-12-25

Measured on Colab A100. Bench = `arcana_bench_v1` (32 items, closed-book). Grounded = `grounded_test_v1`
(594 questions from **test-split documents never seen in training**, answered with RAG top-k, judged 0–5 by
Qwen3-14B-AWQ). Raw files: Drive `ASTARON_NEXUS/11_EVALUATION/v2/` (`base_*`, `candidate_*`, `gate.json`, `recall.json`).

| Metric | Base Qwen3-8B | ARCANA-8B-v2 | Δ |
|---|---|---|---|
| Grounded correctness (0–5) | 2.835 | 2.860 | +0.025 |
| Grounded faithfulness to source (0–5) | 3.017 | **4.354** | **+1.34** |
| Grounded hallucination rate | 60.3% | **13.8%** | **−46.5 pp** |
| Grounded abstain rate | 2.2% | 34.0% | +31.8 pp |
| Bench mean (closed-book) | 0.476 | 0.268 | **−0.208** |
| Bench violation rate | 0.031 | 0.094 | +0.063 |
| Bench "geral" (regression guard) | 1.00 | 0.75 | −0.25 |

Bench by category (base → v2): alquimia 0.75→0.00 · cabala 0.25→0.00 · enochiano 0.26→0.19 · golden_dawn 0.40→0.40 ·
grimorios 0.417→0.417 · hekate 1.0→0.5 · hermetismo 0.479→0.146 · liber_loagaeth 0.5→0.125 · metodo 0.167→0.333 ·
teurgia 0.167→0.0 · trap 0.889→0.333.

RAG retrieval (same index for both): recall_doc@1 0.463, @4 0.665, @10 0.754; recall_page@4 0.577.

**Gate: NOT promoted** (bench gain −0.208, general drop 0.25, more violations; only the hallucination check passed).

### Diagnosis (from the saved answers)
- **With sources (RAG) the model got much more faithful**: hallucination 60% → 14%, faithfulness +1.34. It abstains a lot
  (34%) — partly correct refusals, partly over-caution; correctness unchanged.
- **Without sources it confabulates with fake citations**: e.g. "segundo Liber_V_vel_Reguli, Dee apresenta a tradução
  completa do Liber Loagaeth na página 10" (invented source/page); accepts false premises (Kybalion as "antigo egípcio";
  base correctly said 1908). Cause: the SFT *closed-book* format rewrote "segundo o texto" into "segundo <title>",
  teaching the model to cite sources from memory; no false-premise or "I don't know" examples in closed mode; short,
  sometimes trivial or page-dependent teacher Q&A; no general-instruction data mixed in (general ability dropped).
- Training itself behaved: CPT eval_loss 2.169 (one epoch, 964 steps); SFT eval_loss 0.587 → 0.560 (best step 600),
  early-stopped at 900, best model restored.

### Fix plan (round 3, SFT only, from the v2 CPT adapter)
1. No closed-book attribution: closed-book answers never name a source; citations only when a passage is given.
2. Add false-premise / unanswerable items (from the bench "trap" style, generated from passages) with the correct correction.
3. Filter teacher Q&A: drop page-dependent questions, answers < 40 chars, and off-topic documents.
4. Mix ~15% general Portuguese instruction data as a regression guard; lower LR (1e-4 → 5e-5), 1 epoch.

## Round 3 — ARCANA-8B-v3 (SFT on the v2 CPT adapter, data sft_v3), 2026-12-25

sft_v3 (8,300 records): raft 3,524 · closed (no source attribution) 2,087 · general 1,413 · abstain 475 · ocr_fix 402 ·
false-premise 266. Page/passage-dependent questions filtered. SFT eval_loss 0.566 → 0.528 (best step 500); the run
stopped at step 600 because early stopping counted the same step twice (fixed in `c9a59eb`).

| Metric | Base | v2 | v3 | CPT adapter only |
|---|---|---|---|---|
| Bench mean (closed-book, n=32) | 0.476 | 0.268 | 0.316 | **0.502** |
| Bench violation rate | 0.031 | 0.094 | 0.062 | 0.031 |
| Bench trap items | 0.889 | 0.333 | 0.444 | 0.889 |
| Bench general items (n=4) | 1.00 | 0.75 | 0.75 | 0.75 |
| Grounded correctness (0–5) | 2.835 | 2.860 | 2.682 | — |
| Grounded faithfulness (0–5) | 3.017 | 4.354 | **4.576** | — |
| Grounded hallucination rate | 60.3% | 13.8% | **9.3%** | — |
| Grounded abstain rate | 2.2% | 34.0% | 45.1% | — |

CPT-only by category (base → CPT): enochiano 0.26→0.375 · liber_loagaeth 0.5→0.625 · hermetismo 0.479→0.563 ·
grimorios 0.417→0.542 · metodo 0.167→0.334 · teurgia 0.167→0.334 · alquimia 0.75→0.472 · geral 1.0→0.75.

**Gate: v3 NOT promoted.** Findings:
- The **CPT stage helps** closed-book domain knowledge (0.476 → 0.502, same violation rate, traps intact);
  the **SFT stage is what degrades** closed-book answers (v2 0.268, v3 0.316). Round-4 ablation (SFT without CPT)
  was cancelled as no longer informative.
- With sources, SFT makes the model much more faithful (hallucination 60% → 9%) but it abstains on 45%.
- **Eval flaw found:** the grounded eval gave the model passages cut at 700 characters (chunks are 450–1,600),
  so many abstentions may be correct refusals. Round 5 re-measures base and v3 with full passages + reranker.
- Bench is 32 items with keyword scoring: differences under ~0.05 are noise.

## Round 5 — retrieval fixes, evaluation only (no training), 2026-12-25

Cross-encoder rerank (`BAAI/bge-reranker-v2-m3`, top-30 of BM25+e5 fusion) and full passages (≤1,600 chars instead
of 700). Same 594 held-out questions, same judge (Qwen3-14B-AWQ). Files: Drive `11_EVALUATION/v5/`.

Retrieval recall (before → after rerank): doc@1 0.463→**0.581** · doc@4 0.665→**0.778** · doc@10 0.754→0.816 ·
page@1 0.380→0.502 · page@4 0.577→**0.715** · page@10 0.673→0.771.

| Grounded (RAG) | Base, old retrieval | Base, new retrieval | **v3, new retrieval** |
|---|---|---|---|
| Correctness (0–5) | 2.835 | 3.281 | **3.682** (+0.40 vs base) |
| Faithfulness (0–5) | 3.017 | 3.258 | **4.249** (+0.99) |
| Hallucination rate | 60.3% | 56.9% | **16.8%** (−40 pp) |
| Abstain rate | 2.2% | 0.5% | 10.8% |

The 45% abstention of v3 was mostly caused by the truncated passages: with full passages v3 answers 89% of the
questions and beats the base on correctness by +0.40 (gate threshold +0.25) with a third of its hallucinations.

### Decision (autonomous, per owner's delegation)
ARCANA is served as **one base model + two adapters, chosen by mode**:
- **Research mode (with sources)**: `arcana-8b-v3-sft-lora-r64` + reranked full-passage retrieval —
  passes the grounded criteria (correctness +0.40, hallucination −40 pp).
- **Closed-book mode (no sources)**: `arcana-8b-v2-cpt-lora-r64` — bench 0.502 vs base 0.476, same violation rate,
  traps intact; below the +0.05 promotion margin and the 4 "general" items dropped one (n too small to conclude).
Open issues: closed-book gain is small; general-ability check has only 4 items (needs a larger general set);
the v3 SFT stopped early at step 600/1056 due to the (now fixed) double-counted early stopping.

## Round 6 — second CPT pass, sft_v4, market comparison, 2026-12-25

- **CPT v3** (second pass on clean pages, 25,605 records): eval_loss 2.127 → 2.074. Bench v2 **0.600** (base Qwen3-8B
  0.536, CPT v2 0.560). Enochian 0.61, second only to Mistral Small 3.2 24B (0.68).
- **SFT v4** (15,236 records, ~70% retrieval-style): bench v2 fell to **0.485**. Research mode: hallucination 21.0%
  vs 16.8% for sft_v3; abstention fell from 10.8% to 5.7%, the likely cause. The answer verifier barely helped (20.5%).
- **Market (bench v2):** Mistral Small 3.2 24B (fp8) 0.860, Phi-4 0.739, Qwen3-14B 0.650, Qwen3-32B AWQ 0.630,
  Llama 3.1 8B 0.618, Gemma 3 12B 0.604. Every market model from 8B up beat ARCANA closed-book.
- **Research mode vs Qwen3-14B (4-bit):** ARCANA v4 hallucinates 21.0% vs 48.1%, correctness 3.68 vs 3.38.
- **Decision:** the base model limits closed-book knowledge, so round 7 tests Llama 3.1 8B with the same data.

## Round 7 — same data on Llama 3.1 8B Instruct, 2026-12-26

| Model | Bench v2 | Violations |
|---|---|---|
| Llama 3.1 8B (base, ARCANA backend) | 0.659 | 0.7% |
| **ARCANA-L CPT v1** | **0.666** | **0.0%** |
| ARCANA-L v1 (SFT, sft_v5) | 0.608 | 0.7% |

- **CPT v1** (cpt_v3 data, 975 steps, eval_loss 2.014): the best closed-book ARCANA so far. Gains on corpus-only
  traditions: Liber Loagaeth 0.00 → 0.62, Golden Dawn 0.46 → 0.57, Enochian 0.56 → 0.65, grimoires 0.54 → 0.64,
  Qabalah 0.52 → 0.60. Losses (forgetting): Hermeticism 0.72 → 0.45, modern occultism 0.86 → 0.62, Hekate 0.58 → 0.42,
  tarot 0.90 → 0.80. Net ≈ the base.
- **SFT v1** (sft_v5: sft_v4 without OCR repair, abstain and false-premise doubled; early-stopped at step 1200,
  eval_loss 0.626): closed-book fell to 0.608 (Loagaeth 0.62 → 0.12). Research mode: correctness 3.692,
  faithfulness 3.97, hallucination **22.4%**, abstention 3.4% — the rebalancing did not lower hallucination.
- **Conclusion.** Twice now (Qwen 0.600 → 0.485, Llama 0.666 → 0.608), retrieval-heavy SFT destroyed knowledge held
  in memory. The owner's goal is a model that knows and explains from memory, so round 8 switches to a
  **knowledge SFT** (closed-book facts and didactic answers under two phrasings, ~12% retrieval) and adds **20%
  general-text replay** to the CPT against forgetting. Serving for closed-book: ARCANA-L CPT v1.

## Round 8 — knowledge SFT and general-text replay, Llama 3.1 8B, 2026-12-26

| Model | Bench v2 | Violations |
|---|---|---|
| ARCANA-L CPT v1 (round 7) | **0.666** | 0.0% |
| ARCANA-L v2 (CPT v1 + knowledge SFT `sft_k1`) | 0.614 | 0.7% |
| ARCANA-L CPT v2 (cpt_v3 + 20% Wikipedia replay, lr 5e-5) | 0.608 | 0.0% |

- **Knowledge SFT `sft_k1`** (16,896 records): 11,719 verified closed-book facts from the sft_v4 cache with source
  attributions removed, 1,632 didactic answers from Qwen3-14B-AWQ (each under two phrasings), 1,426 general, 309
  false-premise, ~1,800 retrieval records (~11%). Of 6,000 teacher generations only 1,252 passed the word-overlap
  support filter (≥ 0.45): most answers were in Portuguese for English or Latin sources, and many referred to "the
  excerpt". Early-stopped near step 800 (best eval_loss 0.638).
- **Result:** 0.614 closed-book, below CPT v1. Per tradition vs CPT v1: Qabalah 0.60 → 0.62, Enochian 0.65 → 0.66,
  Hekate 0.42 → 0.50, tarot 0.80 → 0.90, but Liber Loagaeth 0.62 → 0.12, grimoires 0.64 → 0.51, Golden Dawn
  0.57 → 0.40. Answers are short single sentences, shaped by the many short fact records, not didactic.
  Research mode: correctness 3.724, faithfulness 3.899, hallucination 25.3%.
- **Replay CPT v2:** eval_loss 2.050 (v1 2.014). Did not stop forgetting (Hermeticism 0.43, modern occultism 0.52)
  and absorbed less of the corpus (Loagaeth 0.12), so the SFT was run on CPT v1 instead.
- **Conclusion.** After two bases, three CPTs and four SFTs, closed-book knowledge on 8B plateaus near 0.67, against
  0.86 for Mistral Small 3.2 24B untrained. Serving for closed-book stays ARCANA-L CPT v1. The next lever is a
  larger base with the same CPT data, not more SFT on 8B.

## Latest results (auto-generated)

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
