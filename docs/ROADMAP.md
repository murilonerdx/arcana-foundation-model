# Roadmap

Owner priorities (2026-12-25), in order. Every phase is measured on the same benchmarks before anything is promoted.

## Done
- **A Diagnostics, B Inventory, C Document test, D Preparation** — Colab diagnostics, inventory of the collection,
  OCR competition and full re-OCR, RAG index, CPT/SFT datasets, benchmarks v1, grounded test set.
- **E Experiments** — CPT v2, SFT v2/v3, reranked retrieval with full passages (rounds 1–5).
  Research mode: hallucination 56.9% → 16.8% vs base Qwen3-8B.

## 1. ARCANA-8B until it is excellent — in progress
- Round 6: bench v2 (149 items), CPT second pass on every document (clean pages only), SFT over 15k chunks,
  answer verifier, **market comparison** (same bench on well-known open models).
- Rounds 7, 8 and more: one lever per round, measured on bench v2 + grounded test + market comparison. The 8B
  stays the focus until it is clearly excellent (owner's bar), not merely until it stops improving.
- **Ritual builder** (`docs/RITUAL_BUILDER.md`): complete, source-faithful rituals step by step (altar layout,
  implements, signs, invocations, closing), with structured ritual data, a ritual benchmark and a verifier.
- Next levers: table-to-sentence conversion of correspondence tables (777, Sepher Sephiroth), structured lists
  (72 Shem angels, Olympic spirits, Goetia, Enochian Calls), per-tradition false-premise/abstain data,
  citation-checked answers, re-OCR of the garbage/empty pages, larger grounded test set, human review of the bench.

## 2. ARCANA-8B as our own standalone model
- When the 8B is excellent, the LoRA is merged into the Qwen3-8B weights: **ARCANA-8B**, one complete model
  (bf16 safetensors) that no longer needs a separate adapter, plus quantized builds (GGUF Q4_K_M / Q5_K_M / Q8_0,
  AWQ 4-bit), each re-run on the benchmarks before release.
- This merged model is the base for everything after it.

## 3. Specialist LoRA / QLoRA adapters on the final ARCANA-8B
- Full plan after round 8 (master + router, ritual specialists, astrology with a calculation engine): `docs/AFTER_ROUND_8.md`. — prepared (`configs/specialists/`)
- Built on top of the merged ARCANA-8B, one small adapter per tradition, chosen by a router.
- Enochian, Goetia, Solomonic, ceremonial ritual, astrology (large share of the collection), tarot,
  Hermeticism/alchemy, Qabalah/Golden Dawn, theurgy/Hekate; narrower ones later (Shem ha-Mephorash angels, Olympic spirits, Picatrix,
  Heptameron, Abramelin, ...).
- LoRA (bf16 base) is the default on the A100; QLoRA (4-bit base) variants for smaller GPUs.
- Per specialist: many generated questions and answer patterns from that tradition's books — ritual structure,
  correspondence tables (angels, spirits, planets, hours, seals), names and attributions checked against the source
  page, false-premise traps, and "not in the sources" abstentions — so the adapter learns to answer without inventing.
- Structured reference data extracted from public-domain sources, used for training and as an exact-lookup tool.
- Enochian pilot first; promotion rule: +0.05 on its own bench subset, no drop > 0.02 elsewhere.

## 4. Qwen3-14B — last, when all of the above is ready (`configs/14b/`, `docs/SPECIALISTS_AND_14B.md`)
- Same datasets and benchmarks (8B adapters do not transfer: different layer sizes), CPT → SFT, ~10–12 A100 h.
- Release formats: full-precision merged weights (bf16 safetensors) and quantized builds for other machines
  (GGUF Q4_K_M / Q5_K_M / Q8_0 for llama.cpp/Ollama; AWQ 4-bit for vLLM). Each quantized build is re-run on
  the benchmarks; a build that loses more than 2 points is not published.

## Benchmarks: always against the market
- Every published result compares ARCANA with its base (Qwen3-8B) **and** well-known open models measured with
  the same bench, prompt, decoding and judge (`scripts/bench_market.sh`): Qwen3-14B, Qwen3-32B (AWQ),
  Llama 3.1 8B Instruct, Gemma 3 12B, Mistral Small 3.2 24B, Phi-4 14B.
- Closed API models (GPT, Claude, Gemini) are paid services: added only with the owner's authorization.

## Later
- Knowledge graph, Liber Loagaeth research lab, agents, dashboard, ARCANA-VL (manuscript reading).
