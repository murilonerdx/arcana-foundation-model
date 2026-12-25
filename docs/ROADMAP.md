# Roadmap

Owner priorities (2026-12-25), in order. Every phase is measured on the same benchmarks before anything is promoted.

## Done
- **A Diagnostics, B Inventory, C Document test, D Preparation** — Colab diagnostics, inventory of the collection,
  OCR competition and full re-OCR, RAG index, CPT/SFT datasets, benchmarks v1, grounded test set.
- **E Experiments** — CPT v2, SFT v2/v3, reranked retrieval with full passages (rounds 1–5).
  Research mode: hallucination 56.9% → 16.8% vs base Qwen3-8B.

## 1. Less hallucination, more quality, more data and precision (ARCANA-8B) — in progress
- Round 6: bench v2 (149 items), CPT second pass on clean pages only, SFT over 15k chunks (was 6k).
- Continuous improvement: one lever per round, measured on bench v2 + grounded test. Move to 14B only when
  8B plateaus (two consecutive rounds without a significant gain on either benchmark).
- Next levers after round 6: abstain/false-premise data per tradition, citation-checked answers,
  re-OCR of the 2.7k garbage/empty pages, larger grounded test set, human review of the bench.

## 2. Qwen3-14B — prepared (`configs/14b/`, `docs/SPECIALISTS_AND_14B.md`)
- Same datasets, two runs (CPT → SFT), ~7–8 A100 h.
- Release formats: full-precision merged weights (bf16 safetensors) and quantized builds for other machines
  (GGUF Q4_K_M / Q5_K_M / Q8_0 for llama.cpp/Ollama; AWQ 4-bit for vLLM). Each quantized build is re-run on
  the benchmarks; a build that loses more than 2 points is not published.

## 3. Specialist LoRAs — prepared (`configs/specialists/`)
- Hermeticism/alchemy, astrology (large share of the collection), Enochian, Solomonic, Goetia, ceremonial ritual,
  Qabalah/Golden Dawn, theurgy/Hekate; narrower ones later (Shem ha-Mephorash angels, Olympic spirits, Picatrix,
  Heptameron, Abramelin, ...).
- Per specialist: many generated questions and answer patterns from that tradition's books — ritual structure,
  correspondence tables (angels, spirits, planets, hours, seals), names and attributions checked against the source
  page, false-premise traps, and "not in the sources" abstentions — so the adapter learns to answer without inventing.
- Structured reference data (e.g. the 72 Shem angels, Olympic spirits, Goetia spirits, Enochian Calls and tables)
  extracted from public-domain sources and used both for training and as an exact-lookup tool.
- Enochian pilot first; promotion rule: +0.05 on its own bench subset, no drop > 0.02 elsewhere.

## Later
- Knowledge graph, Liber Loagaeth research lab, agents, dashboard, ARCANA-VL (manuscript reading).
