# Specialist adapters and the move to 14B — PREPARED, NOT RUN

> **Order (owner, 2026-12-25):** ARCANA-8B until excellent → specialist LoRA/QLoRA adapters on that 8B → Qwen3-14B last.


Status (2026-12-25): configs and code prepared; nothing trained. Start only after round 6 results and owner go-ahead.

## 1. Moving to Qwen3-14B without redoing the work

A LoRA adapter is tied to the shapes of the model it was trained on (Qwen3-8B: hidden 4096, 36 layers;
Qwen3-14B: hidden 5120, 40 layers), so the 8B adapters **cannot be copied** into 14B. What carries over is
everything that cost the most to build, and it is reused as is:

| Asset | Reused for 14B |
|---|---|
| OCR of 93k+ pages (Paddle + Chandra), audit | yes, unchanged |
| RAG index (235k chunks, BM25 + e5, reranker) | yes, unchanged (model-independent) |
| Datasets `cpt_v3`, `sft_v4`, teacher caches | yes, unchanged |
| Benchmarks (bench v2, grounded_test_v1), judge, gate | yes, unchanged |
| Training/eval code, early stopping, best-adapter delivery | yes (`configs/14b/`) |

So "14B" = two training runs on the existing data, no data work: `configs/14b/train_cpt_14b.json` then
`configs/14b/train_sft_14b.json`. Estimate (from 8B measurements ×~1.8): CPT ~3.5–4 h, SFT ~2–2.5 h,
eval ~1 h → **~7–8 A100 h (~95–105 Colab units)**. Peak memory for bf16 LoRA r64 ~35–45 GB (fits A100-80GB).
Smoke-test first (`--smoke 20`) to measure real speed before the full run, as for 8B.

Optional, cheaper variant: knowledge distillation (14B teacher answers → 8B) is not needed — the 8B already
learns from the 14B-AWQ teacher in sftgen.

## 2. Specialist adapters (one per tradition)

Design: base Qwen3-8B **+ general ARCANA CPT merged at load time**, then a small LoRA (r16) per tradition,
trained on that tradition's slice. A router picks the adapter per question; the general adapters remain the
fallback. Adapters are small (~40 MB each) and can be hot-swapped on one loaded base (vLLM multi-LoRA / PEFT).

| Specialist | Categories (taxonomy) | Bench v2 subset |
|---|---|---|
| enochian | ENOCHIANO/* | enochiano, liber_loagaeth |
| solomonic | GOETIA, GRIMORIOS | grimorios |
| astrology | ASTROLOGIA | astrologia_magia_natural |
| hermetic_alchemy | HERMETISMO, ALQUIMIA | hermetismo, alquimia |
| qabalah_golden_dawn | CABALA, GOLDEN_DAWN | cabala, golden_dawn, taro |
| theurgy_hekate | TEURGIA, HEKATE | teurgia, hekate |

Files: `configs/specialists/*.json`, `src/arcana/specialists.py` (`data` builds the slice, `route` picks the adapter).

Data slice = CPT text of the tradition + grounded SFT items whose passage matches the tradition + 15% general /
false-premise items (regression guard). Promotion rule per specialist: gain ≥ +0.05 on its bench subset AND no
drop > 0.02 on the full bench / general items vs the general ARCANA.

**Pilot: Enochian first** (most material, most bench items). Expected cost per specialist: data <10 min CPU,
training ~20–40 min A100, eval ~15 min → ~1 A100 h each.

### To do before the first specialist run (code not yet written / not tested)
1. `train.py`: implement `merge_adapters` (load base, apply listed adapters, `merge_and_unload()`, then new LoRA).
2. `train.py`: accept plain `{"text": ...}` records in SFT-stage datasets (CPT text mixed into the slice).
3. Category-subset scoring in `evalv2 bench` (`--categories`) to report the specialist's own subset.
4. Router check on bench v2 questions (does each item route to the expected specialist?).
5. Enochian lexicon / Call texts as extra structured data (the Calls, the 19th-Call Aethyr names, Great Table names)
   from public-domain sources (Dee's manuscripts via Casaubon 1659; Sloane MSS transcriptions on esotericarchives).
