# cpt_k2 — every fact in 5–10 renderings (`src/arcana/augcpt2.py`)

`cpt_k2` is the round-10 CPT data set. It applies the recipe in
[02 §2.1](02-continued-pretraining.md) and the generation rules in [07 §3](07-synthetic-data.md): each selected
chunk is rewritten by the teacher (Qwen3-14B-AWQ on vLLM) into several different wordings of the same facts,
checked against the chunk and against copy limits, then mixed with cpt_v3 pages so the model does not forget.
Output records are plain CPT text: `{"text": ..., "src": ..., "kind": ...}`.

Status: code and unit tests only. **No pilot has run yet, so there are no measured numbers.** Every threshold
marked **[policy]** is a starting value to calibrate on the pilot.

## How it differs from cpt_k1 (round 9: 0.580 vs 0.600 for CPT v3, no gain)

| | cpt_k1 (`augcpt.py`) | cpt_k2 (`augcpt2.py`) |
|---|---|---|
| Wordings per chunk | 2 (entry + lesson) + reused Q&A notes | K = 6 by default (up to 8) in one JSON call: entry, lesson, entity relations (EntiGraph-style), reverse statements, 4–6 inline Q&A, comparison / "common misconception", plus advanced lesson and "why" for K = 7–8 |
| Reversal curse | not addressed | `reverse` pairs (direct + attribute-first) and a required reverse question in `qa` |
| Selection | round-robin over the first category, flat 20 per doc | stratum = the chunk's **rarest** category; water-filling with a per-category cap (`--cat-cap 0.25`), per-doc cap `max(5, 5% of the doc's chunks)`; token budget `--target-tokens` |
| Near-duplicates | none | bottom-k MinHash on word 5-grams (Jaccard ≥ 0.8) for chunks and for renderings; train chunks that duplicate a held-out chunk (another edition) are dropped |
| Noisy pages | quality ≥ 0.75 | plus OCR heuristics: garbled words, digit/symbol share, index/TOC lines, list-like pages, character runs |
| Grounding | `support()` ≥ 0.45 word overlap | every number, year, Roman numeral and capitalised name of each sentence must occur in the chunk or `--aliases`; failing sentences dropped; rendering dropped if > 40% of its units fail; optional sentence NLI (`--nli-model`) |
| Copy limits | none | per licence tier: PROT ≤ 12-word shared run and ≤ 10% shared 8-grams; PD ≤ 40 / 35% |
| Raw text | 30% corpus pages of any licence | original chunk text only for **public-domain** chunks (`source_pd`); protected chunks only as renderings; replay of cpt_v3 pages at `--replay-share` (default 0.2) |
| Held-out books | none | `--heldout-list`, or ~5% of doc ids by hash, written to `heldout_docs.txt` for bench v3 |
| Bench safety | — | `guard_path` refuses every input under `benchmarks/` or named `arcana_bench*` (rule 7) |

## Pipeline

1. **Eligibility.** Train split (`split_of`), not private or a ritual template, not a held-out doc, not in
   `--exclude-pages` (bench gold pages ±1, precomputed by the decontamination step — the generator never opens
   bench files), 450–1600 chars, quality ≥ 0.75, OCR heuristics pass.
2. **Dedup.** Held-out chunks are indexed first as blockers; PD chunks are kept before PROT copies of the same page.
3. **Selection.** `n = target_tokens / (est_out_tokens_per_chunk × est_keep)`. Rare strata give all their chunks,
   large strata are subsampled, and no stratum gets more than `cat_cap × n`. The selected list interleaves strata,
   so any prefix (the pilot) is balanced too.
4. **Teacher.** One prompt per chunk asks for a JSON object with the K renderings (Portuguese, original terms kept,
   no meta-references, no outside facts, `{"nada": true}` for non-teachable pages). The parser strips `<think>` and
   code fences and repairs trailing commas. Unparseable answers are retried up to `--max-retries` times, 0.1 warmer
   each time. Every answer goes to `gen_cache.jsonl` keyed by chunk id, so a disconnected Colab run resumes where
   it stopped. Changing the prompt version or K regenerates.
5. **Grounding** (rule 6) per unit: a sentence for prose, an item for relations / reverse pairs / Q&A. Relation
   items must name both entities. With `--nli-model`, every surviving sentence also needs entailment ≥ 0.5 and
   contradiction < 0.5 against 2-sentence windows of the chunk. Framed misconceptions ("Uma confusão comum é
   pensar que…") and questions are exempt from NLI.
6. **Copy limits** per tier, measured on folded word tokens against the source chunk.
7. **Mixing.** Near-duplicate renderings removed, PD originals added, cpt_v3 replay added up to `--replay-share`
   of the final characters (replay rows from held-out docs are removed), shuffled with `--data-seed`.
   `val.jsonl` is copied unchanged from cpt_v3, so `eval_loss` stays comparable.
8. **Manifest.** Records, characters and token estimates (chars / 2.9) per kind, per category and per tier; drop
   reasons for selection, teacher and filters; measured teacher seconds and output chars; plan; seeds; all args;
   `private: true`.

## Running on Colab (never on the owner's PC)

```bash
DS=/content/drive/MyDrive/ASTARON/07_DATASETS
# 0. dry run: CPU only, no model. Writes plan.json (+ heldout_docs.txt when no list is given)
python -m arcana.augcpt2 --rag /content/rag_local --catalog "$INV/catalog.jsonl,$WEB/catalog.jsonl" \
    --out $DS/cpt_k2 --target-tokens 20000000 --dry-run

# 1. pilot: ~300 chunks on the teacher. Writes pilot_review.md / .jsonl and manifest_pilot.json, no train.jsonl
python -m arcana.augcpt2 --rag /content/rag_local --catalog "..." --out $DS/cpt_k2 \
    --heldout-list $DS/cpt_k2/heldout_docs.txt --pilot 300

# 2. full build (reuses the pilot's cache; refuses to overwrite an existing train.jsonl)
python -m arcana.augcpt2 --rag /content/rag_local --catalog "..." --out $DS/cpt_k2 \
    --heldout-list $DS/cpt_k2/heldout_docs.txt --replay-cpt $DS/cpt_v3 --replay-share 0.2 \
    --est-out-tokens <measured> --est-keep <measured>
```

Optional: `--aliases aliases.json` (`{"canonical": ["alias", ...]}`), `--exclude-pages pages.tsv`,
`--nli-model MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` (Colab GPU; adds NLI time to the budget),
`--per-chunk-renderings 8`, `--no-pd-source`.

Order of operations (CLAUDE.md rules 2, 3, 7):
1. Dry run → read `plan.json` (chunks per stratum, shortfall, teacher prompt/output tokens).
2. Pilot → the owner reviews `pilot_review.md` (source excerpt ≤ 300 chars, every rendering, every dropped
   sentence with its reason, LCS and 8-gram numbers) and approves or changes the thresholds. This file contains
   excerpts of protected books: private, never committed or uploaded.
3. Put the pilot's measured throughput and keep rate into `arcana.budget`, record GPU type and unit rate in
   `results/compute_ledger.jsonl`, and get the estimate approved before the full run.
4. After the full build, run the output-side decontamination (8-gram + SequenceMatcher + embedding vs every bench)
   on `train.jsonl` before any training. That step is separate on purpose: the generator never reads bench files.

## The throughput question (to be measured)

No teacher throughput has been measured on our setup yet (07 §3.8). The pilot logs `teacher_seconds`,
`teacher_out_chars`, `teacher_out_tokens_per_s_est` and `kept_tokens_per_chunk_est` in `manifest_pilot.json`.
Tokens there are estimates (chars / 2.9); for the budget, re-count a sample with the real tokenizer.

Planning formula, filled in from the pilot:

```
chunks          = target_tokens / (out_tokens_per_chunk × keep_rate)
teacher_hours   = chunks × out_tokens_per_chunk / (tokens_per_s × 3600)   (+ prefill, small with prefix caching)
```

The defaults (≈ 1,460 output tokens per chunk for K = 6, keep rate 0.7) are **[policy]** placeholders, not
measurements. A pilot of 300 chunks is ≈ 0.44 M output tokens at those placeholders.

## Known limits

- **Held-out books are clean only for runs that start from the base model.** cpt_v3 (and every adapter trained on
  it) already read those books. A round that continues the CPT v3 adapter cannot use them as a true held-out split.
  Bench v3 must say which models are eligible for its held-out split.
- The lexical grounding check is crude. It skips the first word of a sentence when it is a common Portuguese word,
  and it accepts a 5-character prefix match for words of 6+ letters (inflection). English chunks rendered into
  Portuguese will lose translated names unless the alias table lists them. Expect a higher drop rate there and
  calibrate on the pilot.
- Not implemented yet from 07: per-document alias extraction (3.2), cross-source comparison T5, best-of-n
  candidates, claims appendix and QAG audit, opener control, per-entity caps, Q&A in the chat template.
- Copy limits are checked against the source chunk only, not against the whole document's 8-gram index.
