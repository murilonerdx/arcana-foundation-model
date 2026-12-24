# Architecture

```
D:\Espiritualidade ──(upload)──> Drive 01_RAW_DOCUMENTS
        │
  inventory.py  → 02_INVENTORY/catalog.jsonl|csv, duplicates.json, summary.json   (sha256, pages, lang, text layer, categories, private flag)
        │
  extract.py    → 04_EXTRACTED_TEXT/<doc_id>.jsonl  (1 record/page: method, text, quality, ocr_conf, flags)
  ocr_bench.py  → 03_OCR/bench                       (engine comparison on real pages)
        │
   ┌────┴─────────────┐
 rag.py              datasets.py
 12_RAG (BM25+dense)  07_DATASETS/cpt_vN (doc-level split), sft_vN (grounded, synthetic, review pending)
   │                    │
   │              Colab notebook 02: Qwen3-8B 4-bit + LoRA (Unsloth) → CPT → SFT
   │                    │      checkpoints 09_CHECKPOINTS/<run>  (resume automatic)
   │              evaluate.py: same benchmark before/after → gate (promote / regress)
   │                    │
   └──── answer = model(question + retrieved passages with [n] citations) ────> export GGUF / Ollama / HF (private)
```

## Web harvester (`src/arcana/harvest/`, see HARVESTER.md)
```
Orchestrator (topic frontier, SQLite checkpoint, budget) ──> SearchAgent adapters (Wikimedia, Archive, Gutenberg, site indexes)
      ▲  concept links                                            │ candidate URLs
      │                                                    ValidationAgent (robots, spam, lang, quality, relevance,
      │                                                      sha256 + MinHash dedupe vs harvest + corpus catalog, license)
      └──────────────── ImplementationAgent: PDF (Playwright) + text JSONL + catalog ──rclone──> ASTARON_RAW/02_WEB_HARVEST
                                    │                         └─> rag_queue.jsonl ─> arcana.rag build (web index)
                                    └─> web_vN dataset (public_domain + cc_by_sa only) + READY_FOR_TRAINING.json
                                          └─> (human) batched training run ─> evaluate.compare gate
```

## Key rules encoded in code
- Original files are read-only; outputs are written atomically (`.tmp` → rename); datasets refuse to overwrite a version.
- Provenance: every page/chunk/example carries `doc_id` (sha256 prefix), `rel_path`, `page`, extraction `method`.
- OCR text is `review_status: unvalidated`; auto categories and near-duplicates are `pending` review.
- Private docs (personal astrological readings of real people) are excluded from extraction, RAG and datasets by default.
- Train/val/test split by document hash → no page of a held-out document is seen in training.
- Benchmark items are checked for 13-gram overlap with training data (`datasets check`).

## Specialization strategy (to be decided experimentally)
Option A: one ARCANA-8B with domain CPT + SFT. Option B: shared base + per-domain LoRA adapters
(Enochian / Hermetic / Research) hot-swapped. Decision only after comparing both on `arcana_bench`
per category (see DECISIONS.md D-006).

## Future modules (not implemented yet)
Knowledge graph (13_KNOWLEDGE_GRAPH: triples with source+page+confidence), research lab for Liber Loagaeth
(grid transcription, n-gram frequencies vs null model), specialized agents, dashboard.
