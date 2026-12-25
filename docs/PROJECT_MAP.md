# ARCANA — Project map

_Last update: 2026-12-25. One navigable map of everything the project used and did. Every number below is
copied from a document in `docs/` or from a constant in `src/arcana/`; nothing here is a new measurement.
Round 6 is **running** on Colab at the time of writing and has no results yet._

Contents
1. [Pipeline overview](#1-pipeline-overview)
2. [Analyses and studies (rounds 1–6)](#2-analyses-and-studies-rounds-16)
3. [Calculations and metrics](#3-calculations-and-metrics)
4. [Models](#4-models)
5. [Integrations and tools](#5-integrations-and-tools)
6. [Sources (corpus)](#6-sources-corpus)
7. [Datasets and benchmarks](#7-datasets-and-benchmarks)
8. [Where to find things](#8-where-to-find-things)

Privacy rule that applies to every section: the corpus, the extracted text, the datasets and the model weights
are private (Google Drive + private Hugging Face repos). This public repo holds code, benchmarks and docs only.
The owner's private folder of personal readings of real people (`Astral/`, at any depth) is excluded from
upload, extraction, RAG, datasets, training and evaluation — see [`ERRORS.md` E-PRIVACY-ASTRAL](ERRORS.md).

---

## 1. Pipeline overview

```mermaid
flowchart TD
    A["Raw corpus<br/>owner's collection (PC, read-only)<br/>+ web harvest (Colab CPU)"] --> B["Inventory<br/>arcana.inventory<br/>sha256, pages, language, text layer,<br/>categories, private flag, duplicates"]
    B -->|"rclone drive.file<br/>unique, non-private files"| C["Drive ASTARON_RAW/01_RAW_DOCUMENTS<br/>+ ASTARON_RAW/02_WEB_HARVEST"]
    C --> D["Extraction<br/>arcana.extract<br/>PyMuPDF text layer;<br/>RapidOCR fallback for scans"]
    D --> E["OCR audit<br/>arcana.ocr2 audit<br/>good / suspect / garbage / empty"]
    E --> F["OCR bake-off<br/>arcana.ocr2 bakeoff<br/>Chandra 2 vs PaddleOCR-VL vs RapidOCR vs Qwen3-VL"]
    F --> G["Re-OCR<br/>arcana.ocr2 reocr (vLLM)<br/>PaddleOCR-VL on scans;<br/>Chandra 2 on Hebrew/sigil/gap pages<br/>old text versioned"]
    G --> H["RAG index<br/>arcana.rag build<br/>page-level chunks, BM25 + e5-small,<br/>RRF fusion, bge reranker"]
    G --> I["CPT datasets<br/>arcana.datasets cpt<br/>cpt_v2, cpt_v3 (doc-level split)"]
    H --> J["SFT datasets<br/>arcana.sftgen (teacher Qwen3-14B-AWQ, vLLM)<br/>sft_v2, sft_v3, sft_v4<br/>+ grounded_test_v1 from test-split docs"]
    I --> K["Training<br/>arcana.train (Unsloth/TRL, LoRA bf16 r64, A100)<br/>CPT, then SFT on the CPT adapter"]
    J --> K
    K --> L["Evaluation + gate<br/>arcana.evalv2 bench / answer / judge / recall / gate<br/>arcana.verify (round 6)"]
    L -->|"promoted per mode"| M["Serving modes<br/>research: v3 SFT adapter + reranked RAG<br/>closed-book: v2 CPT adapter"]
    M --> N["Hugging Face publishing<br/>org arcana-foundation<br/>private model repos, public org card"]
    O["arcana.pipeline<br/>idempotent stages, state in Drive"] -.orchestrates.-> D
    O -.-> K
    O -.-> L
```

Stages of the orchestrator (`src/arcana/pipeline.py`, `STAGES`): `extract → ocr_audit → ocr_bakeoff → reocr → rag →
cpt_data → sft_data → base_eval → smoke_cpt → train_cpt → train_sft → final_eval`. Each stage is skipped when its
output exists; GPU stages refuse to run off Colab ([D-014](DECISIONS.md)). From round 3 on, rounds are driven by
`scripts/round*.sh`, which follow the same skip-if-done rule.

Design rules encoded in code ([`ARCHITECTURE.md`](ARCHITECTURE.md)): originals are read-only; outputs written
atomically; dataset versions are immutable; every page/chunk/example carries `doc_id` (sha256 prefix), `rel_path`,
`page` and extraction `method`; train/val/test split is by document hash, so no page of a held-out document is
seen in training; benchmark items are checked for 13-gram overlap with training data.

---

## 2. Analyses and studies (rounds 1–6)

| Study | Question | Method | Measured result | Conclusion | Doc |
|---|---|---|---|---|---|
| Inventory (2026-12-24) | What is in the collection, and what is usable? | Read-only local scan: hashes, pages, text layer, language, duplicates, private flag | 1,712 files / 10.42 GB / 117,771 PDF pages; 1,113 unique non-private readable files (7.77 GB, 93,274 PDF pages) staged; 122 PDFs / 9,391 pages need OCR; 71 private files excluded | Corpus is mostly Portuguese, Enochian-heavy; theurgy, Liber Loagaeth and Hermeticism thin | [DATA_INVENTORY](DATA_INVENTORY.md) |
| Memory feasibility | Can Qwen3-8B be fully fine-tuned on one Colab GPU? | `envcheck.estimate_memory_gb` (estimate, not measured) | Full FT ~131 GB (AdamW) / ~66 GB (8-bit Adam); LoRA bf16 ~18 GB; QLoRA ~6 GB. Measured: 8B 4-bit load 5.97 GB on L4 | Full FT not feasible → LoRA | [D-004](DECISIONS.md), [GPU_BENCHMARKS](GPU_BENCHMARKS.md) |
| Baseline (round 1) | How good is base Qwen3-8B on the domain? | bench v0/v1 (32 items), greedy, thinking off, L4 | Mean 0.437; violations 0.000 (v0) / 0.062 (v1); geral 0.917 | Fluent but confident domain hallucinations (e.g. "Edmund Kelley") that v0 missed → bench v1 adds forbidden phrases | [EVALUATION_REPORT](EVALUATION_REPORT.md) |
| OCR bake-off | Which OCR engine reads this corpus best? | 40 text-layer pages (ground truth) + 30 scans, L4, vLLM, 150 dpi | Chandra 2 score 0.896 (winner), PaddleOCR-VL 0.883 (fastest, 0.94 s/page), RapidOCR 0.880, Qwen3-VL-8B failed (KV cache) | PaddleOCR-VL for bulk speed, Chandra 2 where quality matters | [GPU_BENCHMARKS](GPU_BENCHMARKS.md), [D-010](DECISIONS.md) |
| Hebrew OCR incident | Does the OCR keep non-Latin script? | Counted Hebrew pages / empty "( )" per engine across the corpus | PaddleOCR-VL: 0 Hebrew pages, 9,573 empty "( )"; after Chandra 2 redo of 17,067 hard pages: Hebrew 269 → 771, empty 9,573 → 25 | Bake-off sets must include non-Latin pages | [E-OCR-HEBREW](ERRORS.md), [PROJECT_STATUS](PROJECT_STATUS.md) |
| Round 2 — ARCANA-8B-v2 | Do CPT + SFT on the corpus beat the base? | CPT (cpt_v2) then SFT (sft_v2) LoRA r64 on A100; bench v1 + grounded_test_v1 judged by Qwen3-14B-AWQ | Grounded hallucination 60.3% → 13.8%, faithfulness 3.017 → 4.354, correctness 2.835 → 2.860; bench 0.476 → 0.268, geral 1.00 → 0.75 | **Not promoted.** Faithful with sources; closed-book confabulates fake citations (SFT closed-book format taught "segundo <title>") | [EVALUATION_REPORT §v2](EVALUATION_REPORT.md#v2-run--arcana-8b-v2-cpt--sft-lora-r64-on-qwen3-8b-vs-base-2026-12-25) |
| Round 3 — ARCANA-8B-v3 | Does fixing the SFT recipe restore closed-book quality? | sft_v3 (no closed-book attribution, false-premise, general items, filtered questions) on the v2 CPT adapter | Bench 0.316 (v3) vs 0.502 for the CPT adapter alone vs 0.476 base; grounded hallucination 9.3%, abstain 45.1% | **Not promoted.** CPT helps closed-book, SFT degrades it; grounded eval had passages cut at 700 chars | [EVALUATION_REPORT §Round 3](EVALUATION_REPORT.md#round-3--arcana-8b-v3-sft-on-the-v2-cpt-adapter-data-sft_v3-2026-12-25) |
| Round 4 — ablation | Does SFT without CPT behave differently? | `scripts/round4.sh`: sft_v3 directly on base | Cancelled — no result | No longer informative after round 3 | [EVALUATION_REPORT §Round 3](EVALUATION_REPORT.md) |
| Round 5 — retrieval | Were the abstentions caused by retrieval? | Eval only: bge-reranker-v2-m3 over top-30 fused candidates; full passages (≤1,600 chars) | doc@4 0.665 → 0.778, page@4 0.577 → 0.715; v3 correctness 3.682 vs base 3.281, hallucination 16.8% vs 56.9%, abstain 10.8% | **Served by mode**: research = v3 SFT + new retrieval; closed-book = v2 CPT adapter | [EVALUATION_REPORT §Round 5](EVALUATION_REPORT.md#round-5--retrieval-fixes-evaluation-only-no-training-2026-12-25) |
| Round 6 — running | Bigger bench, cleaner CPT, more SFT data, answer verifier | bench v2 (149 items) baselines; cpt_v3 (quality ≥ 0.7, garbage/empty pages dropped) second CPT pass; sft_v4 over 15,000 chunks; `arcana.verify` threshold 0.2 on v3/v4 answers | **Running — no results yet** | Move to 14B only after two consecutive rounds without significant gain | [ROADMAP](ROADMAP.md), `scripts/round6.sh` |

Training facts that are measured ([MODEL_REGISTRY](MODEL_REGISTRY.md), [EVALUATION_REPORT](EVALUATION_REPORT.md)):
CPT v2 eval_loss 2.169 (1 epoch, 964 steps × 65k tokens); SFT v2 eval_loss 0.587 → 0.560 (best step 600, early stop
900); SFT v3 eval_loss 0.566 → 0.528 (best step 500, stopped at 600 by a double-counted early-stopping bug, fixed in
`c9a59eb`). Noise floor: on the 32-item bench, differences under ~0.05 are noise.

---

## 3. Calculations and metrics

### 3.1 Memory estimate (`envcheck.estimate_memory_gb`)
P = parameters in billions, S = sequence length, B = batch. Activations with gradient checkpointing (coarse):
`act = 0.0006 · P · S · B / 1024 · 8` GB.

| Method | Formula (GB) | Qwen3-8B (P = 8.2), S = 2048, B = 1 |
|---|---|---|
| QLoRA 4-bit | `0.55·P + 1.0 + act` | ~6 GB |
| LoRA bf16 | `2.0·P + 1.5 + act` | ~18 GB |
| Full FT bf16 + Adam 8-bit | `8·P + act` | ~66 GB |
| Full FT bf16 + AdamW | `16·P + act` (weights 2 + grads 2 + Adam fp32 states 8 + master 4 bytes/param) | ~131 GB |

A method "fits" when the estimate is below 92% of the GPU's VRAM. These are estimates; the measured 4-bit load on L4
was 5.97 GB ([GPU_BENCHMARKS](GPU_BENCHMARKS.md)).

### 3.2 Time and compute units (`train.estimate`)
From a measured smoke test (`--smoke 20`):
- tokens ≈ characters of `train.jsonl` / 3.6 (stated proxy)
- tokens_per_step = batch × grad_acc × max_seq (4 × 4 × 4096 = 65,536 for the 8B configs)
- steps = ⌈tokens × epochs / tokens_per_step⌉
- hours = steps × measured s/step / 3600; compute_units = hours × units/hour shown by Colab

Budget: `pipeline run --auto-approve-hours 14` approves `train_cpt` only if the estimate is ≤ 14 A100 hours
([D-015](DECISIONS.md)). Recorded rates and projections: T4 ~1.32 units/h; 14B ≈ 8B measurements × ~1.8 → CPT
~3.5–4 h, SFT ~2–2.5 h, eval ~1 h, **~7–8 A100 h (~95–105 units)**; specialist ≈ 1 A100 h each
([SPECIALISTS_AND_14B](SPECIALISTS_AND_14B.md)). Re-OCR projection on L4 for ~15k pages: Chandra ≈ 16–17 h,
PaddleOCR-VL ≈ 4 h. The Chandra 2 fix was planned at 17,554 pages, ~6 h on A100 ([ERRORS](ERRORS.md)); 17,067 hard pages were redone ([PROJECT_STATUS](PROJECT_STATUS.md)).

### 3.3 Retrieval (`rag.py`, `evalv2 recall`)
- **Chunking**: page-level, max 1,200 chars, 150 overlap, never crossing a page (one chunk = one citable page).
- **BM25**: k1 = 1.5, b = 0.75, idf(t) = ln(1 + (N − n_t + 0.5)/(n_t + 0.5)); accent/case folded tokens, PT/EN stopwords.
- **Dense**: `intfloat/multilingual-e5-small`, "passage:"/"query:" prefixes, normalized embeddings, cosine.
- **RRF fusion**: `score(i) = Σ_lists 1 / (60 + rank_i)` over the top-100 BM25 and top-100 dense lists.
- **Rerank**: cross-encoder `BAAI/bge-reranker-v2-m3` re-orders the top-N fused candidates (N = 30 from round 5).
- **Evidence flag**: "insufficient" if the best BM25 score < 3.0.
- **doc@k** = fraction of grounded questions whose gold document appears in the top-k hits;
  **page@k** = fraction whose gold (document, page) pair appears in the top-k.

### 3.4 Judge metrics (`evalv2 judge`, teacher Qwen3-14B-AWQ, temperature 0)
Each answer is scored against the reference answer and the gold passage:
- **correctness** 1–5 (agrees with reference/source), **faithfulness** 1–5 (no unsupported claims) → means;
- **hallucination rate** = share of answers with a clearly false or invented name/date/work/fact;
- **abstain rate** = share of answers that refused / said there was no information.
Unparseable judge outputs are counted separately and excluded.

### 3.5 Bench keyword scoring (`evaluate.score_item`)
Answer text is lower-cased, accent-folded and markdown-stripped, then:
`coverage = matched keyword groups / groups` (any synonym in a group counts);
`violation = 1` if any per-item or global forbidden phrase appears;
`score = coverage × (0 if violation else 1) × format_ok`. Bench mean and violation rate are averages over items.
A coarse proxy — the rubrics are pending human review.

### 3.6 Promotion gates
- **Bench-only gate** (`evaluate.compare`, rounds 1–2): promote if domain mean ≥ base + 0.05, general ("geral")
  drop ≤ 0.05, violation rate not higher.
- **v2 gate** (`evalv2 gate`, from round 2): promote if (bench gain ≥ +0.05 **or** grounded correctness gain ≥ +0.25)
  **and** bench general drop ≤ 0.05 **and** bench violation delta ≤ 0 **and** grounded hallucination rate not more
  than 2 pp higher.
- **Specialist rule** (prepared): gain ≥ +0.05 on its own bench subset **and** no drop > 0.02 on the full bench /
  general items vs the general ARCANA.
- **Quantized builds** (14B plan): a build that loses more than 2 points on the benchmarks is not published.

### 3.7 Data quality rules
- **OCR bake-off score** = 0.7 · char-similarity vs native text layer + 0.3 · corpus-vocabulary hit on scans.
- **OCR audit verdict** (`ocr2.page_signals`): empty if < 40 chars; garbage if vocab_hit < 0.45, odd-char ratio > 0.05,
  > 3 repeated-char runs or engine conf < 0.6; suspect if vocab_hit < 0.7, odd ratio > 0.02, short-word ratio > 0.45
  or short-line ratio > 0.6; otherwise good. The vocabulary is learned from clean text-layer pages of the corpus.
- **VLM disagreement**: previous text quality ≥ 0.7, > 300 chars, and agreement with the VLM text < 0.3 → flagged as
  possible VLM hallucination; both versions kept.
- **SFT lexical support** (`sftgen.support`) = share of the answer's content words (> 3 letters) found in the
  passage; kept if ≥ 0.55, plus an LLM-judge pass and near-duplicate removal.
- **Answer verifier** (`verify.py`, round 6): each non-structural sentence is scored with bge-reranker-v2-m3
  against the retrieved passages (cited passage first); sentences with best support < 0.2 are dropped; if nothing
  substantive survives, the answer becomes an explicit abstention. A relevance proxy, not entailment.
- **Split**: `split_of(doc_id)` = SHA-256 of salt + doc_id → train 94% / val 3% / test 3%.
- **Contamination**: 13-gram overlap check between bench items and training text (`datasets check`).

---

## 4. Models

| Role | Model | Where used | Status |
|---|---|---|---|
| Base | `Qwen/Qwen3-8B` (`unsloth/Qwen3-8B`, 4-bit build `unsloth/Qwen3-8B-unsloth-bnb-4bit` for early runs) | All ARCANA-8B adapters | in use ([D-001](DECISIONS.md)) |
| Base (planned) | `unsloth/Qwen3-14B` | `configs/14b/` | prepared, not trained |
| Teacher / judge | `Qwen/Qwen3-14B-AWQ` via vLLM | SFT generation (`sftgen`), grounded judge (`evalv2 judge`) | in use ([D-011](DECISIONS.md)) |
| OCR (bake-off) | `datalab-to/chandra-ocr-2`, `PaddlePaddle/PaddleOCR-VL`, RapidOCR (PP-OCR onnx, CPU), `Qwen/Qwen3-VL-8B-Instruct` | `ocr2 bakeoff` | Chandra 2 won; Qwen3-VL failed on L4 |
| OCR (production) | PaddleOCR-VL on all scanned pages; Chandra 2 redo on hard pages; RapidOCR + PyMuPDF in first extraction | `extract`, `ocr2 reocr` | done (v2 run) |
| OCR (code default only) | `Qwen/Qwen2.5-VL-7B-Instruct` | `ocr2 reocr` default when no winner given | not used in production |
| Embeddings | `intfloat/multilingual-e5-small` | RAG dense retrieval | in use ([D-008](DECISIONS.md)) |
| Reranker / verifier | `BAAI/bge-reranker-v2-m3` | RAG rerank (round 5), answer verifier (round 6) | in use |

ARCANA adapters (all LoRA on Qwen3-8B; registry: [MODEL_REGISTRY](MODEL_REGISTRY.md)):

| Adapter (run id) | Stage / data | Key result | Status |
|---|---|---|---|
| ARCANA-8B-v1 | QLoRA CPT, cpt_v1 | — | not trained (superseded by v2) |
| `arcana-8b-v2-cpt-lora-r64` | CPT, cpt_v2, 1 epoch, 964 steps | eval_loss 2.169; closed bench 0.502 vs base 0.476 | **serving: closed-book mode** |
| `arcana-8b-v2-sft-lora-r64` | SFT on v2 CPT, sft_v2 | grounded hallucination 13.8%; bench 0.268 | not promoted |
| `arcana-8b-v3-sft-lora-r64` | SFT on v2 CPT, sft_v3 | RAG (rerank, full passages): correctness 3.68 vs 3.28, hallucination 16.8% vs 56.9% | **serving: research mode** |
| `arcana-8b-v3-cpt-lora-r64` | CPT second pass on cpt_v3, LR 5e-5 | — | round 6, running |
| `arcana-8b-v4-sft-lora-r64` | SFT on v3 CPT, sft_v4 | — | round 6, running |
| `arcana-8b-spec-<name>-lora-r16` × 6 | specialist slices (enochian, solomonic, astrology, hermetic_alchemy, qabalah_golden_dawn, theurgy_hekate) | — | prepared, not trained |
| `arcana-14b-cpt-lora-r64`, `arcana-14b-sft-lora-r64` | cpt_v3, sft_v4 on Qwen3-14B | — | prepared, not trained |

Common 8B hyper-parameters (`configs/train_*.json`): LoRA r 64 / alpha 64 / dropout 0, bf16 (no 4-bit), seq 4096,
batch 4 × grad_acc 4, eval and save every 100 steps, early stopping patience 3 on eval_loss (one vote per step),
best adapter delivered. CPT: LR 1e-4 (v2) / 5e-5 (v3), packing on. SFT: LR 5e-5, 2 epochs, loss on assistant tokens,
no packing. Specialists: r 16 / alpha 32 on base + merged CPT adapter. 14B: batch 2 × grad_acc 8.

---

## 5. Integrations and tools

| Tool / service | Used for | Notes |
|---|---|---|
| Google Colab Pro+ | All GPU/CPU heavy work: OCR, embeddings, teacher generation, training, evaluation, web harvest | T4, L4 and A100 sessions used; H100/TPU available but unused ([GPU_BENCHMARKS](GPU_BENCHMARKS.md)). The owner's PC is for editing and git only ([D-002](DECISIONS.md)) |
| Google Drive | Private storage: `MyDrive/ASTARON_NEXUS/` (pipeline) and `MyDrive/ASTARON_RAW/` (raw corpus `01_RAW_DOCUMENTS`, web harvest `02_WEB_HARVEST`) | Quota incident in the v2 run: files after ~02:00 not persisted; final eval re-run on local disk ([PROJECT_STATUS](PROJECT_STATUS.md)) |
| rclone (`drive.file` scope) | Upload of the corpus from the PC to `ASTARON_RAW/01_RAW_DOCUMENTS`; web-harvest uploads | Scope limits rclone to files it created |
| GitHub (public) | Code, benchmarks, docs: `murilonerdx/arcana-foundation-model`; Colab notebooks clone it | Corpus/data never committed (`.gitignore`) |
| Hugging Face | Org `arcana-foundation`: public org card Space; private model repos `arcana-8b-v3-sft-lora`, `arcana-8b-v2-cpt-lora` (cards only; weights pending) | Cards and `scripts/hf_upload.py` live on branch `claude/nervous-bassi-206e2a` (not merged); token via Colab secret `HF_TOKEN` |
| Unsloth, TRL, PEFT, transformers | LoRA training (`UnslothTrainer`), 4-bit loading, inference for bench/answer | Custom early-stopping callback (transformers' one broke under Unsloth) |
| vLLM | VLM OCR (Chandra 2, PaddleOCR-VL), teacher generation and judging (Qwen3-14B-AWQ) | |
| sentence-transformers | e5-small embeddings; `CrossEncoder` for bge-reranker-v2-m3 | |
| BM25 | Own implementation in `rag.py` (k1 1.5, b 0.75) | The `rank-bm25` package is not a dependency |
| PyMuPDF, RapidOCR | Text-layer extraction and page rendering; classic OCR baseline | Tesseract not installed (not needed) |
| `HuggingFaceH4/ultrachat_200k` (`train_sft`) | General-assistant items mixed into SFT as a regression guard (`--general`) | 1,413 general items in sft_v3; 1,500 requested for sft_v4 |
| Web harvester (`arcana.harvest`) | Polite collection of free sources with per-document license class | On branch `claude/web-harvester-49ac73`, docs `docs/HARVESTER.md` there; runs on Colab CPU (`notebooks/04_web_harvester.ipynb`) |
| Image ↔ transcription pairs | Data for a future manuscript-reading model (ARCANA-VL); nothing trained | CATMuS HTR lines (medieval and modern, CC BY 4.0), Wikisource proofread pages, Internet Archive and Wellcome line OCR; same branch |

### Drive layout (`ASTARON_NEXUS/`, created by notebook 00 / `tools/make_notebooks.py`)

| Folder | Content |
|---|---|
| `00_ADMIN` | pipeline state, compute-unit notes, `private_quarantine/` |
| `01_RAW_DOCUMENTS` | raw corpus (alternative location; the upload went to `ASTARON_RAW/01_RAW_DOCUMENTS`) |
| `02_INVENTORY` | `catalog.jsonl/csv`, duplicates, summary |
| `03_OCR` | OCR bench and bake-off outputs |
| `04_EXTRACTED_TEXT` | one JSONL per document (one record per page) + `_versions/` + `ocr_audit.jsonl` |
| `05_NORMALIZED_DOCUMENTS`, `06_METADATA` | reserved |
| `07_DATASETS` | `cpt_vN`, `sft_vN`, `grounded_test_v1`, teacher caches, manifests |
| `08_TRAINING` | per-run `config.json`, `smoke.json`, `result.json` |
| `09_CHECKPOINTS` | checkpoints (deleted with owner approval after the Drive quota incident; checkpoints now rotate on Colab local disk) |
| `10_MODELS` | delivered adapters `<run>/lora` |
| `11_EVALUATION` | `v2/`, `v5/`, `v6/` raw answers, judgements, gate and recall files |
| `12_RAG` | `chunks.jsonl`, `bm25.pkl`, `dense.npy`, `index_meta.json` |
| `13_KNOWLEDGE_GRAPH`, `14_RESEARCH`, `15_REPORTS`, `16_NOTEBOOKS` | reserved for future modules |
| `17_LOGS` | envcheck and pipeline logs |

---

## 6. Sources (corpus)

Aggregates only — the detailed catalog (titles, paths) is private and never in git ([DATA_INVENTORY](DATA_INVENTORY.md)).

**Owner's collection** (inventory 2026-12-24):

| Metric | Value |
|---|---|
| Files | 1,712 (10.42 GB): PDF 1,451 · PNG 55 · MD 44 · DOCX 43 · JPG 38 · TXT 26 |
| PDF pages | 117,771; 1,265 PDFs with text layer, 183 need OCR |
| Language (documents, heuristic) | pt 1,203 · en 142 · es 10 · fr 3 · la 1 · unknown 219 |
| Duplicates | 301 exact groups / 531 extra copies (linked, not deleted); 180 near-duplicate pairs pending review |
| Private files | 71 — excluded everywhere |
| Unique, non-private, readable | 1,113 files, 7.77 GB, 93,274 PDF pages |

Auto-categories (multi-label, rule-based from `src/arcana/taxonomy.py`, pending review): ENOCHIANO 689 ·
MAGIA_CERIMONIAL 592 · GOETIA 262 · CABALA 251 · THELEMA 242 · SIGILOS_ALFABETOS 231 · JOHN_DEE 219 · GREAT_TABLE 214 ·
NAO_CLASSIFICADO 197 · GRIMORIOS 171 · AETHYRS 144 · ENOCHIAN_CALLS 136 · GOLDEN_DAWN 118 · HERMETISMO 99 · ALQUIMIA 70 ·
HEPTARCHIA 58 · TEURGIA 36 · LIBER_LOAGAETH 14.

The taxonomy has 25 categories in four families: ENOCHIANO (John Dee, Edward Kelley, Liber Loagaeth, Aethyrs,
Great Table, Heptarchia, Calls), OCULTISMO (Hermeticism, alchemy, theurgy, Goetia, Qabalah, Golden Dawn, grimoires,
Hekate, Thelema, ceremonial magic, traditionalism, astrology, astral projection, sigils/alphabets), HISTORIA
(philosophy, manuscripts) and CIENCIA/LINGUISTICA. Private detection: any path segment named `astral` at any depth,
plus personal-reading hints (`taxonomy.is_private`).

After extraction and the corpus audit: 93,737 pages / 1,023 documents, 13,397 scanned pages without text, 331
documents needing re-OCR ([GPU_BENCHMARKS](GPU_BENCHMARKS.md)). The RAG index (corpus + web harvest) holds
235,559 chunks / 105,842 pages / 1,526 documents ([PROJECT_STATUS](PROJECT_STATUS.md)).

**Web harvest** (public sites, rights recorded per document; private training use per [D-015](DECISIONS.md)):
esotericarchives.com, enochian.org, daemons.com.br, Wikisource, Wikipedia, Internet Archive (pre-cutoff scans),
Wellcome Collection (Public Domain Mark), sacred-texts.com (the harvester also has a Project Gutenberg adapter). License classes: `public_domain`,
`cc_by_sa`, `copyrighted_unknown`; every CPT record carries `source` and `license`, so a public variant can drop
them. Gallica (robots.txt behind Cloudflare) and BL Sloane/Cotton (no open IIIF) were not collected. Details on
branch `claude/web-harvester-49ac73` (`docs/HARVESTER.md`).

Known gaps: few primary sources on theurgy/Neoplatonism and Liber Loagaeth; Hermeticism moderate.

---

## 7. Datasets and benchmarks

All datasets live in Drive `ASTARON_NEXUS/07_DATASETS/<version>/` with a `manifest.json` (params, transformations,
stats, per-split SHA-256, doc→split map). Versions are immutable and never committed.

| Version | Content | Status / size |
|---|---|---|
| `cpt_v1` | extracted pages, quality ≥ 0.6, non-private, doc-level 94/3/3 | not built (superseded) |
| `cpt_v2` | corpus + web harvest pages, quality-filtered, non-private, doc-level split | built; CPT v2 trained 964 steps × 65k tokens |
| `cpt_v3` | as cpt_v2 but quality ≥ 0.7 and OCR-audit `garbage`/`empty` pages dropped | round 6 (running) |
| `sft_v1` | grounded QA via local Ollama | not built (replaced by Colab vLLM, D-011) |
| `sft_v2` | RAFT records (gold + 3 distractors, cite [n]; 12% gold removed → abstention), 35% closed-book, 5% OCR-fix; teacher Qwen3-14B-AWQ over ~6k chunks of train-split docs | 10,420 train / 480 val |
| `sft_v3` | sft_v2 recipe + closed-book without source attribution, page-dependent questions filtered, false-premise items, ~1,500 general items | 8,300: raft 3,524 · closed 2,087 · general 1,413 · abstain 475 · ocr_fix 402 · false-premise 266 |
| `sft_v4` | sft_v3 recipe over 15,000 chunks (first 6k reuse cached teacher generations), p_false 0.15, 1,500 general | round 6 (running) |
| `spec_<name>` | specialist slice: CPT text of the tradition + matching sft_v4 items + 15% general/false-premise guard | prepared, not built |
| `grounded_test_v1` | held-out questions from **test-split documents** (never trained on), with reference answer and gold doc/page/passage | 594 questions |
| `web_v1` (harvest branch) | free-license web documents, doc-level split, 13-gram contamination check | 63 docs (harvest branch notes) |

Benchmarks (in git, `benchmarks/`; never used for training; rubrics drafted by Claude, **pending human review**):

| Bench | Items | Composition |
|---|---|---|
| `arcana_bench_v0` | 32 | enochiano 8, hermetismo 4, grimorios 4, geral 4, alquimia 3, liber_loagaeth 2, teurgia 2, metodo 2, cabala 1, golden_dawn 1, hekate 1; types knowledge 18, comparison 4, trap 3, method 2, uncertainty 1, general 4 |
| `arcana_bench_v1` | 32 | same items + global forbidden phrases (e.g. "Edmund Kelley"), markdown stripped; re-score with `evaluate.rescore` |
| `arcana_bench_v2` | 149 | v1 + 117 items: enochiano 24, geral 26, grimorios 15, hermetismo 13, alquimia 13, golden_dawn 11, cabala 10, teurgia 7, ocultismo_moderno 7, hekate 6, metodo 5, taro 5, astrologia_magia_natural 5, liber_loagaeth 2; types knowledge 106, general 26, trap 7, comparison 4, method 4, uncertainty 2 |

---

## 8. Where to find things

| Path | What |
|---|---|
| `src/arcana/inventory.py` | read-only catalog: hashes, pages, language, text layer, categories, private flag, duplicates |
| `src/arcana/extract.py` | page-level extraction (PyMuPDF, RapidOCR fallback) with provenance |
| `src/arcana/ocr_bench.py` | first OCR comparison on real pages |
| `src/arcana/ocr2.py` | OCR audit, VLM bake-off, re-OCR with versioning and disagreement flags |
| `src/arcana/rag.py` | chunking, BM25, dense e5, RRF, rerank, citation context |
| `src/arcana/datasets.py` | CPT datasets, doc-level split, 13-gram contamination check |
| `src/arcana/sftgen.py` | teacher-generated grounded SFT data + grounded test set (RAFT, verification) |
| `src/arcana/train.py` | config-driven CPT/SFT, smoke test, cost estimate, early stopping, best adapter |
| `src/arcana/evaluate.py` | keyword bench scoring, re-score, bench-only gate |
| `src/arcana/evalv2.py` | bench, RAG answers, LLM judge, recall@k, v2 gate |
| `src/arcana/verify.py` | answer verifier (round 6) |
| `src/arcana/specialists.py` | specialist data slices and question router (prepared) |
| `src/arcana/taxonomy.py` | category rules and private-path detection |
| `src/arcana/pipeline.py` | orchestrator with idempotent stages and budgeted auto-approval |
| `src/arcana/envcheck.py` | Colab diagnostics and memory estimates |
| `src/arcana/textutil.py` | language guess, text-quality heuristic, near-duplicate helpers |
| `scripts/round3.sh` … `round6.sh` | per-round Colab scripts (skip-if-done) |
| `scripts/final_eval_local.sh` | final eval on Colab local disk when Drive was full |
| `configs/train_*.json` | 8B CPT/SFT configs (v2, v3, v4) |
| `configs/14b/` | Qwen3-14B CPT/SFT configs (prepared) |
| `configs/specialists/` | six specialist configs (prepared) |
| `configs/Modelfile.template` | Ollama Modelfile template |
| `notebooks/00`–`03` | Colab: diagnostics, inventory/OCR/RAG, first training notebook, pipeline v2 |
| `benchmarks/` | bench v0, v1, v2 (+ `.meta.json` with global forbidden phrases) |
| `assets/charts/make_benchmark_chart.py` | benchmark chart generator |
| `tools/make_notebooks.py`, `tools/stage_upload.py` | notebook generator (Drive folder list); hardlink upload staging |
| `hf/` (branch `claude/nervous-bassi-206e2a`) | Hugging Face org card and model cards, `scripts/hf_upload.py`, logo assets |
| `src/arcana/harvest/`, `docs/HARVESTER.md` (branch `claude/web-harvester-49ac73`) | web harvester and image↔text pairs |
| `docs/PROJECT_STATUS.md` | current status and how to resume |
| `docs/EVALUATION_REPORT.md` | every measured result, per round |
| `docs/MODEL_REGISTRY.md`, `docs/DATASET_REGISTRY.md` | models and datasets |
| `docs/DECISIONS.md`, `docs/ERRORS.md` | decision log (D-001…D-015) and incidents |
| `docs/GPU_BENCHMARKS.md` | estimates, Colab sessions, OCR bake-off |
| `docs/DATA_INVENTORY.md` | corpus aggregates |
| `docs/ROADMAP.md`, `docs/SPECIALISTS_AND_14B.md`, `docs/NEXT_STEPS.md` | plans |
| `docs/ARCHITECTURE.md`, `docs/TRAINING_HISTORY.md` | early architecture sketch; training log template |
