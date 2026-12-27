# 01 — Data: collection, cleaning, dedup, filtering, decontamination, mixtures, versioning

Status: research notes + the recipe ARCANA follows from round 10 on. Written 2026-12-27.
Scope: the data side of ARCANA (Qwen3-8B + LoRA/QLoRA, continued pretraining (CPT) + light post-training, Colab A100).
Companion docs: `docs/DATA_INVENTORY.md` (measured corpus stats), `docs/DATASET_REGISTRY.md` (versions),
`docs/TRAINING_HISTORY.md` (what each round measured).

Owner rules that override everything here:
- Protected books are **private-use only**. No protected text, title list, path or derived dataset is ever pushed to git,
  a public HF repo, a model card, or a public artifact. Datasets live on Drive and in **private** HF dataset repos.
- The 71 private files (personal readings of real people) never enter any dataset, index or eval.
- Never delete raw files, OCR output or old dataset versions (Drive fills silently — offload, don't delete).
- No heavy compute on the owner's PC: everything below that touches models (OCR, classifiers, embeddings, teacher
  rewrites, tokenizer stats on the full corpus) runs on Colab.

---

## Part A — What the literature says (read, with sources)

Every claim below was checked against the cited page. Numbers are the papers' numbers, not ours.

### A1. Deduplication

- **Dedup helps quality and reduces memorization.** Lee et al. found near-duplicates and long repeated substrings
  everywhere (one 61-word sentence occurs >60,000 times in C4); models trained on deduplicated data emit memorized text
  about 10× less often and need fewer steps for equal or better accuracy; train/test overlap affected >4% of standard
  validation sets. — *Deduplicating Training Data Makes Language Models Better*, https://arxiv.org/abs/2107.06499
- **FineWeb's MinHash recipe:** word 5-grams, 112 hash functions in 14 buckets × 8 hashes, targeting pairs ≥ ~75%
  similar; duplicates are clustered transitively and one random document per cluster is kept. Surprising result: global
  dedup across all 96 crawls was *not* better than no dedup; per-crawl dedup was. Interpretation: aggressive global
  dedup can over-remove good content. — *The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale*,
  https://arxiv.org/abs/2406.17557 (details in the HTML full text, §3)
- **DCLM:** a Bloom-filter dedup (exact doc + paragraph extended to near-dups) and MinHash performed within 0.2 points of
  each other at 7B scale; the Bloom filter was chosen for scaling beyond 10 TB. — *DataComp-LM: In search of the next
  generation of training sets for language models*, https://arxiv.org/abs/2406.11794
- **Llama 3:** URL dedup, global document-level MinHash, and line-level dedup (lines appearing >6 times in buckets of
  30M documents removed — kills boilerplate). — *The Llama 3 Herd of Models*, https://arxiv.org/abs/2407.21783 (§3.1)
- **DeepSeek-V3:** pipeline refined "to minimize redundancy while maintaining corpus diversity"; documents are packed
  without cross-sample attention masking. — *DeepSeek-V3 Technical Report*, https://arxiv.org/abs/2412.19437 (§4.1)
- **FineWeb2:** rebalancing that weights *duplication count together with quality* gives an extra gain over plain
  dedup (i.e. duplicates are a signal, not only noise). — *FineWeb2: One Pipeline to Scale Them All -- Adapting
  Pre-Training Data Processing to Every Language*, https://arxiv.org/abs/2506.20920
- **Tools:** `datatrove` (HF; readers, filters, MinHash / sentence / exact-substring dedup blocks, `LocalPipelineExecutor`
  for single machine) https://github.com/huggingface/datatrove ; `text-dedup` (MinHash+LSH, SimHash, suffix array,
  Bloom filter; MinHash was both more accurate and much faster than SimHash on their CORE benchmark)
  https://github.com/ChenghaoMou/text-dedup

**Takeaway for us:** we are a *book* corpus, not web. Our duplicates are (a) identical files (already found: 301
groups / 531 extra copies), (b) other editions / translations / scans of the same book (180 near-dup pairs pending),
(c) repeated running headers/footers, and (d) anthologies that quote whole primary texts (the Calls, the Goetia
list). Over-deduplicating (d) would remove exactly the canonical texts we want the model to know; FineWeb's and
FineWeb2's findings both argue for *controlled* repetition rather than zero repetition.

### A2. Quality filtering

- **Heuristic filters (FineWeb):** C4 filters minus terminal-punctuation (it removed ~30% of tokens); custom filters:
  drop docs where fraction of lines ending in punctuation ≤ 0.12, fraction of chars in duplicated lines ≥ 0.1, or
  fraction of lines < 30 chars ≥ 0.67; together ~22% of tokens removed. Also Gopher/MassiveText quality and repetition
  filters. — FineWeb paper (above). Gopher's filters: *Scaling Language Models: Methods, Analysis & Insights from
  Training Gopher*, https://arxiv.org/abs/2112.11446
- **Classifier filtering is the main lever.** DCLM's headline: "model-based filtering is key". Their fastText classifier
  (positives: OpenHermes-2.5 instructions + top r/ELI5 posts; negatives: random RefinedWeb), keeping the top 10%, beat
  top-15/20%. They also report human quality judgments had limited value for choosing training data. — DCLM (above)
- **FineWeb-Edu:** Llama-3-70B-Instruct scored 460k pages on an additive 0–5 "educational value" scale; a linear head on
  frozen Snowflake-arctic-embed-m was trained on 410k annotations; threshold ≥ 3 (F1 82%) gave the best trade-off and
  1.3T tokens with large MMLU/ARC gains. — FineWeb paper §FineWeb-Edu
- **Llama 3** used fastText (predict "referenced by Wikipedia") and RoBERTa classifiers trained on Llama-2 judgments;
  **Qwen2.5** used Qwen2-Instruct models as multi-dimensional quality scorers; **Qwen3** annotated >30T tokens on
  educational value, field, domain and safety and optimized the mixture *at the instance level* with small proxy models.
  — Llama 3 §3.1; *Qwen2.5 Technical Report* https://arxiv.org/abs/2412.15115 ; *Qwen3 Technical Report*
  https://arxiv.org/abs/2505.09388

**Takeaway:** the industry pattern is *LLM-annotate a sample → distill to a cheap classifier → score everything →
threshold by ablation*. At our size (~93k pages) we can afford to have the LLM score every page directly on Colab;
no distillation needed.

### A3. OCR / PDF extraction

- **olmOCR:** a fine-tuned 7B VLM for PDF→text; ~US$176 per million pages vs >$6,240 for GPT-4o. — *olmOCR: Unlocking
  Trillions of Tokens in PDFs with Vision Language Models*, https://arxiv.org/abs/2502.18443
- **Qwen3** ran Qwen2.5-VL over "PDF-like documents" and then refined the recognized text with Qwen2.5 to get extra
  high-quality tokens. — Qwen3 report §3.1

**Takeaway:** VLM OCR + LLM post-correction is now standard. Our 435 "garbage" and 1,060 "suspect" OCR pages
(Enochian folder alone) are the obvious target.

### A4. Language ID

- FineWeb keeps English with fastText LID score ≥ 0.65. — FineWeb paper
- **GlotLID** covers 1,665 languages and beats CLD3, FT176, OpenLID and NLLB-LID on F1/false-positive balance; it
  discusses confusion between closely related languages (relevant: pt vs es vs gl). — *GlotLID: Language Identification
  for Low-Resource Languages*, https://arxiv.org/abs/2310.16248
- FineWeb2 adapts the pipeline (incl. thresholds) per language. — FineWeb2 (above)

**Takeaway:** our corpus is mostly Portuguese (1,203 pt / 142 en docs) with Latin, Hebrew, Greek and Enochian
*inside* the text. Language ID must run **per paragraph**, and "other language" spans inside a pt/en document must be
**kept** (they are the content: Hebrew divine names, Latin conjurations, Enochian Calls), not filtered.

### A5. PII

- FineWeb anonymizes emails and public IPs with regex in the release; Llama 3 filters sites likely to contain PII;
  Presidio (Analyzer + Anonymizer; NER + regex + checksums, multi-language, warns it can miss things) is the standard
  open tool. — FineWeb paper; Llama 3 §3.1/§5.4; https://github.com/microsoft/presidio

### A6. Train/eval decontamination

- **Llama 3:** an eval example is contaminated if a ratio T_D of its tokens are covered by 8-grams that occur in the
  pretraining corpus; T_D is chosen per dataset. Post-training data: exact match against benchmark prompts.
  — Llama 3 §5.1.4, §5.2
- **Qwen2.5:** removes a training sequence if its longest common subsequence with a test sequence is ≥ 13 tokens **and**
  ≥ 0.6 × min(train length, test length); applied to pre- and post-training data. — Qwen2.5 report
- **n-gram overlap misses paraphrases and translations**; a 13B model trained on rephrased test items reached GPT-4-level
  scores; they propose an LLM-based decontaminator (embedding retrieval + LLM judge). — *Rethinking Benchmark and
  Contamination for Language Models with Rephrased Samples*, https://arxiv.org/abs/2311.04850

**Takeaway:** our current check (`arcana.datasets check`, 13-gram on folded words) is necessary but **not sufficient**:
our riskiest data is teacher-generated study notes and QA (`sft_v4` cache, `cpt_k1` rewrites), which are *paraphrases*
by construction and often in Portuguese like the bench. That needs the paraphrase-aware check in B7.

Important nuance for a closed-book knowledge model: the *facts* the bench asks about **must** be in training (that is
the goal). Contamination means the *bench item itself* (its question wording, its answer list, its traps) leaked —
not that the fact appears.

### A7. Mixtures, repetition, replay, and knowledge injection

- **Domain-adaptive pretraining works** (DAPT, then task-adaptive TAPT, stacked gains). — *Don't Stop Pretraining:
  Adapt Language Models to Domains and Tasks*, https://arxiv.org/abs/2004.10964
- **Repetition:** up to ~4 epochs of repeated data ≈ unique data for loss; beyond that returns decay. — *Scaling
  Data-Constrained Language Models*, https://arxiv.org/abs/2305.16264
- **Replay against forgetting:** LR re-warm + re-decay + replay matches full retraining; they chose 5% replay for a weak
  distribution shift and 25% for a strong one (English → German). — *Simple and Scalable Strategies to Continually
  Pre-train Large Language Models*, https://arxiv.org/abs/2403.08763
- **Raw domain CPT can hurt prompting/QA ability; converting raw text into reading-comprehension (text + tasks about it)
  fixes it.** — *Adapting Large Language Models to Domains via Reading Comprehension*, https://arxiv.org/abs/2309.09530
- **Knowledge must be augmented to be extractable:** facts seen in one wording can be memorized yet 0% extractable;
  paraphrase / sentence shuffling / translation during pretraining makes them extractable; instruction tuning later
  does not fix it. — *Physics of Language Models: Part 3.1, Knowledge Storage and Extraction*,
  https://arxiv.org/abs/2309.14316
- **Synthetic continued pretraining (EntiGraph):** expand a small corpus into a large synthetic one by extracting
  entities and writing text relating them; the model then answers questions about the source without access to it,
  and gains compose with RAG. — *Synthetic continued pretraining*, https://arxiv.org/abs/2409.07431
- **Rephrasing (WRAP):** training on web text rephrased in styles (e.g. Wikipedia-like, QA) ~3× faster pretraining and
  >10% perplexity gain at equal compute. — *Rephrasing the Web: A Recipe for Compute and Data-Efficient Language
  Modeling*, https://arxiv.org/abs/2401.16380
- Mixture at scale: Llama 3 ≈ 50% general / 25% math+reasoning / 17% code / 8% multilingual, with an annealing phase
  upsampling small high-quality sets; Qwen2.5 down-samples over-represented domains and up-samples science/academic;
  Qwen3 optimizes per instance. — reports above

**Takeaway — this matches what our own rounds measured** (`src/arcana/augcpt.py` header): SFT lowered closed-book
scores, CPT kept improving, and Wikipedia replay in round 8 *hurt* (0.666 → 0.608). The literature says: (1) inject
knowledge via *many wordings* of the same facts as plain text (Physics 3.1, EntiGraph, WRAP, AdaptLLM), (2) keep a
small replay share to protect general/instruct ability, but the replay must be *in-distribution for our use* (Portuguese
explanatory prose, instruct-style text), not random encyclopedia.

### A8. Tokenizer

- Same text can cost up to 15× more tokens in some languages than in English. — *Language Model Tokenizers Introduce
  Unfairness Between Languages*, https://arxiv.org/abs/2305.15425
- Qwen3 uses a byte-level BPE tokenizer with 151,669 vocab, shared across the Qwen series; DeepSeek-V3 extended its
  BPE vocab to 128K and tuned the pretokenizer for multilingual compression. — Qwen3 report §2; DeepSeek-V3 §4.1

**Takeaway:** with LoRA we **do not change the tokenizer** (new embeddings need full embedding training, which LoRA
on an 8B base on Colab can't do well, and breaks GGUF/vLLM compatibility). Byte-level BPE can encode any Hebrew,
Greek, Enochian-transliteration or Latin string; the costs are context length and learning difficulty for rare
strings. We measure fertility (below) and fix *normalization*, not vocabulary.

### A9. Data documentation

- Datasheets (motivation, composition, collection, preprocessing, uses, distribution, maintenance). — *Datasheets for
  Datasets*, Gebru et al., https://arxiv.org/abs/1803.09010
- Dolma and The Pile both shipped their curation code and analyses with the data. — *Dolma: an Open Corpus of Three
  Trillion Tokens for Language Model Pretraining Research*, https://arxiv.org/abs/2402.00159 ; *The Pile: An 800GB
  Dataset of Diverse Text for Language Modeling*, https://arxiv.org/abs/2101.00027

---

## Part B — The ARCANA data recipe (our scale: ~1.1k unique books, ~93k pages, Colab budget)

Scale check (estimate, to be replaced by the measured number in the manifest): ~93k usable pages × ~400–600 tokens ≈
**40–60M tokens of raw text**. That is tiny in pretraining terms — so the bottleneck is *learnability of facts*, not
volume. Everything below is cheap on CPU except B3 (OCR), B4c (LLM scoring) and B6 (rewrites), which run on Colab.

### Pipeline overview

```
raw files (Drive 01_RAW, read-only, hardlinks)
  B1 inventory + privacy gate ──► catalog.jsonl (doc_id, sha256, license_class, private flag)
  B2 extraction (text layer)  ──► pages.jsonl  (doc_id, page, text, src=textlayer|ocr, ocr_conf)
  B3 OCR repair (Colab VLM)   ──► pages.jsonl  (re-OCR suspect/garbage pages, LLM post-correct)
  B4 cleaning + filtering     ──► pages_clean.jsonl + per-page scores (heuristics, lang spans, edu score)
  B5 dedup                    ──► doc clusters (edition groups), line-boilerplate removed, page dedup
  B6 knowledge augmentation   ──► synthetic text (rewrites, lessons, entity relations, reading-comprehension)
  B7 decontamination          ──► removal log vs arcana_bench_v* (n-gram + LCS + embedding + LLM judge)
  B8 mixture + packing        ──► cpt_vN / sft_vN with manifest.json, data card, private HF dataset revision
```

Each stage writes its output **plus a stats JSON** to `ASTARON_NEXUS/07_DATASETS/_stages/<stage>/<run_id>/`. Never
overwrite: new run_id per run.

### B1. Inventory and privacy gate (exists: `arcana.inventory`, `pipeline.enforce_privacy`)

- Add a `license_class` per document: `pd` (public domain, e.g. pre-1929 / author died >70y), `protected`, `unknown`.
  Unknown is treated as protected. This field is what decides publishability of *anything derived*.
- Private files: hard exclusion by doc_id list *and* by content fingerprint (so a renamed copy is still caught).
- Output: `catalog.jsonl`, never in git (already the rule).

### B2–B3. Extraction and OCR repair

1. Text layer first (current `extract.py`). Keep per-page `ocr_conf` and flags.
2. **Re-OCR** pages flagged `garbage | suspect | empty-but-has-image` with a VLM on Colab (olmOCR-7B or Qwen2.5-VL-7B),
   batch via vLLM. Budget: ~10k pages is a fraction of an A100-hour class job — measure throughput on 200 pages first
   (rule: preflight before rounds).
3. **LLM post-correction** (Qwen3-8B/14B, temperature 0): fix hyphenation, broken words, column interleaving; *forbid*
   changing Hebrew/Greek/Enochian/Latin tokens, numbers, and names (prompt + a diff check: reject the correction if
   >X% of non-Portuguese tokens changed; start X = 2%).
4. Choose engine per page by a small blind bake-off already supported by `ocr_bench.py`: 100 pages with a hand-typed
   reference → character error rate (CER). Keep the winner; record CER in the data card.

### B4. Cleaning and quality filtering

a) **Normalization** (deterministic, `textutil.py`): Unicode NFC; unify quotes/dashes; de-hyphenate line breaks;
   remove soft hyphens and zero-width chars; **keep** Hebrew niqqud and Greek diacritics (store an NFC original; a
   folded copy only for matching/dedup). Enochian: normalize transliteration variants only in the *matching* copy,
   never in training text.

b) **Boilerplate removal (book-specific):** per document, lines that repeat on ≥ 30% of its pages (running heads,
   page numbers, publisher footers, scanner watermarks) are removed. This is the book analogue of Llama 3's line-level
   dedup. Also strip tables of contents and indexes (pages where > 50% of lines end in a number) — keep them out of
   CPT, but keep them for RAG.

c) **Heuristic gates per page** (starting thresholds; tune by looking at 50 rejected pages per rule):
   | rule | drop if | source of idea |
   |---|---|---|
   | length | < 200 chars after cleaning (current rule) | ours |
   | alphabetic ratio | < 0.6 of chars are letters (any script) | Gopher-style |
   | short lines | ≥ 0.67 of lines < 30 chars **and** not verse/Call layout | FineWeb |
   | duplicated lines | ≥ 0.1 of chars in duplicated lines (after boilerplate removal) | FineWeb |
   | OCR garbage | mean word length outside 2–15, or > 20% tokens not in a pt/en/la wordlist and not Hebrew/Greek script | ours |
   Do **not** use the terminal-punctuation filter (FineWeb found it too aggressive; our grimoire lists and tables would
   be destroyed). Do not use web "dirty word" lists — they flag legitimate occult vocabulary.

d) **Language spans:** GlotLID (or fastText lid.176) per paragraph. Document language = majority. Keep spans in
   la/he/grc/enochian inside pt/en docs. Drop only documents whose majority language is outside {pt, en, es, fr, la,
   it, de} *and* that have no domain score (catches misfiled junk). Keep es/fr/la — they are sources, and we have few.

e) **Domain/educational score (FineWeb-Edu style, but direct):** Qwen3-14B (our teacher) scores every page 0–5 on an
   additive rubric written for our domain: +1 on-topic (Western esotericism), +1 coherent prose (not OCR noise, not a
   bare list), +1 explains or defines something, +1 contains primary-source material or concrete correspondences
   (names, tables, procedures), +1 suitable as a study text. ~93k pages × short prompt with vLLM ≈ a few A100-hours at
   most; **measure on 1k pages first**. Use the score for *weighting*, not deletion: score ≤ 1 → excluded from CPT
   (kept for RAG), 2 → weight 1×, 3 → 1×, 4–5 → upsample 2× (see B8). Sanity check: 200 pages labelled by the curator,
   report agreement (Spearman) in the data card. (DCLM warns human judgments are weak *predictors of training value*,
   so the final arbiter is the bench ablation, not agreement.)

f) **PII:** the corpus is books, so PII is rare, but course material and personal notes can contain names, phones,
   emails, addresses. Regex for emails/phones/CPF/URLs with personal handles → mask (`<EMAIL>`, `<PHONE>`). Presidio
   with a pt NER model on the subset of documents classified as notes/course/handouts only; log counts, never values.
   Historical persons (Dee, Kelley, Crowley, Mathers) are not PII — whitelist them.

### B5. Deduplication (three levels)

1. **Exact file** (done): sha256 → keep one, link the rest.
2. **Document / edition clusters:** MinHash on word 5-grams of the *folded* text, 128 permutations (`datasketch` or
   `text-dedup`), LSH tuned to Jaccard ≈ 0.8 at document level; plus page-level MinHash for partial overlaps (anthology
   reprints). Output: `edition_group` per doc. Policy: **keep one canonical edition fully** (best OCR CER, most
   complete), and from the others keep only pages *not* near-duplicated (Jaccard < 0.8 vs canonical). Translations of
   the same work (pt vs en) are **not** duplicates — keep both (translation is a recommended augmentation, Physics 3.1).
3. **Paragraph-level exact** (hash of normalized paragraph, ≥ 50 words): if a paragraph occurs in > 4 documents,
   keep 4 occurrences (ceiling from the "≤ 4 epochs ≈ unique" result) — except paragraphs on the **canon whitelist**
   (Enochian Calls, Goetia spirit list, Shem ha-Mephorash, Liber AL, etc.), which are capped at 8 because they are
   the texts the model must reproduce exactly. Log every whitelist hit.

Report per run: % pages removed per level, top 20 edition clusters (counts only in git; titles stay private).

### B6. Knowledge augmentation (the main lever for closed-book recall)

Extends round 9's `cpt_k1` (`src/arcana/augcpt.py`). Per source chunk (≈ 1–2 pages, score ≥ 2), with the 14B teacher
on Colab, generate **K different wordings**, all in plain text for the CPT loss:
- encyclopedic entry; lesson for a beginner; Q&A study notes (reading-comprehension format: passage → questions → answers,
  per AdaptLLM); **entity-relation passages** (EntiGraph: extract entities — angels, spirits, names, sephiroth, planets,
  Aethyrs — and write short texts relating pairs/triples *only with facts in the chunk*); a pt↔en translation of
  key passages.
- K by importance: K = 2 for score 2–3, K = 4 for score 4–5 and canon entities. Total synthetic ≈ 2–4× the raw tokens
  (EntiGraph/WRAP regime), within the Colab budget — **measure tokens/hour on 500 chunks before launching**.
- **Faithfulness gate (mandatory):** reject a generation if any named entity / number / Hebrew-Greek-Enochian string
  in it is absent from the source chunk (string match on folded forms) or if word-support < threshold (current
  `augcpt` check). Sample 100 accepted items per run for curator spot-check; target ≤ 3% factual errors.
- Exact tables (Calls, Goetia ranks/legions, Shem angels, correspondences) are **copied verbatim**, never regenerated
  (rule in `AFTER_ROUND_8.md`); they enter as several *formats* of the same verbatim data (table, prose list,
  per-entity card).
- Synthetic data derived from protected books is itself **protected** (inherits `license_class` of its source).

### B7. Decontamination against `arcana_bench_v*` (and every future eval)

The bench is the measuring stick; contamination makes every number meaningless. Run on **every** training file
(raw CPT, synthetic CPT, SFT/teach caches) before the training step, inside the dataset build, and fail the build on
hits above threshold.

1. **Normalize both sides** with the same `fold()` (lowercase, strip accents, collapse whitespace).
2. **n-gram (Llama 3 style):** token 8-grams (Qwen tokenizer) of each bench item's question + reference points +
   forbidden/trap strings. A training *document* is flagged if it contains ≥ 1 8-gram from a bench question **and**
   the bench item's question is ≥ 50% covered by 8-grams present in that document. (Short bench questions make the
   current 13-gram word check nearly blind — 13 words is often the whole question.)
3. **LCS (Qwen2.5 style):** for candidate pairs from step 2 or step 4, drop the training sequence if LCS ≥ 13 tokens and
   ≥ 0.6 × min(len).
4. **Paraphrase / translation (2311.04850 style):** embed bench questions and every *synthetic question* and every
   synthetic paragraph with a multilingual embedder (e.g. `intfloat/multilingual-e5-base`, on Colab); for top-k = 5
   neighbours with cosine ≥ 0.85, ask the teacher "is this the same question (possibly reworded or translated)?";
   remove on yes. Report the count; target 0 after removal.
5. **Generation-side guard:** the teacher prompts for B6 must never see bench files (they are not on the Colab path
   used for generation; assert it in code).
6. **Gold-page holdout (exists since round 6):** the source pages behind grounded-test questions (gold page ± 1) stay
   out of CPT. Keep it — it is how we measure grounded RAG separately from closed-book.
7. Write `decontam_report.json` into the dataset manifest: items checked, flagged per method, removed docs/lines.

What *not* to remove: source pages that merely contain the fact a knowledge question asks about (unless they are
gold pages for a grounded item). Removing facts would sabotage the closed-book goal.

### B8. Mixture, repetition and packing

Per CPT round (starting point; change one knob per round and attribute the delta on the bench):

| component | share of tokens | notes |
|---|---|---|
| raw domain pages (score ≥ 2, deduped) | 35–45% | score 4–5 upsampled 2×; nothing seen > 4 epochs total across rounds |
| synthetic knowledge text (B6) | 40–50% | multiple wordings per fact; this is what moves closed-book recall |
| canon verbatim (Calls, tables, lists) | 3–5% | multiple formats; capped repetition (≤ 8) |
| replay (protect instruct/general) | 5–10% | in-distribution replay: Portuguese explanatory prose + a small instruct-style text sample generated by the *base* Qwen3-8B itself (self-replay), **not** Wikipedia (round 8: −0.058) |

- Language balance: keep the natural pt-majority (product language) but ensure every *canon* item exists in pt and en.
- Subject balance: report tokens per taxonomy category (`subjects.py`); upsample gap areas (theurgy, Loagaeth,
  Hermeticism — `DATA_INVENTORY.md`) up to 2×, *only* if synthetic augmentation of their few sources passed the
  faithfulness gate. Never exceed 4 epochs on a single source.
- Packing: concatenate documents with EOS separators to sequence length (DeepSeek-V3 also packs without cross-document
  masking); split long books at section/page boundaries, never mid-sentence.
- Annealing (Llama 3 idea): the last ~10% of steps of a round use only score 4–5 raw + verified synthetic + canon.
- Validation split: fixed doc-level val set copied unchanged across versions so `eval_loss` stays comparable (as
  `augcpt` already does); plus per-component val subsets (raw / synthetic / canon / replay) to see what is learned.

### B9. Tokenizer handling

- Keep Qwen3's tokenizer unchanged (LoRA, GGUF/vLLM compatibility).
- Measure once per dataset version (Colab, cheap): **fertility** = tokens per word for pt, en, la, Hebrew script,
  Greek script, Enochian transliteration; % of sequences truncated at our max length. Put it in the data card.
- Normalization choices that help the tokenizer: NFC (not NFD — NFD splits diacritics into extra tokens); a single
  consistent Enochian transliteration per source in synthetic text (e.g. keep the source's own spelling, add the common
  variant in parentheses once); Hebrew names written both in Hebrew script and transliteration in synthetic text so the
  model links them.

### B10. Versioning, manifests and data cards

Already in place: immutable `07_DATASETS/<version>/manifest.json` with per-split SHA-256 (`DATASET_REGISTRY.md`).
Add:

1. **Private HF dataset repo** per family (`arcana-foundation/arcana-cpt-private`, `.../arcana-sft-private`), visibility
   **private**, each version = a git tag `cpt_v5` on the repo; Drive stays the source of truth, HF is the
   off-Drive backup and the thing Colab pulls. (Saves Drive quota; never public.)
2. **manifest.json fields:** `version`, `parent_version`, `created`, `git_commit` of the code, exact CLI command,
   `stage_run_ids`, source `catalog_sha256`, per-file `sha256` + `n_rows` + `n_tokens` (Qwen tokenizer), mixture
   table (tokens per component / language / subject), filter stats (rows removed per rule), dedup stats,
   `decontam_report`, `license_classes` present, `private: true`.
3. **Data card** (`DATACARD.md` inside the private repo, datasheet structure): motivation, composition (aggregates
   only), collection, preprocessing (this recipe + thresholds actually used), known gaps/biases (pt-majority,
   modern-commentary heavy, few primary theurgy texts), license statement ("contains protected works, private use
   only, do not redistribute"), maintenance. A **public-safe aggregate** version (no titles, no text) may go in
   `docs/DATASET_REGISTRY.md`.
4. **Lineage rule:** every training run logs the dataset version + manifest hash in `MODEL_REGISTRY.md`; a model
   result without a dataset hash is not reported.
5. **Publish guard:** the `arcana-publish` flow and `hf_upload.py` refuse to upload any file whose manifest says
   `private: true` or `license_classes` ∋ `protected|unknown` to a public repo. (Add as an assert.)

### B11. What to measure every dataset version (goes in the manifest + `DATASET_REGISTRY.md`)

| metric | why |
|---|---|
| tokens per component / language / subject; epochs per source | mixture actually trained |
| pages kept / removed per rule; edition clusters; paragraph-dup ceiling hits | filter health |
| OCR CER on the 100-page reference set; share of pages re-OCR'd | input quality |
| teacher edu-score histogram; curator agreement (200 pages) | scorer sanity |
| synthetic faithfulness: auto-reject rate; spot-check error rate (target ≤ 3%) | hallucination injected by data |
| decontam: flagged/removed per method (8-gram, LCS, embedding+judge) | eval validity |
| tokenizer fertility per script; truncation rate | cost / context |
| PII masks applied (counts only) | privacy |
| **downstream:** bench v2 closed-book score, traps, grounded score, per-category deltas vs previous version | the only real verdict |

Ablation discipline (DCLM/FineWeb practice, scaled down): when a data change is big (new filter, new mixture), test it
with a **short CPT run** (e.g. 10–20% of a full round's steps, same seed, same hyperparameters) on two dataset
versions and compare bench + per-component val loss, before spending a full round. One knob per comparison.

---

## Part C — Concrete next steps (in order)

1. Add `license_class` to the catalog (B1) and the publish guard assert (B10.5). Cheap, protects the owner.
2. Replace the 13-gram check with the 8-gram + LCS check and add the embedding+judge pass for synthetic data (B7);
   rerun it on `cpt_k1` and `sft_v4` caches and record the report.
3. Book boilerplate removal + paragraph-level dedup with canon whitelist (B4b, B5.3) → `cpt_v5_raw`.
4. Teacher edu-score of all pages on Colab (measure 1k pages first) → weights (B4e).
5. Re-OCR garbage/suspect pages with a VLM + post-correction after a 100-page CER bake-off (B3).
6. Scale B6 augmentation with K by score, EntiGraph-style entity passages, verbatim canon formats; build
   `cpt_k2` with the B8 mixture; short-run ablation vs `cpt_k1` before a full round.

## Sources (all read for this document)

- Lee et al., *Deduplicating Training Data Makes Language Models Better* — https://arxiv.org/abs/2107.06499
- Penedo et al., *The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale* — https://arxiv.org/abs/2406.17557 (full text https://arxiv.org/html/2406.17557v2)
- Li et al., *DataComp-LM: In search of the next generation of training sets for language models* — https://arxiv.org/abs/2406.11794
- *FineWeb2: One Pipeline to Scale Them All -- Adapting Pre-Training Data Processing to Every Language* — https://arxiv.org/abs/2506.20920
- *The Llama 3 Herd of Models* — https://arxiv.org/abs/2407.21783
- *DeepSeek-V3 Technical Report* — https://arxiv.org/abs/2412.19437
- *Qwen2.5 Technical Report* — https://arxiv.org/abs/2412.15115
- *Qwen3 Technical Report* — https://arxiv.org/abs/2505.09388
- Rae et al., *Scaling Language Models: Methods, Analysis & Insights from Training Gopher* — https://arxiv.org/abs/2112.11446
- *Dolma: an Open Corpus of Three Trillion Tokens for Language Model Pretraining Research* — https://arxiv.org/abs/2402.00159
- Gao et al., *The Pile: An 800GB Dataset of Diverse Text for Language Modeling* — https://arxiv.org/abs/2101.00027
- *olmOCR: Unlocking Trillions of Tokens in PDFs with Vision Language Models* — https://arxiv.org/abs/2502.18443
- *GlotLID: Language Identification for Low-Resource Languages* — https://arxiv.org/abs/2310.16248
- *Rethinking Benchmark and Contamination for Language Models with Rephrased Samples* — https://arxiv.org/abs/2311.04850
- *Don't Stop Pretraining: Adapt Language Models to Domains and Tasks* — https://arxiv.org/abs/2004.10964
- *Scaling Data-Constrained Language Models* — https://arxiv.org/abs/2305.16264
- *Simple and Scalable Strategies to Continually Pre-train Large Language Models* — https://arxiv.org/abs/2403.08763
- *Adapting Large Language Models to Domains via Reading Comprehension* — https://arxiv.org/abs/2309.09530
- Allen-Zhu & Li, *Physics of Language Models: Part 3.1, Knowledge Storage and Extraction* — https://arxiv.org/abs/2309.14316
- Yang et al., *Synthetic continued pretraining* — https://arxiv.org/abs/2409.07431
- *Rephrasing the Web: A Recipe for Compute and Data-Efficient Language Modeling* — https://arxiv.org/abs/2401.16380
- Petrov et al., *Language Model Tokenizers Introduce Unfairness Between Languages* — https://arxiv.org/abs/2305.15425
- Gebru et al., *Datasheets for Datasets* — https://arxiv.org/abs/1803.09010
- datatrove — https://github.com/huggingface/datatrove ; text-dedup — https://github.com/ChenghaoMou/text-dedup ;
  Presidio — https://github.com/microsoft/presidio
