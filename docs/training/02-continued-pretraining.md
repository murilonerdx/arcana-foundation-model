# 02 - Continued pretraining and knowledge injection

Status: research note + proposed recipe (2026-12-27). Nothing in the "recipe" part has been run yet; every number
there is a starting point to be measured, not a result. Findings are taken from the papers listed in
[Sources](#sources), which were read (abstract + relevant sections) for this note. Where a statement is our own
engineering judgment rather than a paper's result, it is marked **(judgment)**.

## 0. Where ARCANA stands

| Observation (measured) | Reading |
|---|---|
| CPT on raw book chunks: closed-book bench 0.536 -> 0.560 -> 0.600, then plateau | Raw text gives some recall, then saturates - the classic "memorised but not extractable" picture (Sec. 1.1) |
| Replay CPT v2: 0.608 | Replay protects but does not add knowledge |
| Every SFT lowered the closed-book bench (Qwen 0.600 -> 0.485; Llama 0.666 -> 0.608/0.614) | SFT teaches a style/format, and fine-tuning on facts the model does not know is known to raise hallucination (Sec. 1.4) |
| Round 9 (`scripts/round9.sh`, `configs/train_cpt_v4.json`): teacher rewrites into entries + lessons + study notes, 30% original pages, LoRA r64 / alpha 64, LR 5e-5 cosine, 2 epochs, no embeddings, no general replay | Right direction (Sec. 1.1-1.2). Gaps vs. the literature: no Q&A *inside* CPT as a deliberate mix, no general replay, LoRA alpha = r and a low LoRA LR, no reversal-direction text, cosine instead of WSD, and the eval cannot yet tell "learned the fact" from "learned the style" |

## 1. Findings from the literature

### 1.1 Knowledge must be seen in many forms to become *extractable* (Physics of LMs 3.1)

Allen-Zhu & Li, *Physics of Language Models: Part 3.1, Knowledge Storage and Extraction* (synthetic biographies,
GPT-2-class models trained from scratch):

- One biography per person -> **9.7%** QA accuracy on held-out people, although the model memorises the text
  (99+% first-token accuracy). Five diverse biographies with sentence shuffling (**multi5+permute**) -> **96.6%**.
  Multiplicity alone (multi5) -> 41%; permuting one biography 5 times -> 70% (from 4.4%).
- Pretrain-on-bios then fine-tune-on-QA gives ~0% QA accuracy on held-out people *in all fine-tune settings
  tested*: "A model pretrained to word-by-word memorize knowledge may never be fine-tuned to extract knowledge."
- **Mixed training** (QA for half the people included during pretraining) reaches 86.6% (bioS) / 77.7% (bioR) on
  the *other* half.
- **Celebrity effect**: augmenting only a subset ("celebrities") raises extraction for the non-augmented minority
  from 4.4% to 86.8% (bioS). Augmentation teaches the model *how to store* facts, not only the augmented facts.
- Probing ties extractability to whether the attribute is (nearly) linearly encoded on the entity-name tokens.
- Their stated recommendations: rewrite pretraining data with small auxiliary models for augmentation, and put more
  instruction-style data into pretraining.

**For ARCANA:** our raw-chunk CPT is the "bioS single" regime: facts appear once or twice, in one wording, buried in
book prose. The plateau at ~0.60 is what this paper predicts. Diversity of wording *and* ordering per fact is the
lever, and Q&A must be present during CPT rather than after it.

### 1.2 Synthetic rewriting scales knowledge acquisition (EntiGraph, WRAP)

Yang et al., *Synthetic continued pretraining* (EntiGraph):

- QuALITY: 265 books/articles, ~1.3M tokens -> **455M** synthetic tokens (gpt-4-turbo) by extracting entities and
  writing text about the *relations between sampled entities*.
- Llama 3 8B Base closed-book QA: **39.49% -> 56.22%** (GPT-4 closed-book: 51.30%). Raw CPT on the source
  "performs even worse than Llama 3 8B Base"; simple rephrasing ("Rephrase CPT", stopped at 38M tokens) "scales
  poorly compared with EntiGraph".
- Accuracy grows **log-linearly** with synthetic tokens up to 455M; a fitted curve has linear, log-linear and
  plateau stages.
- Recipe (App. C): **full-parameter** training, seq 2048, batch 16, peak LR **5e-6**, 5% linear warmup, cosine
  decay, **2 epochs** on the synthetic corpus, **10% RedPajama replay** (also 0.1 chosen for Raw CPT, which used 4
  epochs).
- Gains compound with RAG (62.60% vs 60.35% for base + RAG).

Maini et al., *Rephrasing the Web* (WRAP): rephrasing documents with an instruction-tuned model into styles such as
"like Wikipedia" and question-answer format, *mixed with the real text*, gives ~3x faster pretraining on C4, >10%
better perplexity and >2% zero-shot QA; the rephrase style matters for out-of-distribution performance.

**For ARCANA:** plain paraphrase is the weak baseline; relation-centric text (entity A *in relation to* entity B -
e.g. a Goetic spirit vs. its planetary attribution, its seal, the grimoire that lists it) scales better. Our 14B
teacher producing encyclopedia entries + lessons is closer to WRAP; adding an EntiGraph-style "pairs of entities"
generator is the main data upgrade. Keep real pages in the mix (WRAP and EntiGraph both do).

### 1.3 Q&A during CPT beats Q&A after CPT (PIT, Instruction Pre-Training, MiniCPM)

Jiang et al., *Instruction-tuned Language Models are Better Knowledge Learners* (Llama-2 7B/70B, Wiki2023):

- CPT on new docs then instruction-tuning: perplexity on the docs is minimised yet QA stays low ("perplexity
  curse"). EM (7B / 70B): CPT 27.6 / 41.7; +instruction-tuning 30.3 / 46.4; **mix all data 39.4 / 57.1**;
  **PIT** (QA first, then QA+docs) 45.4 / 62.7; **PIT++** 48.1 (7B).
- Epochs on docs (7B, PIT): 1 -> 33.3, 3 -> 45.4, 5 -> 45.8, 10 -> 46.5 EM. Most of the gain comes by epoch 3.

Cheng et al., *Instruction Pre-Training*: augmenting raw corpora with synthesized instruction-response pairs (200M
pairs, 40+ task types) improves both from-scratch and continual pretraining; in continual pretraining Llama3-8B
becomes "comparable to or even outperform[s] Llama3-70B" on their domains.

Hu et al., *MiniCPM*: the **WSD** schedule (warmup - long stable - ~10% decay; "a decay of 10% of the total tokens
is sufficient", 2.5% falls short); loss drops sharply in the decay phase; adding high-quality / SFT-style data **at
the start of the decay stage** beats adding it only at SFT (Table 1: C-Eval 52.6 vs 40.0, GSM8K 42.3 vs 27.7).

**For ARCANA:** Q&A items belong *in* the CPT stream (mixed), weighted up in the final decay phase - not in a
separate SFT stage that, for us, has measurably damaged recall.

### 1.4 Fine-tuning on unknown facts raises hallucination (Gekhman et al.)

*Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?*: examples carrying new knowledge are "learned
significantly slower" and, once fitted, "linearly increase the model's tendency to hallucinate". Recommended:
**early stopping** rather than a fixed number of steps, or filtering out *Unknown* examples; *MaybeKnown* examples
are the most useful. Their thesis: models acquire facts mainly in pretraining; fine-tuning teaches how to use them.
This matches our SFT regressions and argues for "inject in CPT, keep SFT tiny and on known facts" (see
`01`/later SFT notes).

### 1.5 How many exposures, how many epochs (Physics 3.3, Muennighoff)

Allen-Zhu & Li, *Part 3.3, Knowledge Capacity Scaling Laws*: ~**2 bits/parameter** at **1000 exposures** per fact;
at **100 exposures** capacity drops by no more than 2x (>= 1 bit/param). With 7/8 of tokens "junk", capacity at 100
exposures can drop **20x** (3x / 1.5x / 1.3x at 300 / 600 / 1000 exposures); **prepending a domain token** (their
example "wikipedia.org") to useful data cuts that loss from 20x to 2x. int8 is harmless; int4 costs >2x capacity
(0.7 bit/param).

Muennighoff et al., *Scaling Data-Constrained Language Models*: up to **4 epochs** of repeated data give
"negligible changes to loss compared to having unique data"; "meaningful gains from repeating data can be made up to
around 16 epochs" (fitted R*_D ~ 15), after which extra compute is close to worthless.

**For ARCANA (judgment):** these are from-scratch, synthetic-data results, so treat them as orders of magnitude.
Capacity is not our bottleneck (an 8B model, and even a 175M-param LoRA, has far more bits than our fact base);
*exposure count and diversity* are. Each fact currently gets a handful of exposures. Target **tens of exposures in
distinct wordings** (renderings x epochs), not hundreds of identical repeats. OCR noise and boilerplate are "junk"
in the 3.3 sense: clean them, and tag high-quality text with a source token.

### 1.6 Direction matters: the reversal curse

Berglund et al., *The Reversal Curse*: a model trained on "A is B" does not learn "B is A" (fictitious facts: the
reverse answer is no more likely than a random name; not fixed by their data augmentation). Real celebrities, GPT-4:
parent questions 79% vs reverse 33%. Allen-Zhu & Li (Part 3.2, *Knowledge Manipulation*): inverse search is
"virtually 0%" regardless of prompt; classification/comparison over stored facts needs chain-of-thought in *both*
training and inference. Golovneva et al., *Reverse Training to Nurse the Reversal Curse*: training on reversed
strings with entities kept intact improves reversal tasks at equal compute and does not hurt standard tasks at equal
data.

**For ARCANA:** occult questions are often in the *reverse* direction ("which spirit teaches geometry and rules 36
legions?", "which Aethyr is governed by X?"). Training text must state facts from **both ends** (entity-first and
attribute-first renderings), and comparison questions need worked reasoning in the training data.

### 1.7 Forgetting, replay and learning-rate re-warming (Ibrahim et al.; Gururangan et al.)

Ibrahim et al., *Simple and Scalable Strategies to Continually Pre-train LLMs*: LR re-warming + re-decaying +
replay matches full re-training at a fraction of compute. Re-warming "increases both adaptation and forgetting".
Replay tested at 0.5-50%; chosen **5% for a weak shift** (Pile -> SlimPajama) and **25% for a strong shift**
(English -> German); "even small amounts of replay are good at mitigating forgetting". They propose
schedules that hold a constant LR and decay at the end (same spirit as WSD) to avoid repeated re-warming.

Gururangan et al., *Don't Stop Pretraining*: domain-adaptive pretraining (DAPT) helps in all four domains tested,
and task-adaptive pretraining (TAPT) on the task's own unlabeled text helps further on top. For us, the "task
text" is the style of the bench questions - which is what the Q&A mix provides.

### 1.8 LoRA vs. full fine-tuning for CPT (Biderman et al.; Physics 3.1; Unsloth)

Biderman et al., *LoRA Learns Less and Forgets Less*: in **continued pretraining** (20B tokens) LoRA "substantially
underperforms" full fine-tuning (HumanEval 0.224 at r=256 vs 0.263 full; GSM8K 0.202 vs 0.293) but forgets less.
Full FT learns perturbations of rank 10-100x typical LoRA ranks. Best practices: prefer LoRA for instruction tuning
rather than CPT; if used, **all modules, r=256, alpha = 2r** ("crucial for high ranks"); LoRA LR ~**10x** the
full-FT LR, sweep 1e-5..5e-4 and take the highest stable one. Physics 3.1 also found LoRA worked best for knowledge
extraction when the **embedding layer got a large rank**. Unsloth's CPT guide: add `embed_tokens` and `lm_head` to
`target_modules` with `embedding_learning_rate` **2-10x smaller** than `learning_rate` (example 5e-5 / 5e-6); on
memory pressure add only `lm_head`.

Ovadia et al., *Fine-Tuning or Retrieval?*: unsupervised fine-tuning injects new facts poorly compared with RAG and
"exposing them to numerous variations of the same fact during training could alleviate this problem". (Our goal is
closed-book, so we take the second half of this result as the design rule.)

## 2. The ARCANA CPT recipe (round 10 proposal)

### 2.1 Data: one fact -> many renderings

Unit of work = a **fact record** (entity, relation, value, source pages), extracted by the 14B teacher from chunks
and verified against the source (keep only facts whose value string appears in or is entailed by the page).

Per fact (or per entity bundle of facts), generate:

| Rendering | Count | Why |
|---|---|---|
| Encyclopedia entry (entity-first) | 1-2 | WRAP "Wikipedia" style; Physics 3.1 diversity |
| Lesson / explanatory paragraph | 1-2 | teaches context, not just the triple |
| Relation text between 2-3 entities (EntiGraph-style) | 2-4 per entity pair sampled | best scaling in EntiGraph |
| Attribute-first / reverse statement ("The spirit that rules 66 legions and appears with three heads is Bael") | 1-2 | reversal curse |
| Q&A pairs, 3 different question phrasings incl. one reverse question | 3 | mixed training / PIT |
| Comparison or classification item with short reasoning | 0-1 | Part 3.2: CoT in training |

Target **5-10 distinct renderings per fact** (Physics 3.1: multi5+permute) and shuffle sentence order inside
entries where it does not break meaning ("permute"). With 2-3 epochs that gives ~15-30 exposures per fact in
distinct wordings (judgment; see 1.5). Prefer **more unique renderings over more epochs**: a third epoch should see a
*fresh* set of renderings if the teacher budget allows.

Source token: prefix each high-quality document with a short tag, e.g. `<arcana:encyclopedia>` / `<arcana:lesson>`
/ `<book:Title>` (Physics 3.3 domain-name result; cheap; ablate it).

Hygiene: strip OCR garbage, page headers, indices and duplicated front matter (they are "junk" that dilutes
capacity); dedupe near-identical renderings (MinHash) so "10 renderings" is not "10 copies".

**Leakage rule:** the bench (`benchmarks/arcana_bench_v2.jsonl`) must never be in training, including as a teacher
paraphrase. Build Q&A only from *training-entity* facts, hold out entities for the probe set (2.6), and run an
n-gram / answer-string overlap check between bench items and the CPT set before every round. The round-9 `cpt_k1`
set uses the verified Q/A of the `sft_v4` cache; check that none of those questions were derived from bench items.

### 2.2 Mixture (by tokens)

| Stream | Share | Notes |
|---|---|---|
| Synthetic renderings (entries, lessons, relation text, reverse statements) | ~50% | the knowledge carrier |
| Q&A + short worked comparisons, in Qwen3's chat template | ~15% (rising to ~30% in the decay phase) | mixed training; MiniCPM decay-phase result |
| Original cleaned book pages | ~20-25% | anchors facts to real phrasing; WRAP/EntiGraph keep real data |
| General replay | ~10-15% | Ibrahim: 5% weak / 25% strong shift; EntiGraph 10%. Occult-book English is a moderate shift (judgment). Use a general web/edu sample plus a small general chat/instruction sample so Qwen3-8B (post-trained, not Base) keeps its assistant behaviour |

Loss on Q&A: train on the answer tokens only (completion-only), or on full text in plain "Q: / A:" format - ablate;
for the CPT stream itself the loss is over all tokens.

### 2.3 Learning rate and schedule

- **WSD**: warmup 3-5% -> constant -> **linear or exponential decay over the last ~10-15% of steps**, decay phase
  with the Q&A share raised (MiniCPM). Replace the current cosine.
- **LoRA LR**: sweep **{1e-4, 2e-4}** at alpha = 2r (or rsLoRA), keep the highest stable (Biderman: LoRA LR ~10x
  full FT; EntiGraph's full-FT peak 5e-6 -> LoRA ~5e-5..1e-4 is the low end). The current 5e-5 with alpha = r is
  effectively ~half of 5e-5 at alpha = 2r - probably too gentle for new knowledge (judgment, to be measured).
- **Embeddings / lm_head**: `embedding_learning_rate` = LR/10 (Unsloth: 2-10x smaller).
- **Full FT (if used)**: peak 5e-6 to 1e-5, same WSD shape.
- Continuing an existing adapter = re-warming; it trades extra adaptation for extra forgetting (Ibrahim). Either
  start a fresh adapter from Qwen3-8B on the full new mixture (cleaner ablations) or re-warm to a lower peak (0.5x).
- Weight decay 0-0.01; grad clip 1.0.

### 2.4 Epochs and stopping

- **2-3 epochs** over the augmented set (PIT: most gain by epoch 3; EntiGraph: 2 epochs synthetic, 4 raw;
  Muennighoff: <= 4 epochs ~ unique data). Never > ~4 epochs of the *same* renderings.
- **Stop on the knowledge probe, not on val loss** - the perplexity curse means val loss keeps improving while QA
  does not (PIT); and over-fitting unknown facts raises hallucination (Gekhman). Evaluate the probe set (2.6) every
  ~10% of training; keep the best checkpoint by probe accuracy, with general-replay loss as a guard.

### 2.5 LoRA vs. full parameters on one A100 80GB

**Parameter counts (Qwen3-8B, 36 layers, hidden 4096, MLP 12288, 32 Q / 8 KV heads x 128):** ~8.2B total; the
untied `embed_tokens` and `lm_head` are 151,936 x 4,096 = ~0.62B each.

**LoRA r64, all 7 linear projections:** per layer r x (in+out): q 0.52M, k 0.33M, v 0.33M, o 0.52M, gate/up/down
1.05M each -> ~4.85M/layer x 36 = **~175M trainable params (~2%)**. r=256 -> ~700M. Adding full-rank-trained
`embed_tokens` + `lm_head` (Unsloth trains them as full modules) adds ~1.24B trainable params and their optimizer
state (~15-20 GB more with fp32 Adam states) - fits on 80GB with bf16 base weights.

**Full fine-tune memory (estimate, judgment):**

| Component | Standard mixed precision (fp32 master + AdamW fp32) | Lean: bf16 weights + 8-bit AdamW + stochastic rounding |
|---|---|---|
| Weights | 16.4 GB bf16 + 32.8 GB fp32 master | 16.4 GB |
| Gradients | 16.4 GB (bf16) | 16.4 GB |
| Optimizer states | 65.6 GB (2 x fp32) | ~16.4 GB (2 x 8-bit) |
| Activations (grad checkpointing, seq 4096, micro-batch 1, chunked CE) | ~4-8 GB | ~4-8 GB |
| **Total** | **~135 GB - does not fit** | **~55-60 GB - fits** |

The lean option needs an optimizer that does **stochastic rounding or Kahan-compensated updates** on bf16 weights
(otherwise updates of ~1e-6 relative size are rounded away); verify the exact library/version on Colab before
relying on it. Alternatives: freeze `embed_tokens` (saves ~5 GB of states), or paged 8-bit AdamW with offload.

**Operational cost of full FT (the real blocker):** one bf16 checkpoint is ~16 GB and a resumable checkpoint with
optimizer state ~33+ GB. Drive has 15 GB and fills silently (see memory: protect models/data). Full FT therefore
requires checkpointing to Colab local disk + private HF upload, and a Colab disconnect costs the run unless the
upload succeeded. LoRA checkpoints are ~0.7-3 GB.

**Throughput (estimate):** 6 x 8.2e9 FLOPs/token, A100 bf16 at ~40% MFU -> ~9M tokens/h for full FT; LoRA saves
the weight-gradient matmuls (~1/3) -> ~12-15M tokens/h with Unsloth (judgment; measure in the first 50 steps). A
60M-token mixture x 2 epochs ~ 8-10 A100-h full FT, ~6-8 h LoRA - inside the ~14 A100-h cap only for one big run.

**Recommendation:** stay on **LoRA for the next round, but r=128-256, alpha=2r, all linear modules + `lm_head` +
`embed_tokens` with LR/10**. Run full FT only as one ablation *after* the data ablations, if LoRA r256 plateaus
below the gate - Biderman shows a real gap for CPT, but our bigger gap today is data form (Sec. 1.1-1.3), and full
FT forgets more.

### 2.6 Sequence length and packing

- `max_seq` 2048 is enough (EntiGraph used 2048); 4096 only if entries are long. Shorter seq = more optimizer steps
  per token at the same micro-batch, and less activation memory.
- **Packing on**, but with **document-boundary attention masking** if the trainer supports it (padding-free /
  position-id reset), so facts about entity A do not attend into an unrelated entity B's entry; otherwise put EOS +
  the source tag between documents. Do not pack Q&A items across chat-template boundaries without masking.
- Effective batch ~32-64 sequences of 2048 (~64-128k tokens/step) for LoRA.

## 3. Ablations, in order (cheap first)

Budget each ablation at **~20-40 A100-minutes** by using a **probe micro-corpus**: ~300-500 facts that Qwen3-8B
demonstrably does *not* know (score the base model on them first; keep facts it fails), e.g. Goetic spirit ranks,
legions and offices, Enochian Aethyr governors, Olympic spirit provinces. Train a fresh LoRA from Qwen3-8B on
micro-corpus + replay; ~2-5M tokens per run.

| # | Variable | Arms | Decides |
|---|---|---|---|
| A1 | Rendering diversity | raw pages only / +1 rewrite / +5 renderings / +10 renderings (same token budget via epochs) | paraphrases per fact |
| A2 | Q&A in CPT | none / Q&A for 50% of entities mixed / PIT order (Q&A first, then mix) | whether Q&A generalizes to *untrained* entities |
| A3 | Reverse renderings | without / with attribute-first text and reverse questions | reversal accuracy |
| A4 | Relation (EntiGraph-style) text vs. single-entity entries at equal tokens | | which generator to scale |
| A5 | LR x alpha | {5e-5, 1e-4, 2e-4} x alpha {r, 2r} | LR |
| A6 | Rank / modules | r64 / r256 / r64 + embed+lm_head | capacity of adapter |
| A7 | Source tag on/off; WSD vs cosine | | cheap wins |
| A8 | (only then) full FT, lean optimizer | vs best LoRA | whether to pay full-FT ops cost |

Then scale the winner to the full fact base with the 14B teacher and run the full bench.

## 4. How to tell the knowledge was really learned

The bench alone cannot separate "knows the fact" from "answers in the trained style". Add:

1. **Entity-held-out probe** (Physics 3.1 protocol): Q&A included in CPT for entities in split A only; measure on
   entities in split B whose facts were seen *only as prose*. Gain on B = real extractable knowledge.
2. **Paraphrased questions**: 3 phrasings per probe fact never used in training (different wording, order,
   register, PT/EN if relevant). Report mean *and* min across phrasings; a fact counts as known only if >= 2 of 3
   are right.
3. **Reversal probes**: for every forward probe ("Bael rules how many legions?"), a reverse one ("Which spirit is
   first in the Goetia and rules 66 legions?"). Report forward vs reverse accuracy separately.
4. **Style-free scoring**: multiple-choice by **log-likelihood of each option** under a fixed neutral prompt (no
   generation), plus exact-match on short answers. This makes CPT and SFT checkpoints comparable and removes the
   style confound behind our SFT drops.
5. **Base-model control**: every probe also run on Qwen3-8B; only facts the base fails count as "injected".
6. **Manipulation probes** (Part 3.2): comparisons ("who rules more legions, Bael or Agares?") with and without
   CoT - expect low scores without CoT; track, do not gate on it yet.
7. **Hallucination probe**: questions about plausible but non-existent entities (made-up spirit names); the model
   should decline. Gekhman predicts this degrades when unknown facts are over-fitted.
8. **Forgetting guard**: perplexity on held-out general text + a small general suite (e.g. MMLU subset, HellaSwag,
   IFEval sample). Gate: <= 1-2 points drop vs. the base.
9. **Contamination check**: n-gram and answer-string overlap of bench items vs. the training set, logged in the
   round report.
10. **Optional diagnostic**: linear probe on the entity-name hidden state for a categorical attribute (rank,
    element) - Physics 3.1 links extractability to this; useful to explain a failure, not to gate.

Gate for keeping a CPT round: closed-book bench above the best previous (0.600 Qwen CPT v3; 0.666 Llama CPT v1),
**and** entity-held-out probe up, **and** paraphrase-min up, **and** forgetting guard within limits.

## 5. Concrete changes to the repo (when approved)

- `src/arcana/augcpt.py`: emit fact records; add reverse renderings, relation (entity-pair) text, 3-phrasing Q&A,
  source tags, permutation, MinHash dedupe; write the probe split (entity hold-out) alongside train.
- `src/arcana/train.py`: WSD scheduler; `lora_alpha = 2r` default for CPT; `train_embeddings: true` with
  `emb_lr = lr/10`; mixture weights per stream with a decay-phase reweight; early stopping on a probe metric
  callback rather than eval loss.
- `src/arcana/evalv2.py`: log-likelihood MC scoring, paraphrase/reverse/held-out probe reports, base control.
- New config `configs/train_cpt_v5.json` from the A1-A7 winners.

## Sources

1. Zeyuan Allen-Zhu, Yuanzhi Li. *Physics of Language Models: Part 3.1, Knowledge Storage and Extraction.* arXiv
   2309.14316. https://arxiv.org/abs/2309.14316
2. Zeyuan Allen-Zhu, Yuanzhi Li. *Physics of Language Models: Part 3.2, Knowledge Manipulation.* arXiv 2309.14402.
   https://arxiv.org/abs/2309.14402
3. Zeyuan Allen-Zhu, Yuanzhi Li. *Physics of Language Models: Part 3.3, Knowledge Capacity Scaling Laws.* arXiv
   2404.05405. https://arxiv.org/abs/2404.05405
4. Zitong Yang, Neil Band, Shuangping Li, Emmanuel Candès, Tatsunori Hashimoto. *Synthetic continued pretraining.*
   arXiv 2409.07431. https://arxiv.org/abs/2409.07431
5. Pratyush Maini, Skyler Seto, He Bai, David Grangier, Yizhe Zhang, Navdeep Jaitly. *Rephrasing the Web: A Recipe
   for Compute and Data-Efficient Language Modeling.* arXiv 2401.16380. https://arxiv.org/abs/2401.16380
6. Daixuan Cheng, Yuxian Gu, Shaohan Huang, Junyu Bi, Minlie Huang, Furu Wei. *Instruction Pre-Training: Language
   Models are Supervised Multitask Learners.* EMNLP 2024. arXiv 2406.14491. https://arxiv.org/abs/2406.14491
7. Zhengbao Jiang, Zhiqing Sun, Weijia Shi, Pedro Rodriguez, Chunting Zhou, Graham Neubig, Xi Victoria Lin, Wen-tau
   Yih, Srinivasan Iyer. *Instruction-tuned Language Models are Better Knowledge Learners.* ACL 2024. arXiv
   2402.12847. https://arxiv.org/abs/2402.12847
8. Adam Ibrahim, Benjamin Thérien, Kshitij Gupta, Mats L. Richter, Quentin Anthony, Timothée Lesort, Eugene
   Belilovsky, Irina Rish. *Simple and Scalable Strategies to Continually Pre-train Large Language Models.* arXiv
   2403.08763. https://arxiv.org/abs/2403.08763
9. Dan Biderman et al. *LoRA Learns Less and Forgets Less.* TMLR. arXiv 2405.09673.
   https://arxiv.org/abs/2405.09673
10. Suchin Gururangan, Ana Marasović, Swabha Swayamdipta, Kyle Lo, Iz Beltagy, Doug Downey, Noah A. Smith. *Don't
    Stop Pretraining: Adapt Language Models to Domains and Tasks.* ACL 2020. arXiv 2004.10964.
    https://arxiv.org/abs/2004.10964
11. Niklas Muennighoff, Alexander M. Rush, Boaz Barak, Teven Le Scao, Aleksandra Piktus, Nouamane Tazi, Sampo
    Pyysalo, Thomas Wolf, Colin Raffel. *Scaling Data-Constrained Language Models.* arXiv 2305.16264.
    https://arxiv.org/abs/2305.16264
12. Lukas Berglund, Meg Tong, Max Kaufmann, Mikita Balesni, Asa Cooper Stickland, Tomasz Korbak, Owain Evans. *The
    Reversal Curse: LLMs trained on "A is B" fail to learn "B is A".* arXiv 2309.12288.
    https://arxiv.org/abs/2309.12288
13. Olga Golovneva, Zeyuan Allen-Zhu, Jason Weston, Sainbayar Sukhbaatar. *Reverse Training to Nurse the Reversal
    Curse.* arXiv 2403.13799. https://arxiv.org/abs/2403.13799
14. Shengding Hu et al. *MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training
    Strategies.* arXiv 2404.06395. https://arxiv.org/abs/2404.06395
15. Zorik Gekhman, Gal Yona, Roee Aharoni, Matan Eyal, Amir Feder, Roi Reichart, Jonathan Herzig. *Does
    Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?* EMNLP 2024. arXiv 2405.05904.
    https://arxiv.org/abs/2405.05904
16. Oded Ovadia, Menachem Brief, Moshik Mishaeli, Oren Elisha. *Fine-Tuning or Retrieval? Comparing Knowledge
    Injection in LLMs.* arXiv 2312.05934. https://arxiv.org/abs/2312.05934
17. Unsloth documentation, *Continued Pretraining.* https://unsloth.ai/docs/basics/continued-pretraining
