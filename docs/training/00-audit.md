# 00 — Training pipeline audit (ARCANA, after round 8, before round 9)

_Audit date: 2026-12-27. Scope: everything in the repo (code, configs, scripts, docs, `results/leaderboard.json`,
benchmarks). Nothing was run except light Python over repo files: no training, no tests, no Drive access. Numbers
come only from repo files, and each one names its file. Numbers marked **(derived)** were computed here from repo
values; the formula is shown._

---

## 1. Pipeline map (what actually runs, with file paths)

```
D:\Espiritualidade (owner PC, read-only)
  │  src/arcana/inventory.py            → catalog.jsonl (sha256, pages, lang, private flag, auto-categories)
  │  tools/stage_upload.py              → D:\ASTARON_UPLOAD (hardlinks) → rclone → Drive ASTARON_RAW / ASTARON_NEXUS/01_RAW_DOCUMENTS
  ▼
Colab (A100), Drive root  /content/drive/MyDrive/ASTARON_NEXUS  ($N)
  │  src/arcana/extract.py              → 04_EXTRACTED_TEXT/<doc_id>.jsonl (1 record/page: method, text, quality)
  │  src/arcana/ocr2.py + ocr_bench.py  → page audit (good/suspect/empty/garbage), VLM OCR bake-off, re-OCR (versioned)
  │                                        PaddleOCR-VL on scans, Chandra OCR 2 redo on ~17k hard/Hebrew pages
  │  web harvest                        → ASTARON_RAW/02_WEB_HARVEST/{text,catalog.jsonl}   (branch web-harvester)
  ▼
  src/arcana/rag.py  build              → 12_RAG: chunks.jsonl (235,559 chunks / 1,526 docs), BM25 + e5-small dense,
  │                                        optional bge-reranker-v2-m3 rerank (round 5)
  src/arcana/datasets.py cpt            → 07_DATASETS/cpt_vN/{train,val,test}.jsonl + manifest.json (params, stats,
  │                                        per-file SHA-256, doc→split map). Doc-level split by salted hash
  │                                        (94/3/3, salt "arcana-split-v1"); cpt_v3 uses --holdout-from (all docs train,
  │                                        gold page ±1 of grounded-test questions → val). Exact page dedupe (md5 of first
  │                                        2,000 folded chars), quality ≥ min, ≥ 200 chars, OCR-audit verdict filter.
  src/arcana/replay.py                  → cpt_mix_v1 = cpt_v3 + 20% (chars) PT/EN Wikipedia esoteric/religion articles
  src/arcana/sftgen.py (vLLM teacher    → sft_v2..v4 (RAFT: gold + 3 distractors, cite [n]; closed-book; abstain;
  │   Qwen/Qwen3-14B-AWQ)                  false-premise; general; ocr_fix), sft_*_val, grounded_test_v1 (594 Q from
  │                                        test-split docs). Verification: lexical support ≥ 0.55, optional LLM judge,
  │                                        near-dup question removal. Raw generations cached (gen_cache.jsonl).
  round7.sh inline Python               → sft_v5 = sft_v4 − ocr_fix, abstain/false-premise duplicated (seed 7)
  src/arcana/knowgen.py                 → sft_k1 (closed-book facts from sft_v4 cache + didactic teacher answers ×2
  │                                        phrasings + general/false-premise guards + ~11% retrieval)
  src/arcana/augcpt.py                  → cpt_k1 (round 9, NOT RUN): study notes from verified QA + teacher
  │                                        "VERBETE"/"LIÇÃO" rewrites (support ≥ 0.45) + 30% original pages; val = cpt_v3 val
  ▼
  src/arcana/train.py  (Unsloth + TRL, one JSON config per run: configs/*.json)
  │   LoRA bf16, r=64, alpha=64, dropout 0, targets q/k/v/o/gate/up/down, adamw_8bit, cosine, warmup 3%,
  │   wd 0.01, seq 4096, batch 4 × grad_acc 4 (16 seq ≈ 65.5k tokens/step), seed 3407, save/eval every 100 steps,
  │   save_total_limit 2, custom EvalOnSave + Patience early stopping (patience 3) on eval_loss, best-or-last delivery,
  │   CPT = packed raw text + EOS; SFT = chat template, loss on assistant tokens only (train_on_responses_only),
  │   no packing. A later stage CONTINUES the previous stage's adapter (same LoRA weights keep training).
  │   Output: 08_TRAINING/<run>/{config.json,metrics.jsonl,result.json}; adapter → 10_MODELS or /content/models_local,
  │   backed up to private HF repos (round 7+).
  ▼
  src/arcana/evalv2.py + evaluate.py
  │   bench   : closed-book, benchmarks/arcana_bench_v2.jsonl (149 items), greedy, 450 new tokens, PT system prompt,
  │             keyword-group coverage × no-forbidden-phrase × format. Backend: Unsloth for ARCANA, vLLM for market.
  │   answer  : RAG mode on grounded_test_v1 (594), top-4, rerank 30, excerpts 1,600 chars
  │   judge   : Qwen3-14B-AWQ scores correctness/faithfulness (1–5), hallucination/abstained flags
  │   recall  : retriever recall@k; gate: evalv2 gate (rounds 2–3 only)
  │   scripts/bench_market.sh: same bench on open models via vLLM
  ▼
  src/arcana/report.py collect → <eval>/report.json → scripts/publish.sh → results/leaderboard.json (merge),
  scripts/update_docs.py (README/docs tables, charts), scripts/hf_upload.py (HF cards). Orchestration per round:
  scripts/round{3..9}.sh launched by scripts/launch_round.py (Colab Secrets → env); scripts/session_home.sh = round 9
  + private knowledge dataset (src/arcana/conhecimento.py) in one unattended session. Legacy orchestrator:
  src/arcana/pipeline.py (rounds 1–2; the only place the bench contamination check is wired in).
```

Data volumes (from `docs/DATA_INVENTORY.md`, `docs/PROJECT_STATUS.md`, `results/leaderboard.json`):

| Item | Value | Source |
|---|---|---|
| Owner corpus | 1,712 files, 117,771 PDF pages; 1,113 unique non-private files staged; language pt 1,203 / en 142 / unknown 219 docs | DATA_INVENTORY.md |
| Category skew | ENOCHIANO 689, MAGIA_CERIMONIAL 592 … HERMETISMO 99, ALQUIMIA 70, TEURGIA 36, LIBER_LOAGAETH 14 | DATA_INVENTORY.md |
| RAG | 235,559 chunks / 105,842 pages / 1,526 docs | PROJECT_STATUS.md |
| cpt_v3 | 25,605 records, 182,632,908 chars | leaderboard.json `train.cpt_v3` |
| cpt_mix_v1 | 31,847 records, 228,405,750 chars | leaderboard.json `train.llama_cpt_v2` |
| sft_v2 / v3 / v4 / v5 / k1 | 10,420 / 8,300 / 15,236 / 16,476 / 16,896 records | EVALUATION_REPORT.md, leaderboard.json |
| grounded_test_v1 | 594 questions (test-split docs) | EVALUATION_REPORT.md |

---

## 2. Round table (measured numbers only)

Bench v1 = 32 items, bench v2 = 149 items (both closed-book keyword score 0–1). Grounded = 594 RAG questions judged
by Qwen3-14B-AWQ (correctness 0–5 / hallucination rate). Sources: `docs/EVALUATION_REPORT.md` (ER),
`results/leaderboard.json` (LB), `configs/*.json` (CFG), `docs/MODEL_REGISTRY.md` (MR).

| Round | What changed | Training facts | Closed-book | Research mode (grounded) | Source |
|---|---|---|---|---|---|
| 0 baseline | Qwen3-8B 4-bit (L4), no training | — | bench v0 0.437; v1 0.437 (2/32 violations) | — | ER |
| "v2 run" (LB tags round 4) | CPT `cpt_v2` from Qwen3-8B, then SFT `sft_v2` continuing the CPT adapter | CPT lr 1e-4, 1 ep, 964 steps, eval_loss 2.169; SFT lr 5e-5, best step 600, early stop 900, eval_loss 0.560 | base 0.476 (v1, bf16 run); CPT 0.502 (v1) / 0.560 (v2); SFT v2 0.268 (v1) | base 2.835 / 60.3%; SFT v2 2.860 / 13.8% (700-char excerpts) | ER, CFG train_*_v2, MR |
| 3 | SFT `sft_v3` (8,300: no closed-book attribution, false-premise 266, general 1,413) on cpt_v2 | eval_loss 0.528 best step 500; stopped at 600 by double-counted early stop (bug fixed c9a59eb) | 0.316 (v1) | 2.682 / 9.3%, abstain 45.1% | ER |
| 4 | SFT without CPT (ablation) | **cancelled** | — | — | ER, scripts/round4.sh |
| 5 | Eval only: rerank + full 1,600-char passages | — | — | base 3.281 / 56.9%; v3 3.682 / 16.8%; recall doc@4 0.665→0.778 | ER |
| 6 | Bench v2 introduced; CPT `cpt_v3` (clean pages, continues cpt_v2 adapter, lr 5e-5); SFT `sft_v4` (15,236, ~70% retrieval) on cpt_v3; market bench | CPT 981 steps, 3.45 h, eval_loss 2.074; SFT 1,200 steps, 1.31 h, eval_loss 0.572 | base 0.536; cpt_v2 0.560; **cpt_v3 0.600**; sft_v4 0.485 (trap 0.81→0.19) | sft_v4 3.682 / 21.0%; +verifier 3.672 / 20.5%; Qwen3-14B 3.377 / 48.1% | ER, LB |
| 7 | Same data on Llama 3.1 8B Instruct; CPT v1 (cpt_v3, lr 1e-4); SFT `sft_v5` | CPT 975 steps, 3.19 h, eval_loss 2.014; SFT 1,200 steps, 1.29 h, eval_loss 0.626 | Llama base 0.659 (Unsloth) / 0.618 (vLLM); **CPT v1 0.666**; SFT v1 0.608 | SFT v1 3.692 / 22.4% | ER, LB, CFG |
| 8 | Knowledge SFT `sft_k1` on Llama CPT v1; replay CPT v2 (`cpt_mix_v1`, lr 5e-5) | SFT 800 steps, 0.49 h, eval_loss 0.638 (train_loss 1.318); CPT 1,131 steps, 3.77 h, eval_loss 2.050 | SFT v2 0.614; replay CPT v2 0.608 | SFT v2 3.724 / 25.3% | ER, LB |
| 9 | Knowledge-augmented CPT `cpt_k1` (2 epochs, continues Qwen CPT v3, lr 5e-5, eval every 50), no SFT | **prepared, never run** | — | — | scripts/round9.sh, CFG train_cpt_v4 |

Market reference (bench v2, LB): Mistral Small 3.2 24B 0.860, Phi-4 0.739, Qwen3-14B 0.650, Qwen3-32B AWQ 0.630,
Llama 3.1 8B Instruct 0.618, Gemma 3 12B 0.604.

Measured GPU time for the six runs with `result.json` in LB (rounds 6–8): 48,617 s = **13.5 A100 h** (derived: sum of
`runtime_s`). Training time for rounds 2–3, teacher generation, OCR and eval time are not recorded in the repo.

---

## 3. Diagnosis

### 3.1 The measuring instrument is too weak to rank most of these runs

- **Sample size.** 149 items. Treating the item score as a [0,1] variable, its variance is at most p(1−p), so a
  conservative 95% half-width for one model's mean is 1.96·√(p(1−p)/149) ≈ **±0.079 at p=0.60 and ±0.076 at
  p=0.666** (derived). For an *unpaired* difference of two models the half-width is ≈ **±0.11**. A paired test on the
  same items would be tighter, but no paired analysis exists: per-item rows live only on Drive (`11_EVALUATION/v*/`).
- **What that means for the history.** Llama CPT v1 vs Llama base (0.666 vs 0.659, Δ0.007), SFT k1 vs replay CPT
  (0.614 vs 0.608), Qwen CPT v2 vs base (0.560 vs 0.536) are all far inside noise. Only large moves (Qwen base→CPT v3
  +0.064, CPT v3→SFT v4 −0.115, Mistral 24B vs everything) are plausibly real, and the first still needs a paired test.
  **The current "best closed-book model" (ARCANA-L CPT v1) cannot be distinguished from untrained Llama 3.1 8B.**
- **Tiny slices are over-read in the docs.** Category sizes in bench v2 (derived from the jsonl): liber_loagaeth **2**,
  metodo 5, taro 5, astrologia 5, hekate 6, teurgia 7, ocultismo_moderno 7; types: trap **7**, uncertainty 2,
  comparison 4, method 4. "Liber Loagaeth 0.62 → 0.12" (ER rounds 7–8) is one or two items; "traps 0.81 → 0.19" is
  about 4 of 7 items.
- **Backend effect ≈ a whole round's effect.** The same Llama 3.1 8B Instruct scored **0.659 with the Unsloth backend
  and 0.618 with vLLM** (LB `llama_base` vs `llama31_8b`): Δ0.041 from inference code alone. Market models (vLLM) and
  ARCANA adapters (Unsloth) are compared across that gap. Likewise Qwen3-8B base on bench v1 was 0.437 (4-bit, L4)
  and 0.476 (bf16 run) (ER).
- **The scorer rewards length and vocabulary, not correctness.** `evaluate.score_item` = fraction of keyword groups
  found anywhere in the answer × no forbidden phrase. 65 of 149 items have a single keyword group (binary), one has
  none. A longer, enumerative answer hits more groups; a short correct answer in other words scores low. Bench facts
  were drafted by Claude and are "PENDING HUMAN REVIEW" (`arcana_bench_v2.meta.json`).
- **Eval loss is not comparable across rounds and does not track the goal.** cpt_v2 val (doc-level split) and cpt_v3
  val (held-out gold pages) are different sets, so 2.169 → 2.074 is not an improvement measure. Within Llama, CPT v1
  had the lower eval_loss and the higher bench, but replay CPT v2's 2.050 vs 2.014 says nothing about the 0.058 bench
  gap. Early stopping and best-adapter selection run on this loss, not on any knowledge metric.

### 3.2 Why SFT lowered the closed-book score (evidence and likely mechanisms)

1. **Answer-style shift that the scorer punishes.** ER round 8: answers became "short single sentences, shaped by the
   many short fact records". sftgen asks for 2–6-sentence answers; sft_k1 has 11,719 short fact records out of
   16,896. Fewer words → fewer keyword groups matched. Part of the "SFT damage" is probably a scoring artifact, part
   is real loss of elaboration. Not yet measured: mean answer length per model (computable from the Drive rows).
2. **Retrieval-heavy mixes teach dependence on context.** sft_v4 was ~70% retrieval records (ER round 6); without
   passages the model confabulates citations (ER v2 diagnosis: invented "Liber_V_vel_Reguli … página 10").
3. **Trap/false-premise collapse.** sft_v4 trap 0.81 → 0.19, llama SFT v1 0.667 → 0.333 (LB by_type). False-premise
   records were ~2% of the mix (266/8,300 in sft_v3; 309/16,896 in sft_k1): the model learns to answer whatever is asked.
4. **SFT keeps training the *same* adapter that holds the CPT knowledge.** `train.py`: when `base` is an adapter
   dir, only `lora_` weights are unfrozen and training continues on them. The SFT gradient directly rewrites the
   low-rank deltas that carry the CPT gains; there is no merge-then-new-adapter step.
5. **Weak teacher and lossy filters.** The teacher (Qwen3-14B-AWQ) itself scores 0.650 closed-book, about the
   students' level. In sft_k1 only 1,252 of 6,000 teacher generations passed the ≥0.45 word-support filter, because
   answers were Portuguese for English/Latin sources (ER round 8) — the filter is language-biased and the surviving
   facts are skewed toward Portuguese sources.
6. **Generic fact: SFT is a poor vehicle for new knowledge.** Facts the base model did not know are learned slowly in
   SFT and tend to raise hallucination; SFT mainly changes format. This matches the repo's own evidence (every SFT
   ≤ its CPT parent on the closed bench while improving grounded faithfulness).
7. **Anomaly to check:** `llama_sft_v2` train_loss 1.318 vs eval_loss 0.638 (LB), while the other SFT runs have
   train ≈ eval. Possible response-masking or averaging issue in that run; `metrics.jsonl` on Drive would settle it.

### 3.3 Why CPT plateaued

1. **Small, single-exposure token budget.** cpt_v3: 182.6 M chars ≈ 50.7 M tokens at 3.6 chars/token, trained in
   981 steps × 65,536 token slots ≈ 64 M (derived), **one epoch**. Each fact is seen roughly once, in one wording.
   Knowledge that can be recalled from memory usually needs several exposures and paraphrases. Round 9 (cpt_k1,
   2 epochs, rewrites) targets exactly this, so it is the right next experiment.
2. **LoRA capacity and LR for CPT.** r=64 on all linear layers ≈ 175 M trainable params on Qwen3-8B, ≈ 168 M on
   Llama 3.1 8B (derived from public layer dims; `result.json.trainable_params` on Drive has the exact value). LoRA
   learns less and forgets less than full fine-tuning in CPT. LR 1e-4 (and 5e-5 for continuation/replay) is at the
   low end for LoRA; the replay run halved LR and "absorbed less of the corpus" (ER round 8). No LR or rank sweep
   was ever run.
3. **Corpus vs bench coverage mismatch → forgetting.** The corpus is dominated by Enochian/ceremonial material (689
   / 592 docs) with little Hermeticism (99), alchemy (70), theurgy (36). The bench is broad (13 traditions + 26
   general items). CPT lifts the corpus-heavy traditions and erodes the others (Llama: Hermeticism 0.72 → 0.45,
   modern occultism 0.86 → 0.62), so the mean barely moves.
4. **Base capacity.** Untrained Mistral Small 3.2 24B scores 0.860 and Phi-4 0.739 against ~0.60–0.67 for every
   8B variant. Part of the ceiling is the model size.
5. **The plateau may partly be the noise floor.** With ±0.08 per model, the 0.600 → 0.666 → 0.608/0.614 sequence is
   consistent with no change at all in the last three rounds.
6. **Llama CPT on the Instruct checkpoint.** Raw text CPT on an instruct model and then chat-format SFT: the instruct
   behaviour can drift; Qwen CPT was also done on the post-trained Qwen3-8B. Not measured separately.

---

## 4. Gaps vs a professional model lab

| Area | Current state (evidence) | Gap |
|---|---|---|
| Data versioning | Good base: immutable dataset dirs, `manifest.json` with params, stats, SHA-256 per file, doc→split map (`datasets.py`). | Derived sets made by inline scripts (sft_v5 in `round7.sh`) have no manifest of their own; sft_v3/v4 caches were lost when Drive filled (`round6.sh` comments); `DATASET_REGISTRY.md` still lists only cpt_v1/sft_v1/bench_v0 as "not built". No data cards. |
| Dedup | Exact page md5 (first 2,000 folded chars); file-level exact dups linked (531 copies). | No near-dup (MinHash/simhash): 180 near-duplicate file pairs "pending review" (DATA_INVENTORY). Repeated editions inflate some texts' weight. |
| Decontamination | `datasets check` (13-gram, bench question + reference points vs train) exists. | Wired only into `pipeline.py` for cpt_v2. Never run on cpt_v3, cpt_mix_v1, sft_v4/v5/k1, cpt_k1. 13-gram cannot catch teacher paraphrases of bench facts. grounded_test docs train in cpt_v3 except gold page ±1 (by design, but it weakens the "never seen" claim). |
| Experiment tracking | `metrics.jsonl` + `result.json` per run on Drive; leaderboard JSON in git. | `report_to="none"`; no git SHA, no dataset hash, no package versions in `result.json`; `TRAINING_HISTORY.md` still says "No training run executed yet". Run-name collision: `arcana-8b-v4-sft-lora-r64` is used by both the cancelled round-4 ablation script and the round-6 config. Round numbers differ between LB (`cpt_v2` = round 4) and ER ("v2 run", round 3 = sft_v3). |
| Reproducibility | Fixed `seed 3407` for training; split salt; generator seeds. | Dependencies unpinned (`pip install -q vllm unsloth` in `session_home.sh`; `requirements.txt` lists no training libs); one seed per config, never repeated; greedy decoding only; Unsloth patching already changed behaviour once (no periodic eval, EarlyStopping KeyError — `train.py` comments). |
| Statistical eval | Single-number means; ER states "differences under ~0.05 are noise" (actual noise is larger, §3.1). | No CIs, no paired bootstrap/McNemar, no seeds/sampling variance, no length control, no human-reviewed gold, 2–7-item slices reported as findings. One judge model, never calibrated against humans. |
| Ablations | Round 4 ablation (SFT without CPT) cancelled; rounds change several variables at once (round 8: data + LR + replay; round 7: base model + SFT data). | No one-variable-at-a-time runs, no small-model proxy experiments, no LR/rank/epoch sweep. |
| Checkpoint policy | `save_total_limit 2`, best-by-eval_loss kept as `lora_best`, adapters backed up to private HF (round 7+), Drive full-quota guard. | Best is chosen by eval_loss, not by the goal metric; no intermediate checkpoint is benched; checkpoints of rounds 2–3 deleted (Drive quota, PROJECT_STATUS). |
| Cost tracking | `train.estimate` (smoke-test projection), runtime_s per run, budget cap D-015 (14 A100 h). | No ledger of actual hours/units per round (teacher gen, OCR, eval not recorded); only 13.5 h of training can be summed from the repo. |
| Eval/serving parity | — | ARCANA adapters benched through Unsloth/HF generate; market models through vLLM; 0.041 measured backend gap (§3.1). |

---

## 5. Prioritized recommendations

**P0 — fix the instrument before spending more GPU time (cheap, CPU or <1 A100 h)**
1. **Paired statistics on existing results.** Pull per-item rows from `11_EVALUATION/v6–v8`, compute paired bootstrap
   95% CIs (10k resamples) for every pair in the leaderboard, and add a CI column to `leaderboard.json`. Rule: no
   claim of improvement unless the paired CI excludes 0.
2. **One inference backend for everything.** Bench adapters through vLLM `--enable-lora` (same as market models), or
   re-bench the market through Unsloth. Re-run base, Qwen CPT v3 and Llama CPT v1 under it.
3. **A larger, reviewed, multi-format closed-book eval (bench v3).** Target ≥ 600 items, ≥ 30 per tradition,
   balanced to the corpus *and* to the owner's priorities; three item types: (a) multiple-choice with 4 options
   (exact, low-variance), (b) short-answer with canonical answer + aliases, (c) explanation items judged by a stronger
   judge with a rubric and length normalization. Human spot-review of ≥ 20%. Freeze it; keep a private held-out half.
4. **Closed-book probes from the corpus itself.** `evalv2 answer --mode closed` already exists: run grounded_test_v1
   (594 items) closed-book and judge it. It measures exactly "knows from memory what the books say" and has 4× the
   items of bench v2.
5. **Length/format diagnostics.** Report mean answer length and keyword hit rate per model, so style shifts are not
   mistaken for knowledge loss.

**P1 — make every run reproducible and comparable**
6. Pin a lockfile (`pip freeze` of a working Colab image committed as `requirements-colab.lock`) and write git SHA,
   lock hash, dataset SHA-256s and GPU into `result.json`. Turn on a tracker (W&B free tier or MLflow on Drive).
7. Wire `datasets check` (13-gram) plus an embedding-similarity check (e5, cosine > 0.9 between bench items and
   training records) into every round script as a preflight gate; run it on cpt_k1 before round 9 trains.
8. One registry for runs (unique run ids `rNN-<base>-<stage>-<data>`), one round numbering, and fill
   `TRAINING_HISTORY.md` / `DATASET_REGISTRY.md` from `result.json` and manifests automatically.
9. Cost ledger: append GPU type, wall hours and Colab units for every stage (OCR, teacher gen, train, eval) to a
   `results/cost_ledger.jsonl`.

**P2 — training recipe (run as ablations, one variable at a time, with 2 seeds where affordable)**
10. **Run round 9 as planned, but evaluate it with P0 items 1–4** (paired CI vs CPT v3 on bench v2 + closed-book
    grounded). It is the cleanest test of the "multiple exposures / paraphrases" hypothesis.
11. **Recipe ablations on a small proxy first** (Qwen3-1.7B or 4B, ~10× cheaper): CPT LR {1e-4, 2e-4, 3e-4}, rank
    {64, 256}, epochs {1, 2, 3} on cpt_k1, with the same evals. Move the winner to 8B.
12. **Never continue the CPT adapter during SFT.** Merge the CPT adapter into the base, then train a fresh, small
    SFT adapter (r 16–32) on a small, high-quality, long-answer style set (1–3k didactic answers + ~10% false-premise
    + general), 1–2 epochs, and select the checkpoint on the closed-book eval, not on eval_loss.
13. Replace Wikipedia replay with self-replay (the base model's own answers on a broad esoteric question set) to
    protect pre-existing knowledge without diluting the corpus.
14. Given the measured ceiling (24B untrained 0.860 vs 8B ≤ 0.666), schedule the 14B/24B-class base experiment
    once the P0 eval exists, so the comparison is decided with CIs, not with single numbers.

**P3 — data quality**
15. Near-duplicate removal (MinHash, Jaccard ≥ 0.8) across corpus + web harvest; language ID per page; data card per
    dataset version.
16. Make the teacher support filter language-aware (translate-then-check, or embedding support) so English/Latin
    sources are not filtered out; consider a stronger teacher for rewrites.
17. Fill corpus gaps the bench exposes (Hermeticism, theurgy, alchemy, Loagaeth) or weight them up in the CPT mix.
