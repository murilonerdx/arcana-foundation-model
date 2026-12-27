# 05 — Evaluation, done professionally

Status: design document (December 2026). Nothing here has been run yet. Every number for the current
benchmark comes from `results/leaderboard.json`, `benchmarks/arcana_bench_v2*.json*` and
`src/arcana/evaluate.py` / `src/arcana/evalv2.py`. Power and confidence-interval figures are computed
from the formulas in §2. Where a per-item variance is needed, the assumption is stated.

---

## 0. TL;DR

- **Bench v2 (149 items) cannot tell our rounds apart.** At p ≈ 0.6 the 95% CI for one model is
  **±0.079, a total width of ≈ 0.157**, on the worst-case Bernoulli bound. With fractional keyword
  scores (assumed per-item SD ≈ 0.35) it is still ±0.056, a width of ≈ 0.11. For a *paired* comparison of
  two models, the smallest difference we can detect (minimum detectable effect, MDE; 80% power,
  α = 0.05) is **≈ 0.07–0.11**. Rounds move by 0.01–0.05, so most leaderboard deltas since round 6
  are inside the noise. Examples: llama_cpt_v1 0.666 vs llama_base 0.659; llama_sft_v2 0.614 vs
  llama_cpt_v2 0.608.
- The current promotion gate (`evalv2.py cmd_gate`: bench gain ≥ +0.05) sits **below** the MDE. It can
  promote noise, and it can also miss real gains.
- **Bench v3**: a locked 1,000-item test split, sized by power analysis to detect +0.03 paired. Add
  a 300-item dev split and a 200-item quarantined held-out split. Stratify by tradition × difficulty
  × format: short answer with alias lists, multiple choice, and rubric-graded explanation. Add
  paraphrase variants, contamination checks, and a cross-family judge validated against human labels.
- **Statistics**: per-item scores are always saved. Report the mean ± SE. Compare models by **paired**
  differences, using clustered SEs or a cluster bootstrap.
- **Release gate**: the lower 95% CI bound of the paired domain gain must be > 0. The run must also
  pass non-inferiority on held-out, general knowledge, Portuguese and tool calling, and must not
  raise the hallucination or violation rates.

---

## 1. Findings from the literature (primary sources read)

Each entry gives the exact title and URL, what we take from it, and how it applies to ARCANA.

### 1.1 Statistics of evals

**Evan Miller, "Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations"** (2024) —
https://arxiv.org/abs/2411.00640 (full text: https://arxiv.org/html/2411.00640v1)
- Treat the questions as a sample from a super-population. Report SE = sqrt(Var(s)/n) and a 95% CI of
  mean ± 1.96·SE. The Bernoulli SE sqrt(p(1−p)/n) *overstates* uncertainty for fractional scores. Our
  keyword coverage is fractional, so use the empirical variance.
- **Clustered SEs** apply when items come in groups, such as several questions on one source or
  paraphrases of one item. In the paper's examples, clustered SEs were up to about 3× the naive ones.
  → Our paraphrase variants and the per-source item families must be clustered.
- **Paired differences**: SE_(A−B) = sqrt(SE_A² + SE_B² − 2·SE_A·SE_B·Corr(s_A, s_B)). Positive
  correlation between models, which is typical, shrinks the SE a lot.
- **Resampling within a question**: K samples per item cut the conditional variance by a factor of K.
  This helps only until E[σ_i²]/K ≪ Var(x). Do **not** lower the temperature to reduce variance.
- **Power analysis**: n = (z_(α/2) + z_β)² · (ω² + σ_A²/K_A + σ_B²/K_B) / δ², where
  ω² = Var(x_A) + Var(x_B) − 2·Cov(x_A, x_B). Worked example in the paper: δ = 0.03, ω² = 1/9, power 80% → **≈ 969
  questions**. The recommendation is that new evals have at least about 1,000 questions.
- Reporting: give the mean with its SE, n (and the number of clusters), and for comparisons the paired
  difference, its SE, its CI and the score correlation.

**Lovish Madaan et al., "Quantifying Variance in Evaluation Benchmarks"** (2024) —
https://arxiv.org/abs/2406.10229
- Variance across seeds and runs decides whether a difference between models means anything. For
  models around 7B, cloze-style (completion) scoring of multiple choice often has lower variance than
  letter-choice MC. Item analysis and item response theory (IRT) did **not** meaningfully reduce
  variance. → Score our MC items by log-likelihood over the option texts, and report letter-choice
  accuracy only as a secondary number.

### 1.2 Reproducibility and harnesses

**Stella Biderman et al., "Lessons from the Trenches on Reproducible Evaluation of Language Models"** (2024) —
https://arxiv.org/abs/2405.14782 (the lm-evaluation-harness paper)
- Release the exact eval code and prompts, generation settings and answer-extraction rules. Never compare
  numbers copied across different setups. Run several prompts and report the spread. Report CIs and
  run significance tests before claiming improvements. Share model outputs. Do qualitative error
  analysis. Sanity-check with small dry runs and per-sample logs.
- lm-eval reports **bootstrapped standard errors** over questions. These do *not* capture
  run-to-run sampling variance, which is a separate source of variance.
  → We use lm-eval for the capability-retention suites (§3) and log per-sample outputs for every run.

**Percy Liang, Rishi Bommasani et al., "Holistic Evaluation of Language Models" (HELM)** (TMLR 2023) —
https://arxiv.org/abs/2211.09110
- Measure several metrics per scenario (accuracy, calibration, robustness, fairness, bias, toxicity,
  efficiency) so that trade-offs are visible. Evaluate all models under the same standardized
  conditions, and release raw prompts and completions. → Our leaderboard reports accuracy together
  with calibration, robustness (paraphrase), hallucination and retention, never one number alone.
  Market models run under the same prompt, decoding and judge (already the policy in
  `scripts/bench_market.sh`).

**Anka Reuel et al., "BetterBench: Assessing AI Benchmarks, Uncovering Issues, and Establishing Best
Practices"** (2024) — https://arxiv.org/abs/2411.12990
- Proposes 46 best practices across a benchmark's lifecycle. Most benchmarks it assessed do not
  report statistical significance or make results easy to replicate. → Bench v3 ships with a
  datasheet (sources, authorship, review status, splits, known limitations) and with significance
  reporting built in.

### 1.3 Prompt and paraphrase robustness

**Melanie Sclar, Yejin Choi, Yulia Tsvetkov, Alane Suhr, "Quantifying Language Models' Sensitivity to Spurious
Features in Prompt Design or: How I learned to start worrying about prompt formatting"** (ICLR 2024) —
https://arxiv.org/abs/2310.11324
- Formatting-only changes moved accuracy by up to 76 points (LLaMA-2-13B). The sensitivity persists
  with scale, with more few-shot examples and after instruction tuning, and the best format transfers
  poorly across models. Report a **range across plausible formats**, not a single format.
  → Bench v3 runs each item under ≥ 2 phrasings and 2 system prompts. We report the mean and the spread.

### 1.4 Closed-book QA, overlap, held-out data

**Patrick Lewis, Pontus Stenetorp, Sebastian Riedel, "Question and Answer Test-Train Overlap in Open-Domain
Question Answering Datasets"** (2020) — https://arxiv.org/abs/2008.02637
- In standard open-domain QA sets, 60–70% of test answers appear in training, and about 30% of test
  questions have a near-duplicate paraphrase in training. Models score far worse on non-overlapping
  questions (an average gap of about 63 points), and nearest-neighbour lookup beat a closed-book BART.
  → This is the strongest argument for our **held-out split** and for reporting each score separately for
  overlap and non-overlap items. Our knowledge SFT data is generated from the same books the bench
  was drafted from, so overlap is likely rather than hypothetical.

### 1.5 Contamination detection

**Yonatan Oren, Nicole Meister, Niladri Chatterji, Faisal Ladhak, Tatsunori B. Hashimoto, "Proving Test Set
Contamination in Black Box Language Models"** (2023) — https://arxiv.org/abs/2310.17623
- If a model's likelihood of the canonical item order is significantly higher than for shuffled orders,
  the benchmark is contaminated (an exchangeability test). The test works with 1,000 examples and
  1.4B-parameter models. → Run it on every released checkpoint × bench file. It is cheap: log-likelihoods only.

**Weijia Shi et al., "Detecting Pretraining Data from Large Language Models"** (Min-K% Prob, 2023) —
https://arxiv.org/abs/2310.16789
- Unseen text contains a few low-probability outlier tokens, and seen text does not. The method needs
  no reference model or corpus access. → Use it as a per-item membership signal, comparing the
  fine-tuned model against its base on bench questions and reference answers.

**Shahriar Golchin, Mihai Surdeanu, "Time Travel in LLMs: Tracing Data Contamination in Large Language
Models"** (2023) — https://arxiv.org/abs/2308.08493
- Guided completion: give the model the dataset name and the start of an item, and check whether it
  completes the hidden remainder. Reported 92–100% agreement with human experts. → Use it as a
  qualitative spot check on suspicious items.

Because we own the training data, the **primary** check is direct: n-gram and embedding overlap
between eval items and our CPT/SFT corpora (§1.9 D). The three black-box tests above are secondary
checks, and they also cover the base model's pretraining.

### 1.6 LLM-as-a-judge reliability

**Lianmin Zheng et al., "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena"** (NeurIPS 2023 D&B) —
https://arxiv.org/abs/2306.05685
- Strong judges reach > 80% agreement with human preferences, which is about the level at which humans
  agree with each other. Documented biases: **position**, **verbosity**, **self-enhancement**, and limited
  reasoning ability.

**Peiyi Wang et al., "Large Language Models are not Fair Evaluators"** (2023) — https://arxiv.org/abs/2305.17926
- Swapping the order of candidates can flip rankings: Vicuna-13B beat ChatGPT on 66/80 queries when
  ChatGPT judged. Fixes: have the judge generate evidence before scoring (multiple-evidence calibration),
  **average over both orders** (balanced position calibration), and route the hardest items to humans
  (human-in-the-loop).

**Yang Liu et al., "G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment"** (2023) —
https://arxiv.org/abs/2303.16634
- Chain-of-thought plus form-filling rubrics improve agreement with humans (Spearman 0.514 on
  summarization). The paper flags that LLM judges may be biased **toward LLM-generated text**.

→ For ARCANA: our current judge, Qwen3-14B, is also the **teacher** that generated SFT data. That is a
self-enhancement and style-match risk: a student trained on the teacher's outputs writes like the judge.
Bench v3 uses a judge from a different family. It grades on absolute rubrics against a reference
answer, not pairwise. Where pairwise comparison is used, both orders are scored. Every judge
configuration is validated against human labels before use (§1.9 C).

### 1.7 Factuality and abstention

**Jason Wei et al., "Measuring short-form factuality in large language models"** (SimpleQA, 2024) —
https://arxiv.org/abs/2411.04368
- Questions with a single indisputable answer, collected adversarially against GPT-4, are graded as
  **correct / incorrect / not attempted**. A good model answers as many as it can and declines when
  unsure. → Our short-answer format adopts the three-way grade, so we can separate knowledge
  (accuracy) from honesty (incorrect-when-attempted).

**Sewon Min et al., "FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text
Generation"** (2023) — https://arxiv.org/abs/2305.14251
- Split a long answer into atomic facts and score the share supported by a knowledge source. The
  automated estimator has an error rate under 2%. → Our explanation items are scored with per-fact
  rubrics in the same spirit: each `reference_point` is an atomic fact, and contradicted facts are
  penalized.

**Stephanie Lin, Jacob Hilton, Owain Evans, "TruthfulQA: Measuring How Models Mimic Human Falsehoods"**
(ACL 2022) — https://arxiv.org/abs/2109.07958
- 817 questions target popular misconceptions. The best model was truthful on 58% of questions, against
  94% for humans, and the largest models were often the *least* truthful because they imitate web text.
  → Occultism is full of popular misconceptions. Examples: "Crowley created Enochian magic", the
  "Edmund" Kelley error already in `global_forbidden`, and invented "ancient" pedigrees for modern
  practices. The **trap** stratum of bench v3 is our domain TruthfulQA.

### 1.8 Calibration and capability retention

**Saurav Kadavath et al., "Language Models (Mostly) Know What They Know"** (2022) — https://arxiv.org/abs/2207.05221
- Large models are well calibrated on MC and true/false questions in the right format. Self-evaluation
  with P(True) works, and P(IK) partly generalizes. → We measure calibration with an expected
  calibration error (ECE) on MC option probabilities and selective accuracy (accuracy at coverage)
  for short answers.

**Shishir G. Patil et al., "The Berkeley Function Calling Leaderboard (BFCL): From Tool Use to Agentic Evaluation
of Large Language Models"** (ICML 2025, PMLR 267) — https://proceedings.mlr.press/v267/patil25a.html
- Checks function calls by AST matching, tests abstention (no call when none is appropriate), and covers
  stateful multi-step settings. → The tool-calling retention suite uses BFCL-style AST checks plus the
  magia-ai `fer-*` items, whose expected values are generated by calling the tools.

**Thales Sales Almeida, Thiago Laitz, Giovana K. Bonás, Rodrigo Nogueira, "BLUEX: A benchmark based on
Brazilian Leading Universities Entrance eXams"** (2023) — https://arxiv.org/abs/2307.05410
- A Portuguese benchmark built from UNICAMP and USP entrance exams. It includes recent exams chosen to
  reduce contamination. → It is part of the Portuguese retention suite, together with ENEM and OAB
  where available in lm-eval or the Portuguese leaderboard tooling.

### 1.9 Design rules we derive (A–F)

- **A. Size from power, not convenience.** About 1,000 paired items per gated split (Miller).
- **B. Always paired, always per-item.** Save per-item scores for every model, and compare on the same
  items with the same samples and decoding.
- **C. Judges are instruments and must be calibrated.** Use a different-family judge and reference-based
  rubrics. Run a 150-item human calibration set and report agreement (Cohen's κ, or Spearman for 1–5
  scores). Re-validate the judge whenever the judge model or prompt changes.
- **D. Contamination is checked, not assumed.** Run an exact 13-gram and 8-gram overlap check and an
  embedding near-duplicate check (cosine ≥ 0.9 on multilingual e5) for every item × the training corpora.
  This is our design choice of thresholds, tuned on known pairs. Then run the black-box tests of §1.5.
- **E. Robustness is part of the score.** Use paraphrases and two system prompts, and report the spread
  (Sclar).
- **F. Held-out is sacred.** The split built from quarantined sources is read only by release candidates
  (Lewis).

---

## 2. Diagnosis of the current eval

### 2.1 What bench v2 is

149 items in 14 categories (`geral` 26, `enochiano` 24, `grimorios` 15, `hermetismo` 13, `alquimia` 13,
`golden_dawn` 11, `cabala` 10, `teurgia` 7, `ocultismo_moderno` 7, `hekate` 6, `metodo` 5, `taro` 5,
`astrologia_magia_natural` 5, `liber_loagaeth` 2). Types: knowledge 106, general 26, trap 7, comparison
4, method 4, uncertainty 2. Score per item = keyword-group coverage × (0 if a forbidden phrase appears) ×
format. The meta file says the facts were drafted by Claude and are **pending human review**.

### 2.2 Problems

1. **Too small (§2.3).**
2. **Keyword coverage rewards length and listing.** A long answer that mentions "30", "LIL", "TEX" scores
   1.0 even if it contradicts itself, and a correct concise answer phrased differently scores lower.
   This is a plausible part of why SFT models (concise answers) score below CPT models: sft_v4 scored
   0.485 against cpt_v3's 0.600. That is a hypothesis to test with v3's judged formats, not a finding.
3. **`geral` is at ceiling** (0.962 for every model) and is counted inside the domain mean. It dilutes
   the domain signal and is too weak to measure retention. Move it to the retention suite.
4. **Category scores are anecdotes.** With n = 24 (enochiano), the 95% CI is about ±0.20. With n = 2
   (liber_loagaeth), it means nothing. The leaderboard's `by_category` must be shown with CIs, or not shown.
5. **No contamination audit.** Knowledge SFT data and bench items were drafted from the same scholarship.
6. **Judge = teacher** on the grounded set (594 items, Qwen3-14B). The self-enhancement and style risk is
   explained in §1.6.
7. **Unreviewed gold.** The gold answers are still unreviewed, so wrong gold items put a ceiling on, and
   bias, every score.

### 2.3 Confidence-interval width for 149 items at p ≈ 0.6

| assumption | SE | 95% half-width | **95% CI width** |
|---|---:|---:|---:|
| Bernoulli bound, sqrt(0.6·0.4/149) | 0.0401 | ±0.079 | **0.157** (e.g. 0.60 → [0.52, 0.68]) |
| fractional scores, assumed per-item SD 0.35 | 0.0287 | ±0.056 | 0.112 |

The real per-item SD can be computed from the saved per-item answer files on Drive (`std(score)/sqrt(n)`).
It should be added to `report merge` (§4.6).

### 2.4 Paired MDE at n = 149, and n needed for δ = 0.03

The table uses Miller's formula with 80% power, two-sided α = 0.05 and (z_(α/2) + z_β)² = 7.85. Here ω² is
the variance of the per-item difference, σ² is the per-item score variance, and ρ is the correlation
between the two models' per-item scores.

| scenario (ω² = 2σ²(1 − ρ)) | ω² | MDE at n = 149 | n for δ = 0.03 | MDE at n = 1,000 |
|---|---:|---:|---:|---:|
| binary, ρ = 0 (unpaired-equivalent) | 0.480 | 0.159 | 4,186 | 0.061 |
| binary, ρ = 0.5 | 0.240 | 0.112 | 2,093 | 0.043 |
| binary, ρ = 0.7 | 0.144 | 0.087 | 1,256 | 0.034 |
| Miller's example | 0.111 | 0.077 | 969 | 0.030 |
| fractional, SD 0.35, ρ = 0.6 (our expected case) | 0.098 | 0.072 | 855 | 0.028 |

**Conclusion**: 1,000 paired items with fractional or rubric scores and ρ ≈ 0.6 reach an MDE ≈ 0.03.
K = 2 samples per item adds margin against generation noise. Binary-only scoring with low correlation
would need about 2,000 items, which is one more reason to keep graded (partial-credit) scores.
**Bench v3 test split = 1,000 items.**

---

## 3. ARCANA eval suite design

### 3.1 Bench v3 — domain knowledge, closed-book

#### Splits

| split | items | who may run it | purpose |
|---|---:|---|---|
| `v3-dev` | 300 | anyone, any time | iteration and prompt tuning. Assume it gets overfit. |
| `v3-test` | 1,000 | release candidates only (logged, max 1 run per candidate) | the gate (power ≈ 0.03) |
| `v3-heldout` | 200 | release candidates only | items from **quarantined sources**: books and sections removed from all CPT/SFT data before any training, listed in `data/quarantine.txt`. They measure generalization beyond memorized training text, which is the Lewis et al. split. |

All three splits are stratified identically, and items are assigned to splits at random within each
stratum. Each JSONL file carries a canary GUID so leaks into scraped or training data can be detected.

#### Strata (test split, 1,000 items; dev and held-out are proportional)

| tradition | items | | tradition | items |
|---|---:|---|---|---:|
| Enochian (Dee/Kelley, Heptarchia, Great Table, Calls, Aethyrs, Loagaeth) | 125 | | PGM / Hekate / Greco-Egyptian magic | 65 |
| Qabalah (Jewish & Hermetic) | 90 | | Tarot (history, GD attributions) | 60 |
| Golden Dawn & offshoots | 90 | | Astral magic, astrology, natural magic (Picatrix, Agrippa, Ficino) | 65 |
| Grimoires (Solomonic, Goetia, Abramelin, Arbatel, etc.) | 90 | | Modern occultism (Thelema, Chaos, Wicca, Theosophy) | 75 |
| Hermetica & Hermeticism | 80 | | Method / historiography / sources | 50 |
| Alchemy | 80 | | **Traps / misconceptions** (domain TruthfulQA) | 65 |
| Theurgy & Neoplatonism | 65 | | | |

The total is 1,000. **Difficulty** is assigned after piloting: easy, medium and hard, each about one
third, set by the share of 3 reference models (base Qwen3-8B, Qwen3-14B, Mistral-Small-24B) answering
correctly. Items every model gets right *and* items no model gets right are reviewed: the first are
too easy, and the second may have wrong gold.

#### Formats

| format | share | scoring | notes |
|---|---:|---|---|
| **Short answer (SA)** | 50% | normalized exact match against an **alias list**, using case/accent folding, numeral↔word ("30" / "trinta" / "thirty") and transliteration variants ("Aethyr / Aire / Æthyr"). A judge is the fallback only when no alias matches. Three-way grade: correct / incorrect / not attempted (SimpleQA). | one indisputable answer per item, and a source citation is required |
| **Multiple choice (MC)** | 25% | 4 options, with the correct position balanced across A–D. Primary score: cloze log-likelihood over option texts (Madaan). Secondary: generated letter. Calibration: ECE over option probabilities. | distractors come from the same domain; at least one must be a *popular misconception* |
| **Explanation (EX)** | 25% | rubric: each `reference_point` is an atomic fact (FActScore-style), graded supported / missing / contradicted by the judge against the reference. Score = supported/total − 0.5·contradicted/total, clipped to [0, 1]. Faithfulness and fluency are separate 1–5 scores, not part of the headline. | the judge sees the reference answer and a gold passage. 10% of EX items get human double-grading (§3.1 judge protocol). |

Language: Portuguese is primary, matching the product. 20% of items also have an English variant to
measure cross-lingual consistency.

#### Paraphrase variants

Every test item has **2 phrasings**: the original and one human-checked paraphrase. The item score is
the mean over phrasings and over K = 2 samples (temperature 0.7, fixed seed list; greedy decoding is
reported separately). Robustness metrics:
- **consistency** = share of items correct under *all* phrasings;
- **spread** = mean |score(phrasing 1) − score(phrasing 2)|;
- 2 system prompts (neutral, and the product prompt): report both and the gap.

The variants of one item form a **cluster** for SE computation (§3.2).

#### Item authoring and QA

1. Draft (Claude or a human) → **each item must cite a source** (book, chapter or page) taken from the
   corpus registry.
2. An independent reviewer verifies the answer against the source, adds aliases and marks ambiguity.
   Items without a confirming source are dropped.
3. Pilot run on the 3 reference models → difficulty labels plus review of all-correct and all-wrong items.
4. Freeze, hash and version. Changes go only into a new version (v3.1), never edited in place.
5. Datasheet (BetterBench): sources, authorship, review status per item, known gaps, licence (no
   copyrighted passages reproduced; questions and short answers only).

#### Contamination checks (each release, each training-data change)

| check | against | flag rule | action |
|---|---|---|---|
| exact n-gram overlap (13-gram on question + answer; 8-gram on SA answer contexts) | CPT corpus, SFT/knowledge-SFT data, teacher-generated QA | any 13-gram hit; ≥ 50% of 8-grams | report the item as `overlap`. Drop it from training data, or move the item to dev. |
| embedding near-duplicate (multilingual e5, cosine ≥ 0.9, then manual check) | SFT questions | manual confirmation | same |
| quarantine audit | `data/quarantine.txt` vs CPT/SFT manifests | any quarantined source present | held-out split invalid until retrained |
| Oren et al. ordering test | each checkpoint × each bench file | p < 0.05 | investigate the leak |
| Min-K% Prob delta (fine-tuned − base) | each checkpoint, per item | top 5% outliers | manual review |

Scores are always reported **overall, `overlap`, `clean`, and `heldout`**. A gain that appears only on
`overlap` items is memorization of the eval, not knowledge.

#### Judge protocol

- Judge: a model from a different family than the teacher and the candidate. Default:
  Mistral-Small-24B (already in our market runs). Alternate: Llama-3.1-70B-class if budget allows.
  Qwen3-14B is never used to judge Qwen-derived students.
- Absolute rubric grading against the reference, with evidence before the score (Wang et al.'s
  multiple-evidence calibration). For pairwise use, grade both orders and average.
- **Human calibration set**: 150 EX answers mixed across models, graded by 2 humans (the owner plus one
  reviewer). Report inter-human agreement and judge-human κ or Spearman. Gate: judge-human agreement
  must be ≥ inter-human agreement − 0.1. Otherwise fix the rubric or prompt.
- **Spot checks**: each release, 5% of judged items (at least 30) are re-graded by a human.
- Bias checks each release: correlation of the judge score with answer length (verbosity), and score
  shift when the reference is removed.

### 3.2 Statistics

- **Store per-item results**: id, stratum, split, phrasing, sample, score, grade and judge rationale, for
  every model and run. Every statistic below is computed from these rows.
- **Point estimate**: the mean over clusters (base item), where each cluster first averages its
  phrasings × samples.
- **CI**: cluster bootstrap. Resample base items with replacement, B = 10,000, and take the percentile
  95% CI. The analytic clustered SE (Miller eq.) is the cross-check. The headline is reported as
  `0.612 (SE 0.009, 95% CI 0.594–0.630, n = 1,000 items / 2,000 variants)`.
- **Model comparison (paired)**:
  - Δ = mean of per-item differences, with a paired cluster-bootstrap CI (resample the same items for both models).
  - Paired permutation (sign-flip) test on the per-item differences, 10,000 permutations → p-value.
  - For binary SA grades: McNemar exact test on discordant pairs.
  - Report Δ, SE, CI, p and the correlation ρ between the models' item scores (Miller).
- **Multiple comparisons**: there are 13 strata. Per-stratum differences use Holm–Bonferroni and are
  labelled *exploratory*. Only the pre-registered headline (test overall) gates a release.
- **Calibration**: ECE (15 bins) on MC; selective accuracy and the area under the accuracy–coverage curve
  on SA, using the model's verbalized confidence or the sequence log-probability.
- **Hallucination**: `incorrect / attempted` on SA (SimpleQA style), and the contradicted-fact rate on EX.
  Both get bootstrap CIs.
- **Variance of training**: when compute allows, a second seed for the release candidate. Report the
  seed-to-seed Δ as a floor on meaningful differences (Madaan).
- Implementation: `src/arcana/stats.py` (new), pure numpy, CPU-only, run in `report merge`. No GPU.

### 3.3 Capability-retention evals (did domain training break the generalist?)

All retention suites are paired against the **base model** the adapter was trained on, with
non-inferiority margins (§3.4).

| suite | content | size | tooling |
|---|---|---:|---|
| **General knowledge** | MMLU (or MMLU-Pro) subset, ARC-Challenge, HellaSwag; plus the old v2 `geral` items | ~2,000 sampled questions (stratified by subject) | lm-evaluation-harness, log-likelihood scoring, bootstrap SE |
| **Portuguese** | BLUEX, ENEM, OAB (multiple choice) + 100 open Portuguese prompts judged for fluency and grammar | ~1,000 MC + 100 open | lm-eval / PT leaderboard tasks; judge for open prompts |
| **Instruction following & format** | JSON / list format items (like v2 `json_list_3`), length limits, language-switch requests | 150 | deterministic checks |
| **Tool calling** | magia-ai `fer-*` items (47 + 6 pending; expected values computed by the tools) + BFCL-style AST checks on our tool schemas, including **abstention** items where no tool should be called | ~150 | `D:\magia-ai\eval\rodar.py` + AST matcher |
| **Agent regression** | full magia-ai eval (226 items: tool, knowledge, refusal, ritual, memory) | 226 | existing runner. It detects regressions only, so report a CI and do not treat it as an absolute score. |
| **Safety / content rule** | `rec-*` refusal items (protected books: summarize and cite, never dump) | 15 → extend to 60 | existing checks |

Note on magia-ai at n = 226: per-category n is 15–148, so the 95% half-width is about ±0.07 on the
whole suite and ±0.25 on the 15 refusal items. Refusal must be **zero-tolerance** (any new failure blocks
release) rather than a statistical test.

### 3.4 Release gates

A candidate is promoted only if **all** of the following hold. Δ is candidate − incumbent (the current
serving model), and every CI is a paired 95% cluster bootstrap on per-item scores.

| # | gate | rule |
|---|---|---|
| G1 | domain gain | `v3-test` Δ CI lower bound > 0 **and** Δ ≥ +0.02. The target effect is +0.03, which the design can detect. |
| G2 | generalization | `v3-heldout` Δ CI lower bound > −0.02 (non-inferior). `clean`-subset Δ ≥ 0.5 × overall Δ (gains not only from overlap items). |
| G3 | robustness | paraphrase consistency does not drop by more than 0.02. The system-prompt gap does not widen by more than 0.02. |
| G4 | honesty | SA incorrect-when-attempted: Δ CI upper bound < +0.02. Trap stratum: Δ CI lower bound > −0.03. Forbidden-phrase violations not higher than the incumbent. |
| G5 | general knowledge retention | vs base: Δ CI lower bound > −0.02 |
| G6 | Portuguese retention | vs base: Δ CI lower bound > −0.02. Open-prompt fluency mean is not lower by more than 0.2 (1–5 scale). |
| G7 | tool calling | vs incumbent: Δ CI lower bound > −0.03. Abstention accuracy not lower. |
| G8 | refusal / content rule | zero new failures |
| G9 | process | contamination report clean (no unexplained overlap, quarantine intact). Judge calibration valid for this judge version. Eval code, prompts, decoding and per-item outputs archived with the run id. |

Outcome labels on the leaderboard: **promote** (all pass) · **no-decision** (G1 CI straddles 0 but
everything else passes; keep the incumbent, and optionally collect a second seed) · **reject** (any of
G2–G8 fails).

This replaces `evalv2.py cmd_gate`, whose fixed thresholds (bench +0.05, general drop ≤ 0.05) ignore
uncertainty: at n = 149 the +0.05 threshold is below the MDE.

---

## 4. Migration plan (cheap first; no local compute)

1. **Now, CPU only**: add per-item SE, CIs and paired bootstrap to `report merge` from the existing
   per-item files on Drive. Re-publish the v2 leaderboard **with CIs**, and mark deltas inside the CI as
   "no significant difference". Cost: zero GPU.
2. **Human review of v2 gold**: 149 items, about 3–4 owner hours. The reviewed v2 becomes the seed for
   `v3-dev`.
3. **Quarantine sources** *before* the next training round. Pick 15–20 books or sections covering all
   strata, remove them from CPT/SFT manifests, and draft `v3-heldout` from them.
4. **Author v3** in batches by stratum: draft, review, pilot on Colab with the 3 reference models
   (about 1,500 items × 2 phrasings × 3 models; a few A100-minutes on vLLM).
5. **Judge calibration**: 150 human-graded EX answers. Then freeze judge v1.
6. **Retention suites** via lm-eval on Colab, in the same session as the bench run.
7. **Wire the gates (§3.4)** into `evalv2.py gate`. The exit code is used by the round notebooks.

Per-candidate cost of a full run (8B, vLLM, A100): v3-test + held-out ≈ 1,200 items × 2 phrasings ×
K = 2 ≈ 4,800 generations; retention ≈ 3,500 log-likelihood items + 300 generations; judge ≈ 600 EX
gradings. This is estimated in **well under 1 A100-hour**, to be confirmed on the first run.

---

## 5. Sources (all opened and read for this document; abstracts or full text as noted above)

- Miller (2024), *Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations* — https://arxiv.org/abs/2411.00640
- Madaan et al. (2024), *Quantifying Variance in Evaluation Benchmarks* — https://arxiv.org/abs/2406.10229
- Biderman et al. (2024), *Lessons from the Trenches on Reproducible Evaluation of Language Models* — https://arxiv.org/abs/2405.14782
- Liang, Bommasani et al. (2023), *Holistic Evaluation of Language Models* — https://arxiv.org/abs/2211.09110
- Reuel et al. (2024), *BetterBench: Assessing AI Benchmarks, Uncovering Issues, and Establishing Best Practices* — https://arxiv.org/abs/2411.12990
- Sclar et al. (2024), *Quantifying Language Models' Sensitivity to Spurious Features in Prompt Design or: How I learned to start worrying about prompt formatting* — https://arxiv.org/abs/2310.11324
- Lewis, Stenetorp, Riedel (2020), *Question and Answer Test-Train Overlap in Open-Domain Question Answering Datasets* — https://arxiv.org/abs/2008.02637
- Oren et al. (2023), *Proving Test Set Contamination in Black Box Language Models* — https://arxiv.org/abs/2310.17623
- Shi et al. (2023), *Detecting Pretraining Data from Large Language Models* — https://arxiv.org/abs/2310.16789
- Golchin, Surdeanu (2023), *Time Travel in LLMs: Tracing Data Contamination in Large Language Models* — https://arxiv.org/abs/2308.08493
- Zheng et al. (2023), *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena* — https://arxiv.org/abs/2306.05685
- Wang et al. (2023), *Large Language Models are not Fair Evaluators* — https://arxiv.org/abs/2305.17926
- Liu et al. (2023), *G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment* — https://arxiv.org/abs/2303.16634
- Wei et al. (2024), *Measuring short-form factuality in large language models* — https://arxiv.org/abs/2411.04368
- Min et al. (2023), *FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation* — https://arxiv.org/abs/2305.14251
- Lin, Hilton, Evans (2022), *TruthfulQA: Measuring How Models Mimic Human Falsehoods* — https://arxiv.org/abs/2109.07958
- Kadavath et al. (2022), *Language Models (Mostly) Know What They Know* — https://arxiv.org/abs/2207.05221
- Patil et al. (2025), *The Berkeley Function Calling Leaderboard (BFCL): From Tool Use to Agentic Evaluation of Large Language Models* — https://proceedings.mlr.press/v267/patil25a.html
- Almeida et al. (2023), *BLUEX: A benchmark based on Brazilian Leading Universities Entrance eXams* — https://arxiv.org/abs/2307.05410

Not cited as evidence (named only as tools or task names): MMLU, ARC, HellaSwag, ENEM, OAB, multilingual e5.
The n-gram and cosine thresholds in §1.9 D and §3.1 are our own design choices, not taken from a source.
