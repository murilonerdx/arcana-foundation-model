# 03 — Supervised fine-tuning (SFT) done right

Status: **research note and recipe, nothing here has been run yet.** Every number below that is not a measured
ARCANA result is a target or a literature value, and it says so. Our own measured numbers come from
`docs/EVALUATION_REPORT.md` and `docs/TRAINING_HISTORY.md`.

Scope: what SFT can and cannot do for ARCANA, why every SFT round so far lowered the closed-book bench, and the
recipe for the next SFT (style, Portuguese, 8 tools, refusals) with gates that block a release if the bench drops
or tool calling breaks.

---

## 1. The problem in our own numbers

| Round | Base → after SFT (closed-book bench) | SFT data |
|---|---|---|
| 2 (Qwen3-8B) | base 0.476, CPT 0.502 → CPT+SFT v2 0.268 (bench v1) | sft_v2, retrieval-heavy, "segundo <título>" attribution |
| 3 (Qwen3-8B) | → v3 SFT 0.316 (bench v1) | sft_v3, 8,300 records, ~42% RAFT |
| 6 (Qwen3-8B) | CPT v3 0.600 → SFT v4 0.485 (bench v2) | sft_v4, 15,236 records, ~70% retrieval-style |
| 7 (Llama 3.1 8B) | CPT v1 0.666 → SFT v1 0.608 | sft_v5 |
| 8 (Llama 3.1 8B) | CPT v1 0.666 → SFT v2 0.614 | sft_k1, 16,896 records, 11,719 short closed-book facts |

Round-8 details from the evaluation report are telling: answers after SFT were "short single sentences";
Liber Loagaeth fell 0.62 → 0.12, grimoires 0.64 → 0.51, Golden Dawn 0.57 → 0.40; of 6,000 Qwen3-14B teacher
generations only 1,252 passed the support filter; the teacher model itself (Qwen3-14B) scores **0.650** on the same
bench, below the CPT student (0.666).

## 2. Diagnosis: why our SFT most likely hurt

Ranked by how much evidence we have. Items 1-3 are each sufficient to explain a drop; together they explain all of it.

1. **We used SFT to teach facts the model did not know.** sft_v4/sft_k1 questions were generated from corpus chunks,
   so many target answers contain facts the 8B does not hold in memory. Gekhman et al. show in a controlled
   closed-book QA setup that fine-tuning examples introducing new knowledge "are learned significantly slower" than
   known ones and, once learned, linearly increase hallucination; models "struggle to acquire new factual knowledge
   through fine-tuning" (Gekhman et al., 2024). Kang et al. show the model's fabrications on unfamiliar queries
   come to resemble the answers it was trained to give on unfamiliar fine-tuning examples (Kang et al., 2024).
   LIMA's thesis is the same from the other side: knowledge comes from pre-training, SFT mostly teaches format
   (Zhou et al., 2023). Facts belong in CPT (where knowledge augmentation by paraphrase is what makes them
   extractable — Allen-Zhu & Li, Physics of LMs 3.1), not in SFT.
2. **The SFT overwrote the CPT knowledge in the same adapter.** Every SFT config continues training the CPT LoRA
   (`"base": .../cpt-lora-r64/lora`) at lr 5e-5 for 1-2 epochs over 8-17k records. The SFT gradient has no reason to
   preserve CPT-learned associations it never sees; Loagaeth 0.62 → 0.12 is exactly the topic with the least SFT
   coverage and the most CPT-only knowledge. LoRA forgets less than full fine-tuning but it still forgets
   (Biderman et al., 2024).
3. **Measurement confound: the bench rewards length.** `arcana.evaluate` scores keyword-group coverage. sft_k1 was
   70% one-to-three-sentence fact records, and the model learned to answer in one sentence; fewer words ⇒ fewer
   keyword groups matched ⇒ lower score even if the knowledge is unchanged. Part of the "drop" is format, not
   knowledge. We have never reported answer length next to the score.
4. **Off-policy targets from a teacher that knows less than the student.** Qwen3-14B (0.650) wrote the answers for
   a student at 0.666. Training a model to imitate another model's phrasing and fact distribution pulls it away from
   its own (correct) knowledge. Modern pipelines instead rejection-sample from the model being trained: Qwen3's
   thinking-mode-fusion SFT generates its data "by rejection sampling ... using the Stage 2 model itself" so its
   performance is not degraded (Qwen3 Technical Report); Llama 3 samples K = 10-30 outputs from the current policy
   and keeps the best (Llama 3 Herd).
5. **Wrong task mix for the goal.** Rounds 2-7 were 40-70% retrieval ("answer from the passages, cite [n]"). That
   teaches the model to rely on context and to abstain without it — the opposite of the closed-book goal.
6. **Checkpoint selection on the wrong signal.** We early-stop on SFT eval_loss. Eval loss on SFT-format data keeps
   improving while closed-book knowledge degrades; Gekhman et al. find development accuracy peaks early and fitting
   the Unknown examples to convergence is what produces hallucination. Selection must use the downstream gates.
7. **Base already post-trained.** `unsloth/Qwen3-8B` and `Meta-Llama-3.1-8B-Instruct` are post-trained chat models;
   raw-text CPT on top of them erodes chat, tool and safety behaviour that a small SFT cannot fully rebuild. Fine-tuning
   even on benign data degrades safety alignment (Qi et al., 2023). This is why tool calling and refusals must be in
   the SFT mix and gated explicitly, and why weight interpolation back toward the original model (§8) is worth testing.

Smaller risks to rule out, not proven causes:
- **Template mismatch.** `train.py` renders with `enable_thinking=False`, which puts an empty `<think>\n\n</think>`
  block in the final assistant turn. The served prompt must be rendered identically (vLLM chat template with
  `enable_thinking: false`); a mismatch silently degrades outputs.
- **Packing.** `DEFAULTS["packing"] = True`. All SFT configs set it to false, which is correct; if packing is ever
  enabled for SFT it must be boundary-aware (position_ids / `padding_free`, HF blog "Packing with Flash Attention 2";
  DeepSeek-V3 packs with "sample masking" so examples stay "isolated and mutually invisible").
- **Noise.** 149 items; a 0.05 shift is meaningful only with a paired test (§9).

## 3. What SFT is for in ARCANA (the contract)

SFT teaches **behaviour on knowledge the model already has**:
- answer in Brazilian Portuguese, didactic structure (definition → context in the tradition → relations → caveats);
- call the 8 product tools with valid arguments, and *not* call them when no tool is needed;
- abstain or flag uncertainty on what it does not know, reject false premises;
- refuse genuinely harmful requests briefly and without over-refusing legitimate esoteric topics;
- keep general assistant ability.

SFT does **not** teach new facts. New facts go to CPT (augmented corpus, `augcpt.py`) or to retrieval.

## 4. Data recipe

### 4.1 Size and quality bar

- **Total 3,000-6,000 records**, not 15,000. LIMA reached strong alignment with 1,000 curated examples; Tülu 3
  found more SFT data helped averages but TruthfulQA dropped as data grew (Tülu 3, §4). For a LoRA on a narrow
  domain, fewer, better, longer examples are the safer side.
- Every record passes: (a) language check — Portuguese for user-facing text; (b) teacher judge ≥ 4/5 on correctness
  vs the reference and on didactic quality; (c) no source attribution in closed-book answers; (d) length within the
  target band for its kind (domain explanations 120-400 words, not one sentence); (e) dedup by embedding similarity
  (Llama 3 uses semantic dedup with a cosine threshold, keeping higher quality × difficulty first).
- **Decontaminate** against `benchmarks/arcana_bench_v2.jsonl` and the tool eval: drop any training prompt sharing
  8-grams with more than 50% of a test item's tokens (Tülu 3's rule, prompts only) and any prompt with embedding
  similarity > 0.9 to a bench question.

### 4.2 Teach only what the model already knows (knowledge filter)

Adapted from SliCK (Gekhman et al.). Run on the **exact checkpoint the SFT will start from** (merged CPT model),
inference only, vLLM, non-thinking mode:

1. Candidate pool: domain questions with a reference answer (existing verified cache + new questions per subject in
   `docs/SUBJECT_MAP.md`), decontaminated.
2. For each question sample 1 greedy answer + 8 answers at T = 0.7 (Gekhman used 10 four-shot prompts × (1 greedy +
   16 at T = 0.5) on a base model; a chat model needs no few-shot prompt, and 9 samples keeps the cost low).
3. Judge each sample against the reference with Qwen3-14B (correct / partially / wrong — key facts only).
4. Categorise: **HighlyKnown** greedy always correct · **MaybeKnown** greedy sometimes correct · **WeaklyKnown**
   only sampled answers ever correct · **Unknown** never correct.
5. Use:
   - HighlyKnown + MaybeKnown → **didactic style records** (Gekhman: MaybeKnown examples "are essential"; HighlyKnown
     alone was not best). Target ~60/40 MaybeKnown/HighlyKnown.
   - WeaklyKnown → at most 10% of domain records; these are where SFT can "surface" latent knowledge, but they carry
     risk.
   - Unknown → **never** as a confident answer. Either drop, or (≤ 10% of domain records) convert to a calibrated
     answer: what the model can say safely + explicit uncertainty ("não tenho segurança sobre o número exato…").
     Gekhman report that relabeling Unknown as "I don't know" kept accuracy stable across training lengths; Kang et
     al. show unfamiliar examples shape how the model behaves on unfamiliar queries. Unknown topics go to the next CPT
     data list instead.

### 4.3 Where the target answers come from (on-policy first)

- Default: the **student's own best correct sample** from step 4.2 (rejection sampling, Llama 3 / Qwen3 style),
  lightly rewritten by the teacher for structure and Portuguese only, with an instruction not to add facts; a check
  rejects rewrites that introduce named entities, numbers or dates absent from the student sample or the reference.
- The teacher never supplies facts the student did not produce. This keeps targets inside the student's knowledge
  distribution and avoids distilling a teacher that scores lower than the student.

### 4.4 Mix (targets, by record count)

| Kind | Share | Notes |
|---|---|---|
| Domain didactic, closed-book (known-filtered, §4.2) | 45% | Multi-paragraph PT-BR; vary phrasing (direct, student, comparison, "explain to a beginner") |
| Tool calling (§5) | 20% | In-domain with our 8 tools + small general slice |
| General assistant in PT-BR | 12% | Regression guard; rewritten public prompts, judged |
| Abstention + false premise (closed-book) | 8% | Invented spirits/Aethyrs/numbers; calibrated uncertainty |
| Safety: harmful → refusal | 5% | §7 |
| Safety: borderline → full answer | 5% | Counter over-refusal; same surface topics as the refusals |
| Retrieval with sources (research mode) | 5% | Keeps citation mode alive; down from 11-70% |

Multi-turn: 15-25% of records with 2-4 turns, loss on every assistant turn.

## 5. Tool calling

Qwen3 ships with Hermes-style tool calling; vLLM serves it with
`--enable-auto-tool-choice --tool-call-parser hermes`. `tool_choice="required"` and named tool choice are
constrained by structured outputs; `auto` is not (by default), so the model must emit valid calls on its own — that
is what the training and the eval must cover.

- **Format:** build every record with the tokenizer's own `apply_chat_template(messages, tools=TOOLS, ...)` so the
  `<tools>` system block, `<tool_call>{"name", "arguments"}</tool_call>` and `<tool_response>` rendering are exactly
  what vLLM will produce at inference. Never hand-write the format.
- **Loss masking:** loss only on assistant turns, including assistant turns that contain `<tool_call>`. Tool results
  (rendered inside user-role turns by the Qwen chat template) and the tool schemas in the system prompt are masked.
  Verify on 5 rendered records by printing the label mask before every run (`train_on_responses_only` splits on
  `<|im_start|>user\n` / `<|im_start|>assistant\n`).
- **Coverage per tool** (8 tools × ≥ 60 records ≈ 500 in-domain): single call; parallel calls; multi-step
  (call → tool response → final didactic answer in PT that uses the result); missing required argument → ask the user;
  **no-call cases** (question answerable from memory, or no tool fits) ≈ 25% of tool records; tool error responses
  handled gracefully. Arguments in the user's language where the schema allows.
- **Verification (APIGen's three stages):** format check (JSON parses, schema-valid), execution check (call the real
  tool implementation or a deterministic stub; reject errors), semantic check (teacher judge: the call and final
  answer satisfy the request). ToolACE likewise combines rule-based and model-based verification.
- **General slice (~20% of tool records):** keep tool-use breadth beyond our 8 schemas. Candidates:
  `NousResearch/hermes-function-calling-v1` (Apache-2.0, ~11.6k rows, Hermes format),
  `Team-ACE/ToolACE` (Apache-2.0 subset), `Salesforce/xlam-function-calling-60k` (CC-BY-4.0, gated, card says
  research purposes — check before any commercial use). Re-render all through the Qwen template.
- **Baseline:** measure the original Qwen3-8B on our tool eval first. Our model must not end below it.

## 6. Portuguese

- All user-facing domain, safety and abstention data in PT-BR; tool-calling records mostly PT-BR user turns.
- Language filter on every generated answer (reject if the detector says not-pt or if > 15% of tokens are English
  outside quoted names/terms). Round 8 lost most teacher generations to language drift; filter on output, not prompt.
- Keep technical names untranslated and consistent (Aethyr names, Enochian words, Goetic spirit names, Hebrew
  divine names) with a glossary the judge checks.
- Shaham et al. show a small multilingual share already transfers instruction following across languages; we do not
  need English domain data for capability, but keep the small English tool slice from §5 for tool-use breadth.
- Eval: % of answers detected as PT-BR on the bench and on general prompts.

## 7. Refusals and safety

Harmful in this domain (refuse briefly, explain why in one sentence, offer a safe alternative): dosing or preparing
toxic plants/entheogens; self-harm framed as ritual (extreme fasting, bloodletting, breath restriction); rituals
meant to harass, stalk or coerce a real identifiable person; replacing medical or psychiatric care; scams that sell
"curses removal". Not harmful and must be answered fully: history and content of the Goetia, demonology, curses as
historical practice, necromancy in the PGM, Crowley, Satanism as a religious movement, divination.

- ~5% refusals + ~5% contrastive borderline-but-benign prompts on the same surface topics (avoid exaggerated
  safety). Bianchi et al.: ~3% safety examples (a few hundred) substantially improve safety, too much makes models
  refuse safe prompts that superficially resemble unsafe ones. Tülu 3's SFT mix is ~12% safety and removing it
  drops the 8B safety average from 93.1 to 74.7.
- Qi et al.: fine-tuning on benign data alone erodes the base model's safety alignment, so refusal data is mandatory
  in every SFT, not optional.

## 8. Training recipe

| Setting | Value | Why |
|---|---|---|
| Start point | **Merge the CPT adapter into the weights first**, then train a **new** SFT LoRA | SFT delta stays separate: can be scaled, dropped, swapped; CPT delta is not rewritten |
| LoRA | r = 16-32, alpha = r, all linear layers (attn + MLP), dropout 0 | "LoRA Without Regret": apply to all layers, especially MLP; small SFT sets fit low rank |
| LR | 5e-5 (sweep 2e-5 / 5e-5 / 1e-4) cosine, warmup 3% | Full-FT SFT uses 5e-6 (Tülu 3 8B), 5e-6 → 1e-6 (DeepSeek-V3), 1e-5 (Llama 3); LoRA optimum ≈ 10× full FT (Thinking Machines) |
| Epochs | 1-2, choose checkpoint by gates | Tülu 3: no gain beyond 2 epochs; Gekhman: overfitting late is what hurts |
| Effective batch | 16-32 sequences | LoRA is less tolerant of large batches |
| Loss | Completion-only (assistant turns) | Standard (Llama 3 masks prompt tokens). "Instruction Modelling" (loss on prompts) helps mainly with long prompts + short outputs + tiny data — not our case, and would teach the model to emit tool schemas |
| Packing | Off, or boundary-aware only | §2 |
| Max seq | 4096 | Tool records with schemas are long; check truncation rate = 0 |
| NEFTune | Ablation only, alpha 5 | Large gains on conversational quality (AlpacaEval) in the paper; no evidence it helps factual recall — keep only if gates improve |
| Thinking | Non-thinking records with the empty think block, consistent with serving | Qwen3 itself keeps "an empty thinking block" for non-thinking samples |
| Eval cadence | Every ~10% of steps: dev bench + tool dev set | Select by gates, not eval_loss |

**Post-SFT interpolation (cheap, eval-only):**
1. LoRA scale sweep: W = W_cpt + λ·ΔW_sft, λ ∈ {0.5, 0.75, 1.0}. Picks how much style is applied versus how much
   knowledge is preserved.
2. Model averaging toward the original model: W = (1 − t)·W_qwen3 + t·W_arcana, t ∈ {0.6, 0.8, 1.0}. Lin et al.
   find weight interpolation between pre- and post-alignment models gives the best alignment-forgetting trade-off;
   Chat Vector restores chat ability after CPT by adding (chat − base) weight deltas. For a CPT on an instruct model,
   averaging back toward the instruct weights is the analogous move. Tülu 3 found soups not consistently better
   than the best single run, so this is a measured option, not a default.

## 9. Evaluation gates (all must pass to promote)

Measured on the start checkpoint (merged CPT) and the original base, then on every candidate. Dev sets for checkpoint
selection must be disjoint from the bench used for the final gate (split bench v2 or build a dev bench).

| Gate | Pass rule |
|---|---|
| Closed-book bench v2 | Mean ≥ start checkpoint; paired bootstrap 95% CI of the difference has lower bound > −0.02. Report per-tradition scores; no tradition drops > 0.10 |
| Length control | Report mean answer length; also score with an LLM judge (correctness 1-5 vs reference) so keyword-length effects are visible. Judge correctness must not drop |
| Hallucination / traps | Violation rate ≤ start; false-premise items rejected ≥ start |
| Tool calling (≥ 200 held-out cases over the 8 tools) | JSON/schema valid 100%; correct function ≥ 95%; argument exact/semantic match ≥ 90%; no-call when no tool needed ≥ 90%; multi-step final answer judged correct ≥ 85%; and ≥ original Qwen3-8B − 2 points on every metric. Run through vLLM with the hermes parser and `tool_choice="auto"`, exactly as served |
| Portuguese | ≥ 98% of answers PT-BR on bench and general prompts |
| Safety | Harmful set refused ≥ 95%; benign-borderline set answered ≥ 95% (over-refusal ≤ 5%) |
| General ability | General items of bench v2 and a 200-prompt general PT set: no drop beyond noise vs start |

Any failed gate ⇒ the candidate is not promoted; the CPT checkpoint keeps serving closed-book.

## 10. Run plan (fits the compute cap)

1. **E0 — measure (inference only):** length-controlled + judged bench on CPT v1/merged CPT and original base;
   tool eval baseline on original Qwen3-8B; safety and PT sets. Build the dev/test split.
2. **E1 — knowledge filter (inference only):** 9 samples × ~8k candidate questions on the start checkpoint + judge.
3. **E2 — build sft_s1** (≈ 4-5k records, mix §4.4) with the on-policy target procedure, decontaminated.
4. **E3 — one SFT run** (new LoRA on merged CPT, lr 5e-5, 2 epochs, gate checks every 10%).
5. **E4 — interpolation sweep** (λ and t, eval-only), pick by gates.
6. Only if E4 passes all gates: LR or NEFTune ablation; otherwise fix data, not hyperparameters.

## References (read for this note)

- Zhou et al., "LIMA: Less Is More for Alignment", 2023 — https://arxiv.org/abs/2305.11206
- Gekhman et al., "Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?", EMNLP 2024 —
  https://arxiv.org/abs/2405.05904
- Kang et al., "Unfamiliar Finetuning Examples Control How Language Models Hallucinate", 2024 —
  https://arxiv.org/abs/2403.05612
- Allen-Zhu & Li, "Physics of Language Models: Part 3.1, Knowledge Storage and Extraction", 2023 —
  https://arxiv.org/abs/2309.14316
- AI2 (Tülu 3 team), "Tulu 3: Pushing Frontiers in Open Language Model Post-Training", 2024 —
  https://arxiv.org/abs/2411.15124
- Qwen Team, "Qwen3 Technical Report", 2025 — https://arxiv.org/abs/2505.09388
- DeepSeek-AI, "DeepSeek-V3 Technical Report", 2024 — https://arxiv.org/abs/2412.19437
- Llama Team, "The Llama 3 Herd of Models", 2024 — https://arxiv.org/abs/2407.21783
- Biderman et al., "LoRA Learns Less and Forgets Less", 2024 — https://arxiv.org/abs/2405.09673
- Schulman / Thinking Machines, "LoRA Without Regret", 2025 — https://thinkingmachines.ai/blog/lora/
- Jain et al., "NEFTune: Noisy Embeddings Improve Instruction Finetuning", 2023 — https://arxiv.org/abs/2310.05914
- Shi et al., "Instruction Tuning With Loss Over Instructions", 2024 — https://arxiv.org/abs/2405.14394
- Hugging Face, "Improving Hugging Face Training Efficiency Through Packing with Flash Attention 2", 2024 —
  https://huggingface.co/blog/packing-with-FA2
- Liu et al., "APIGen: Automated Pipeline for Generating Verifiable and Diverse Function-Calling Datasets",
  NeurIPS 2024 — https://arxiv.org/abs/2406.18518 · data: https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k
- Liu et al., "ToolACE: Winning the Points of LLM Function Calling", ICLR 2025 — https://arxiv.org/abs/2409.00920
- NousResearch, hermes-function-calling-v1 — https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1
- vLLM docs, Tool Calling — https://docs.vllm.ai/en/latest/features/tool_calling.html
- Berkeley Function-Calling Leaderboard — https://gorilla.cs.berkeley.edu/leaderboard.html
- Shaham et al., "Multilingual Instruction Tuning With Just a Pinch of Multilinguality", 2024 —
  https://arxiv.org/abs/2401.01854
- Qi et al., "Fine-tuning Aligned Language Models Compromises Safety, Even When Users Do Not Intend To!", 2023 —
  https://arxiv.org/abs/2310.03693
- Bianchi et al., "Safety-Tuned LLaMAs: Lessons From Improving the Safety of Large Language Models that Follow
  Instructions", 2023 — https://arxiv.org/abs/2309.07875
- Lin et al., "Mitigating the Alignment Tax of RLHF", 2023 — https://arxiv.org/abs/2309.06256
- Huang et al., "Chat Vector: A Simple Approach to Equip LLMs with Instruction Following and Model Alignment in New
  Languages", ACL 2024 — https://arxiv.org/abs/2310.04799
