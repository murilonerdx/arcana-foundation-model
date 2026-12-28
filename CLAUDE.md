# CLAUDE.md — ARCANA

ARCANA is a closed-book domain LLM for Western esotericism (magic, Kabbalah,
astrology, grimoires, Golden Dawn, Enochian). Goal: a model that **knows and
explains from memory**. RAG citations and exact calculations belong to the product
(Aira AI, private repo `magia-ai`), not to the model.

The training manual is [`docs/training/README.md`](docs/training/README.md). Read it
before changing any data, training, eval or release code.

## Hard rules (owner)

- Never invent training results, benchmarks, metrics, documents, citations or references.
- Never delete or overwrite models, datasets, checkpoints or OCR output. New versions
  get new names; old ones stay. Drive is 15 GB and fills silently — check free space.
- Nothing AI-related runs on the owner's PC. All training, eval, OCR and teacher
  generation run on Colab. Locally only: `py_compile`, `ruff`, `bash -n`, reading files.
- Do not spend Colab compute units without an estimate (memory, hours, units) first.
  Shut the runtime down when idle.
- No paid external services and no sending private/protected documents to external
  services without the owner's OK.
- Secrets only in Colab Secrets / env vars. Never commit tokens. Never ask for them in chat.
- Never publish full texts of protected books or any dataset. HF repos stay private;
  assert privacy in code before every upload.
- Do not use names of people found in the source material.
- Books are not committed to git.
- Do not retrain automatically on every new document.
- Do not claim full-weight training when only adapters were trained.
- Do not declare a step done without verifiable evidence (logs, files, CI).
- Commits and docs in English; chat with the owner in Portuguese (pt-BR).

## Training rules (lab standard)

1. **Run config.** Every run has `configs/runs/<run_id>.yaml` with all hyperparameters,
   base/adapter/dataset pinned by HF commit sha, seed and data_seed, budget block and
   the gate. Run id: `arcana-<base>-<stage>-<data>-<adapter><r>-s<seed>[-ablation]`.
2. **Preflight and budget first.** `arcana.preflight` must pass and `arcana.budget`
   must print GPU-hours and units (from measured throughput, real token counts and the
   unit rate read from the Colab UI that session) before any launch. Record the actual
   GPU type and unit rate in `results/compute_ledger.jsonl`.
3. **Gate written before training.** Promotion needs the paired-bootstrap 95% CI lower
   bound of the domain gain > 0 on the bench test split, and no regression on held-out,
   tools, PT-BR, safety and general skills. Otherwise "no decision" / "reject".
4. **One ruler.** All models (ours and market) evaluated on the same backend (vLLM),
   prompts and sampling. Save per-item results. Report CI, answer length and
   hallucination rate next to every score. Select checkpoints on the dev split, gate on
   the test split, never on eval_loss alone.
5. **Facts in CPT, style in SFT.** Knowledge is injected by CPT with 5–10 varied
   renderings per fact (entries, lessons, entity relations, reverse statements, Q&A).
   SFT teaches only format/didactics/tool use/refusals on facts the model already knows
   (SliCK filter), in a fresh LoRA on top of merged CPT weights.
6. **Teacher output must be grounded.** Every number, year and name in generated text
   must appear in the source chunk or the alias table; NLI check per sentence; copy
   limits for protected works (longest shared run ≤ 12 words, ≤ 10% shared 8-grams)
   **[policy, calibrate on pilot]**.
7. **Decontaminate every dataset** against every eval set (8-gram + LCS + embedding
   similarity + generators never see bench files). Remove leaked questions, not facts.
8. **Checkpoints to a private HF repo** (`ckpt-<run_id>`), resume from the Hub. Never
   rely on VM disk or Drive alone.
9. **One variable per ablation.** Cheap proxy runs (probe micro-corpus) before full rounds.
10. **RL only where it pays:** a task family with pass@8 − pass@1 ≥ 15 points and a
    verifiable reward (tool outputs, reference tables). Keep KL > 0; read rollouts.
11. **Release:** merge into bf16 base (never the 4-bit base), quantize (FP8 on Ada/Hopper,
    AWQ otherwise), re-run evals before/after, regurgitation test on protected works and
    the domain safety set must pass. Pin serving to commit shas; keep the last two
    releases deployable.
12. **Licences (owner decision 2026-12-27):** only the Qwen line (Apache-2.0 base) is served
    in products; Llama models are kept but not served. Adapters/weights are private, all rights
    reserved (`license: other`, `license_name: arcana-private`). Code stays MIT.

## Decision agents (owner decision 2026-12-28)

The owner does not want to be asked research decisions. Route them through the project agents in
`.claude/agents/` instead of asking:
1. `arcana-eval-auditor` - validates any result/metric before it is believed (length, truncation, scale,
   contamination, CI); blinded answer review.
2. `arcana-budget-guard` - GO / NO-GO and estimate before any GPU spend.
3. `arcana-research-director` - decides the next step from the evidence and both verdicts, one variable at a
   time, and appends the record to `results/decisions.jsonl`.
The main session executes the decision and reports it. Ask the owner only for what the director escalates
(paid services, spend over the cap, external sharing of protected docs, public release, licences,
irreversible deletion, the owner's own clicks such as Drive consent).

## Layout

- `src/arcana/` — pipeline code (OCR, RAG chunks, dataset builders, train, eval, publish)
- `scripts/` — Colab round scripts (`round*.sh`, `session_home.sh`, `launch_round.py`)
- `benchmarks/` — bench definitions; `results/` — leaderboard and reports
- `docs/training/` — playbook and research reports (sources cited there)
