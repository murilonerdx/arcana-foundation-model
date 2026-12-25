---
name: arcana-publish
description: Publish a finished ARCANA training/evaluation round - merge its measured numbers into results/leaderboard.json, regenerate benchmark charts and doc tables, commit and push to GitHub, update the Hugging Face org card and model cards (and private adapters on Colab). Use whenever a round ends (ROUND*_DONE in the Colab log), a new model is trained or evaluated, or the owner asks to update the benchmark, docs, GitHub or Hugging Face.
---

# ARCANA publish

One source of truth: `results/leaderboard.json` (aggregate measured numbers only). Everything public is generated
from it: `assets/charts/*.png`, the `AUTO` blocks in README / docs / `hf/org-card/README.md`, and HF model cards.

## Rules (owner's, non-negotiable)
- Measured numbers only. Never type a number into the leaderboard that is not in a report produced by
  `arcana.report collect` (or an earlier documented measurement). No estimates in charts or tables.
- Never commit data, document text, weights, tokens or rclone.conf. Docs and cards in English only.
- HF model repos stay PRIVATE (the uploader aborts otherwise). The org card Space has text and charts only.
- Never delete models, datasets, OCR or extracted text to make room (see memory protect-models-data).
- Heavy work (eval, training) runs on Colab only. Locally: git, small chart renders, text edits.

## Fully automatic path (Colab with secrets)
If the round was started with `%run /content/arcana/scripts/launch_round.py scripts/roundN.sh` and Colab Secrets
`HF_TOKEN` / `GH_TOKEN` exist, the round script ends with `arcana.report collect` + `scripts/publish.sh` by itself.
Check the log for `PUBLISH_DONE` (or `PUBLISH_FAILED`), then `git pull` locally. Nothing else to do.

## Manual path (no secrets on Colab, e.g. a round launched from the terminal)
1. On Colab (Terminal), collect the report if the round script did not:
   `cd /content/arcana && PYTHONPATH=src python3 -m arcana.report collect --eval-dir /content/eval_vN --round N --train cpt_vX=$N/08_TRAINING/<run>/result.json --out /content/eval_vN/report.json`
2. Print it compactly: `python3 -c "import json;print(json.dumps(json.load(open('/content/eval_vN/report.json'))))"`
   and copy the JSON exactly into `D:\astaron-nexus-ai\results\reports\roundN.json` (Write tool). Read it as
   numbers only; the report holds no text. If the terminal wraps, use zoom on the terminal or print in parts.
3. If the round added new models, add them to `results/leaderboard.json` → `models` first
   (label, kind base/cpt/sft, round, adapter path under 10_MODELS, hf_repo). Colors: base `#f47230`,
   CPT `#00b894`, SFT `#257de0`; set older versions of a family to the lighter step (`#66d4bd`, `#84b9f3`).
4. Locally: `HF_CARDS_ONLY=1 bash scripts/publish.sh results/reports/roundN.json`
   (merges, picks serving models by rule, renders charts, rewrites AUTO blocks, commits, pushes; HF step is skipped
   without a local HF_TOKEN).
5. Look at `assets/charts/arcana_benchmark.png` (Read tool) for label collisions before reporting.
6. Hugging Face from Colab (weights + cards), in a notebook cell:
   `!cd /content/arcana && git pull -q && python3 scripts/hf_upload.py` (needs the HF_TOKEN secret).
   Without the secret, tell the owner it is the one missing step (they create it; never ask for the token in chat).
7. Write the hand-written analysis (what changed, why, decision) into `docs/EVALUATION_REPORT.md` under a
   `## Round N` heading, outside the AUTO block, and commit.

## Market comparison check (required before publishing)
- Every round's report must include the market models of `scripts/bench_market.sh` on bench v2 (and Qwen3-14B /
  Mistral Small in research mode). Look for `*_bench_v2.json` of `qwen3_14b`, `qwen3_32b`, `llama31_8b`,
  `gemma3_12b`, `mistral_small_24b`, `phi4_14b` in the eval dir and `MARKET_DONE` / `MARKET_FAILED <label>` in the log.
- Missing ones: run `bash scripts/bench_market.sh /content/eval_vN` on Colab (skips the ones done) and collect again.
  A gated model (Llama, Gemma) failing with 401/403 means the owner must accept its license on the model page once:
  report that, do not retry in a loop.
- In the summary to the owner, state where ARCANA ranks against the market models, per benchmark and per tradition,
  with the numbers. Never claim "better than X" unless the measured numbers show it.

## Serving rule (applied by `arcana.report merge`)
- Research mode: lowest hallucination rate among judged ARCANA models (raw or + verifier) with correctness ≥ 3.5.
- Closed-book: best bench v2 mean among ARCANA models with violations ≤ base.
Report the decision with its numbers; if a new model is worse, say so and keep the old one.

## Files
`src/arcana/report.py` · `scripts/publish.sh` · `scripts/update_docs.py` · `scripts/hf_upload.py` ·
`scripts/launch_round.py` · `assets/charts/make_benchmark_chart.py` · `results/leaderboard.json`
