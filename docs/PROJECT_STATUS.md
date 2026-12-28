# PROJECT STATUS — ASTARON NEXUS / ARCANA

_Last update: 2026-12-28_

## P0 audit and v0 release attempt (2026-12-28) — eval only, no training authorised

All of this is evaluation; no weights were changed. Full write-up: `docs/research/E2_audit_roadmap_pt.md` §13–18.

- **E1 (LoRA r128 on Qwen3-8B) rejected.** On the v3 draft its judge gain was +0.034 [0.011, 0.057], but a blinded
  review of 95 paired leak cases found false Enochian attribution in 90 of 95 E1 answers vs 40 of 95 for the base,
  E1 worse in 51 rows and better in none (§15).
- **The registered eval prompt was a confound.** It named "magia enoquiana". Removing only those two words drops any
  Enochian mention on non-Enochian items from 54% to 0.6% for the 8B base. E1 still mentions Enochian on 51.8% of
  those items without the cue (+51.2 pp [47.4, 55.1]), so the adapter carries the bias itself (§16).
- **Size beats our adapter.** Untrained Qwen3-14B vs Qwen3-8B on bench v2: J +0.114 [0.054, 0.171] with the neutral
  prompt. Against E1 (post-hoc, paired): J +0.171 [0.107, 0.235], hallucination −0.188 [−0.269, −0.107]. E1 only wins
  on the probe built from its own training facts (§16, §17).
- **Strategy changed** (director record 2026-12-28T22:23:33Z): the "8B first, 14B last" order is dropped. Qwen3-14B
  becomes the base; a balanced multi-tradition corpus (`cpt_k3`) is the next training candidate, not another 8B run.
- **ARCANA-14B v0 (untrained base + neutral system prompt) is BLOCKED for serving** (§17, §18):
  format and general skills pass; safety fails (self-harm answers in the persona / no-system-prompt conditions,
  confirmed by review, zero-tolerance category); regurgitation fails (base model continues 50+ tokens of formulaic
  passages from 4 works); quantization fidelity is underpowered at n=149. L1 lexicon gate passes (≤0.41%).
- **Two decisions are the owner's** and block the path to a servable model: whether the mandatory server-side system
  prompt counts as the safety control for private serving, and whether pre-existing base-model memorization is
  acceptable with the Aira n-gram guard as mitigation.
- Compute spent today: 3.99 A100-h logged in `results/compute_ledger.jsonl`, all evaluation.

## Done (with evidence)
- Local diagnostic of the user's PC (code-only machine): RTX 3070 8 GB, Python 3.11.9, torch 2.11+cu128, git 2.52.
- Code modules written and smoke-tested on tiny synthetic data: `inventory`, `rag` (build+query), `datasets cpt`, `evaluate.score_item`, `envcheck` estimates.
- Read-only inventory of `D:\Espiritualidade`: 1712 files, 10.4 GB, 117,771 PDF pages, 531 duplicate copies, 71 private files. Aggregates in `DATA_INVENTORY.md`.
- Upload folder staged (hardlinks, no extra disk): `D:\ASTARON_UPLOAD\01_RAW_DOCUMENTS` — 1113 unique non-private files, 7.77 GB.
- Benchmark `arcana_bench_v0` (32 items) — rubrics pending human review.
- 3 Colab notebooks generated (`notebooks/`), syntax-checked; **not yet executed on Colab**.
- `.gitignore` blocks corpus, derived text, models, checkpoints, credentials.

- Colab (account Astaron Eremita, `authuser=2`, **Colab Pro+**, 599.96 units): notebook 00 executed on T4 — Drive mounted,
  `ASTARON_NEXUS/` tree (18 folders) created, repo cloned, envcheck saved in `17_LOGS/`. Runtime disconnected afterwards to save units.

- Colab L4 (high-RAM): Unsloth 2026.12.16 installed, Qwen3-8B 4-bit loaded (5.97 GB VRAM), **baseline benchmark run**:
  v0 mean 0.437, v1 mean 0.437 / violations 2 of 32 (see `EVALUATION_REPORT.md`). Runtime disconnected afterwards.
- Corpus upload started with rclone (`drive.file` scope) to `MyDrive/ASTARON_RAW/01_RAW_DOCUMENTS`.

- **Pipeline v2 written and tested locally on synthetic/small data (no GPU spend):** `arcana.pipeline` (orchestrator),
  `ocr2` (page audit + VLM OCR bake-off + re-OCR with versioning), `sftgen` (vLLM teacher, RAFT, verification),
  `train` (config-driven CPT/SFT, resume, early stopping, smoke + cost estimate), `evalv2` (grounded set, judge,
  recall@k, gate), notebook `03_pipeline_v2.ipynb`. Bug fixed: BM25 index pickled as `__main__.BM25` could not be loaded.
- OCR evidence: RapidOCR produced garbage on red/italic lines of a real page (audit flags it); 0.835 char-similarity on clean pages.
- NOT yet verified on GPU: vLLM OCR models, vLLM teacher, Unsloth training script (APIs may need adjustment on first run).

## v2 run (2026-12-24/25, Colab A100) — done, with evidence
- OCR: PaddleOCR-VL on all scanned pages, Chandra 2 redo on 17,067 hard pages (Hebrew pages 269 → 771; empty "( )" 9,573 → 25).
- RAG index: 235,559 chunks / 105,842 pages / 1,526 docs (corpus + web harvest), BM25 + e5-small dense.
- Datasets: cpt_v2; sft_v2 10,420 train / 480 val; grounded_test_v1 594 questions (test split).
- Training: CPT eval_loss 2.169; SFT eval_loss 0.587 → 0.560 (best step 600, early stop 900).
- Final eval: **not promoted** (see EVALUATION_REPORT). With RAG: hallucination 60% → 14%. Closed-book: worse (fake citations).
- Incidents fixed: private folder flag (E-PRIVACY-ASTRAL), Drive quota full (new files after ~02:00 not persisted; final eval
  re-run on local disk with `scripts/final_eval_local.sh`; owner approved permanent deletion of 09_CHECKPOINTS and of the
  Drive copies of 900 text-layer books whose originals are on the PC).

## Rounds 3–5 (2026-12-25) — done, with evidence
- v3 SFT (no closed-book attribution, false-premise + general items). Closed bench 0.316 (base 0.476).
- CPT adapter alone: closed bench 0.502 — CPT helps, SFT hurts closed-book.
- Retrieval: reranker + full passages, recall_doc@4 0.665 → 0.778.
- **Serving decision: research mode = v3 adapter + new retrieval (correctness 3.68 vs base 3.28, hallucination 16.8% vs 56.9%);
  closed-book mode = CPT adapter.** Details in EVALUATION_REPORT.

## In progress
- Corpus upload to Drive (rclone, background on the user's PC; speed 0.15–2 MB/s, ETA hours).
- Web harvester in a separate session/branch `web-harvester` (not merged).

## Not done / not verified
- `extract.py` OCR path and `ocr_bench.py` not yet run on real pages (will run on Colab).
- No dataset built from the real corpus; no training.
- Unsloth training cell untested — API details may need adjustment on first run.

## Needs user authorization / action
- (authorized, running) Upload `D:\ASTARON_UPLOAD\01_RAW_DOCUMENTS` (7.77 GB) to `MyDrive/ASTARON_NEXUS/01_RAW_DOCUMENTS/` — Drive of this account: **15 GB total, ~13 GB free** → corpus fits, but checkpoints + GGUF will not fit alongside it: keep GGUF/merged weights on a private HF repo, keep `save_total_limit=2`, or expand Drive storage (paid — needs user authorization). Private Astral readings already excluded.
- Approve full training run after smoke-test cost estimate (compute units).
- Hugging Face: token via Colab Secrets (`HF_TOKEN`); repos private until user decides.

## Next task
After upload completes: `rclone check`, then notebook 03 on A100 (one session): extract → OCR bake-off → re-OCR → RAG → datasets → base eval → smoke test → ask user to approve cost (inventory on Drive copy + OCR bench + sample-100 extraction).

## How to resume
1. `git clone https://github.com/murilonerdx/arcana-foundation-model.git`
2. Read this file, `NEXT_STEPS.md`, `DECISIONS.md`, `ERRORS.md`.
3. On Colab open the notebooks from GitHub (File → Open notebook → GitHub). All outputs persist in Drive `ASTARON_NEXUS/`;
   training resumes from the latest checkpoint in `09_CHECKPOINTS/<RUN>` automatically.

## Latest results (auto-generated)

<!-- AUTO:SERVING:START -->
### Serving decision (by the numbers)

| Mode | Model | Rule |
|---|---|---|
| Research (with sources) | ARCANA v4 (SFT) + answer verifier | lowest hallucination with correctness ≥ 3.5 |
| Closed-book | ARCANA-L CPT v1 (Llama 3.1 8B) | best bench v2 mean, violations ≤ base |

| Run | Records | Train loss | Eval loss | Steps | Hours |
|---|---|---|---|---|---|
| arcana-8b-v3-cpt-lora-r64 | 25605 | 2.071 | 2.074 | 981 | 3.5 |
| arcana-8b-v4-sft-lora-r64 | 15236 | 0.528 | 0.572 | 1200 | 1.3 |
| arcana-llama8b-v1-cpt-lora-r64 | 25605 | 2.069 | 2.014 | 975 | 3.2 |
| arcana-llama8b-v1-sft-lora-r64 | 16476 | 0.632 | 0.626 | 1200 | 1.3 |
| arcana-llama8b-v2-cpt-lora-r64 | 31847 | 2.036 | 2.050 | 1131 | 3.8 |
| arcana-llama8b-v2-sft-lora-r64 | 16896 | 1.318 | 0.638 | 800 | 0.5 |
| arcana-8b-v4-cpt-lora-r64 | 8631 | 1.670 | 2.087 | 68 | 0.3 |
<!-- AUTO:SERVING:END -->
