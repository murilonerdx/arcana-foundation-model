# 06 — Efficient, reproducible training infrastructure

Status: standard (proposed 2026-12-27). Applies to every ARCANA training run (Qwen3-8B now, Qwen3-14B later,
LoRA/QLoRA specialists) on Google Colab Pro+.
Companion code today: `src/arcana/train.py`, `scripts/round*.sh`, `scripts/launch_round.py`,
`scripts/session_home.sh`, `configs/train_*.json`.

Rule of this document: every external claim has a numbered reference in §11 that was read for this document.
Numbers marked **measured** come from our own `results/leaderboard.json`. Anything else is labelled
**estimate** or **unverified**.

---

## 1. Where we stand (audit of the current pipeline)

What already works and stays:

| Area | Current behaviour (code) | Verdict |
|---|---|---|
| Method | LoRA bf16 r64, all linear layers, Unsloth `use_gradient_checkpointing="unsloth"`, `optim="adamw_8bit"`, seed 3407 (`train.py` DEFAULTS) | keep |
| Packing | `packing=True` for CPT only; SFT unpacked + `train_on_responses_only` | keep (see §3.3) |
| Resume | resumes from the newest *complete* local checkpoint; incomplete ones moved aside, never deleted | keep the logic |
| Result record | `result.json`: runtime, s/step, approx tokens/s, peak VRAM, eval loss/ppl, dataset manifest | keep, extend |
| Preflight | per-round shell loops (`[ -s "$f" ] || exit 5`, Drive free MB, local disk) | generalise |
| Backups | final adapter pushed to a **private** HF repo, asserted private | keep |

Gaps that cost money or reproducibility:

1. **Checkpoints live on `/content/ckpt` (VM local disk).** A Colab disconnect deletes the VM, so `resume` only
   survives a *Python* crash, not a lost runtime. A 3.5 h CPT that dies at 3 h is paid twice.
2. **Token-count proxy is wrong.** `train.estimate` uses `chars / 3.6`. Measured on our packed CPT runs:
   **2.84–3.08 characters per trained token** (table §2.6). The proxy under-counts tokens by 15–27 %, so every
   budget so far was optimistic by the same margin.
3. **No A100/H100 compute-unit rate recorded.** Only the T4 rate (~1.32 units/h) is in `GPU_BENCHMARKS.md`.
   Projections in `SPECIALISTS_AND_14B.md` (~7–8 A100 h ≈ 95–105 units) imply ~13 units/h; this was never
   measured and contradicts third-party reports of ~5.4 units/h for A100-40GB [R14]. Must be read from the Colab
   UI at each session start and logged.
4. **Data is referenced by Drive path, not by version.** `dataset: $ROOT/07_DATASETS/cpt_k1` can change under the
   same name. The manifest hash in `result.json` helps after the fact but nothing pins inputs before launch.
5. **`report_to="none"`.** Metrics go to `metrics.jsonl` on Drive only; no live curve outside the notebook, no
   cross-run comparison.
6. **Config is JSON with silent defaults** (`DEFAULTS` merged in code). The effective config is saved as
   `config.json`, but the launch file does not show every hyperparameter, the base-model revision, the
   library versions or the data revision.
7. **Budget gate is advisory.** The estimate exists (`--estimate`) but no script refuses to start when it is
   missing or over the cap (~14 A100 h per the owner's delegation).

---

## 2. Findings from primary sources

### 2.1 Parameter-efficient methods

- **QLoRA** — Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs* [R1]. Back-propagates through a
  frozen 4-bit (NF4) base into LoRA adapters; adds double quantization and *paged optimizers* "to manage memory
  spikes"; fine-tunes a 65B model on one 48 GB GPU while aiming to preserve 16-bit fine-tuning quality.
  *ARCANA use:* 8B fits in bf16 LoRA on A100 (measured, no need for 4-bit). QLoRA is the fallback for 14B on an
  A100-40GB and for running on L4. 4-bit adds dequantization cost per step, so bf16 LoRA is preferred whenever
  it fits.
- **rsLoRA** — Kalajdzievski, *A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA* [R3]. Standard LoRA
  divides the adapter by the rank, which slows learning at high ranks. The paper proves the divisor should be
  √rank. PEFT implements it as `use_rslora=True` → scaling `lora_alpha/math.sqrt(r)` instead of `lora_alpha/r`
  [R7]. Unsloth's guide also recommends it for stability at higher ranks [R8].
  *ARCANA use:* we train at r=64 with alpha=64 (scale 1.0). Under rsLoRA the same alpha gives scale 8. That is a
  different effective learning rate, so it is an **ablation**, never a silent default change.
- **LoRA+** — Hayou, Ghosh, Yu, *LoRA+: Efficient Low Rank Adaptation of Large Models* [R2]. Different learning
  rates for A and B (B higher). Reports 1–2 % better results and up to ~2× faster fine-tuning at the same compute.
  PEFT: `peft.optimizers.create_loraplus_optimizer(..., loraplus_lr_ratio=16)` (example value), usable with a
  bitsandbytes 8-bit Adam [R7].
- **DoRA** — Liu et al., *DoRA: Weight-Decomposed Low-Rank Adaptation* (ICML 2024 oral) [R4]. Splits each weight
  into magnitude and direction, with LoRA on the direction. Consistently beats LoRA in their tests and adds no
  inference overhead *after merging*. PEFT warns that DoRA "introduces a bigger overhead than pure LoRA" during
  training and does not support mixed-adapter batches [R7]. *ARCANA use:* it costs more per step, so only as a
  measured ablation on a small run.
- **Initialisations** (PEFT `init_lora_weights`): `"pissa"` / `"pissa_niter_16"` (converges faster, reduces
  quantization error vs QLoRA), `"olora"`, `"eva"` (data-driven, SVD of activations) [R7]. Not tested by us; keep
  the default until an ablation shows a gain on the closed-book bench.
- **Unsloth defaults** [R8]: rank 16–32 (we use 64 for knowledge absorption), alpha = r or 2r, dropout 0, LR
  2e-4 for LoRA, 1–3 epochs, all of q,k,v,o,gate,up,down, effective batch = batch × grad_acc (their gradient-
  accumulation fix makes the two interchangeable), and train loss < 0.2 as an overfitting signal.
- **Full fine-tuning**: Unsloth supports it (`full_finetuning=True`) but says it "require[s] significantly more
  resources" and is "usually unnecessary" [R9]. Our D-004 estimate (~66 GB with 8-bit Adam for 8B) still holds.
  Not on Colab single GPU.

### 2.2 Memory and speed

- **FlashAttention-2** — Tri Dao [R5]: ~2× over FlashAttention v1, 50–73 % of A100 peak FLOPs, up to 225 TFLOPs/s
  per A100 in GPT training. Unsloth ships its own kernels. Our job is only to confirm the attention backend in the
  run log and not to fall back to eager attention.
- **Unsloth gradient checkpointing** offloads activations to CPU RAM. The April 2024 version cost 1–3 % time; the
  CUDA-streams rewrite costs "at most 0.1 %" [R10]. `unsloth_tiled_mlp=True` cuts peak VRAM ~40 % for ~1.3× step
  time [R10]. That is only worth it when context length, not throughput, is the constraint.
- **8-bit optimizers** — Dettmers et al., *8-bit Optimizers via Block-wise Quantization* (ICLR 2022) [R6]. Match
  32-bit Adam results without changing hyperparameters, using a fraction of the memory. *ARCANA note:* with LoRA
  the optimizer state only covers the adapter (~175 M params at r64 on 8B, **estimate**), so the 8-bit win is
  small (hundreds of MB). Keep `adamw_8bit` because it is free; paged variants matter only for QLoRA on tight GPUs.

### 2.3 Sequence packing and attention masks

- TRL `SFTConfig` [R11]: `packing` (fills `max_length` blocks), `packing_strategy` = `"bfd"` (best-fit decreasing,
  **truncates overflow**, default), `"bfd_split"` (splits overflow instead of dropping it) or `"wrapped"` (cuts
  mid-sequence). `padding_free=True` flattens the batch without padding and "is only supported with the
  FlashAttention 2 or 3". `assistant_only_loss=True` requires `{% generation %}` markers in the chat template,
  which TRL patches automatically for Qwen3. `completion_only_loss` defaults to on for prompt/completion data.
- HF blog *Improving Hugging Face Training Efficiency Through Packing with Flash Attention 2* (2024-08-21) [R12]:
  passing `position_ids` to FA2 (`flash_attn_varlen_func`) keeps packed examples from attending to each other.
  Up to ~2× throughput and −20 % peak memory on FLAN, same validation loss as padded training. Requires
  `attn_implementation="flash_attention_2"`. A comment on the post points out this isolates positions; whether it
  isolates attention depends on the kernel path. **Verify in a smoke test, never assume.**
- *ARCANA consequences:*
  - **CPT** (raw book pages): cross-document attention inside a packed block is the normal pretraining setup, so
    packing on.
  - **SFT** (Q/A): contamination between unrelated answers is a real risk. SFT packing is allowed only with
    `padding_free` + FA2 and a passing mask test (§5.4).
  - **Strategy:** `bfd` silently truncates long pages. For CPT use `bfd_split` (or pre-chunk to ≤ `max_seq`) so
    no knowledge is dropped. Log `dropped_tokens` (§6).

### 2.4 Checkpoint / resume on preemption

- Transformers `TrainingArguments` [R13]:
  - `hub_strategy="checkpoint"`: like `"every_save"`, plus the latest checkpoint is pushed to a `last-checkpoint`
    subfolder "for easy resuming". `"every_save"` pushes asynchronously so training is not blocked.
  - `hub_private_repo`: the repo is public unless the org default is private, and this is ignored if the repo
    already exists. **Create the repo private ourselves first and assert it.**
  - `save_only_model=True` "prevents resuming training from the checkpoint". Never use it for resumable runs.
  - `Trainer.train(resume_from_checkpoint=...)` restores model, optimizer and scheduler state.
- `huggingface_hub` upload guide [R15]: with `hf_xet` (default), `upload_folder` is **resumable** (re-run skips
  committed files) and chunk-deduplicated. `run_as_future=True` gives non-blocking, ordered background uploads.
  `CommitScheduler` pushes a folder every N minutes (≥ 5 recommended), and as a context manager it does a final
  push on exit.
- Colab FAQ [R16]: Pro+ "supports continuous code execution for up to 24 hours if you have sufficient compute
  units". VMs have "a maximum lifetime", limits "can vary over time", and running out of units causes "backend
  termination". **Plan every run to survive a lost VM.**

### 2.5 Tracking, seeds, versioning

- **Trackio** [R17]: free, local-first, `wandb`-API-compatible (`import trackio as wandb`), optional sync to a HF
  Space, logs persisted to a HF Bucket. Transformers supports `report_to="trackio"` with `project`,
  `trackio_space_id`, `trackio_bucket_id` [R13]. No account beyond HF, which we already use. W&B and MLflow are
  also listed in `report_to` [R13]; we did not evaluate W&B's free-tier terms for this document.
- **Determinism** — PyTorch *Reproducibility* note [R18]: "Completely reproducible results are not guaranteed
  across PyTorch releases, individual commits, or different platforms". `torch.use_deterministic_algorithms()` and
  `cudnn.benchmark=False` trade speed for determinism. Transformers: `seed`, a separate `data_seed` for sampling,
  and `full_determinism` (calls `enable_full_determinism`), which "will negatively impact the performance, so only
  use it for debugging" [R13][R19].
  *ARCANA policy:* seeded and version-pinned (statistically reproducible), not bit-exact. Bit-exact only for
  debugging.
- **Hub versioning**: every repo is git. Pin `revision=<commit sha>` for base model and datasets. `upload_folder`
  returns a commit; record its sha [R15].

### 2.6 Throughput: what we measured

All on Colab A100, LoRA bf16 r64, batch 4 × grad_acc 4 × max_seq 4096 = 65,536 tokens/step, packed. Runtime
includes periodic eval. Source: `results/leaderboard.json`.

| Run | Model | Steps | Runtime s | s/step | Tokens trained | **tokens/s** | chars / trained token |
|---|---|---|---|---|---|---|---|
| cpt_v3 | Qwen3-8B | 981 | 12,428.8 | 12.67 | 64.3 M | **5,173** | 2.84 |
| llama_cpt_v1 | Llama-3.1-8B | 975 | 11,483.3 | 11.78 | 63.9 M | **5,564** | 2.86 |
| llama_cpt_v2 | Llama-3.1-8B | 1,131 | 13,584.8 | 12.01 | 74.1 M | **5,456** | 3.08 |
| sft_v4 (unpacked) | Qwen3-8B | 1,200 | 4,719.6 | 3.93 | — | n/a | — |
| llama_sft_v2 (unpacked) | Llama-3.1-8B | 800 | 1,755.1 | 2.19 | — | n/a | — |

Planning constant for 8B packed LoRA r64 on A100: **≈ 5,200 tokens/s (≈ 18.7 M tokens/h)**. The A100 variant
(40/80 GB) was not recorded; from now on `result.json` must carry it. 14B: **estimate** ×1.8 time per token
(project projection, unmeasured) → ~2,900 tokens/s. H100: unmeasured; take a 20-step smoke test before
budgeting.

---

## 3. ARCANA standard — run configuration

### 3.1 One YAML file per run, no hidden defaults

Location: `configs/runs/<run_id>.yaml`. The loader (`arcana.train`) must:

- reject unknown keys;
- write the fully resolved config (after `$ROOT` expansion) to the run's HF checkpoint repo as
  `run_config.resolved.yaml`;
- fail if any field marked *required* is missing.

Existing `configs/train_*.json` remain loadable for history, but new runs use YAML.

```yaml
# configs/runs/arcana-qwen3-8b-cpt-k2-r64-s3407.yaml
schema_version: 1
run_id: arcana-qwen3-8b-cpt-k2-r64-s3407        # = naming rule §3.2, must match filename
round: 10
purpose: "CPT on cpt_k2 (augmented facts) continuing v4; closed-book recall"   # one line, required
parent_run: arcana-qwen3-8b-cpt-k1-r64-s3407    # adapter we continue from, or null

model:
  base_repo: unsloth/Qwen3-8B
  base_revision: <commit-sha>                    # required: never "main"
  init_adapter_repo: arcana-foundation/arcana-8b-v4-cpt-lora   # or null
  init_adapter_revision: <commit-sha>
  load_in_4bit: false                            # true only = QLoRA (14B on A100-40GB, L4)
  attn_implementation: flash_attention_2         # logged; run fails if it falls back to eager
  max_seq: 4096

adapter:
  type: lora                                     # lora | dora | full (full = forbidden on Colab)
  r: 64
  alpha: 64
  dropout: 0.0
  use_rslora: false                              # ablation only (changes effective LR)
  init_lora_weights: true                        # true | pissa_niter_16 | eva  (ablation only)
  target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]
  train_embeddings: false

data:
  stage: cpt                                     # cpt | sft
  train_repo: arcana-foundation/magia-dataset-cpt-k2   # private HF dataset
  train_revision: <commit-sha>                   # required
  train_split: train
  val_split: val
  max_eval_records: 400
  text_field: text                               # cpt: text; sft: messages
  expected_train_tokens: 41_850_000              # from manifest (real tokenizer count), checked at preflight
  packing: true
  packing_strategy: bfd_split                    # bfd truncates; bfd_split keeps all tokens
  padding_free: false                            # sft packing requires true + FA2 + mask test
  loss_on: all                                   # all (cpt) | assistant (sft)

optim:
  optimizer: adamw_8bit
  lr: 5.0e-5
  lr_scheduler: linear                           # linear | cosine
  warmup_ratio: 0.03
  weight_decay: 0.01
  max_grad_norm: 1.0
  loraplus_lr_ratio: null                        # e.g. 16 for a LoRA+ ablation
  per_device_batch: 4
  grad_acc: 4                                    # tokens/step = 4*4*4096 = 65,536
  epochs: 2
  max_steps: -1

eval:
  eval_steps: 100
  early_stopping_patience: 3
  metric: eval_loss
  gate:                                          # decided before the run, never after
    bench: benchmarks/arcana_bench_v2.jsonl
    must_beat: {cpt_v4: 0.600, llama_cpt_v1: 0.666}

checkpoint:
  save_steps: 100                                # ≈ 21 min at 12.7 s/step; keep save interval 15–30 min
  save_total_limit: 2                            # local disk
  hub_repo: arcana-foundation/ckpt-arcana-qwen3-8b-cpt-k2-r64-s3407   # private, created + asserted at preflight
  hub_strategy: checkpoint                       # pushes last-checkpoint/ for resume
  local_dir: /content/ckpt/${run_id}             # VM disk; NOT Drive

repro:
  seed: 3407
  data_seed: 3407
  full_determinism: false                        # true only for debugging (slow)

tracking:
  report_to: [trackio]
  project: arcana
  trackio_space_id: null                         # null = local + files pushed with checkpoints

budget:
  gpu_expected: A100                             # A100 | H100 | L4
  units_per_hour: null                           # REQUIRED at launch: read from Colab UI, no default
  max_gpu_hours: 6.0                             # this run; session cap ~14 A100 h (owner delegation)
  throughput_tokens_per_s: 5200                  # measured constant (§2.6) or smoke-test value

outputs:
  adapter_repo: arcana-foundation/arcana-8b-v5-cpt-lora   # private, final delivered adapter
  report_path: results/runs/${run_id}/report.md
```

### 3.2 Run naming

`arcana-<base>-<stage>-<data>-<adapter><r>-s<seed>[-<ablation>]`, lower case, ASCII, ≤ 80 chars.

- `base`: `qwen3-8b`, `qwen3-14b`, `llama31-8b`
- `stage`: `cpt` | `sft` | `dpo`
- `data`: dataset short name with version (`k2`, `v4`)
- `adapter`: `r64`, `qr64` (QLoRA), `dr64` (DoRA)
- ablation suffix: `-rslora`, `-loraplus16`, `-pissa`

Examples: `arcana-qwen3-8b-cpt-k2-r64-s3407`, `arcana-qwen3-14b-cpt-k2-qr64-s3407`,
`arcana-qwen3-8b-cpt-k2-r64-s3407-rslora`.

The run id is used verbatim for the config filename, checkpoint repo (`ckpt-<run_id>`), trackio run name and
report folder. Public model names (ARCANA-8B-vN, AIRA) are assigned only at promotion, never during training.

### 3.3 Efficiency defaults (change only via a measured ablation)

| Setting | Default | Why |
|---|---|---|
| 8B method | bf16 LoRA r64, all linear | fits A100, no dequant cost [R1][R8] |
| 14B method | bf16 LoRA on A100-80GB / H100; QLoRA on A100-40GB | memory [R1] |
| Gradient checkpointing | `"unsloth"` | ≤ 0.1 % overhead, offloads activations [R10] |
| Optimizer | `adamw_8bit` | free; small gain under LoRA [R6] |
| Attention | FA2 or Unsloth kernel, asserted | [R5] |
| CPT packing | on, `bfd_split` | no truncated knowledge [R11] |
| SFT packing | off unless `padding_free` + FA2 + mask test | contamination [R11][R12] |
| Tokens/step | 65,536 (4 × 4 × 4096) | keeps comparability with rounds 2–9 |
| Ablations allowed | rsLoRA, LoRA+, DoRA, PiSSA | one variable per run, ≤ 10 % of budget, short runs |

---

## 4. Data and model versioning

1. **Datasets live on HF private dataset repos**, not only on Drive (Drive is 15 GB and fills silently). Every
   dataset build pushes `train.jsonl`, `val.jsonl` and `manifest.json` in one commit.
2. `manifest.json` must contain: builder module + git sha of this repo, inputs with their revisions, record
   counts, **real token counts** with the base tokenizer (`train_tokens`, `val_tokens`; not chars/3.6), sha256 of
   each file, dedup/filter stats, creation time.
3. Runs pin `train_revision` / `base_revision` / `init_adapter_revision` to commit shas. `main` is rejected.
4. Final adapters are pushed to `arcana-foundation/<name>` private. The repo commit sha goes into the leaderboard
   entry. Nothing is ever deleted (owner rule). Superseded repos are only marked in the model card.
5. Library versions (`torch`, `transformers`, `trl`, `peft`, `unsloth`, `bitsandbytes`, `vllm`, CUDA driver)
   are written to `env.json` in the checkpoint repo at step 0.

---

## 5. Automatic preflight (`python -m arcana.preflight --config <yaml>`)

Runs on the Colab VM before any GPU work. It is cheap (CPU, < 2 min) and **every failure exits non-zero with a
single marker line**, so the round script stops before spending GPU time.

| # | Check | Fail marker / exit |
|---|---|---|
| 1 | YAML valid, no unknown keys, all required fields, `run_id` = filename = naming rule | `PREFLIGHT_CONFIG` / 10 |
| 2 | Secrets: `HF_TOKEN` present with write access (`whoami`) | `PREFLIGHT_TOKEN` / 11 |
| 3 | Base model, init adapter and dataset revisions resolve on the Hub (`model_info` / `dataset_info` at sha) | `PREFLIGHT_MISSING <repo@rev>` / 12 |
| 4 | Dataset manifest present, `train_tokens` within ±2 % of `expected_train_tokens` | `PREFLIGHT_DATA_DRIFT` / 13 |
| 5 | Every other input the round reads exists and is non-empty (bench file, caches, chunks) | `PREFLIGHT_MISSING <path>` / 12 |
| 6 | GPU type and VRAM (`nvidia-smi`) match `budget.gpu_expected`; VRAM ≥ estimate (§6.3) / 0.92 | `PREFLIGHT_GPU <name> <GB>` / 14 |
| 7 | Local disk free ≥ 3 × checkpoint size + model cache (~40 GB for 8B, ~70 GB for 14B, **estimate**) | `PREFLIGHT_DISK` / 15 |
| 8 | Drive free ≥ 300 MB if anything writes to Drive; nothing large is written to Drive | `DRIVE_FULL` / 3 |
| 9 | Checkpoint repo: create if absent (`private=True`), then **assert `private`**; if `last-checkpoint/` exists, report `RESUME_FROM <step>` | `PREFLIGHT_PRIVACY` / 16 |
| 10 | Output adapter repo exists or is creatable and private | `PREFLIGHT_PRIVACY` / 16 |
| 11 | Budget estimate (§6) present, `units_per_hour` provided, hours ≤ `max_gpu_hours`, session total ≤ cap | `BUDGET_BLOCK <h> <units>` / 17 |
| 12 | Gate defined in config (bench + thresholds) before training | `PREFLIGHT_NO_GATE` / 18 |
| 13 | (SFT with packing only) mask test: two packed examples, tokens of B must get identical logits with and without A in front | `PREFLIGHT_MASK_LEAK` / 19 |

Success prints `PREFLIGHT_OK run=<id> gpu=<name> est_h=<h> est_units=<u> resume=<step|none>`.

`scripts/round*.sh` keep their existing per-round checks, but call this first.

---

## 6. Budget estimator (mandatory before any launch)

`python -m arcana.budget --config <yaml> [--smoke result.json]` → prints and writes `budget.json` to the
checkpoint repo. Preflight check 11 refuses to start without it.

### 6.1 Formula

```
train_tokens     = manifest.train_tokens                      # real tokenizer count, NOT chars/3.6
tokens_per_step  = per_device_batch × grad_acc × max_seq      # packed; 65,536 for our 8B configs
steps            = ceil(train_tokens × epochs / tokens_per_step)
train_hours      = steps × tokens_per_step / throughput_tokens_per_s / 3600
eval_hours       = (steps / eval_steps) × eval_cost_s / 3600  # eval_cost from last run, else 60 s
ckpt_hours       = (steps / save_steps) × upload_block_s / 3600  # ~0 when async; 30 s default
overhead_hours   = setup (pip + model download ≈ 0.25 h) + teacher/data gen (if any, own estimate)
                 + bench (≈ 0.25–0.5 h for bench_v2 on vLLM, from last round)
gpu_hours        = (train_hours + eval_hours + ckpt_hours) × 1.10 + overhead_hours   # 10 % contingency
units            = gpu_hours × units_per_hour                  # rate read from Colab UI this session
```

Unpacked SFT: do not use tokens/s. Use measured s/step from a 20-step smoke test on the same data
(`--smoke 20`) × steps.

### 6.2 Throughput source, in priority order

1. A 20-step smoke test of this exact config on this GPU in this session (costs ~5 min; mandatory for any new
   base model, GPU type, `max_seq`, QLoRA, DoRA or 14B).
2. The measured constant for the same model/GPU/settings (§2.6: 5,200 tokens/s, 8B A100 packed LoRA r64).
3. Never a guess. If neither exists, the estimator refuses.

### 6.3 Memory estimate (reused from `PROJECT_MAP.md` §3.1)

LoRA bf16 ≈ `2.0·P + 1.5 GB + activations`; QLoRA ≈ `0.55·P + …`. "Fits" = estimate < 92 % of VRAM. The
measured `peak_vram_gb` of the smoke test replaces the estimate.

### 6.4 Worked example (round 9 config, corrected token count)

cpt_k1-sized set of ~118 M characters (**illustrative**): tokens ≈ 118 M / 2.9 ≈ 40.7 M (old proxy said 32.8 M)
→ ×2 epochs / 65,536 = 1,242 steps → 1,242 × 65,536 / 5,200 / 3600 = **4.35 h** train, +10 % → 4.8 h,
+0.75 h overhead → **≈ 5.5 A100 h**. With `units_per_hour` read from Colab (e.g. if the UI shows 5.4 → 30 units;
if it shows 13 → 72 units). The old chars/3.6 proxy would have said ~4.6 h: ~16 % short.

### 6.5 Session ledger

`results/compute_ledger.jsonl`, one line per session: date, GPU, units/h shown, units before/after (from the UI),
runs executed, GPU-hours estimated vs actual. Estimator error > 20 % → update the constants in §2.6 the same day.

---

## 7. Checkpointing to HF (not Drive) and resume

### 7.1 Protocol

1. Preflight creates `arcana-foundation/ckpt-<run_id>` **private** and asserts it (TrainingArguments'
   `hub_private_repo` is ignored for existing repos [R13]).
2. Trainer saves to local `/content/ckpt/<run_id>` every `save_steps` (15–30 min of wall time) with full
   optimizer/scheduler/RNG state. `save_only_model` stays `False` [R13].
3. Push: either `push_to_hub=True, hub_strategy="checkpoint", hub_model_id=<ckpt repo>` [R13], or our own
   `on_save` callback doing `HfApi.upload_folder(..., path_in_repo="last-checkpoint", run_as_future=True)` [R15].
   The callback route is preferred because it also pushes `metrics.jsonl`, `env.json`, `budget.json`,
   `run_config.resolved.yaml`, and it checks that the previous future finished before queueing the next (no
   upload pile-up).
4. A checkpoint counts as pushed only when the commit contains `trainer_state.json` **and**
   `adapter_model.safetensors`. The callback logs `CKPT_PUSHED step=<n> sha=<commit>`.
5. Resume at start (before training): if the local dir has no complete checkpoint, `snapshot_download(ckpt_repo,
   allow_patterns="last-checkpoint/*")`, verify `trainer_state.json`, then `trainer.train(resume_from_checkpoint=
   <dir>)`. The existing "move incomplete aside, never delete" logic stays.
6. The data order must be identical on resume: same `seed`/`data_seed`, same dataset revision (pinned), same
   packing. Preflight check 4 guarantees the data side.
7. End of run: delivered adapter (best or last by eval_loss, as today) → `outputs.adapter_repo` (private,
   asserted). The checkpoint repo is **kept** (owner rule: never delete models); squashing its history needs the
   owner's OK.

### 7.2 Sizes and cost (**estimate**, to be measured on the first run)

Qwen3-8B LoRA r64 on 7 projections × 36 layers ≈ 175 M adapter params → ~0.35 GB in bf16, ~0.7 GB in fp32, plus
8-bit Adam state. A resumable checkpoint is ≈ 1–1.5 GB. At one push every ~20 min that is ~3–4.5 GB/h of
upload, async. Hub storage of the checkpoint repo grows per push (git history). Monitor it in the post-run
report and ask the owner before cleaning.

### 7.3 What may still go on Drive

Small files only: logs, `result.json`, reports (< 50 MB per run). No checkpoints, no merged models, no datasets
over 500 MB (they go to HF). Drive free space stays checked by preflight.

---

## 8. Logging and metrics

### 8.1 During training (every `logging_steps=5`)

`loss`, `grad_norm`, `learning_rate`, `epoch`, `num_tokens` (TRL logs this [R11]), tokens/s (rolling),
`mean_token_accuracy` (SFT), GPU memory allocated/peak, wall time. Every eval: `eval_loss`, perplexity,
early-stopping counter. Every save: `CKPT_PUSHED`.

Sinks:
- `metrics.jsonl`: local file pushed with each checkpoint. This is the source of truth.
- `report_to=["trackio"]` (free, local-first, `wandb`-compatible [R17]). Optional private HF Space for live
  curves.

### 8.2 Run log markers (grep-able, used by `arcana-publisher`)

`PREFLIGHT_OK`, `BUDGET_OK est_h=.. units=..`, `RESUME_FROM <step>|none`, `CKPT_PUSHED step= sha=`,
`EARLY_STOP step=`, `TRAIN_DONE`, `BACKUP_OK <repo>`, `BENCH <label> <score>`, `GATE_PASS|GATE_FAIL`,
`ROUND<n>_DONE`.

### 8.3 `result.json` additions

`gpu` (with VRAM), `units_per_hour`, `budget_estimate_h`, `actual_gpu_h`, `train_tokens` (real),
`dropped_tokens` (packing truncation), `tokens_per_s` (measured from `num_tokens`, not assumed full packing),
`resume_count`, `base_revision`, `dataset_revision`, `adapter_repo@sha`, `ckpt_repo`, `env` (versions), `seed`,
`data_seed`.

### 8.4 Reproducibility policy

Seeds (`seed`, `data_seed`) plus pinned revisions plus `env.json` = a rerun gives the same curve within noise. We
do **not** promise bit-exact results (PyTorch does not guarantee them across releases or platforms [R18]).
`full_determinism=true` only when debugging a divergence [R13]. Any benchmark claim of "A beats B" with a delta
under the bench noise band (to be measured: 2 seeds of one config, once) must say "within noise".

---

## 9. Post-run report template

Saved to `results/runs/<run_id>/report.md` and summarised into `docs/TRAINING_HISTORY.md` + the leaderboard by
`arcana-publisher`.

```markdown
# <run_id> — round <n>

**Purpose (from config):** <one line>
**Verdict:** PROMOTED | KEPT AS CANDIDATE | REJECTED  — gate: <bench> <score> vs <thresholds>

## Identity
| field | value |
|---|---|
| base | <repo>@<sha> |
| init adapter | <repo>@<sha> or none |
| dataset | <repo>@<sha> — train_tokens <n>, val records <n>, dropped_tokens <n> |
| config | configs/runs/<run_id>.yaml @ git <sha> |
| env | torch / transformers / trl / peft / unsloth / bnb / vllm versions |
| seed / data_seed | 3407 / 3407 |
| delivered adapter | <repo>@<sha> (best step <n> | last) |
| checkpoint repo | <repo> (size <GB>) |

## Cost
| | estimated | actual | error |
|---|---|---|---|
| GPU | <A100-80GB> | <nvidia-smi name> | |
| GPU hours | <h> | <h> | <±%> |
| compute units (rate <u/h> from Colab UI) | <u> | <u (UI before-after)> | <±%> |
| resumes after disconnect | — | <n> (lost <min>) | |

## Training
steps <n> / planned <n>; tokens/s <n>; s/step <n>; peak VRAM <GB>;
train loss <x>; eval loss <x> (ppl <x>); early stop <yes at step n | no>;
curve: <link to trackio / metrics.jsonl>; anomalies: <grad-norm spikes, NaN, loss < 0.2 overfit signal>

## Evaluation (closed-book is the goal metric)
| model | bench_v2 | Δ vs parent | Δ vs best | notes |
|---|---|---|---|---|

Per-subject regressions > 5 pts: <list>. Samples: 3 good, 3 bad answers (ids).

## What we learned
- <finding with numbers>
- <what changes in the next config, and why>

## Follow-ups
- [ ] constants updated in 06-infra §2.6 if estimator error > 20 %
- [ ] leaderboard + HF card updated (arcana-publisher)
```

---

## 10. Implementation backlog (not done in this change)

| # | Item | Files |
|---|---|---|
| 1 | YAML loader with strict schema, resolved-config dump | `src/arcana/train.py` (or `runconfig.py`), `configs/runs/` |
| 2 | `arcana.preflight` (checks §5) and call it from every round script | new `src/arcana/preflight.py`, `scripts/round*.sh`, `session_home.sh` |
| 3 | `arcana.budget` replacing `train.estimate` (real tokens, measured constants, refusal) | `src/arcana/train.py` → `budget.py` |
| 4 | HF checkpoint callback + resume-from-Hub | `src/arcana/train.py` |
| 5 | Real token counts in dataset manifests; datasets pushed to private HF repos with sha | `augcpt.py`, `datasets.py`, `conhecimento.py` |
| 6 | `report_to=trackio`, extra `result.json` fields | `src/arcana/train.py` |
| 7 | `bfd_split` for CPT packing, `dropped_tokens` | `src/arcana/train.py` |
| 8 | Record the A100/H100 units/h in `GPU_BENCHMARKS.md` + `results/compute_ledger.jsonl` | docs, `launch_round.py` (prompt/arg) |
| 9 | One-off noise-band measurement: same config, 2 seeds, small run | owner budget approval |

---

## 11. References (all read for this document, 2026-12-27)

- [R1] Tim Dettmers, Artidoro Pagnoni, Ari Holtzman, Luke Zettlemoyer. *QLoRA: Efficient Finetuning of Quantized
  LLMs.* arXiv:2305.14314. https://arxiv.org/abs/2305.14314
- [R2] Soufiane Hayou, Nikhil Ghosh, Bin Yu. *LoRA+: Efficient Low Rank Adaptation of Large Models.*
  arXiv:2402.12354. https://arxiv.org/abs/2402.12354
- [R3] Damjan Kalajdzievski. *A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA.* arXiv:2312.03732.
  https://arxiv.org/abs/2312.03732
- [R4] Shih-Yang Liu et al. *DoRA: Weight-Decomposed Low-Rank Adaptation.* arXiv:2402.09353 (ICML 2024).
  https://arxiv.org/abs/2402.09353
- [R5] Tri Dao. *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning.*
  arXiv:2307.08691. https://arxiv.org/abs/2307.08691
- [R6] Tim Dettmers, Mike Lewis, Sam Shleifer, Luke Zettlemoyer. *8-bit Optimizers via Block-wise
  Quantization.* arXiv:2110.02861 (ICLR 2022). https://arxiv.org/abs/2110.02861
- [R7] Hugging Face PEFT docs. *LoRA* (developer guide: `use_rslora`, `use_dora`, LoRA+, `init_lora_weights`,
  `all-linear`). https://huggingface.co/docs/peft/developer_guides/lora
- [R8] Unsloth docs. *LoRA fine-tuning Hyperparameters Guide.*
  https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide
- [R9] Unsloth docs. *Fine-tuning LLMs Guide* (FFT statement, as surfaced by search; LoRA/QLoRA first).
  https://unsloth.ai/docs/get-started/fine-tuning-llms-guide (and TRL *Unsloth Integration*,
  https://huggingface.co/docs/trl/en/unsloth_integration, for `full_finetuning=True`). *Read via search
  excerpts only.*
- [R10] Unsloth docs. *500K Context Length Fine-tuning* (gradient-checkpointing offload ≤ 0.1 % overhead,
  tiled MLP). https://unsloth.ai/docs/blog/500k-context-length-fine-tuning
- [R11] Hugging Face TRL docs (v1.20.0). *SFT Trainer* (`packing`, `packing_strategy`, `padding_free`,
  `assistant_only_loss`, logged metrics). https://huggingface.co/docs/trl/sft_trainer
- [R12] Hugging Face blog. *Improving Hugging Face Training Efficiency Through Packing with Flash Attention 2*
  (2024-08-21). https://huggingface.co/blog/packing-with-FA2
- [R13] Hugging Face Transformers docs. *Trainer* / `TrainingArguments` (`hub_strategy`, `hub_private_repo`,
  `save_only_model`, `full_determinism`, `data_seed`, `report_to`). https://huggingface.co/docs/transformers/main_classes/trainer
- [R14] Third-party, **not authoritative**: compute-unit burn rates reported by users (~5.4 units/h A100-40GB),
  90-day unit expiry, Pro+ allowance 500 vs 600 units/month disagreeing between sources (search results,
  2026-12-27). Treat as unverified. The Colab UI value is the only accepted rate.
- [R15] Hugging Face Hub docs. *Upload files to the Hub* (`upload_folder` resumable with `hf_xet`,
  `run_as_future`, `CommitScheduler`). https://huggingface.co/docs/huggingface_hub/guides/upload
- [R16] Google. *Colab FAQ* (Pro+ up to 24 h continuous execution with sufficient units; VM max lifetime;
  backend termination when units run out). https://research.google.com/colaboratory/faq.html
  Also: Google Workspace Updates, *Introducing Colab Pro and Colab Pro+ for Google Workspace* (2024-06-25: Pro+
  500 units/month, background execution).
  https://workspaceupdates.googleblog.com/2024/06/google-workspace-colab-pro-and-colab-pro-plus.html
- [R17] Hugging Face. *Trackio* docs. https://huggingface.co/docs/trackio/index
- [R18] PyTorch docs (2.16). *Reproducibility.* https://docs.pytorch.org/docs/2.16/notes/randomness.html
- [R19] Hugging Face Transformers docs. *Utilities for Trainer* (`set_seed`, `enable_full_determinism`).
  https://huggingface.co/docs/transformers/internal/trainer_utils
