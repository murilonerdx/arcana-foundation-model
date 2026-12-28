# Run configs (`configs/runs/<run_id>.yaml`)

One YAML per training run (CLAUDE.md rule 1). Validated by `src/arcana/runcfg.py`; consumed by
`python -m arcana.train --run`, `arcana.budget` and `arcana.preflight`. Background and rationale:
[`docs/training/06-infra.md`](../../docs/training/06-infra.md) §3, §5, §6, §7.
Legacy `configs/train_*.json` stay loadable with `--config` and keep their old behaviour.

The schema is strict: unknown keys and missing required keys are errors. PyYAML is required (preinstalled on
Colab). `${run_id}` is expanded everywhere; `$ROOT` is expanded from `--root` (the Drive project folder).

## Run id

`arcana-<base>-<stage>-<data>-<adapter><r>-s<seed>[-<ablation>]`, lower case, ≤ 80 chars. The hyphen is the
separator, so fields use `[a-z0-9_.]` (e.g. `qwen3_8b`). `stage` ∈ `cpt|sft|dpo|grpo`; `adapter` ∈ `lora|qlora|dora`.
The validator checks that the id matches the file name and agrees with `data.stage`, `data.name` (suffix),
`adapter.type`, `adapter.r` and `repro.seed`.

Example: `arcana-qwen3_8b-cpt-k2-lora128-s42`.

## Fields (R = required)

| Section | Key | R | Meaning |
|---|---|---|---|
| top | `schema_version` | R | `1` |
| | `run_id`, `round`, `purpose` | R | id (see above), round number, one-line purpose |
| | `parent_run` | | run whose adapter this continues, or `null` |
| | `inputs` | | extra files the round reads; preflight checks they exist and are non-empty |
| | `notes` | | free text |
| `model` | `base_repo` | R | HF repo of the base model (Qwen line only is served, rule 12) |
| | `init_adapter_repo` | | adapter to continue (`null` = fresh adapter) |
| | `load_in_4bit` | R | `true` only with `adapter.type: qlora` |
| | `max_seq` | R | sequence length |
| `pins` | `base_revision` | R | 40-char HF commit sha of `base_repo` |
| | `init_adapter_revision` | | sha, required when `init_adapter_repo` is set |
| | `dataset_revision` | | sha, required when `data.hf_repo` is set |
| `adapter` | `type`, `r`, `alpha`, `dropout` | R | LoRA settings |
| | `target_modules` | R | projections; `embed_tokens`/`lm_head` are added by `train_embeddings` |
| | `train_embeddings` | R | train `embed_tokens` + `lm_head` (full modules in Unsloth) |
| | `embedding_lr` | | required when `train_embeddings` (LR/10 by default policy) |
| `data` | `stage` | R | `cpt` or `sft` (dpo/grpo not supported by `arcana.train` yet) |
| | `name`, `path` | R | short name (`cpt_k2`); dir with `train.jsonl`, `val.jsonl`, `manifest.json` |
| | `hf_repo` | | private dataset repo (pinned by `pins.dataset_revision`) |
| | `packing` | R | packed CPT (`true`); SFT stays unpacked |
| | `max_eval_records`, `expected_train_tokens` | | val cap; manifest token count checked by preflight (±2 %) |
| `optim` | `optimizer`, `lr`, `scheduler`, `warmup_ratio` | R | `scheduler` ∈ `cosine|linear|constant|wsd` |
| | `wsd_decay_ratio`, `wsd_min_lr_ratio` | | WSD: linear decay over the last fraction of steps, to min ratio |
| | `weight_decay`, `max_grad_norm`, `per_device_batch`, `grad_acc`, `epochs` | R | |
| | `max_steps` | | `-1` = epochs decide |
| `eval` | `eval_steps`, `early_stopping_patience` | R | patience `0` = off (rule 4: never select on eval_loss alone) |
| `checkpoint` | `save_steps`, `save_total_limit`, `local_dir` | R | local rotation on the VM disk |
| | `hub_repo` | R | must be `<org>/ckpt-<run_id>`; private, asserted before every upload |
| | `hub_keep_last` | | checkpoint folders kept in the repo head (default 0 = keep all, per the owner rule "never delete checkpoints"). Older folders leave the head in the same commit that adds the new one, and remain in the repo's git history |
| `repro` | `seed`, `data_seed` | R | |
| `outputs` | `run_dir`, `model_dir` | R | logs/result.json dir; delivered adapter dir |
| | `adapter_repo` | | private repo for the delivered adapter |
| `budget` | `gpu_expected`, `min_vram_gb`, `min_local_disk_gb`, `min_drive_free_mb` | R | preflight thresholds |
| | `units_per_hour` | R | rate read from the Colab UI in the launch session (`null` until then; preflight fails) |
| | `throughput_tokens_per_s` | R | measured: `arcana.budget --from-leaderboard <key>` or a 20-step smoke |
| | `max_gpu_hours`, `est_gpu_hours` | R | cap and the `arcana.budget` estimate (preflight fails if empty or over the cap) |
| | `chars_per_token`, `est_units`, `eval_hours`, `bench_hours`, `teacher_hours`, `setup_hours` | | budget inputs |
| `gate` | `bench_test`, `bench_dev`, `baseline`, `metric`, `rule` | R | written **before** training (rule 3); bench files must exist |
| | `no_regression` | R | must cover `held_out`, `tools`, `pt_br`, `safety`, `general` |
| | `decision_if_fail` | R | `no decision` or `reject` |

`null` is allowed for required budget fields in a draft; preflight refuses to launch until they are filled.
Pins set to `TODO-pin` are refused unless `--allow-unpinned` (smoke tests only; `arcana.train` also refuses a
non-smoke run with unpinned revisions).

## Workflow on Colab

```bash
export PYTHONPATH=src ROOT=/content/drive/MyDrive/ASTARON_NEXUS
R=configs/runs/<run_id>.yaml
python -m arcana.runcfg $R --root $ROOT                       # validate, print the trainer config
python -m arcana.budget --run $R --root $ROOT --from-leaderboard cpt_v4 \
    --units-per-hour <rate from Colab UI> --bench-hours <h> --write /content/budget.json
python -m arcana.preflight --run $R --root $ROOT --units-per-hour <rate> --budget-json /content/budget.json
python -m arcana.train --run $R --root $ROOT --resume-from-hub
python -m arcana.ledger add --run-id <run_id> --gpu-type <nvidia-smi name> --units-per-hour <rate> \
    --hours <h> --units <u> --note "how the numbers were obtained"
```

## Compute ledger (`results/compute_ledger.jsonl`)

Append-only JSON Lines (no comments possible), written by `arcana.ledger`. One object per session/run:
`date`, `logged_utc`, `run_id`, `gpu_type` (as reported by the GPU), `units_per_hour` (Colab UI), `hours`,
`units`, `note` (how each number was obtained), plus optional extra keys (e.g. `session_start_utc`,
`hours_source`). Unknown values stay `null`; never fill them with guesses. Backfilled entries carry
`"backfilled": true`.
