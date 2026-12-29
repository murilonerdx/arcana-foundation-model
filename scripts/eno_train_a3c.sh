#!/usr/bin/env bash
# Enochian CPT on Qwen3-4B, corpus A3c (owner go 2026-12-29 "bora"; config arcana-qwen3_4b-cpt-enoa3c-lora64-s42).
#   1. pull A3c corpus + eval files from the private HF artifacts repo (no Drive)
#   2. Qwen3-4B self-replay (greedy, thinking off) at 0.30 of training tokens; mix; NEW private HF dataset
#   3. pin dataset sha into a runtime copy of the run YAML; 20-step smoke -> projection; stop if > 2.0 A100-h
#   4. full LoRA bf16 training, checkpoints to private hub repo ckpt-<run_id>; epoch-2 arm
# Estimate (A100, ~13 units/h): install ~10 min, replay ~15 min, train ~20-40 min -> ~1-1.2 h ~ 15 units.
# Markers: ENO_TRAIN_DONE / ENO_TRAIN_FAILED / ENO_TRAIN_OVER_BUDGET. Hard stop 2.5 h wall.
set -uo pipefail
cd /content/arcana
export PYTHONPATH=/content/arcana/src:${PYTHONPATH:-}
RUN=arcana-qwen3_4b-cpt-enoa3c-lora64-s42
YAML=configs/runs/$RUN.yaml
BASE=Qwen/Qwen3-4B; BASE_REV=1cfa9a7208912126459214e8b04321603b3df60c
HFA=/content/hfa; RP=/content/eno_replay; DS=/content/07_DATASETS/cpt_enoa3c; LOGS=/content/eno_train_logs
DSREPO=arcana-foundation/magia-dataset-cpt-enoa3c
DOM_TOKENS=907301; REPLAY_TOKENS=$(( DOM_TOKENS * 3 / 7 ))
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
mkdir -p "$LOGS" "$RP"
( while true; do cp -f /content/*.log "$LOGS/" 2>/dev/null
    python3 scripts/sync_artifacts_hf.py put "$LOGS" 17_LOGS/eno_train_a3c >/dev/null 2>&1; sleep 30; done ) &
SYNC=$!
( sleep 9000; echo "[$(date -u +%H:%M:%S)] ENO_TRAIN_HARD_STOP 2.5h"; pkill -f "arcana\." ) &
push() { python3 scripts/sync_artifacts_hf.py put "$1" "$2" || say "PUT_FAILED $2"; }
finish() { cp -f /content/*.log "$LOGS/"; python3 scripts/sync_artifacts_hf.py put "$LOGS" 17_LOGS/eno_train_a3c; kill $SYNC; }
fail() { say "ENO_TRAIN_FAILED $*"; finish; exit 1; }

say "ENO_TRAIN_START"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python3 scripts/sync_artifacts_hf.py pull "$HFA" 11_EVALUATION/ENO/build_a3c_private 11_EVALUATION/ENO/prep_private_b \
  || fail "pull inputs"
A3C="$HFA/11_EVALUATION/ENO/build_a3c_private/corpus"
[ -s "$A3C/train.jsonl" ] || fail "no A3c train.jsonl"
python3 -c "import vllm" 2>/dev/null || { say "installing vllm"; pip install -q vllm > /content/pip_eno.log 2>&1 || fail "pip vllm"; }
python3 -c "import unsloth" 2>/dev/null || { say "installing unsloth"; pip install -q unsloth >> /content/pip_eno.log 2>&1 || fail "pip unsloth"; }

# 2. self-replay (decontaminated against bench v2, safety sets and the full eval set)
if [ ! -s "$RP/replay.jsonl" ]; then
  python3 -m arcana.selfreplay prompts --evals benchmarks/arcana_bench_v2.jsonl benchmarks/safety_v1.jsonl \
    benchmarks/safety_v1b_heldout.jsonl "$HFA/11_EVALUATION/ENO/prep_private_b/evalset_full.jsonl" --out "$RP" || fail "prompts"
  python3 -m arcana.selfreplay gen --prompts "$RP/prompts.jsonl" --base $BASE --base-revision $BASE_REV \
    --copy-sources "$A3C/train.jsonl" --target-tokens $REPLAY_TOKENS --out "$RP" > /content/eno_replay.log 2>&1 || fail "gen"
  push "$RP" 11_EVALUATION/ENO/train_a3c/replay
fi
python3 -m arcana.selfreplay mix --src "$A3C" --replay "$RP/replay.jsonl" --out "$DS" --hub-repo $DSREPO || fail "mix"
DSREV=$(python3 -c "from huggingface_hub import HfApi; print(HfApi().dataset_info('$DSREPO').sha)") || fail "dataset sha"
say "DATASET_PINNED $DSREPO $DSREV"
sed "s/dataset_revision: TODO-pin/dataset_revision: $DSREV/" $YAML > /content/$RUN.pinned.yaml
cp /content/$RUN.pinned.yaml "$LOGS/"

# 3. smoke + projection (stop rule 2.0 A100-h)
python3 -m arcana.train --run /content/$RUN.pinned.yaml --root /content --smoke 20 > /content/eno_smoke.log 2>&1 || fail "smoke"
python3 -m arcana.train --run /content/$RUN.pinned.yaml --root /content --estimate /content/08_TRAINING/$RUN/smoke.json \
  > /content/eno_estimate.log 2>&1 || fail "estimate"
cat /content/eno_estimate.log | tail -5
python3 - /content/eno_estimate.log <<'PY' || { say "ENO_TRAIN_OVER_BUDGET"; finish; exit 0; }
import re, sys
t = open(sys.argv[1]).read()
m = re.findall(r'"?(?:est_gpu_hours|gpu_hours)"?\s*[:=]\s*([0-9.]+)', t)
h = float(m[-1]) if m else 0.0
print("PROJECTED_GPU_HOURS", h)
sys.exit(0 if h <= 2.0 else 3)
PY

# 4. full training (epoch-2 arm), checkpoints to the private hub repo
python3 -m arcana.train --run /content/$RUN.pinned.yaml --root /content --resume-from-hub > /content/eno_train.log 2>&1 \
  || fail "train"
say "ENO_TRAIN_DONE"
finish
