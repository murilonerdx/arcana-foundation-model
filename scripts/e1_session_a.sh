#!/usr/bin/env bash
# E1 Session A (GPU, inference only). Decisions: results/decisions.jsonl 2026-12-28T10:11:27Z + 12:13:12Z.
#   1. bleed validity v2 on the stored E0 answers (CPU)
#   2. judge calibration v2 (Mistral-Small-3.2-24B fp8) - stops the session if it fails (no point making data)
#   3. self-replay prompts from oasst2 (licence asserted, filters, decontamination)
#   4. Qwen3-8B base answers (greedy) -> 556,965 tokens -> mix with probe_eno_v1 -> NEW private HF dataset
# NO Google Drive: inputs from / outputs to the private HF dataset arcana-foundation/arcana-eval-artifacts.
# Every finished file is pushed at once. Hard stop 90 min. Markers: E1A_DONE (auto-off) / E1A_FAILED / E1A_CALIB_FAILED.
#   Launch: exec(open('/content/arcana/scripts/launch_round.py').read() ...) with scripts/e1_session_a.sh
set -uo pipefail
cd /content/arcana
export PYTHONPATH=/content/arcana/src:${PYTHONPATH:-}
CFG=configs/runs/arcana-qwen3_8b-e1-eval-rp30-s42.json
HFA=/content/hfa; DATA=/content/e1_data; OUT=/content/e1a_out; LOGS=/content/e1a_logs; RP=/content/e1_replay
MIX=/content/data/probe_eno_rp30; DSREPO=arcana-foundation/probe_eno_rp30
BASE_REV=946bc9ac74a6c1f8cf012497c503a119b2fcf2eb
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
mkdir -p "$DATA" "$OUT" "$LOGS" "$RP"
( while true; do cp -f /content/*.log "$LOGS/" 2>/dev/null
    python3 scripts/sync_artifacts_hf.py put "$LOGS" 17_LOGS/e1a >/dev/null 2>&1; sleep 60; done ) &
SYNC=$!
( sleep 5400; echo "[$(date -u +%H:%M:%S)] E1A_HARD_STOP 90min"; pkill -f "arcana\." ) &
push() { python3 scripts/sync_artifacts_hf.py put "$1" "$2" || say "PUT_FAILED $2"; }
finish() { cp -f /content/*.log "$LOGS/"; python3 scripts/sync_artifacts_hf.py put "$LOGS" 17_LOGS/e1a; kill $SYNC; }
fail() { say "E1A_FAILED $*"; push "$OUT" 11_EVALUATION/E1/session_a; finish; exit 1; }

say "E1A_START"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python3 scripts/sync_artifacts_hf.py pull "$HFA" 07_DATASETS/probe_eno_v1 11_EVALUATION/audit_r10_phase2 \
  11_EVALUATION/E0 || fail "pull inputs"
cp "$HFA/07_DATASETS/probe_eno_v1/probe_dev.jsonl" "$HFA/07_DATASETS/probe_eno_v1/probe_test.jsonl" \
   "$HFA/11_EVALUATION/audit_r10_phase2/contaminated_ids.json" benchmarks/arcana_bench_v2.jsonl "$DATA/" || fail "inputs"

# 1. bleed validity v2 (exit 2 = failed validity: recorded, Q3 becomes descriptive; not a session failure)
python3 -m arcana.e1 bleedcheck --cfg $CFG --data "$DATA" --e0 "$HFA/11_EVALUATION/E0" --out "$OUT"
rc=$?; [ $rc -le 2 ] || fail "bleedcheck rc=$rc"
push "$OUT" 11_EVALUATION/E1/session_a

python3 -c "import vllm" 2>/dev/null || { say "installing vllm"; pip install -q vllm > /content/pip_e1a.log 2>&1 || fail "pip vllm"; }
python3 -c "import sentence_transformers" 2>/dev/null || pip install -q sentence-transformers >> /content/pip_e1a.log 2>&1

python3 -c "import vllm; print('VLLM_VERSION', vllm.__version__)"
# 2. judge calibration v2 (the judge stage with no answer files only writes judge_calibration.json).
# E1A_CALIB=0 on an L4 (the 24B judge does not fit): calibration then runs at the start of Session B, before training.
if [ "${E1A_CALIB:-1}" = 1 ]; then
T0=$(date +%s)
python3 -m arcana.e0 judge --cfg $CFG --data "$DATA" --out "$OUT" || fail "judge calibration"
say "E1A_CALIB_SECONDS $(( $(date +%s) - T0 ))"; push "$OUT" 11_EVALUATION/E1/session_a
python3 - "$OUT/judge_calibration.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))["report"]
print("E1A_CALIBRATION", json.dumps(r))
sys.exit(0 if r.get("passed") else 3)
PY
if [ $? -ne 0 ]; then say "E1A_CALIB_FAILED (judge calibration v2 did not pass: no replay data made)"; finish; exit 0; fi
else say "E1A_CALIB_SKIPPED (moved to Session B start)"; fi

# 3. prompts
python3 -m arcana.selfreplay prompts --evals "$DATA/arcana_bench_v2.jsonl" "$DATA/probe_dev.jsonl" \
  "$DATA/probe_test.jsonl" --out "$RP" || fail "prompts"
push "$RP" 11_EVALUATION/E1/session_a/replay

# 4. base answers + budget, mix, private dataset
T1=$(date +%s)
python3 -m arcana.selfreplay gen --prompts "$RP/prompts.jsonl" --base unsloth/Qwen3-8B --base-revision $BASE_REV \
  --copy-sources "$HFA/07_DATASETS/probe_eno_v1/train.jsonl" --target-tokens 556965 --out "$RP" || fail "gen"
say "E1A_GEN_SECONDS $(( $(date +%s) - T1 ))"; push "$RP" 11_EVALUATION/E1/session_a/replay
python3 -m arcana.selfreplay mix --src "$HFA/07_DATASETS/probe_eno_v1" --replay "$RP/replay.jsonl" --out "$MIX" \
  --hub-repo $DSREPO || fail "mix"
cp "$MIX/manifest.json" "$OUT/probe_eno_rp30_manifest.json"; push "$OUT" 11_EVALUATION/E1/session_a
finish
say "E1A_DONE"
