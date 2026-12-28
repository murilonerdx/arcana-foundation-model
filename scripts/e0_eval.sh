#!/usr/bin/env bash
# E0 - eval-only re-measurement of round 10 (no training), GPU runtime. Decisions: results/decisions.jsonl
# (2026-12-28T03:31Z + amendment). NO Google Drive: inputs come from and outputs/logs go to the private HF dataset
# arcana-foundation/arcana-eval-artifacts (scripts/sync_artifacts_hf.py), so no consent click is needed.
# Whole job under a 2 h hard stop. Markers: E0_DONE (success -> auto-off) / E0_FAILED (runtime kept 45 min).
#   Launch: exec(open('/content/arcana/scripts/launch_round.py').read() ...) with scripts/e0_eval.sh
set -uo pipefail
# E0_STAGES (env): "gen judge score" (default). On an L4 (24 GB) the 24B judge does not fit: run E0_STAGES=gen there
# (marker E0_GEN_DONE, auto-off), then "judge score" on an A100/H100 - every stage resumes from the HF outputs.
STAGES=${E0_STAGES:-gen judge score}
has() { case " $STAGES " in *" $1 "*) return 0;; esac; return 1; }
cd /content/arcana
export PYTHONPATH=/content/arcana/src:${PYTHONPATH:-}
CFG=configs/runs/arcana-qwen3_8b-e0-evalonly-r10-s42.json
HFA=/content/hfa; DATA=/content/e0_data; OUT=/content/e0_out; HUB=/content/ckpt_hub; LOGS=/content/e0_logs
REPO=arcana-foundation/ckpt-arcana-qwen3_8b-cpt-probeeno-lora128-s42
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
mkdir -p "$DATA" "$OUT" "$LOGS"
( while true; do cp -f /content/*.log "$LOGS/" 2>/dev/null
    python3 scripts/sync_artifacts_hf.py put "$LOGS" 17_LOGS/e0 >/dev/null 2>&1; sleep 120; done ) &
SYNC=$!
( sleep 7200; echo "[$(date -u +%H:%M:%S)] E0_HARD_STOP 2h"; pkill -f "arcana.e0" ) &
push() { python3 scripts/sync_artifacts_hf.py put "$OUT" 11_EVALUATION/E0 || say "PUT_FAILED"; }
fail() { say "E0_FAILED $*"; push; cp -f /content/*.log "$LOGS/"; python3 scripts/sync_artifacts_hf.py put "$LOGS" 17_LOGS/e0; kill $SYNC; exit 1; }

say "E0_START"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
df -h /content | tail -1
python3 scripts/sync_artifacts_hf.py pull "$HFA" 07_DATASETS/probe_eno_v1 11_EVALUATION/v10 \
  11_EVALUATION/audit_r10_phase2 17_LOGS/live || fail "pull inputs"
cp "$HFA/07_DATASETS/probe_eno_v1/probe_dev.jsonl" "$HFA/07_DATASETS/probe_eno_v1/probe_test.jsonl" \
   "$HFA/11_EVALUATION/audit_r10_phase2/contaminated_ids.json" benchmarks/arcana_bench_v2.jsonl "$DATA/" || fail "inputs"
python3 scripts/sync_artifacts_hf.py pull "$HFA" 11_EVALUATION/E0 >/dev/null 2>&1 && cp -rn "$HFA/11_EVALUATION/E0/." "$OUT/" \
  && say "resumed outputs: $(ls "$OUT/answers" 2>/dev/null | wc -l) answer files"
python3 -m arcana.e0 prep --cfg $CFG --data "$DATA" --v10 "$HFA/11_EVALUATION/v10" --logs "$HFA/17_LOGS/live" \
  --out "$OUT" || fail "prep"
cp "$DATA/bench_content_lost_ids.json" "$OUT/"; push   # pre-registered before any E0 generation

python3 -c "import vllm" 2>/dev/null || { say "installing vllm"; pip install -q vllm > /content/pip_e0.log 2>&1 || fail "pip vllm"; }
python3 - "$REPO" "$HUB" "$OUT/meta.json" <<'PY' || fail "checkpoint download"
import json, os, sys
from huggingface_hub import HfApi, snapshot_download
repo, dst, meta = sys.argv[1:]
api = HfApi(token=os.environ["HF_TOKEN"])
info = api.model_info(repo)
assert info.private, "checkpoint repo must be private"
snapshot_download(repo, local_dir=dst, allow_patterns=["checkpoints/*"],
                  ignore_patterns=["*optimizer.pt", "*scheduler.pt", "*rng_state*"])
base = api.model_info("Qwen/Qwen3-8B")
judge = api.model_info("mistralai/Mistral-Small-3.2-24B-Instruct-2506")
import hashlib, arcana.e0 as e
json.dump({"ckpt_repo_sha": info.sha, "base_sha": base.sha, "judge_sha": judge.sha,
           "judge_prompt_sha256": hashlib.sha256(e.JUDGE_PROMPT.encode()).hexdigest()}, open(meta, "w"), indent=1)
print("E0_META", open(meta).read())
PY
ls "$HUB/checkpoints"

if has gen; then
T0=$(date +%s)
python3 -m arcana.e0 gen --cfg $CFG --data "$DATA" --ckpt-dir "$HUB/checkpoints" --out "$OUT" --budget-seconds 4200 \
  || fail "gen"
say "E0_GEN_SECONDS $(( $(date +%s) - T0 ))"; push
fi
if ! has judge; then cp -f /content/*.log "$LOGS/"; python3 scripts/sync_artifacts_hf.py put "$LOGS" 17_LOGS/e0
  kill $SYNC; say "E0_GEN_DONE (stages: $STAGES)"; exit 0; fi
T1=$(date +%s)
python3 -m arcana.e0 judge --cfg $CFG --data "$DATA" --out "$OUT" || fail "judge"
say "E0_JUDGE_SECONDS $(( $(date +%s) - T1 ))"; push
python3 -m arcana.e0 score --cfg $CFG --data "$DATA" --out "$OUT" || fail "score"
push
cp -f /content/*.log "$LOGS/"; python3 scripts/sync_artifacts_hf.py put "$LOGS" 17_LOGS/e0
kill $SYNC
say "E0_DONE"
