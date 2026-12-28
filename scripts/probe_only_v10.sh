#!/usr/bin/env bash
# Re-run ONLY the round-10 probe (selection on dev, gate on test + bench v2) on the checkpoints already in the private
# HF repo - the teacher data (Drive probe_eno_v1) and the training (5 epoch checkpoints on the Hub) are not redone.
# Why: on 2026-12-28 the first probe crashed, round10_eno.sh exited (set -e) and the trigger unassigned the runtime,
# taking the only log with it. Now every /content/*.log is mirrored to Drive 17_LOGS/live every 30 s, and a failure
# keeps the runtime up (PROBE_ONLY_FAILED) so it can be debugged.
# On PASS it hands over to the round 10 -> 11 trigger, with the measured round-10 timings (teacher 2300 s, train
# 1167 s, 1468 chunks, read from the round-10 log before it was lost) plus the probe time measured here.
#
# Launch in a notebook cell:  %run /content/arcana/scripts/launch_round.py scripts/probe_only_v10.sh
set -uo pipefail
cd /content/arcana
N=/content/drive/MyDrive/ASTARON_NEXUS
OUT=$N/07_DATASETS/probe_eno_v1
EV=/content/eval_v10
BENCH=benchmarks/arcana_bench_v2.jsonl
REPO=arcana-foundation/ckpt-arcana-qwen3_8b-cpt-probeeno-lora128-s42
HUB=/content/ckpt_hub
LIVE=$N/17_LOGS/live
say() { echo "[$(date -u +%H:%M:%S)] $*"; }

mkdir -p "$LIVE"
( while true; do for f in /content/*.log; do [ -s "$f" ] && cp -f "$f" "$LIVE/" 2>/dev/null; done; sleep 30; done ) &
SYNC=$!
fail() { say "PROBE_ONLY_FAILED $*"; for f in /content/*.log; do cp -f "$f" "$LIVE/" 2>/dev/null; done; kill $SYNC; exit 1; }

say "PROBE_ONLY_START"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python3 -c "import vllm" 2>/dev/null || { say "installing vllm"; pip install -q vllm > /content/pip_probe.log 2>&1 || fail "pip vllm"; }
for f in "$OUT/probe_dev.jsonl" "$OUT/probe_test.jsonl" "$BENCH"; do [ -s "$f" ] || fail "missing $f"; done

say "downloading checkpoints from $REPO (no optimizer state)"
python3 - "$REPO" "$HUB" <<'PY' || fail "checkpoint download"
import os, sys
from huggingface_hub import HfApi, snapshot_download
repo, dst = sys.argv[1], sys.argv[2]
api = HfApi(token=os.environ["HF_TOKEN"])
assert api.model_info(repo).private, "checkpoint repo must be private"
snapshot_download(repo, local_dir=dst, token=os.environ["HF_TOKEN"], allow_patterns=["checkpoints/*"],
                  ignore_patterns=["*optimizer.pt", "*scheduler.pt", "*rng_state*"])
PY
ls "$HUB/checkpoints"

T0=$(date +%s)
python3 -m arcana.probe run --base Qwen/Qwen3-8B --ckpt-dir "$HUB/checkpoints" --dev "$OUT/probe_dev.jsonl" \
  --test "$OUT/probe_test.jsonl" --bench $BENCH --out "$EV" --min-gain 0.15 --max-lora-rank 128 || fail "arcana.probe exit $?"
PR=$(( $(date +%s) - T0 ))
say "PROBE_SECONDS $PR"

mkdir -p "$N/11_EVALUATION/v10" && cp "$EV"/*.json "$N/11_EVALUATION/v10/" 2>/dev/null
python3 - "$EV/selection.json" <<'PY' || say "BACKUP_FAILED"
import json, os, sys
from huggingface_hub import HfApi
sel = json.load(open(sys.argv[1]))
repo = "arcana-foundation/arcana-8b-probe-eno-v1-lora"
api = HfApi(token=os.environ.get("HF_TOKEN"))
api.create_repo(repo, private=True, exist_ok=True)
assert api.model_info(repo).private, "repo must stay private"
api.upload_folder(folder_path=sel["best_path"], repo_id=repo, commit_message=f"round 10 probe adapter ({sel['best']})",
                  ignore_patterns=["optimizer.pt", "scheduler.pt", "rng_state*.pth"])
print("BACKUP_OK", repo, sel["best"])
PY

# hand over to the trigger: rebuild the round-10 timing lines it reads (values measured on 2026-12-28)
{ echo "[00:00:00] PLAN chunks=1468 (cap 2500)"; echo "[00:00:00] TEACHER_AND_BUILD_SECONDS 2300"
  echo "[00:00:00] TRAIN_SECONDS 1167"; echo "[00:00:00] PROBE_SECONDS $PR"
  grep -a "PROBE_GATE" /content/probe_only_v10.log | tail -n 1; echo "[00:00:00] ROUND10_DONE"; } > /content/round10_eno.log
say "PROBE_ONLY_DONE - starting the round 10 -> 11 trigger"
bash scripts/round10_then_11.sh >> /content/round10_then_11.log 2>&1
for f in /content/*.log; do cp -f "$f" "$LIVE/" 2>/dev/null; done
kill $SYNC
say "CHAIN_DONE"
