#!/usr/bin/env bash
# E2 session (GPU, A100-80GB or H100-80GB). Decisions: results/decisions.jsonl 2026-12-28T17:16:27Z + 17:36:00Z.
#   0. judge calibration v2 (same judge/prompt as E1); if it fails: stop, no training
#   1. train the E2 SOURCE arm (rp30src data) and the same-session control (E1 rp30 recipe retrained, ctrle2)
#   2. gen base / rp30-ctl / e2-arm on the E0 ruler, 3. judge, 4. arcana.e2 score (gate G1-G4)
# No Drive: inputs/outputs on private HF repos. Hard stop 2 h. Runtime kept on (owner order 2026-12-28).
# Markers: E2_DONE / E2_FAILED / E2_CALIB_FAILED.
set -uo pipefail
cd /content/arcana
export PYTHONPATH=/content/arcana/src:${PYTHONPATH:-}
CFG=configs/runs/arcana-qwen3_8b-e2-eval-rp30src-s42.json
RUN=configs/runs/arcana-qwen3_8b-cpt-probeeno_rp30src-lora128-s42.yaml
RID=arcana-qwen3_8b-cpt-probeeno_rp30src-lora128-s42
CRUN=configs/runs/arcana-qwen3_8b-cpt-probeeno_rp30-lora128-s42-ctrle2.yaml
CRID=arcana-qwen3_8b-cpt-probeeno_rp30-lora128-s42-ctrle2
HFA=/content/hfa; DATA=/content/e1_data; OUT=/content/e2_out; LOGS=/content/e2_logs; ADP=/content/e2_adapters
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
mkdir -p "$DATA" "$OUT" "$LOGS" "$ADP"
( while true; do cp -f /content/e2_session.log /content/e2_train*.log "$LOGS/" 2>/dev/null
    cp -f /content/runs/$RID/metrics.jsonl "$LOGS/" 2>/dev/null
    python3 scripts/sync_artifacts_hf.py put "$LOGS" 17_LOGS/e2 >/dev/null 2>&1; sleep 60; done ) &
SYNC=$!
( sleep 7200; echo "[$(date -u +%H:%M:%S)] E2_HARD_STOP 2h"; pkill -f "arcana\." ) &
HARD=$!
push() { python3 scripts/sync_artifacts_hf.py put "$1" "$2" || say "PUT_FAILED $2"; }
finish() { kill $HARD 2>/dev/null; pkill -f "sleep 7200" 2>/dev/null
  cp -f /content/e2_session.log /content/e2_train*.log "$LOGS/" 2>/dev/null
  python3 scripts/sync_artifacts_hf.py put "$LOGS" 17_LOGS/e2; kill $SYNC; }
fail() { say "E2_FAILED $*"; push "$OUT" 11_EVALUATION/E2/session; finish; exit 1; }

say "E2_START"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
[ "${MEM:-0}" -ge 76000 ] || fail "GPU has ${MEM} MiB; E2 needs an A100-80GB or H100-80GB"
DISK=$(df -BG --output=avail /content | tail -1 | tr -dc 0-9)
say "DISK_FREE_GB $DISK"; [ "${DISK:-0}" -ge 60 ] || fail "only ${DISK} GB free on /content"
python3 scripts/sync_artifacts_hf.py pull "$HFA" 07_DATASETS/probe_eno_v1 11_EVALUATION/audit_r10_phase2 || fail "pull inputs"
cp "$HFA/07_DATASETS/probe_eno_v1/probe_dev.jsonl" "$HFA/07_DATASETS/probe_eno_v1/probe_test.jsonl" \
   "$HFA/11_EVALUATION/audit_r10_phase2/contaminated_ids.json" benchmarks/arcana_bench_v2.jsonl "$DATA/" || fail "inputs"
python3 scripts/sync_artifacts_hf.py pull "$HFA" 11_EVALUATION/E2/session >/dev/null 2>&1 \
  && cp -rn "$HFA/11_EVALUATION/E2/session/." "$OUT/" && say "resumed: $(ls "$OUT/answers" 2>/dev/null | wc -l) answer files"
python3 -c "import vllm" 2>/dev/null || { say "installing vllm"; pip install -q vllm > /content/pip_e2.log 2>&1 || fail "pip vllm"; }
python3 -c "import vllm; print('VLLM_VERSION', vllm.__version__)"

# 1. training data snapshots at the pinned revisions (both private)
for R in $RUN $CRUN; do
python3 - "$R" <<'PY' || fail "dataset snapshot $R"
import os, sys, yaml
from huggingface_hub import HfApi, snapshot_download
c = yaml.safe_load(open(sys.argv[1]))
repo, rev, dst = c["data"]["hf_repo"], c["pins"]["dataset_revision"], c["data"]["path"]
assert rev and len(rev) == 40, f"{sys.argv[1]}: dataset_revision not pinned"
assert HfApi().repo_info(repo, repo_type="dataset").private, f"{repo} must be private"
snapshot_download(repo, repo_type="dataset", revision=rev, local_dir=dst)
print("E2_DATA", repo, rev, sorted(os.listdir(dst)))
PY
done
python3 -m arcana.budget --run $RUN --root /content --tokens-per-sec 7030 --units-per-hour "${E2_RATE:?set E2_RATE from the Colab UI}" || fail "budget"
python3 -m arcana.preflight --run $RUN --root /content --units-per-hour "$E2_RATE" || fail "preflight"
python3 -m arcana.preflight --run $CRUN --root /content --units-per-hour "$E2_RATE" || fail "preflight control"
# both mixes must carry the byte-identical round-10 part
python3 - /content/data/probe_eno_rp30src/manifest.json /content/data/probe_eno_rp30/manifest.json <<'PY' || fail "round-10 part sha"
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:])
print("E2_SOURCE_SHA", a.get("source_train_sha256"), b.get("source_train_sha256"), "domain_tokens", a.get("domain_tokens"))
sys.exit(0 if a.get("source_train_sha256") == b.get("source_train_sha256") else 5)
PY
push "$OUT" 11_EVALUATION/E2/session
# 0. judge calibration v2
if [ ! -f "$OUT/judge_calibration.json" ]; then
  T0=$(date +%s)
  python3 -m arcana.e0 judge --cfg $CFG --data "$DATA" --out "$OUT" || fail "judge calibration"
  say "E2_CALIB_SECONDS $(( $(date +%s) - T0 ))"; push "$OUT" 11_EVALUATION/E2/session
fi
python3 - "$OUT/judge_calibration.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))["report"]
print("E2_CALIBRATION", json.dumps(r))
sys.exit(0 if r.get("gold_vs_swapped_accuracy", 0) >= 0.90 and r.get("preamble_flip_rate", 1) <= 0.05 else 3)
PY
if [ $? -ne 0 ]; then say "E2_CALIB_FAILED (no training, director re-decides)"; finish; exit 0; fi

python3 -c "import unsloth" 2>/dev/null || { say "installing unsloth"; pip install -q unsloth >> /content/pip_e2.log 2>&1 || fail "pip unsloth"; }
for PAIR in "$RUN:$RID:e2_train" "$CRUN:$CRID:e2_train_ctrl"; do
  R=${PAIR%%:*}; REST=${PAIR#*:}; I=${REST%%:*}; L=${REST#*:}
  if ! ls /content/ckpt/$I/checkpoint-*/trainer_state.json >/dev/null 2>&1; then
    T1=$(date +%s)
    python3 -m arcana.train --run $R --root /content --resume-from-hub > /content/$L.log 2>&1 || fail "train $I"
    say "E2_TRAIN_SECONDS $I $(( $(date +%s) - T1 ))"
  fi
  grep -E "PRECISION_PROBE|STOP_AFTER_EPOCHS|CKPT_PUSHED|int8 LoRA base" /content/$L.log | head -20
done
cp -f /content/runs/$RID/result.json "$OUT/train_result.json" 2>/dev/null
cp -f /content/runs/$CRID/result.json "$OUT/train_result_ctrl.json" 2>/dev/null; push "$OUT" 11_EVALUATION/E2/session

# 2. adapters side by side: e2-arm and rp30-ctl (single epoch-1 checkpoints)
python3 - "$ADP" "$RID" "$OUT/meta.json" "$CRID" <<'PY' || fail "adapters"
import glob, hashlib, json, os, shutil, sys
from huggingface_hub import HfApi, snapshot_download
import arcana.e0 as e
dst, rid, meta, crid = sys.argv[1:]
api = HfApi()
picked, shas = {}, {}
ign = ["*optimizer.pt", "*scheduler.pt", "*rng_state*"]
for name, repo in (("e2-arm", f"arcana-foundation/ckpt-{rid}"), ("rp30-ctl", f"arcana-foundation/ckpt-{crid}")):
    assert api.model_info(repo).private, f"{repo} must be private"
    snapshot_download(repo, local_dir=f"{dst}/_{name}", allow_patterns=["checkpoints/*"], ignore_patterns=ign)
    cks = sorted(glob.glob(f"{dst}/_{name}/checkpoints/checkpoint-*"), key=lambda p: int(p.rsplit("-", 1)[1]))
    assert len(cks) == 1, f"{name} must have exactly one (epoch-1) checkpoint, found {cks}"
    shutil.copytree(cks[0], f"{dst}/{name}", dirs_exist_ok=True)
    shutil.rmtree(f"{dst}/_{name}")
    picked[name], shas[name] = os.path.basename(cks[0]), api.model_info(repo).sha
json.dump({"ckpt_sha": shas, "checkpoints": picked, "base_sha": api.model_info("Qwen/Qwen3-8B").sha,
           "judge_sha": api.model_info("mistralai/Mistral-Small-3.2-24B-Instruct-2506").sha,
           "judge_prompt_sha256": hashlib.sha256(e.JUDGE_PROMPT.encode()).hexdigest()}, open(meta, "w"), indent=1)
print("E2_META", open(meta).read())
PY
T2=$(date +%s)
python3 -m arcana.e0 gen --cfg $CFG --data "$DATA" --ckpt-dir "$ADP" --out "$OUT" --budget-seconds 4800 || fail "gen"
say "E2_GEN_SECONDS $(( $(date +%s) - T2 ))"; push "$OUT" 11_EVALUATION/E2/session
T3=$(date +%s)
python3 -m arcana.e0 judge --cfg $CFG --data "$DATA" --out "$OUT" || fail "judge"
say "E2_JUDGE_SECONDS $(( $(date +%s) - T3 ))"; push "$OUT" 11_EVALUATION/E2/session
python3 -m arcana.e2 score --cfg $CFG --data "$DATA" --out "$OUT" || fail "score"
push "$OUT" 11_EVALUATION/E2/session
finish
say "E2_DONE"
