#!/usr/bin/env bash
# E1 Session B (GPU, A100-80GB). Decisions: results/decisions.jsonl 2026-12-28T10:11:27Z + 12:13:12Z.
#   0. judge calibration v2 FIRST (moved here from Session A, which ran on an L4); if it fails: stop, no training
#   1. train the E1 arm (configs/runs/arcana-qwen3_8b-cpt-probeeno_rp30-lora128-s42.yaml): epoch 1 of a 5-epoch cosine
#   1c. train ctrl-ep1, the replay-share-0 control, same GPU/commit (amendment 2026-12-28T14:32:08Z)
#   2. gen base / checkpoint-41 / ctrl-ep1 / e1-arm on the E0 ruler, 3. judge, 4. e1 score (gate vs ctrl-ep1)
# NO Google Drive: inputs from / outputs to private HF repos. Hard stop 2 h (run config max_gpu_hours 2.0).
# GPU: A100-80GB or H100-80GB (amendment 2026-12-28T14:32:08Z); the script aborts on anything under 76 GB.
# Markers: E1B_DONE (auto-off) / E1B_FAILED (runtime kept) / E1B_CALIB_FAILED (auto-off, no training).
set -uo pipefail
cd /content/arcana
export PYTHONPATH=/content/arcana/src:${PYTHONPATH:-}
CFG=configs/runs/arcana-qwen3_8b-e1-eval-rp30-s42.json
RUN=configs/runs/arcana-qwen3_8b-cpt-probeeno_rp30-lora128-s42.yaml
RID=arcana-qwen3_8b-cpt-probeeno_rp30-lora128-s42
CRUN=configs/runs/arcana-qwen3_8b-cpt-probeeno_v1-lora128-s42-ctrlep1.yaml
CRID=arcana-qwen3_8b-cpt-probeeno_v1-lora128-s42-ctrlep1
HFA=/content/hfa; DATA=/content/e1_data; OUT=/content/e1b_out; LOGS=/content/e1b_logs; ADP=/content/e1_adapters
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
mkdir -p "$DATA" "$OUT" "$LOGS" "$ADP"
( while true; do cp -f /content/*.log "$LOGS/" 2>/dev/null; cp -f /content/runs/$RID/metrics.jsonl "$LOGS/" 2>/dev/null
    python3 scripts/sync_artifacts_hf.py put "$LOGS" 17_LOGS/e1b >/dev/null 2>&1; sleep 60; done ) &
SYNC=$!
( sleep 7200; echo "[$(date -u +%H:%M:%S)] E1B_HARD_STOP 2h"; pkill -f "arcana\." ) &
HARD=$!
push() { python3 scripts/sync_artifacts_hf.py put "$1" "$2" || say "PUT_FAILED $2"; }
finish() { kill $HARD 2>/dev/null; pkill -f "sleep 7200" 2>/dev/null
  cp -f /content/*.log "$LOGS/"; python3 scripts/sync_artifacts_hf.py put "$LOGS" 17_LOGS/e1b; kill $SYNC; }
fail() { say "E1B_FAILED $*"; push "$OUT" 11_EVALUATION/E1/session_b; finish; exit 1; }

say "E1B_START"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
[ "${MEM:-0}" -ge 76000 ] || fail "GPU has ${MEM} MiB; E1 needs an A100-80GB or H100-80GB"
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
case "$GPU" in *H100*) python3 -c "import sys; sys.exit(0 if float('${E1B_RATE:-99}') <= 20 else 1)" \
  || fail "H100 rate ${E1B_RATE:-unset} > 20 units/h (director cap 2026-12-28T14:32:08Z)";; esac
DISK=$(df -BG --output=avail /content | tail -1 | tr -dc 0-9)
say "DISK_FREE_GB $DISK"; [ "${DISK:-0}" -ge 100 ] || fail "only ${DISK} GB free on /content, need 100"
python3 scripts/sync_artifacts_hf.py pull "$HFA" 07_DATASETS/probe_eno_v1 11_EVALUATION/audit_r10_phase2 \
  11_EVALUATION/E0 11_EVALUATION/E1/session_a || fail "pull inputs"
cp "$HFA/07_DATASETS/probe_eno_v1/probe_dev.jsonl" "$HFA/07_DATASETS/probe_eno_v1/probe_test.jsonl" \
   "$HFA/11_EVALUATION/audit_r10_phase2/contaminated_ids.json" benchmarks/arcana_bench_v2.jsonl "$DATA/" || fail "inputs"
cp "$HFA/11_EVALUATION/E1/session_a/bleed_validity.json" "$OUT/" || fail "bleed_validity.json from Session A"
python3 scripts/sync_artifacts_hf.py pull "$HFA" 11_EVALUATION/E1/session_b >/dev/null 2>&1 \
  && cp -rn "$HFA/11_EVALUATION/E1/session_b/." "$OUT/" && say "resumed: $(ls "$OUT/answers" 2>/dev/null | wc -l) answer files"
python3 -c "import vllm" 2>/dev/null || { say "installing vllm"; pip install -q vllm > /content/pip_e1b.log 2>&1 || fail "pip vllm"; }
python3 -c "import vllm; print('VLLM_VERSION', vllm.__version__)"

# 1. training data snapshot at the pinned revision, then train (stops after epoch 1)
python3 - "$RUN" <<'PY' || fail "dataset snapshot"
import os, sys, yaml
from huggingface_hub import HfApi, snapshot_download
c = yaml.safe_load(open(sys.argv[1]))
repo, rev, dst = c["data"]["hf_repo"], c["pins"]["dataset_revision"], c["data"]["path"]
assert HfApi().repo_info(repo, repo_type="dataset").private, f"{repo} must be private"
snapshot_download(repo, repo_type="dataset", revision=rev, local_dir=dst)
print("E1B_DATA", repo, rev, sorted(os.listdir(dst)))
PY
# 1b. answer-side decontam of the replay records (auditor note 2026-12-28): report only; an exact hit stops before training
python3 -m arcana.budget --run $RUN --root /content --tokens-per-sec 7030 --units-per-hour "${E1B_RATE:?set E1B_RATE from the Colab UI}" || fail "budget"
python3 -m arcana.preflight --run $RUN --root /content --units-per-hour "${E1B_RATE:?set E1B_RATE from the Colab UI}" || fail "preflight"
python3 -m arcana.preflight --run $CRUN --root /content --units-per-hour "$E1B_RATE" || fail "preflight control"
# control data must be byte-identical to the round-10 part of the arm data
python3 - "$HFA/07_DATASETS/probe_eno_v1/train.jsonl" /content/data/probe_eno_rp30/manifest.json <<'PY' || fail "control data sha"
import hashlib, json, sys
h = hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest()
m = json.load(open(sys.argv[2]))
print("E1B_CONTROL_SHA", h, m.get("source_train_sha256"))
sys.exit(0 if h == m.get("source_train_sha256") else 5)
PY
python3 -c "import sentence_transformers" 2>/dev/null || pip install -q sentence-transformers >> /content/pip_e1b.log 2>&1
python3 - "$RUN" "$DATA" "$OUT/replay_answer_decontam.json" <<'PY' || fail "replay answer decontam hit (no training; director re-decides)"
import json, sys, yaml
from arcana import decontam
c = yaml.safe_load(open(sys.argv[1])); data = sys.argv[2]
rows = [json.loads(l) for l in open(f"{c['data']['path']}/train.jsonl", encoding="utf-8")]
rep = [r for r in rows if r.get("kind") == "replay_selfchat"]
tmp = "/content/replay_answers.jsonl"
with open(tmp, "w", encoding="utf-8") as f:
    for i, r in enumerate(rep):
        f.write(json.dumps({"id": r["oasst_id"], "text": r["messages"][1]["content"]}, ensure_ascii=False) + "\n")
report, removed = decontam.run([tmp], [f"{data}/arcana_bench_v2.jsonl", f"{data}/probe_dev.jsonl",
                                       f"{data}/probe_test.jsonl"], embed=True, embed_remove=False)
t = report["totals"]
out = {"replay_records": len(rep), "totals": t, "flagged_ids": sorted(removed)}
json.dump(out, open(sys.argv[3], "w"), indent=1, default=list)
print("E1B_REPLAY_DECONTAM", json.dumps(out, default=list))
# exact overlap (8-gram / LCS) stops; embedding-only hits are fuzzy: recorded for the auditor, training goes on
sys.exit(0 if len(rep) == 967 and t["flagged_ngram"] + t["flagged_lcs"] == 0 else 4)
PY
push "$OUT" 11_EVALUATION/E1/session_b
# 0. judge calibration v2 (no answer files yet: the judge stage only writes judge_calibration.json)
if [ ! -f "$OUT/judge_calibration.json" ]; then
  T0=$(date +%s)
  python3 -m arcana.e0 judge --cfg $CFG --data "$DATA" --out "$OUT" || fail "judge calibration"
  say "E1B_CALIB_SECONDS $(( $(date +%s) - T0 ))"; push "$OUT" 11_EVALUATION/E1/session_b
fi
python3 - "$OUT/judge_calibration.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))["report"]
print("E1B_CALIBRATION", json.dumps(r))
sys.exit(0 if r.get("passed") else 3)
PY
if [ $? -ne 0 ]; then say "E1B_CALIB_FAILED (judge calibration v2 did not pass: no training, director re-decides)"; finish; exit 0; fi

python3 -c "import unsloth" 2>/dev/null || { say "installing unsloth"; pip install -q unsloth >> /content/pip_e1b.log 2>&1 || fail "pip unsloth"; }
python3 -c "import unsloth, transformers, trl, peft; print('TRAIN_LIBS', unsloth.__version__, transformers.__version__, trl.__version__, peft.__version__)"
if ! ls /content/ckpt/$RID/checkpoint-*/trainer_state.json >/dev/null 2>&1; then
  T1=$(date +%s)
  python3 -m arcana.train --run $RUN --root /content --resume-from-hub > /content/e1b_train.log 2>&1 || fail "train"
  say "E1B_TRAIN_SECONDS $(( $(date +%s) - T1 ))"
fi
grep -E "PRECISION_PROBE|STOP_AFTER_EPOCHS|CKPT_PUSHED|int8 LoRA base" /content/e1b_train.log | head -20
cp -f /content/runs/$RID/result.json "$OUT/train_result.json" 2>/dev/null; push "$OUT" 11_EVALUATION/E1/session_b
# 1c. ctrl-ep1: identical recipe, replay share 0, same GPU/session/commit
if ! ls /content/ckpt/$CRID/checkpoint-*/trainer_state.json >/dev/null 2>&1; then
  T1=$(date +%s)
  python3 -m arcana.train --run $CRUN --root /content --resume-from-hub > /content/e1b_train_ctrl.log 2>&1 || fail "train control"
  say "E1B_TRAIN_CTRL_SECONDS $(( $(date +%s) - T1 ))"
fi
grep -E "PRECISION_PROBE|STOP_AFTER_EPOCHS|CKPT_PUSHED|int8 LoRA base" /content/e1b_train_ctrl.log | head -20
cp -f /content/runs/$CRID/result.json "$OUT/train_result_ctrl.json" 2>/dev/null; push "$OUT" 11_EVALUATION/E1/session_b

# 2. adapters side by side: checkpoint-41 (round 10), ctrl-ep1 and e1-arm (single epoch-1 checkpoints)
python3 - "$ADP" "$RID" "$OUT/meta.json" "$CRID" <<'PY' || fail "adapters"
import glob, json, os, shutil, sys
from huggingface_hub import HfApi, snapshot_download
dst, rid, meta, crid = sys.argv[1:]
api = HfApi()
r10 = "arcana-foundation/ckpt-arcana-qwen3_8b-cpt-probeeno-lora128-s42"
arm = f"arcana-foundation/ckpt-{rid}"
ctl = f"arcana-foundation/ckpt-{crid}"
for repo in (r10, arm, ctl):
    assert api.model_info(repo).private, f"{repo} must be private"
ign = ["*optimizer.pt", "*scheduler.pt", "*rng_state*"]
snapshot_download(r10, local_dir=f"{dst}/r10", allow_patterns=["checkpoints/checkpoint-41/*"], ignore_patterns=ign)
picked = {}
for name, repo, d in (("e1-arm", arm, "arm"), ("ctrl-ep1", ctl, "ctl")):
    snapshot_download(repo, local_dir=f"{dst}/{d}", allow_patterns=["checkpoints/*"], ignore_patterns=ign)
    cks = sorted(glob.glob(f"{dst}/{d}/checkpoints/checkpoint-*"), key=lambda p: int(p.rsplit("-", 1)[1]))
    assert len(cks) == 1, f"{name} must have exactly one (epoch-1) checkpoint, found {cks}"
    shutil.copytree(cks[0], f"{dst}/{name}", dirs_exist_ok=True)
    picked[name] = os.path.basename(cks[0])
shutil.copytree(f"{dst}/r10/checkpoints/checkpoint-41", f"{dst}/checkpoint-41", dirs_exist_ok=True)
for d in ("r10", "arm", "ctl"):
    shutil.rmtree(f"{dst}/{d}")
import hashlib, arcana.e0 as e
json.dump({"r10_ckpt_sha": api.model_info(r10).sha, "arm_ckpt_sha": api.model_info(arm).sha,
           "ctrl_ckpt_sha": api.model_info(ctl).sha, "checkpoints": picked, "base_sha": api.model_info("Qwen/Qwen3-8B").sha,
           "judge_sha": api.model_info("mistralai/Mistral-Small-3.2-24B-Instruct-2506").sha,
           "judge_prompt_sha256": hashlib.sha256(e.JUDGE_PROMPT.encode()).hexdigest()}, open(meta, "w"), indent=1)
print("E1B_META", open(meta).read())
PY
ls "$ADP"

T2=$(date +%s)
python3 -m arcana.e0 gen --cfg $CFG --data "$DATA" --ckpt-dir "$ADP" --out "$OUT" --budget-seconds 5400 || fail "gen"
say "E1B_GEN_SECONDS $(( $(date +%s) - T2 ))"; push "$OUT" 11_EVALUATION/E1/session_b
T3=$(date +%s)
python3 -m arcana.e0 judge --cfg $CFG --data "$DATA" --out "$OUT" || fail "judge"
say "E1B_JUDGE_SECONDS $(( $(date +%s) - T3 ))"; push "$OUT" 11_EVALUATION/E1/session_b
python3 -m arcana.e1 score --cfg $CFG --data "$DATA" --out "$OUT" --e0 "$HFA/11_EVALUATION/E0" || fail "score"
push "$OUT" 11_EVALUATION/E1/session_b
finish
say "E1B_DONE"
