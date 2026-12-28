#!/usr/bin/env bash
# Round 12: cheap ablation on the round-10 Enochian data (no teacher run - the dataset is reused from Drive).
# Finding from round 10 (11_EVALUATION/v10): with the adapter, bench v2 answers fell from ~180 to ~24 words
# (0.511 -> 0.368) - the 3078 short chat Q&A records taught a one-sentence answer style, which the keyword-coverage
# scorer punishes and which also hides part of the knowledge gain.
#   arm A: same recipe, chat_qa records removed from train            (one variable: chat Q&A)
#   arm B: arm A data, lr 1e-4 instead of 2e-4                        (one variable vs A: lr)
# Each arm: 5 epochs, one checkpoint per epoch (pushed to its own private Hub repo), probe on dev -> gate on test +
# bench v2, same gate as round 10. Logs mirrored to Drive 17_LOGS/live every 30 s; failure keeps the runtime up.
#
# Launch in a notebook cell:  %run /content/arcana/scripts/launch_round.py scripts/round12_ablate.sh
set -uo pipefail
cd /content/arcana
N=/content/drive/MyDrive/ASTARON_NEXUS
SRC=$N/07_DATASETS/probe_eno_v1
DST=$N/07_DATASETS/probe_eno_v1_nochat
BENCH=benchmarks/arcana_bench_v2.jsonl
LIVE=$N/17_LOGS/live
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
mkdir -p "$LIVE"
( while true; do for f in /content/*.log; do [ -s "$f" ] && cp -f "$f" "$LIVE/" 2>/dev/null; done; sleep 30; done ) &
SYNC=$!
fail() { say "ROUND12_FAILED $*"; for f in /content/*.log; do cp -f "$f" "$LIVE/" 2>/dev/null; done; kill $SYNC; exit 1; }

say "ROUND12_START"
GPU_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python3 -c "import vllm, unsloth" 2>/dev/null || { say "installing vllm, unsloth"; pip install -q vllm unsloth > /content/pip_r12.log 2>&1 || fail "pip"; }
for f in "$SRC/train.jsonl" "$SRC/val.jsonl" "$SRC/probe_dev.jsonl" "$SRC/probe_test.jsonl" "$BENCH"; do
  [ -s "$f" ] || fail "missing $f"; done

# dataset without chat Q&A (new version; the round-10 dataset is not touched)
if [ ! -s "$DST/train.jsonl" ]; then
  mkdir -p "$DST"
  python3 - "$SRC" "$DST" <<'PY' || fail "dataset filter"
import json, shutil, sys
src, dst = sys.argv[1], sys.argv[2]
kept = dropped = 0
with open(f"{src}/train.jsonl", encoding="utf-8") as fi, open(f"{dst}/train.jsonl", "w", encoding="utf-8") as fo:
    for ln in fi:
        if not ln.strip():
            continue
        if "messages" in json.loads(ln):
            dropped += 1
            continue
        fo.write(ln); kept += 1
for f in ("val.jsonl", "probe_dev.jsonl", "probe_test.jsonl"):
    shutil.copy(f"{src}/{f}", f"{dst}/{f}")
print(f"DATASET_NOCHAT kept={kept} dropped_chat_qa={dropped}")
PY
fi

run_arm() {  # $1 arm letter, $2 lr
  local ARM=$1 LR=$2
  local RUN=arcana-qwen3_8b-cpt-probeeno-lora128-s42-nochat-lr${LR}
  local CFG=/content/cfg_r12_${ARM}.json EV=/content/eval_v12_${ARM}
  python3 - "$CFG" "$RUN" "$LR" "$GPU_MB" <<'PY' || return 1
import json, sys
cfg_path, run, lr, gpu_mb = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
c = json.load(open("configs/train_probe_eno_v1.json"))
c.update(run=run, dataset="$ROOT/07_DATASETS/probe_eno_v1_nochat", ckpt_dir=f"/content/ckpt/{run}",
         model_dir=f"/content/models_local/{run}", hub_ckpt_repo=f"arcana-foundation/ckpt-{run}", lr=lr)
if gpu_mb < 70000:  # 40 GB card: same effective batch (16), half the micro-batch
    c.update(batch=4, grad_acc=4)
c["_notes"] = f"Round 12 ablation arm: round-10 recipe, chat_qa records removed, lr {lr}."
json.dump(c, open(cfg_path, "w"), indent=1)
PY
  say "ARM_$ARM train lr=$LR"
  local T0=$(date +%s)
  [ -f "$N/08_TRAINING/$RUN/result.json" ] || python3 -m arcana.train --config "$CFG" --root "$N" || return 1
  say "ARM_${ARM}_TRAIN_SECONDS $(( $(date +%s) - T0 ))"
  python3 -m arcana.probe run --base Qwen/Qwen3-8B --ckpt-dir "/content/ckpt/$RUN" --dev "$DST/probe_dev.jsonl" \
    --test "$DST/probe_test.jsonl" --bench $BENCH --out "$EV" --min-gain 0.15 --max-lora-rank 128 || return 1
  mkdir -p "$N/11_EVALUATION/v12_$ARM" && cp "$EV"/*.json "$N/11_EVALUATION/v12_$ARM/"
  say "ARM_${ARM}_DONE"
}

run_arm A 2e-4 || fail "arm A"
run_arm B 1e-4 || fail "arm B"
grep -a "PROBE_GATE\|PROBE_SELECTED" /content/round12_ablate.log | tail -n 4
for f in /content/*.log; do cp -f "$f" "$LIVE/" 2>/dev/null; done
kill $SYNC
say "ROUND12_DONE"
