#!/usr/bin/env bash
# Trigger: wait for round 10 (Enochian probe) to finish, read its gate, then
#   PASS  -> size round 11 (all categories) from the MEASURED round-10 timings and launch it
#   other -> launch nothing
# and always end with CHAIN_DONE, which the notebook auto-off thread turns into runtime.unassign().
#
# Sizing (rule 2: from measured throughput, not guesses):
#   teacher s/chunk = TEACHER_AND_BUILD_SECONDS / PLAN chunks      (round 10)
#   train   s/chunk = TRAIN_SECONDS / PLAN chunks * 4/5            (round 11 runs 4 epochs, round 10 ran 5)
#   fixed         = PROBE_SECONDS + SETUP_SECONDS                  (probe cost does not grow with the dataset)
#   chunks        = (MAX_HOURS*3600 - fixed) / (teacher + train)   capped by MAX_CHUNKS_CAP
# MAX_HOURS default 14 = owner budget cap per training run [policy]. Units = hours x the A100 rate shown in Colab.
#
# Launch in a notebook cell:  %run /content/arcana/scripts/launch_round.py scripts/round10_then_11.sh
set -uo pipefail
L10=/content/round10_eno.log
GATE=/content/eval_v10/gate.json
MAX_HOURS=${MAX_HOURS:-14}
SETUP_SECONDS=${SETUP_SECONDS:-1200}
MAX_CHUNKS_CAP=${MAX_CHUNKS_CAP:-20000}
TOKENS_PER_CHUNK=${TOKENS_PER_CHUNK:-1000}
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
LIVE=/content/drive/MyDrive/ASTARON_NEXUS/17_LOGS/live
persist() { mkdir -p "$LIVE" 2>/dev/null && for f in /content/*.log; do cp -f "$f" "$LIVE/" 2>/dev/null; done; }
# logs leave the VM before the auto-off can unassign it (the round-10 log was lost that way on 2026-12-28)

say "CHAIN_WAIT round 10"
while ! grep -qa "ROUND10_DONE" "$L10" 2>/dev/null; do
  if ! pgrep -f "round10_eno.sh" >/dev/null; then
    sleep 30
    grep -qa "ROUND10_DONE" "$L10" 2>/dev/null && break
    say "ROUND10_ENDED_WITHOUT_DONE (crash or stop) - round 11 not launched"
    tail -n 5 "$L10" 2>/dev/null
    persist; say "CHAIN_DONE"; exit 0
  fi
  sleep 60
done

VERDICT=$(python3 -c "import json;print(json.load(open('$GATE'))['decision']['verdict'])" 2>/dev/null || echo MISSING)
say "ROUND10_GATE $VERDICT"
grep -a "PROBE_GATE" "$L10" | tail -n 1
if [ "$VERDICT" != "PASS" ]; then
  say "round 11 not launched (gate $VERDICT): no further knowledge-training spend"
  persist; say "CHAIN_DONE"; exit 0
fi

num() { grep -a "$1" "$L10" | tail -n 1 | grep -oE "$2[0-9]+" | grep -oE "[0-9]+"; }
CH=$(num "PLAN chunks=" "chunks=")
TT=$(num "TEACHER_AND_BUILD_SECONDS" "SECONDS ")
TR=$(num "TRAIN_SECONDS" "SECONDS ")
PR=$(num "PROBE_SECONDS" "SECONDS ")
if [ -z "$CH" ] || [ -z "$TT" ] || [ -z "$TR" ] || [ -z "$PR" ]; then
  say "SIZING_INPUTS_MISSING ch=$CH teacher=$TT train=$TR probe=$PR - round 11 not launched"
  persist; say "CHAIN_DONE"; exit 0
fi
read -r CHUNKS EST_H <<<"$(python3 - "$CH" "$TT" "$TR" "$PR" "$MAX_HOURS" "$SETUP_SECONDS" "$MAX_CHUNKS_CAP" <<'PY'
import sys
ch, tt, tr, pr, h, setup, cap = (float(x) for x in sys.argv[1:])
per = tt / ch + tr / ch * 4 / 5
fixed = pr + setup
n = int(min(cap, max(0, (h * 3600 - fixed) / per)))
print(n, round((fixed + n * per) / 3600, 2))
PY
)"
say "SIZING r10: chunks=$CH teacher_s=$TT train_s=$TR probe_s=$PR -> r11 chunks=$CHUNKS est_hours=$EST_H (cap ${MAX_HOURS} h)"
if [ "${CHUNKS:-0}" -le "$CH" ]; then
  say "round 11 would not be larger than round 10 within the cap - not launched"
  persist; say "CHAIN_DONE"; exit 0
fi

GPU_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
if [ "${GPU_MB:-0}" -lt 70000 ]; then
  say "GPU_TOO_SMALL ${GPU_MB} MiB: round 11 (teacher 24B + r128 training sized on an 80 GB A100) needs 80 GB - not launched"
  persist; say "CHAIN_DONE"; exit 0
fi

export TARGET_TOKENS=$(( CHUNKS * TOKENS_PER_CHUNK ))
export MAX_CHUNKS=$(( CHUNKS * 11 / 10 ))
say "ROUND11_LAUNCH TARGET_TOKENS=$TARGET_TOKENS MAX_CHUNKS=$MAX_CHUNKS"
cd /content/arcana && git pull -q --ff-only || true
bash scripts/round11_full.sh >> /content/round11_full.log 2>&1
say "ROUND11_EXIT $? (log /content/round11_full.log)"
tail -n 3 /content/round11_full.log
persist; say "CHAIN_DONE"
