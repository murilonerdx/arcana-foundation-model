#!/usr/bin/env bash
# E1 post-hoc checks on the runtime that ran Session B (director decision 2026-12-28T17:16:27Z).
# Length-control judge (GPU, same judge as Session B) + CPU stats + blinded dumps. Descriptive only.
# Runtime is kept on (owner order); failures print E1P_FAILED and leave the machine up.
set -u
cd /content/arcana
export PYTHONPATH=/content/arcana/src
CFG=configs/runs/arcana-qwen3_8b-e1-post-s42.json
SRC=/content/e1b_out; DATA=/content/e1_data; OUT=/content/e1_post; LOGS=/content/e1p_logs; HFA=/content/hfa
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
mkdir -p "$OUT" "$LOGS"
( while true; do cp -f /content/e1_post.log "$LOGS/" 2>/dev/null
    python3 scripts/sync_artifacts_hf.py put "$LOGS" 17_LOGS/e1post >/dev/null 2>&1; sleep 60; done ) &
SYNC=$!
fin() { cp -f /content/e1_post.log "$LOGS/"; python3 scripts/sync_artifacts_hf.py put "$LOGS" 17_LOGS/e1post; kill $SYNC; }
fail() { say "E1P_FAILED $*"; python3 scripts/sync_artifacts_hf.py put "$OUT" 11_EVALUATION/E1_post; fin; exit 1; }
say "E1P_START"
if [ ! -d "$SRC/judged" ]; then
  python3 scripts/sync_artifacts_hf.py pull "$HFA" 11_EVALUATION/E1/session_b || fail "pull session_b"
  SRC="$HFA/11_EVALUATION/E1/session_b"
fi
[ -f "$DATA/probe_test.jsonl" ] || fail "data folder $DATA missing (Session B inputs)"
python3 -m arcana.e1_post prep-trunc --src "$SRC" --out "$OUT" || fail "prep-trunc"
python3 -m arcana.e0 judge --cfg $CFG --data "$DATA" --out "$OUT" || fail "judge"
python3 -m arcana.e1_post stats --cfg $CFG --data "$DATA" --src "$SRC" --out "$OUT" || fail "stats"
python3 scripts/sync_artifacts_hf.py put "$OUT" 11_EVALUATION/E1_post || fail "push"
say "E1P_DONE"
fin
