#!/usr/bin/env bash
# Blinded C1/C6 classification with the Session B judge model + E2 branch rule (director 2026-12-28T17:16:27Z).
set -u
cd /content/arcana
export PYTHONPATH=/content/arcana/src
CFG=configs/runs/arcana-qwen3_8b-e1-post-s42.json; OUT=/content/e1_post; LOGS=/content/e1p_logs
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
mkdir -p "$LOGS"
( while true; do cp -f /content/e1_post_classify.log "$LOGS/" 2>/dev/null
    python3 scripts/sync_artifacts_hf.py put "$LOGS" 17_LOGS/e1post >/dev/null 2>&1; sleep 60; done ) &
SYNC=$!
fin() { cp -f /content/e1_post_classify.log "$LOGS/"; python3 scripts/sync_artifacts_hf.py put "$LOGS" 17_LOGS/e1post; kill $SYNC; }
say "E1C_START"
[ -f "$OUT/classify_blind.jsonl" ] || { say "E1C_FAILED no classify_blind.jsonl"; fin; exit 1; }
python3 -m arcana.e1_post classify --cfg $CFG --out "$OUT" || { say "E1C_FAILED classify"; fin; exit 1; }
python3 scripts/sync_artifacts_hf.py put "$OUT" 11_EVALUATION/E1_post || say "PUT_FAILED"
say "E1C_DONE"
fin
