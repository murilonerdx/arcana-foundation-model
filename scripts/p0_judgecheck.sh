#!/usr/bin/env bash
# P0 length + judge checks on bench v3 test (owner order 2026-12-28). EVALUATION ONLY: no training, no router change.
# Markers: JC_DONE / JC_FAILED.
set -u
cd /content/arcana
export PYTHONPATH=/content/arcana/src
CFG=configs/runs/arcana-qwen3_8b-e1-eval-rp30-s42.json
BV=/content/p0_bv3; SRC=/content/p0_eval; OUT=/content/p0_judgecheck; LOGS=/content/jc_logs
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
mkdir -p "$OUT" "$LOGS"
( while true; do cp -f /content/p0_judgecheck.log "$LOGS/" 2>/dev/null
    python3 scripts/sync_artifacts_hf.py put "$LOGS" 17_LOGS/p0_judgecheck >/dev/null 2>&1; sleep 30; done ) &
SYNC=$!
fin() { python3 scripts/sync_artifacts_hf.py put "$OUT" 11_EVALUATION/P0/judgecheck || say "PUT_FAILED out"
  cp -f /content/p0_judgecheck.log "$LOGS/"; python3 scripts/sync_artifacts_hf.py put "$LOGS" 17_LOGS/p0_judgecheck; kill $SYNC; }
fail() { say "JC_FAILED $*"; fin; exit 1; }
say "JC_START"
for f in $BV/drafts_test.jsonl $SRC/base__v3.judged.jsonl $SRC/e1-arm__v3.judged.jsonl; do
  [ -s "$f" ] || fail "preflight missing $f"; done
python3 -c "from huggingface_hub import HfApi; a=HfApi(); print('JC_PREFLIGHT phi4', a.model_info('microsoft/phi-4').sha, 'mistral', a.model_info('mistralai/Mistral-Small-3.2-24B-Instruct-2506').sha)" || fail "judge models"
python3 -m arcana.p0_judgecheck leaks --drafts $BV --src $SRC --out $OUT || fail leaks
python3 -m arcana.p0_judgecheck e0checks --drafts $BV --src $SRC --out $OUT --cfg $CFG || fail e0checks
python3 -m arcana.p0_judgecheck judge2 --drafts $BV --src $SRC --out $OUT || fail judge2
python3 -m arcana.p0_judgecheck stats --drafts $BV --src $SRC --out $OUT || fail stats
say "JC_DONE"
fin
