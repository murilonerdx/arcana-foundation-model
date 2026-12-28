#!/usr/bin/env bash
# P0 neutral-prompt + Qwen3-14B size-ceiling eval (owner delegated 2026-12-28). EVALUATION ONLY: no training,
# no weight change, registered ruler unchanged (NEU is a separate condition). Markers: NP_DONE / NP_FAILED.
set -u
cd /content/arcana
export PYTHONPATH=/content/arcana/src
CFG=configs/runs/arcana-qwen3_8b-e1-eval-rp30-s42.json
BV=/content/p0_bv3; DATA=/content/e1_data; AD=/content/e1_adapters/e1-arm; OUT=/content/p0_neutral; LOGS=/content/np_logs
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
mkdir -p "$OUT" "$LOGS"
( while true; do cp -f /content/p0_neutral.log "$LOGS/" 2>/dev/null
    python3 scripts/sync_artifacts_hf.py put "$LOGS" 17_LOGS/p0_neutral >/dev/null 2>&1; sleep 30; done ) &
SYNC=$!
fin() { python3 scripts/sync_artifacts_hf.py put "$OUT" 11_EVALUATION/P0/neutral || say "PUT_FAILED out"
  cp -f /content/p0_neutral.log "$LOGS/"; python3 scripts/sync_artifacts_hf.py put "$LOGS" 17_LOGS/p0_neutral; kill $SYNC; }
fail() { say "NP_FAILED $*"; fin; exit 1; }
say "NP_START"
# hard stop at 2.0 h (eval-only cap, budget-guard GO); kills only this job's python stages, runtime stays on
( sleep 7200; say "NP_HARD_STOP 2h"; pkill -f "arcana.p0_neutral" ) &
STOPPER=$!
for f in $BV/drafts_test.jsonl $DATA/probe_test.jsonl $DATA/arcana_bench_v2.jsonl $DATA/contaminated_ids.json $AD/adapter_config.json; do
  [ -s "$f" ] || fail "preflight missing $f"; done
python3 -c "from huggingface_hub import HfApi; a=HfApi(); print('NP_PREFLIGHT', {m: a.model_info(m).sha for m in ['Qwen/Qwen3-8B','Qwen/Qwen3-14B','mistralai/Mistral-Small-3.2-24B-Instruct-2506','microsoft/phi-4']})" || fail "model shas"
A="--drafts $BV --data $DATA --cfg $CFG --out $OUT"
python3 -m arcana.p0_neutral gen $A --family 8b --adapter $AD || fail gen8
python3 -m arcana.p0_neutral gen $A --family 14b || fail gen14
python3 -m arcana.p0_neutral judge $A || fail judge
python3 -m arcana.p0_neutral bleedjudge $A || fail bleedjudge
python3 -m arcana.p0_neutral stats $A || fail stats
say "NP_DONE"
kill $STOPPER 2>/dev/null
fin
