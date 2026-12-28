#!/usr/bin/env bash
# E2 SOURCE data build (decisions 2026-12-28T17:16:27Z + 17:36:00Z). GPU (vLLM Qwen3-8B greedy) + CPU filters.
# Output: NEW private dataset arcana-foundation/probe_eno_rp30src (never overwrites). Runtime kept on (owner order).
# Markers: E2D_DONE / E2D_FAILED / E2D_DOMAIN_SHORT (<100k domain tokens: director re-decides).
set -u
cd /content/arcana
export PYTHONPATH=/content/arcana/src
HFA=/content/hfa; DATA=/content/e1_data; W=/content/e2_data; LOGS=/content/e2d_logs
BASE_REV=946bc9ac74a6c1f8cf012497c503a119b2fcf2eb
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
mkdir -p "$W" "$LOGS"
( while true; do cp -f /content/e2_data.log "$LOGS/" 2>/dev/null
    python3 scripts/sync_artifacts_hf.py put "$LOGS" 17_LOGS/e2d >/dev/null 2>&1; sleep 60; done ) &
SYNC=$!
fin() { cp -f /content/e2_data.log "$LOGS/"; python3 scripts/sync_artifacts_hf.py put "$LOGS" 17_LOGS/e2d; kill $SYNC; }
fail() { say "E2D_FAILED $*"; python3 scripts/sync_artifacts_hf.py put "$W" 11_EVALUATION/E2/data; fin; exit 1; }
say "E2D_START"
[ -f "$DATA/probe_test.jsonl" ] || fail "eval data $DATA missing"
[ -f "$HFA/07_DATASETS/probe_eno_v1/train.jsonl" ] || python3 scripts/sync_artifacts_hf.py pull "$HFA" 07_DATASETS/probe_eno_v1 || fail "pull v1"
GEN=$HFA/11_EVALUATION/E1/session_a/replay/replay.jsonl
[ -f "$GEN" ] || python3 scripts/sync_artifacts_hf.py pull "$HFA" 11_EVALUATION/E1/session_a || fail "pull session_a"
[ -f "$GEN" ] || fail "no E1 general replay.jsonl"
if [ ! -f "$W/dom/domain.jsonl" ]; then
  python3 -m arcana.e2 domain --evals "$DATA/arcana_bench_v2.jsonl" "$DATA/probe_dev.jsonl" "$DATA/probe_test.jsonl" \
    --general "$GEN" --copy-sources "$HFA/07_DATASETS/probe_eno_v1/train.jsonl" --base-revision $BASE_REV \
    --out "$W/dom" || fail "domain"
fi
python3 scripts/sync_artifacts_hf.py put "$W/dom" 11_EVALUATION/E2/data/dom || say "PUT_FAILED dom"
python3 -m arcana.e2 mix --src "$HFA/07_DATASETS/probe_eno_v1" --general "$GEN" --domain "$W/dom/domain.jsonl" \
  --out "$W/probe_eno_rp30src" --hub-repo arcana-foundation/probe_eno_rp30src
RC=$?
if [ $RC -eq 6 ]; then say "E2D_DOMAIN_SHORT"; fin; exit 0; fi
[ $RC -eq 0 ] || fail "mix"
cp -f "$W/probe_eno_rp30src/manifest.json" "$W/dom/mix_manifest.json"
python3 scripts/sync_artifacts_hf.py put "$W/dom" 11_EVALUATION/E2/data/dom || say "PUT_FAILED manifest"
python3 -c "from huggingface_hub import HfApi; print('E2D_DATASET_SHA', HfApi().repo_info('arcana-foundation/probe_eno_rp30src', repo_type='dataset').sha)"
say "E2D_DONE"
fin
