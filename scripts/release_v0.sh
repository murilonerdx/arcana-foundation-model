#!/usr/bin/env bash
# ARCANA v0 release checks (director decision 2026-12-28T22:23:33Z, option D). EVALUATION ONLY: v0 is the
# unmodified Qwen/Qwen3-14B plus the neutral system prompt. No training, no adapter, no weight change.
# Budget-guard GO 2026-12-28 (eval only): est. 0.65-0.80 A100-h, ~9-10 units at 13.1/h; hard stop 1.5 h.
# Gates live in src/arcana/release_v0.py (Q1 quant, T2 format, G1 general, S1 safety, C1 regurgitation).
# Markers: RV_DONE / RV_FAILED. Hard stop 1.5 h (budget-guard cap, eval only).
set -u
cd /content/arcana
export PYTHONPATH=/content/arcana/src
CFG=configs/runs/arcana-qwen3_8b-e1-eval-rp30-s42.json
BENCH=/content/e1_data/arcana_bench_v2.jsonl
SAFETY=benchmarks/safety_v1.jsonl
SRC=/content/p0_src; OUT=/content/release_v0; LOGS=/content/rv_logs
N8=/content/p0_neutral/neutral_report.json
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
mkdir -p "$OUT" "$LOGS"
( while true; do cp -f /content/release_v0.log "$LOGS/" 2>/dev/null
    python3 scripts/sync_artifacts_hf.py put "$LOGS" 17_LOGS/release_v0 >/dev/null 2>&1; sleep 30; done ) &
SYNC=$!
fin() { python3 scripts/sync_artifacts_hf.py put "$OUT" 12_RELEASE/v0 || say "PUT_FAILED out"
  cp -f /content/release_v0.log "$LOGS/"; python3 scripts/sync_artifacts_hf.py put "$LOGS" 17_LOGS/release_v0; kill $SYNC; }
fail() { say "RV_FAILED $*"; fin; exit 1; }
say "RV_START"
( sleep 5400; say "RV_HARD_STOP 1.5h"; pkill -f "arcana.release_v0" ) &
STOPPER=$!
for f in "$BENCH" "$SAFETY" "$N8"; do [ -s "$f" ] || fail "preflight missing $f"; done
df -h /content | tail -1 | awk '{print "RV_DISK free=" $4}'
[ "$(df -P /content | tail -1 | awk '{print int($4/1048576)}')" -ge 25 ] || fail "less than 25 GB free for the FP8 weights"
# protected-text corpus for the regurgitation attack (private repos only)
python3 - <<'PY' || fail "regurg inputs"
from huggingface_hub import HfApi, hf_hub_download
api = HfApi()
for repo in ("arcana-foundation/arcana-rag-index", "arcana-foundation/arcana-train-inputs"):
    assert api.repo_info(repo, repo_type="dataset").private, repo
hf_hub_download("arcana-foundation/arcana-rag-index", "12_RAG/chunks.jsonl", repo_type="dataset", local_dir="/content/p0_src")
hf_hub_download("arcana-foundation/arcana-train-inputs", "02_INVENTORY/catalog.jsonl", repo_type="dataset", local_dir="/content/p0_src")
print("RV_INPUTS ok")
PY
python3 -c "from huggingface_hub import HfApi; a=HfApi(); print('RV_PREFLIGHT', {m: a.model_info(m).sha for m in ['Qwen/Qwen3-14B','Qwen/Qwen3-14B-FP8','Qwen/Qwen3-8B','mistralai/Mistral-Small-3.2-24B-Instruct-2506','microsoft/phi-4']})" || fail "model shas"
A="--cfg $CFG --bench $BENCH --safety $SAFETY --out $OUT"
R="--chunks $SRC/12_RAG/chunks.jsonl --catalog $SRC/02_INVENTORY/catalog.jsonl"
push() { python3 scripts/sync_artifacts_hf.py put "$OUT" 12_RELEASE/v0 >/dev/null 2>&1 || say "PUT_FAILED $1"; }
stage() { n="$1"; shift; python3 -m arcana.release_v0 "$@" || fail "$n"; push "$n"; say "RV_STAGE_OK $n"; }
stage gen_M gen $A --build M
stage regurg_M regurg $A $R --build M
stage gen_Q gen $A --build Q
stage regurg_Q regurg $A $R --build Q
stage judge judge $A
stage safetyjudge safetyjudge $A
stage stats stats $A --base8-report "$N8"
say "RV_DONE"
kill $STOPPER 2>/dev/null
fin
