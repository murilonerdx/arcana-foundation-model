#!/usr/bin/env bash
# Round-10 audit phase 2 - CPU only, read-only (decision results/decisions.jsonl 2026-12-28T03:31Z).
# Token-count proof of truncation, contaminated-id file with asserted clean counts, symmetric k-word length
# control (prefix and best window) with paired bootstrap CIs, unbiased regression grid, round-10 precision facts.
# Writes only to a NEW folder 11_EVALUATION/audit_r10_phase2. Launch:
#   %run /content/arcana/scripts/launch_round.py scripts/audit_r10_phase2.sh
set -uo pipefail
cd /content/arcana
N=/content/drive/MyDrive/ASTARON_NEXUS
OUT=$N/11_EVALUATION/audit_r10_phase2
RUN=arcana-qwen3_8b-cpt-probeeno-lora128-s42
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
fail() { say "AUDIT2_FAILED $*"; cp -f /content/audit_r10_phase2.log "$OUT/" 2>/dev/null; exit 1; }
[ -e "$OUT" ] && OUT=${OUT}_$(date -u +%Y%m%d%H%M)
mkdir -p "$OUT"
say "AUDIT2_START out=$OUT"
# one-time mirror of Drive-only artifacts to the private HF dataset: later jobs need no Drive consent click
python3 scripts/sync_artifacts_hf.py push "$N" || say "SYNC_PUSH_FAILED (non-fatal for this audit)"
python3 -m arcana.audit phase2 --eval-dir "$N/11_EVALUATION/v10" --dataset "$N/07_DATASETS/probe_eno_v1" \
  --data-audit "$N/11_EVALUATION/audit_r10/data_audit.json" --bench benchmarks/arcana_bench_v2.jsonl \
  --out "$OUT" || fail phase2
say "PRECISION_FACTS"
for f in "$N/08_TRAINING/$RUN"/*.json; do echo "== $f"; head -c 3000 "$f"; echo; done 2>/dev/null
grep -aihE "int8|4bit|8bit|bf16|bfloat16|load_in|Unsloth:" "$N"/17_LOGS/live/*.log 2>/dev/null | sort | uniq -c | head -30
cp -f /content/audit_r10_phase2.log "$OUT/"
python3 scripts/sync_artifacts_hf.py put "$OUT" "11_EVALUATION/$(basename "$OUT")" || say "SYNC_PUT_FAILED"
say "AUDIT2_DONE out=$OUT"
