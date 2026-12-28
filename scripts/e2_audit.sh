#!/usr/bin/env bash
# E2 data audit + E1 failure analysis (owner directive E2+, 2026-12-28). NO training. Read-only on artifacts.
# Reuses VM files from E1 Session B / E2 data build, else pulls them from private HF. Runtime kept on (owner order).
# Markers: E2A_DONE / E2A_FAILED.
set -u
cd /content/arcana
export PYTHONPATH=/content/arcana/src
CFG=configs/runs/arcana-qwen3_8b-e1-eval-rp30-s42.json
HFA=/content/hfa; DATA=/content/e1_data; OUT=/content/e2_audit; LOGS=/content/e2a_logs
MIX=/content/e2_data/probe_eno_rp30src/train.jsonl; DOM=/content/e2_data/dom
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
mkdir -p "$OUT" "$LOGS"
( while true; do cp -f /content/e2_audit.log "$LOGS/" 2>/dev/null
    python3 scripts/sync_artifacts_hf.py put "$LOGS" 17_LOGS/e2a >/dev/null 2>&1; sleep 60; done ) &
SYNC=$!
fin() { python3 scripts/sync_artifacts_hf.py put "$OUT" 11_EVALUATION/E2/audit || say "PUT_FAILED"
  cp -f /content/e2_audit.log "$LOGS/"; python3 scripts/sync_artifacts_hf.py put "$LOGS" 17_LOGS/e2a; kill $SYNC; }
fail() { say "E2A_FAILED $*"; fin; exit 1; }
say "E2A_START"
[ -f "$MIX" ] || python3 - <<'PY' || fail "mix snapshot"
from huggingface_hub import HfApi, snapshot_download
r = "arcana-foundation/probe_eno_rp30src"
assert HfApi().repo_info(r, repo_type="dataset").private
snapshot_download(r, repo_type="dataset", revision="fe1b84a6d781d7c3ce050cdd54eb2be31b935ca7",
                  local_dir="/content/e2_data/probe_eno_rp30src")
PY
[ -f "$DOM/domain_meta.json" ] || { python3 scripts/sync_artifacts_hf.py pull "$HFA" 11_EVALUATION/E2/data && mkdir -p "$DOM" && cp -n "$HFA/11_EVALUATION/E2/data/dom/"* "$DOM/"; } || fail "dom meta"
[ -f "$HFA/07_DATASETS/probe_eno_v1/train.jsonl" ] || python3 scripts/sync_artifacts_hf.py pull "$HFA" 07_DATASETS/probe_eno_v1 || fail "v1"
[ -d /content/e1b_out/judged ] || { python3 scripts/sync_artifacts_hf.py pull "$HFA" 11_EVALUATION/E1/session_b && mkdir -p /content/e1b_out && cp -rn "$HFA/11_EVALUATION/E1/session_b/." /content/e1b_out/; } || fail "e1 judged"
python3 -m arcana.e2_audit data --mix "$MIX" --meta "$DOM/domain_meta.json" --r10 "$HFA/07_DATASETS/probe_eno_v1/train.jsonl" \
  --bench "$DATA/arcana_bench_v2.jsonl" --out "$OUT" || fail "data"
python3 -m arcana.e2_audit e1 --judged /content/e1b_out/judged --bench "$DATA/arcana_bench_v2.jsonl" --out "$OUT" || fail "e1"
python3 scripts/sync_artifacts_hf.py put "$OUT" 11_EVALUATION/E2/audit || say "PUT_FAILED cpu"
AD=/content/e1_adapters/e1-arm
[ -f "$AD/adapter_config.json" ] || python3 - <<'PY' || fail "e1 adapter"
import glob, shutil
from huggingface_hub import HfApi, snapshot_download
r = "arcana-foundation/ckpt-arcana-qwen3_8b-cpt-probeeno_rp30-lora128-s42"
assert HfApi().model_info(r).private
snapshot_download(r, local_dir="/content/e1_adapters/_arm", allow_patterns=["checkpoints/*"],
                  ignore_patterns=["*optimizer.pt", "*scheduler.pt", "*rng_state*"])
cks = glob.glob("/content/e1_adapters/_arm/checkpoints/checkpoint-*")
assert len(cks) == 1, cks
shutil.copytree(cks[0], "/content/e1_adapters/e1-arm", dirs_exist_ok=True)
PY
python3 -m arcana.e2_audit gen --cfg $CFG --data "$DATA" --adapter "$AD" --out "$OUT" || fail "gen"
python3 -m arcana.e2_audit judge --cfg $CFG --data "$DATA" --mix "$MIX" --out "$OUT" || fail "judge"
python3 -m arcana.e2_audit stats --cfg $CFG --data "$DATA" --out "$OUT" || fail "stats"
say "E2A_DONE"
fin
