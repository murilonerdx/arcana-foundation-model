#!/usr/bin/env bash
# P0 full audit on bench v3 drafts: manifest, contamination, base vs E1 per domain, router fit on dev only,
# human-review sheet. EVALUATION ONLY - no training, no weight change. Runtime kept on (owner order).
# Markers: P0E_DONE / P0E_FAILED.
set -u
cd /content/arcana
export PYTHONPATH=/content/arcana/src
CFG=configs/runs/arcana-qwen3_8b-e1-eval-rp30-s42.json
BV=/content/p0_bv3; OUT=/content/p0_eval; LOGS=/content/p0e_logs; DATA=/content/e1_data
AD=/content/e1_adapters/e1-arm; E1B=/content/e1b_out/judged
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
mkdir -p "$OUT" "$LOGS"
( while true; do cp -f /content/p0_eval.log "$LOGS/" 2>/dev/null
    python3 scripts/sync_artifacts_hf.py put "$LOGS" 17_LOGS/p0_eval >/dev/null 2>&1; sleep 30; done ) &
SYNC=$!
fin() { python3 scripts/sync_artifacts_hf.py put "$OUT" 11_EVALUATION/P0/v3_eval || say "PUT_FAILED out"
  cp -f /content/p0_eval.log "$LOGS/"; python3 scripts/sync_artifacts_hf.py put "$LOGS" 17_LOGS/p0_eval; kill $SYNC; }
fail() { say "P0E_FAILED $*"; fin; exit 1; }
say "P0E_START"
for k in $(seq 1 90); do grep -aq 'P0_DONE\|P0_FAILED' /content/p0_ruler.log && break; sleep 20; done
grep -aq 'P0_DONE' /content/p0_ruler.log || fail "P0 bench v3 drafts not done"
[ -s "$BV/drafts_dev.jsonl" ] && [ -s "$BV/drafts_test.jsonl" ] || fail "drafts missing"
[ -f "$AD/adapter_config.json" ] || fail "E1 adapter missing"
for f in $DATA/probe_dev.jsonl $DATA/probe_test.jsonl $DATA/arcana_bench_v2.jsonl $E1B/base__P1__test.jsonl \
         $E1B/e1-arm__P1__test.jsonl $E1B/base__P1__bench.jsonl $E1B/e1-arm__P1__bench.jsonl; do
  [ -s "$f" ] || fail "preflight missing $f"; done
python3 -c "from huggingface_hub import HfApi; print('P0E_PREFLIGHT judge', HfApi().model_info('mistralai/Mistral-Small-3.2-24B-Instruct-2506').sha)" || fail "judge model"
pip install -q scikit-learn sentence-transformers >/dev/null 2>&1
python3 - <<'PY' || fail "E1 train data"
from huggingface_hub import HfApi, snapshot_download
repo = "arcana-foundation/probe_eno_rp30"
assert HfApi().repo_info(repo, repo_type="dataset").private, repo
snapshot_download(repo, repo_type="dataset", revision="b0bedec3851aca59deeb185cff6d86644f5333d5",
                  local_dir="/content/p0e_train")
print("P0E_TRAIN_DATA ok")
PY
TRAIN=$(find /content/p0e_train -name '*.jsonl' | tr '\n' ' ')
python3 -m arcana.p0_eval manifest --drafts $BV --out $OUT || fail manifest
python3 -m arcana.p0_eval contam --drafts $BV --out $OUT --train $TRAIN || fail contam
python3 -m arcana.p0_eval gen --drafts $BV --out $OUT --cfg $CFG --adapter $AD || fail gen
python3 -m arcana.p0_eval judge --drafts $BV --out $OUT --cfg $CFG || fail judge
python3 -m arcana.p0_eval stats --drafts $BV --out $OUT || fail stats
python3 -m arcana.p0_eval router --drafts $BV --out $OUT --data $DATA --e1b $E1B || fail router
python3 -m arcana.p0_eval review --drafts $BV --out $OUT --n 40 || fail review
say "P0E_DONE"
fin
