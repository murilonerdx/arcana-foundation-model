#!/usr/bin/env bash
# Round-10 experimental audit - CPU runtime only (no GPU, no model inference, no training).
# Reads existing artifacts; writes only to a NEW folder 11_EVALUATION/audit_r10 on Drive. Inputs are never modified.
#   1. manifest with sha256 of the round-10 dataset, eval outputs and logs; HF checkpoint file list with LFS sha256
#   2. trainer_state.json of every checkpoint (loss / grad_norm / lr history) - small files only, no weights
#   3. dataset audit: kinds, real Qwen3 token share, answer lengths, duplicates, 8-gram overlap with probe/bench
#   4. paired audits on saved answers: dev base vs each epoch, test base vs best, bench v2 base vs best,
#      plus blinded A/B review sheets for human review
# Launch in a CPU notebook cell:  %run /content/arcana/scripts/launch_round.py scripts/audit_r10.sh
set -uo pipefail
cd /content/arcana
N=/content/drive/MyDrive/ASTARON_NEXUS
DS=$N/07_DATASETS/probe_eno_v1
EV=$N/11_EVALUATION/v10
OUT=$N/11_EVALUATION/audit_r10
RUN=arcana-qwen3_8b-cpt-probeeno-lora128-s42
BENCH=benchmarks/arcana_bench_v2.jsonl
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
fail() { say "AUDIT_FAILED $*"; cp -f /content/audit_r10.log "$OUT/" 2>/dev/null; exit 1; }
[ -e "$OUT" ] && OUT=${OUT}_$(date -u +%Y%m%d%H%M)   # never overwrite an earlier audit
mkdir -p "$OUT"
say "AUDIT_START out=$OUT"
for f in "$DS/train.jsonl" "$DS/probe_dev.jsonl" "$DS/probe_test.jsonl" "$EV/dev_base.json" "$EV/test_base.json" \
         "$EV/test_best.json" "$EV/bench_v2_base.json" "$EV/bench_v2_best.json" "$EV/gate.json" "$BENCH"; do
  [ -s "$f" ] || say "MISSING $f"; done

python3 -m arcana.audit manifest --root "$DS" --root "$EV" --root "$N/17_LOGS/live" --out "$OUT/manifest_drive.jsonl" \
  || fail manifest
[ -d "$N/08_TRAINING/$RUN" ] && python3 -m arcana.audit manifest --root "$N/08_TRAINING/$RUN" --out "$OUT/manifest_training.jsonl"

python3 - "$RUN" "$OUT" <<'PY' || say "HF_STEP_FAILED (non-fatal)"
import json, sys
from huggingface_hub import HfApi, hf_hub_download
run, out = sys.argv[1], sys.argv[2]
repo = f"arcana-foundation/ckpt-{run}"
api = HfApi()
assert api.model_info(repo).private, "checkpoint repo must be private"
files = [f for f in api.list_repo_tree(repo, recursive=True) if hasattr(f, "size")]
with open(f"{out}/manifest_hf_ckpt.jsonl", "w") as fo:
    for f in files:
        fo.write(json.dumps({"path": f.path, "bytes": f.size, "sha256": f.lfs.sha256 if f.lfs else None,
                             "blob_id": f.blob_id}) + "\n")
states = {}
for f in files:
    if f.path.endswith("trainer_state.json"):
        p = hf_hub_download(repo, f.path)
        st = json.load(open(p))
        states[f.path] = {"global_step": st.get("global_step"), "epoch": st.get("epoch"),
                          "log_history": st.get("log_history")}
for f in files:
    if f.path.endswith("adapter_config.json") or f.path.endswith("training_args.json"):
        states[f.path] = json.load(open(hf_hub_download(repo, f.path)))
json.dump(states, open(f"{out}/trainer_states.json", "w"), indent=1)
print(f"HF_OK files={len(files)} trainer_states={sum(k.endswith('trainer_state.json') for k in states)}")
PY

python3 -m arcana.audit data --dataset "$DS" --probe "$DS/probe_dev.jsonl" --probe "$DS/probe_test.jsonl" \
  --bench "$BENCH" --tokenizer Qwen/Qwen3-8B --out "$OUT/data_audit.json" || fail data

for f in "$EV"/dev_checkpoint-*.json; do
  ck=$(basename "$f" .json | sed 's/^dev_//')
  python3 -m arcana.audit pairs --a "$EV/dev_base.json" --b "$f" --items "$DS/probe_dev.jsonl" --scorer v3 \
    --out "$OUT/pairs_dev_${ck}.json" || fail "pairs dev $ck"
done
python3 -m arcana.audit pairs --a "$EV/test_base.json" --b "$EV/test_best.json" --items "$DS/probe_test.jsonl" \
  --scorer v3 --out "$OUT/pairs_test.json" --review-csv "$OUT/review_test.csv" --review-key "$OUT/review_test_KEY.json" \
  || fail "pairs test"
python3 -m arcana.audit pairs --a "$EV/bench_v2_base.json" --b "$EV/bench_v2_best.json" --items "$BENCH" \
  --scorer v2 --out "$OUT/pairs_bench_v2.json" --review-csv "$OUT/review_bench_v2.csv" \
  --review-key "$OUT/review_bench_v2_KEY.json" || fail "pairs bench"

cp -f /content/audit_r10.log "$OUT/"
say "AUDIT_DONE out=$OUT"
