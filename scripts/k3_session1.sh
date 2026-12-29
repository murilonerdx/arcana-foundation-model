#!/usr/bin/env bash
# cpt_k3 PROXY, GPU session 1 (director decision 2026-12-29T00:36:00Z, action GPU-S1). NO TRAINING in this session.
#   1. teacher run (Mistral-Small-3.2) on the 979 selected chunks -> cpt_k3proxy (tradition cap, contrastive vs a
#      random other tradition, probe split, no page replay)                                 -> D1 checked, stop on fail
#   2. 14B self-replay (oasst2 prompts answered by Qwen3-14B) at 30% of the final mix
#   3. mix + decontamination (8-gram + LCS + e5 embedding) against every eval set           -> D2 report
#   4. headroom: untrained Qwen3-14B on probe_test, judged; J must be <= 0.70              -> stop on fail
#   5. push the decontaminated dataset to a PRIVATE HF repo and print its commit sha (pins the run config)
# Run config: configs/runs/arcana-qwen3_14b-cpt-k3proxy_rp30-lora128-s42.yaml. Markers: K3S1_DONE / K3S1_FAILED /
# K3S1_STOP (a pre-registered check failed: no training follows). Hard stop: K3S1_HARD_STOP_S seconds.
set -u
cd /content/arcana
export PYTHONPATH=/content/arcana/src
HF_TOKEN="${HF_TOKEN:-$(python3 -c 'from huggingface_hub import get_token; print(get_token() or "")')}"
export HF_TOKEN
SRC=/content/p0_src; BV=/content/p0_bv3; DATA=/content/e1_data; K3=/content/k3
OUT=$K3/cpt_k3proxy; RP=$K3/replay; MIX=$K3/cpt_k3proxy_rp30; EV=$K3/eval; LOGS=/content/k3s1_logs
CFG=configs/runs/arcana-qwen3_8b-e1-eval-rp30-s42.json    # eval ruler (max tokens, judge, P1 instruction)
BASE_REV=40c069824f4251a91eefaf281ebe4c544efd3e18          # Qwen/Qwen3-14B, pinned in the run config
DSREPO=arcana-foundation/magia-dataset-cpt-k3proxy
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
push() { python3 scripts/sync_artifacts_hf.py put "$1" "$2" >/dev/null 2>&1 || say "PUT_FAILED $2"; }
mkdir -p "$OUT" "$RP" "$MIX" "$EV" "$LOGS"
( while true; do cp -f /content/k3_session1.log "$LOGS/" 2>/dev/null; push "$LOGS" 17_LOGS/k3_session1; sleep 30; done ) &
SYNC=$!
STOPPER=""
finish() { [ -n "$STOPPER" ] && kill "$STOPPER" 2>/dev/null; push "$OUT" 07_DATASETS/cpt_k3proxy_work
  push "$EV" 11_EVALUATION/K3/session1; cp -f /content/k3_session1.log "$LOGS/"; push "$LOGS" 17_LOGS/k3_session1
  kill $SYNC 2>/dev/null; }
fail() { say "K3S1_FAILED $*"; finish; exit 1; }
stop() { say "K3S1_STOP $*"; finish; exit 0; }
say "K3S1_START"
# hard stop 6300 s (budget guard); kills this job's stages AND the vLLM engine child, never the runtime
( sleep "${K3S1_HARD_STOP_S:-6300}"; say "K3S1_HARD_STOP"
  pkill -f "arcana.augcpt2|arcana.selfreplay|arcana.k3eval|arcana.decontam"; sleep 5; pkill -9 -f "VLLM::EngineCore" ) &
STOPPER=$!

# preflight
for f in "$SRC/12_RAG/chunks.jsonl" "$SRC/02_INVENTORY/catalog.jsonl" "$K3/heldout_docs_k3.txt" "$K3/evalset.jsonl" \
         "$DATA/arcana_bench_v2.jsonl" "$DATA/probe_dev.jsonl" "$DATA/probe_test.jsonl" "$BV/drafts_dev.jsonl" \
         "$BV/drafts_test.jsonl" benchmarks/safety_v1.jsonl benchmarks/safety_v1b_heldout.jsonl "$CFG" \
         scripts/sync_artifacts_hf.py; do [ -s "$f" ] || fail "preflight missing $f"; done
say "K3S1_CODE $(git rev-parse --short HEAD)"
[ "$(df -P /content | tail -1 | awk '{print int($4/1048576)}')" -ge 60 ] || fail "less than 60 GB free disk"
# C6: never overwrite a dataset: the target repo must not exist yet
python3 -c "from huggingface_hub import HfApi; import sys; sys.exit(1 if HfApi().repo_exists('$DSREPO', repo_type='dataset') else 0)" \
  || fail "dataset repo $DSREPO already exists: refusing to overwrite (use a new name)"
[ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" -eq 0 ] || fail "GPU busy (orphan process)"
df -h /content | tail -1 | awk '{print "K3S1_DISK free=" $4}'
python3 -c "from huggingface_hub import HfApi; a=HfApi(); print('K3S1_PREFLIGHT', {m: a.model_info(m).sha for m in ['Qwen/Qwen3-14B','mistralai/Mistral-Small-3.2-24B-Instruct-2506']})" || fail "model shas"
python3 -c "import vllm; print('K3S1_VLLM', vllm.__version__)"

# 1. teacher run (the generator never opens a bench file: held-out docs come from k3prep as a plain id list)
T=$(date +%s)
python3 -m arcana.augcpt2 --rag "$SRC/12_RAG" --catalog "$SRC/02_INVENTORY/catalog.jsonl" --out "$OUT" \
  --target-tokens 1000000 --heldout-list "$K3/heldout_docs_k3.txt" --trad-cap 0.20 --contrast-trad \
  --dataset-name cpt_k3proxy --probe --chat-qa --replay-share 0 --backend vllm --max-model-len 6144 --batch 256 \
  || fail "augcpt2"   # no --nli-model: deviation recorded 2026-12-29T01:20:00Z (NLI would drop every contrastive denial)
say "K3S1_TEACHER_SECONDS $(( $(date +%s) - T ))"; push "$OUT" 07_DATASETS/cpt_k3proxy_work
python3 - "$OUT/manifest.json" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
d1 = (m.get("tradition_cap") or {}).get("D1") or {}
print("K3S1_D1", json.dumps(d1), "tokens_est", m.get("total_tokens_est"))
sys.exit(0 if d1.get("pass") else 3)
PY
[ $? -eq 0 ] || stop "D1 failed (tradition balance): no replay, no training"

# 2. self-replay with the 14B at 30% of the final mix: replay = domain tokens x 0.30 / 0.70
TGT=$(python3 -c "import json; m=json.load(open('$OUT/manifest.json')); print(int(m['total_tokens_est']*0.30/0.70))")
say "K3S1_REPLAY_TARGET $TGT"
python3 -m arcana.selfreplay prompts --evals "$DATA/arcana_bench_v2.jsonl" "$OUT/probe_dev.jsonl" "$OUT/probe_test.jsonl" \
  --out "$RP" || fail "replay prompts"
python3 -m arcana.selfreplay gen --prompts "$RP/prompts.jsonl" --base Qwen/Qwen3-14B --base-revision $BASE_REV \
  --copy-sources "$OUT/train.jsonl" --target-tokens "$TGT" --out "$RP" || fail "replay gen"
push "$RP" 07_DATASETS/cpt_k3proxy_replay

# 3. mix, then decontaminate the mix against every eval set (leaked questions removed, facts kept)
python3 -m arcana.selfreplay mix --src "$OUT" --replay "$RP/replay.jsonl" --out "$MIX" || fail "mix"
python3 -m arcana.k3prep evalset --bench-v2 "$DATA/arcana_bench_v2.jsonl" --bv3 "$BV" \
  --probe "$DATA/probe_dev.jsonl" "$DATA/probe_test.jsonl" "$OUT/probe_dev.jsonl" "$OUT/probe_test.jsonl" \
  --safety benchmarks/safety_v1.jsonl benchmarks/safety_v1b_heldout.jsonl --out "$K3/evalset_full.jsonl" || fail "evalset"
python3 -m arcana.decontam --train "$MIX/train.jsonl" --eval "$K3/evalset_full.jsonl" --out "$EV/decontam_report.json" \
  --write-clean "$MIX/train.clean.jsonl" --embed || fail "decontam"
python3 - "$EV/decontam_report.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
print("K3S1_D2", json.dumps({k: r[k] for k in r if isinstance(r[k], (int, float, str))})[:600])
PY
mv "$MIX/train.jsonl" "$MIX/train.prededup.jsonl" && mv "$MIX/train.clean.jsonl" "$MIX/train.jsonl"
cp "$MIX/manifest.json" "$EV/cpt_k3proxy_rp30_manifest.json"; push "$EV" 11_EVALUATION/K3/session1

# 4. headroom: the untrained 14B on probe_test (pre-registered: J <= 0.70, else no training)
python3 -m arcana.k3eval gen --k3 "$OUT" --bench "$DATA/arcana_bench_v2.jsonl" --bv3 "$BV" --cfg $CFG --out "$EV" \
  --name base --base-revision $BASE_REV --splits probe_test || fail "headroom gen"
python3 -m arcana.k3eval judge --k3 "$OUT" --bench "$DATA/arcana_bench_v2.jsonl" --bv3 "$BV" --cfg $CFG --out "$EV" || fail "headroom judge"
python3 -m arcana.k3eval headroom --k3 "$OUT" --bench "$DATA/arcana_bench_v2.jsonl" --bv3 "$BV" --cfg $CFG --out "$EV" || fail "headroom"
python3 -c "import json,sys; sys.exit(0 if json.load(open('$EV/headroom.json'))['pass'] else 3)" \
  || stop "headroom failed (the 14B already knows these facts, J > 0.70): CPT not worth running"
push "$EV" 11_EVALUATION/K3/session1
mv "$EV/base.jsonl" "$EV/base_probe_test_headroom.jsonl"; mv "$EV/base.judged.jsonl" "$EV/base_probe_test_headroom.judged.jsonl"

# 5. private dataset repo; the printed sha pins the run config
python3 - "$MIX" "$DSREPO" <<'PY'
import sys
from huggingface_hub import HfApi
d, repo = sys.argv[1], sys.argv[2]
api = HfApi()
api.create_repo(repo, repo_type="dataset", private=True, exist_ok=False)  # never overwrite an existing dataset
assert api.repo_info(repo, repo_type="dataset").private, f"{repo} must be private"
api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=d, commit_message="cpt_k3proxy_rp30 (decontaminated)",
                  allow_patterns=["train.jsonl", "val.jsonl", "manifest.json"])
info = api.repo_info(repo, repo_type="dataset")
assert info.private, "repo must still be private"
print("K3S1_DATASET_SHA", info.sha)
PY
[ $? -eq 0 ] || fail "dataset push"
say "K3S1_DONE"
finish
