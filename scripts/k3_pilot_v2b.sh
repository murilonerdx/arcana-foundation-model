#!/usr/bin/env bash
# cpt_k3 generator v2b PILOT (director decision 2026-12-29T02:35:12Z, action GPU-1). NO TRAINING.
# Changes vs pilot v2 (one change on the filter side, decided before any v2b data):
#   - NLI aggregation best_window (v1 "max" vetoed correct sentences via unrelated windows), STARTERS plurals fix
#   - chunk domain/tradition from the blind per-document relabel (classifier failed S-a and is not used)
#   - fresh 200-chunk pool disjoint from the 979 v1 and 130 pilot v2 chunks (built by scripts/k3_v2b_prep.sh)
# Phase 1 (diagnostic only, not a gate): re-filter the cached pilot v2 generations with best_window.
# Phase 2: teacher v2 on the fresh pool -> pilot_kept.jsonl, S-c printed, sentence log, D3 v2 sheet (60 rows).
# Gates (unchanged): S-c >= 40%; S-b = D3 by the auditor, 60 rows, <= 3 ungrounded, 0 copy.
# Markers: KB_DONE / KB_FAILED. Hard stop KB_HARD_STOP_S (default 1800 s = 0.5 h).
set -u
cd /content/arcana
export PYTHONPATH=/content/arcana/src
HF_TOKEN="${HF_TOKEN:-$(python3 -c 'from huggingface_hub import get_token; print(get_token() or "")')}"
export HF_TOKEN
SRC=/content/p0_src; K3=/content/k3; PREP=$K3/pilot_v2b; OUT=$K3/pilot_v2b_run; LOGS=/content/kb_logs
NLI=MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7
BASE="--rag $SRC/12_RAG --catalog $SRC/02_INVENTORY/catalog.jsonl --target-tokens 1000000 --heldout-list $K3/heldout_docs_k3.txt"
GEN="--gen-v2 --no-contrast --probe --chat-qa --replay-share 0 --backend vllm --max-model-len 6144 --batch 256 \
  --nli-model $NLI --nli-agg best_window --sentence-log --private-names configs/k3/private_names.txt"
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
push() { python3 scripts/sync_artifacts_hf.py put "$1" "$2" >/dev/null 2>&1 || say "PUT_FAILED $2"; }
[ -e "$OUT" ] && { say "KB_FAILED dir $OUT exists: use a new dir"; exit 1; }
mkdir -p "$OUT" "$LOGS"
( while true; do cp -f /content/k3_pilot_v2b.log "$LOGS/" 2>/dev/null; push "$LOGS" 17_LOGS/k3_pilot_v2b; sleep 30; done ) &
SYNC=$!
STOPPER=""
finish() { [ -n "$STOPPER" ] && kill "$STOPPER" 2>/dev/null; push "$OUT" 11_EVALUATION/K3/pilot_v2b_run_private
  cp -f /content/k3_pilot_v2b.log "$LOGS/"; push "$LOGS" 17_LOGS/k3_pilot_v2b; kill $SYNC 2>/dev/null; }
fail() { say "KB_FAILED $*"; finish; exit 1; }
say "KB_START"
( sleep "${KB_HARD_STOP_S:-1800}"; say "KB_HARD_STOP"; pkill -f "arcana.augcpt2"; sleep 5; pkill -9 -f "VLLM::EngineCore" ) &
STOPPER=$!
say "KB_CODE $(git rev-parse --short HEAD)"
for f in "$SRC/12_RAG/chunks.jsonl" "$K3/heldout_docs_k3.txt" "$PREP/selection.jsonl" "$PREP/doc_labels_cid.jsonl" \
         "$K3/pilot_v2/gen/gen_cache.jsonl" "$K3/pilot_v2/domain_labels.jsonl" "$K3/cpt_k3proxy/gen_cache.jsonl"; do
  [ -s "$f" ] || fail "preflight missing $f"; done
[ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" -eq 0 ] || fail "GPU busy (orphan process)"
python3 -c "import arcana.augcpt2 as a; assert hasattr(a, 'nli_verdict') and hasattr(a, 'private_names_in')" || fail "stale code"
[ "$(df -P /content | tail -1 | awk '{print int($4/1048576)}')" -ge 5 ] || fail "less than 5 GB free disk"
python3 -c "from huggingface_hub import HfApi; print('KB_NLI_SHA', HfApi().model_info('$NLI').sha); print('KB_TEACHER_SHA', HfApi().model_info('mistralai/Mistral-Small-3.2-24B-Instruct-2506').sha)" || fail "model shas"

# Phase 1 (diagnostic): same 130-chunk pool and labels as pilot v2, cached generations copied (source left intact)
mkdir -p "$OUT/refilter"
cp "$K3/pilot_v2/gen/gen_cache.jsonl" "$OUT/refilter/gen_cache.jsonl"
python3 -m arcana.augcpt2 $BASE --pilot 130 --out "$OUT/refilter" --domain-labels "$K3/pilot_v2/domain_labels.jsonl" $GEN \
  --dataset-name cpt_k3proxyv2b_refilter --max-retries 0 > "$OUT/refilter.log" 2>&1 || { tail -20 "$OUT/refilter.log"; fail "refilter"; }
grep -E "CPT_K3_SC|CPT_K3_SENTLOG" "$OUT/refilter.log" | sed 's/^/KB_REFILTER /'
python3 - "$OUT/refilter/sentence_log.jsonl" <<'PY' || say "KB_REFILTER_SPLIT_FAILED"
import json, sys, collections
c = collections.Counter()
for l in open(sys.argv[1], encoding="utf-8"):
    r = json.loads(l)
    lang = "same" if r["src_lang"] == "pt" else "cross"
    c[(lang, "drop" if (r["lexical"] or r["nli"] not in (None, "not_run")) else "keep")] += 1
print("KB_REFILTER_LANG", json.dumps({f"{a}_{b}": n for (a, b), n in sorted(c.items())}))
PY
push "$OUT" 11_EVALUATION/K3/pilot_v2b_run_private

# Phase 2: fresh pool; selection re-derived with the prep args and asserted equal to the prep file
T=$(date +%s)
python3 -m arcana.augcpt2 $BASE --pilot 200 --seed 43 --exclude-selection "$K3/cpt_k3proxy/gen_cache.jsonl" \
  "$K3/pilot_v2/selection.jsonl" --out "$OUT/gen" --write-selection "$OUT/selection.jsonl" \
  --domain-labels "$PREP/doc_labels_cid.jsonl" $GEN --dataset-name cpt_k3proxyv2b_pilot \
  > "$OUT/gen.log" 2>&1 || { tail -20 "$OUT/gen.log"; fail "teacher v2b"; }
say "KB_TEACHER_SECONDS $(( $(date +%s) - T ))"
cmp -s <(python3 -c "import json,sys;print(sorted(json.loads(l)['cid'] for l in open('$OUT/selection.jsonl')))") \
       <(python3 -c "import json,sys;print(sorted(json.loads(l)['cid'] for l in open('$PREP/selection.jsonl')))") \
  || fail "selection differs from the prep selection"
grep -E "CPT_K3_EXCLUDE|CPT_K3_DOMAIN|CPT_K3_SC|CPT_K3_SENTLOG" "$OUT/gen.log" | sed 's/^/KB_GEN /'
# per-chunk repetition statistic (logged only, no filter: decision 02:35:12Z)
python3 - "$OUT/selection.jsonl" "$OUT/repetition.jsonl" <<'PY' || say "KB_REPETITION_FAILED"
import json, sys, collections
out = open(sys.argv[2], "w", encoding="utf-8"); hi = 0
for l in open(sys.argv[1], encoding="utf-8"):
    r = json.loads(l); w = r["text"].split()
    g = collections.Counter(tuple(w[i:i + 5]) for i in range(max(0, len(w) - 4)))
    share = (sum(n for n in g.values() if n > 1) / max(1, sum(g.values())))
    hi += share > 0.5
    out.write(json.dumps({"cid": r["cid"], "rep5_share": round(share, 3)}) + "\n")
print("KB_REPETITION", json.dumps({"chunks_over_50pct": hi}))
PY
python3 -m arcana.k3prep d3sheet --train "$OUT/gen/pilot_kept.jsonl" --chunks "$SRC/12_RAG/chunks.jsonl" \
  --out-dir "$OUT/d3v2b" || fail "d3 sheet"
say "KB_DONE"
finish
