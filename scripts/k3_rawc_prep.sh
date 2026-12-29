#!/usr/bin/env bash
# Fallback C prep, part 1 (director decision 2026-12-29T03:08:45Z, action CPU-3). CPU only, no model, no GPU.
# 1. Rebuild the v1 selection (same augcpt2 args as scripts/k3_session1.sh, dry run) and assert it covers every chunk
#    of the v1 teacher cache (the chunks that own the cpt_k3proxy probe items).
# 2. Per-document relabel sheet v2: title + up to 3 raw excerpts, preferring excerpts of >= 500 chars, cut at 900,
#    written mechanically (no tags, no classifier output, no folder categories).
# 3. Push privately. Markers: KR_DONE / KR_FAILED.
set -u
cd /content/arcana
export PYTHONPATH=/content/arcana/src
HF_TOKEN="${HF_TOKEN:-$(python3 -c 'from huggingface_hub import get_token; print(get_token() or "")')}"
export HF_TOKEN
SRC=/content/p0_src; K3=/content/k3; OUT=$K3/rawc_prep
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
fail() { say "KR_FAILED $*"; exit 1; }
[ -e "$OUT" ] && fail "dir $OUT exists: use a new dir"
mkdir -p "$OUT"
say "KR_START $(git rev-parse --short HEAD)"
for f in "$SRC/12_RAG/chunks.jsonl" "$SRC/02_INVENTORY/catalog.jsonl" "$K3/heldout_docs_k3.txt" \
         "$K3/cpt_k3proxy/gen_cache.jsonl"; do [ -s "$f" ] || fail "missing $f"; done
python3 -m arcana.augcpt2 --rag "$SRC/12_RAG" --catalog "$SRC/02_INVENTORY/catalog.jsonl" --out "$OUT/sel" \
  --target-tokens 1000000 --heldout-list "$K3/heldout_docs_k3.txt" --trad-cap 0.20 --contrast-trad \
  --dataset-name cpt_k3proxy --probe --chat-qa --replay-share 0 --dry-run \
  --write-selection "$OUT/selection_v1.jsonl" > "$OUT/selection.log" 2>&1 || { tail -5 "$OUT/selection.log"; fail "selection"; }
python3 - "$OUT/selection_v1.jsonl" "$K3/cpt_k3proxy/gen_cache.jsonl" <<'PY' || fail "selection does not cover the v1 cache"
import json, sys
sel = {json.loads(l)["cid"] for l in open(sys.argv[1], encoding="utf-8") if l.strip()}
cache = {json.loads(l)["cid"] for l in open(sys.argv[2], encoding="utf-8") if l.strip()}
print("KR_SELECTION", json.dumps({"selection": len(sel), "v1_cache": len(cache), "cache_not_in_sel": len(cache - sel),
                                  "sel_not_in_cache": len(sel - cache)}))
sys.exit(0 if not (cache - sel) else 3)
PY
python3 -m arcana.k3prep relabel_sheet --selection "$OUT/selection_v1.jsonl" --out-dir "$OUT/relabel" \
  --excerpts 3 --excerpt-chars 900 --min-excerpt-chars 500 --max-part-bytes 56000 --seed 42 || fail "relabel sheet"
python3 scripts/sync_artifacts_hf.py put "$OUT" 11_EVALUATION/K3/rawc_prep_private >/dev/null 2>&1 || fail "push"
say "KR_DONE"
