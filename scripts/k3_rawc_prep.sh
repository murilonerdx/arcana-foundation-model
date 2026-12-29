#!/usr/bin/env bash
# Fallback C prep, part 1 (director decision 2026-12-29T03:08:45Z, action CPU-3). CPU only, no model, no GPU.
# 1. Rebuild the v1 selection from the v1 teacher cache ids (the chunks that own the cpt_k3proxy probe items) joined
#    to chunks.jsonl; every cache id must be found.
# 2. Per-document relabel sheet v2: title + up to 3 raw excerpts, preferring excerpts of >= 500 chars, cut at 900,
#    written mechanically (no tags, no classifier output, no folder categories).
# 3. Push privately. Markers: KR_DONE / KR_FAILED.
set -u
cd /content/arcana
export PYTHONPATH=/content/arcana/src
HF_TOKEN="${HF_TOKEN:-$(python3 -c 'from huggingface_hub import get_token; print(get_token() or "")')}"
export HF_TOKEN
SRC=/content/p0_src; K3=/content/k3; OUT=${KR_OUT:-$K3/rawc_prep}
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
fail() { say "KR_FAILED $*"; exit 1; }
[ -e "$OUT" ] && fail "dir $OUT exists: use a new dir"
mkdir -p "$OUT"
say "KR_START $(git rev-parse --short HEAD)"
for f in "$SRC/12_RAG/chunks.jsonl" "$SRC/02_INVENTORY/catalog.jsonl" "$K3/heldout_docs_k3.txt" \
         "$K3/cpt_k3proxy/gen_cache.jsonl"; do [ -s "$f" ] || fail "missing $f"; done
# The selection is NOT re-drawn: a dry-run re-draw differed from v1 on 593/979 chunks (2026-12-29 03:21Z). It is
# rebuilt from the v1 cache ids joined to chunks.jsonl, which is exactly "the chunks that own the probe items".
python3 - "$SRC/12_RAG/chunks.jsonl" "$K3/cpt_k3proxy/gen_cache.jsonl" "$OUT/selection_v1.jsonl" <<'PY' || fail "selection"
import json, sys
from arcana.sftgen import chunk_id
cache = {json.loads(l)["cid"] for l in open(sys.argv[2], encoding="utf-8") if l.strip()}
seen = set()
with open(sys.argv[3], "w", encoding="utf-8") as f:
    for l in open(sys.argv[1], encoding="utf-8"):
        if not l.strip():
            continue
        c = json.loads(l)
        cid = chunk_id(c)
        if cid in cache and cid not in seen:
            seen.add(cid)
            f.write(json.dumps({"cid": cid, "doc_id": c.get("doc_id"), "title": c.get("title"), "text": c["text"]},
                               ensure_ascii=False) + "\n")
print("KR_SELECTION", json.dumps({"v1_cache": len(cache), "joined": len(seen)}))
sys.exit(0 if len(seen) == len(cache) else 3)
PY
python3 -m arcana.k3prep relabel_sheet --selection "$OUT/selection_v1.jsonl" --out-dir "$OUT/relabel" \
  --excerpts 3 --excerpt-chars 900 --min-excerpt-chars 500 --max-part-bytes 56000 --seed 42 || fail "relabel sheet"
python3 scripts/sync_artifacts_hf.py put "$OUT" 11_EVALUATION/K3/rawc_prep_private >/dev/null 2>&1 || fail "push"
say "KR_DONE"
