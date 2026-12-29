#!/usr/bin/env bash
# cpt_k3 generator v2b PREP, CPU only (director decision 2026-12-29T02:35:12Z, actions CPU-2 and CPU-3). NO GPU, NO TRAINING.
#   1. pytest tests/test_augcpt2.py (the 9fc9e81 hooks have never run)
#   2. fresh 200-chunk pool: augcpt2 --dry-run --write-selection, new seed, excluding the 979 v1 chunks (v1 gen cache)
#      and the 130 pilot v2 chunks; disjointness asserted against both
#   3. per-document relabel sheet (title + up to 2 raw excerpts, no classifier output, no folder categories)
#   4. push selection + sheet to a NEW private HF path
# Markers: KV_DONE / KV_FAILED.
set -u
cd /content/arcana
export PYTHONPATH=/content/arcana/src
HF_TOKEN="${HF_TOKEN:-$(python3 -c 'from huggingface_hub import get_token; print(get_token() or "")')}"
export HF_TOKEN
SRC=/content/p0_src; K3=/content/k3; OUT=$K3/pilot_v2b
V1_CACHE=$K3/cpt_k3proxy/gen_cache.jsonl; PILOT_SEL=$K3/pilot_v2/selection.jsonl
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
fail() { say "KV_FAILED $*"; exit 1; }
[ -e "$OUT" ] && fail "dir $OUT exists: never overwrite, use a new dir"
for f in "$V1_CACHE" "$PILOT_SEL" "$K3/heldout_docs_k3.txt" "$SRC/12_RAG/chunks.jsonl"; do
  [ -s "$f" ] || fail "missing input $f"
done
say "KV_START $(git rev-parse --short HEAD)"
python3 -c "import arcana.augcpt2 as a, arcana.k3prep as p; assert hasattr(a, 'nli_verdict') and hasattr(p, 'cmd_relabel_sheet')" \
  || fail "stale code on the VM"
python3 -m pip install -q pytest >/dev/null 2>&1
python3 -m pytest -q tests/test_augcpt2.py 2>&1 | tail -15
[ "${PIPESTATUS[0]}" -eq 0 ] || fail "pytest"
mkdir -p "$OUT"
python3 -m arcana.augcpt2 --rag "$SRC/12_RAG" --catalog "$SRC/02_INVENTORY/catalog.jsonl" --target-tokens 1000000 \
  --heldout-list "$K3/heldout_docs_k3.txt" --pilot 200 --seed 43 --out "$OUT/sel" --dry-run \
  --exclude-selection "$V1_CACHE" "$PILOT_SEL" --write-selection "$OUT/selection.jsonl" > "$OUT/selection.log" 2>&1 || { tail -20 "$OUT/selection.log"; fail "selection"; }
grep -E "CPT_K3_" "$OUT/selection.log"
python3 - "$OUT/selection.jsonl" "$V1_CACHE" "$PILOT_SEL" <<'PY' || fail "disjointness"
import json, sys
ids = lambda p: {json.loads(l)["cid"] for l in open(p, encoding="utf-8") if l.strip()}
new, v1, pil = ids(sys.argv[1]), ids(sys.argv[2]), ids(sys.argv[3])
print("KV_DISJOINT", json.dumps({"new": len(new), "v1": len(v1), "pilot": len(pil),
                                 "overlap_v1": len(new & v1), "overlap_pilot": len(new & pil)}))
assert len(new) == 200 and not new & v1 and not new & pil
PY
python3 -m arcana.k3prep relabel_sheet --selection "$OUT/selection.jsonl" --out-dir "$OUT/relabel" || fail "relabel sheet"
python3 scripts/sync_artifacts_hf.py put "$OUT" 11_EVALUATION/K3/pilot_v2b_private >/dev/null 2>&1 || fail "HF push"
say "KV_DONE"
