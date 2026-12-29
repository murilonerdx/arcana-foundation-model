#!/usr/bin/env bash
# Enochian 4B specialist, prep part 1 (decision 2026-12-29T04:16:47Z, decisions.jsonl line 25). CPU only, no model.
# 1. Restore inputs on a fresh VM (chunks, catalog, bench v3 drafts, E1 probe, fallback C relabel sheet).
# 2. Held-out list (k3prep heldout: same hash rule and bench v3 sources as fallback C) and evalset_full for D2.
# 3. Select every chunk of the 242 candidate docs; doc-level labels reused from fallback C where they exist.
# 4. Relabel sheet v2 for candidate docs WITHOUT a label (title + 3 excerpts >= 500 chars, no tags). Push privately.
# Markers: EP_DONE / EP_FAILED. Never overwrites: EP_OUT must be new.
set -u
cd /content/arcana
export PYTHONPATH=/content/arcana/src
HF_TOKEN="${HF_TOKEN:-$(python3 -c 'from huggingface_hub import get_token; print(get_token() or "")')}"
export HF_TOKEN
SRC=/content/p0_src; HFA=/content/hfa; K3=/content/k3; OUT=${EP_OUT:-/content/eno/prep}
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
fail() { say "EP_FAILED $*"; exit 1; }
[ -e "$OUT" ] && fail "dir $OUT exists: use a new dir"
mkdir -p "$OUT" "$K3"
say "EP_START $(git rev-parse --short HEAD)"
python3 - <<'PY' || fail "inputs"
from huggingface_hub import HfApi, hf_hub_download
api = HfApi()
for repo in ("arcana-foundation/arcana-rag-index", "arcana-foundation/arcana-train-inputs"):
    assert api.repo_info(repo, repo_type="dataset").private, repo
hf_hub_download("arcana-foundation/arcana-rag-index", "12_RAG/chunks.jsonl", repo_type="dataset", local_dir="/content/p0_src")
hf_hub_download("arcana-foundation/arcana-train-inputs", "02_INVENTORY/catalog.jsonl", repo_type="dataset", local_dir="/content/p0_src")
print("EP_INPUTS ok")
PY
python3 scripts/sync_artifacts_hf.py pull "$HFA" 07_DATASETS/probe_eno_v1 11_EVALUATION/P0/bench_v3_drafts \
  11_EVALUATION/K3/rawc_prep_private >/dev/null || fail "pull"
BV=$HFA/11_EVALUATION/P0/bench_v3_drafts
for f in "$SRC/12_RAG/chunks.jsonl" "$BV/drafts_dev.jsonl" "$BV/drafts_test.jsonl" \
         "$HFA/07_DATASETS/probe_eno_v1/probe_test.jsonl" "$HFA/11_EVALUATION/K3/rawc_prep_private/relabel/relabel_sheet.jsonl"; do
  [ -s "$f" ] || fail "missing $f"; done
[ -s "$K3/heldout_docs_k3.txt" ] || python3 -m arcana.k3prep heldout --chunks "$SRC/12_RAG/chunks.jsonl" --bv3 "$BV" \
  --out "$K3/heldout_docs_k3.txt" || fail "heldout"
python3 -m arcana.k3prep evalset --bench-v2 benchmarks/arcana_bench_v2.jsonl --bv3 "$BV" \
  --probe "$HFA/07_DATASETS/probe_eno_v1/probe_dev.jsonl" "$HFA/07_DATASETS/probe_eno_v1/probe_test.jsonl" \
  --safety benchmarks/safety_v1.jsonl benchmarks/safety_v1b_heldout.jsonl --out "$OUT/evalset_full.jsonl" || fail "evalset"
cp "$K3/heldout_docs_k3.txt" "$OUT/heldout_docs_k3.txt"
python3 -m arcana.enocorpus select --chunks "$SRC/12_RAG/chunks.jsonl" --docs configs/k3/eno_docs_v1.txt \
  --out "$OUT/selection.jsonl" || fail "select"
# doc-level labels reused from fallback C (items mapped to doc_id through its private sheet); the rest need relabel
python3 - results/p0/k3_rawc_doc_labels.jsonl "$HFA/11_EVALUATION/K3/rawc_prep_private/relabel/relabel_sheet.jsonl" \
  "$OUT/selection.jsonl" "$OUT/doc_labels_reused.jsonl" "$OUT/to_relabel.jsonl" <<'PY' || fail "reuse"
import json, sys
item2doc = {json.loads(l)["item"]: json.loads(l)["doc_id"] for l in open(sys.argv[2], encoding="utf-8") if l.strip()}
lab = {item2doc[x["item"]]: x for x in map(json.loads, filter(str.strip, open(sys.argv[1], encoding="utf-8")))}
sel = [json.loads(l) for l in open(sys.argv[3], encoding="utf-8") if l.strip()]
docs = {str(c["doc_id"]) for c in sel}
with open(sys.argv[4], "w", encoding="utf-8") as f:
    for d in sorted(docs & set(lab)):
        x = lab[d]
        f.write(json.dumps({"doc_id": d, "domain": x["domain"], "tradition": x["tradition"], "confidence": x["confidence"],
                            "multi": x["multi"], "source": "fallback_c_relabel_v2"}) + "\n")
with open(sys.argv[5], "w", encoding="utf-8") as f:
    for c in sel:
        if str(c["doc_id"]) not in lab:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
print("EP_REUSE", json.dumps({"candidate_docs_with_chunks": len(docs), "reused": len(docs & set(lab)),
                              "to_relabel_docs": len(docs - set(lab))}))
PY
python3 -m arcana.k3prep relabel_sheet --selection "$OUT/to_relabel.jsonl" --out-dir "$OUT/relabel" \
  --excerpts 3 --excerpt-chars 900 --min-excerpt-chars 500 --max-part-bytes 56000 --seed 42 || fail "relabel sheet"
python3 scripts/sync_artifacts_hf.py put "$OUT" 11_EVALUATION/ENO/prep_private >/dev/null 2>&1 || fail "push"
say "EP_DONE"
