#!/usr/bin/env bash
# Enochian 4B specialist, prep part 2 (decisions.jsonl lines 25-26). CPU only, no model weights (tokenizer only).
# 1. Doc labels: fallback C reused labels + 38 fresh blind labels (results/p0/eno_doc_labels_notheld.jsonl, item-keyed,
#    mapped to doc_id through the private relabel_notheld sheet); the 97 held-out docs carry no label (line 26).
# 2. enocorpus build (C-a, C-x, C-e1, C-b, C-b4..C-b6, D-dup, 6M cap) with the Qwen3-4B tokenizer pinned by sha.
# 3. D2 decontamination vs evalset_full (8-gram + LCS + e5).
# 4. enocloze build (T-in/T-out), enocorpus tout (T-out sentences deleted, leak check).
# 5. C-c sheet and cloze counts; push privately. Markers: EB_DONE / EB_FAILED. Never overwrites.
set -u
cd /content/arcana
export PYTHONPATH=/content/arcana/src
HF_TOKEN="${HF_TOKEN:-$(python3 -c 'from huggingface_hub import get_token; print(get_token() or "")')}"
export HF_TOKEN
PREP=${EP_OUT:-/content/eno/prep_b}; W=${EB_OUT:-/content/eno/build_a}
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
fail() { say "EB_FAILED $*"; exit 1; }
[ -e "$W" ] && fail "dir $W exists: use a new dir"
mkdir -p "$W"
say "EB_START $(git rev-parse --short HEAD)"
for f in "$PREP/selection.jsonl" "$PREP/doc_labels_reused.jsonl" "$PREP/relabel_notheld/relabel_sheet.jsonl" \
         "$PREP/heldout_docs_k3.txt" "$PREP/evalset_full.jsonl" results/p0/eno_doc_labels_notheld.jsonl; do
  [ -s "$f" ] || fail "missing $f"; done
python3 -m pytest -q tests/test_eno.py tests/test_rawcorpus.py || fail "tests"
python3 - "$PREP" "$W/doc_labels.jsonl" <<'PY' || fail "labels"
import json, sys
prep, out = sys.argv[1], sys.argv[2]
rd = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
item2doc = {r["item"]: r["doc_id"] for r in rd(prep + "/relabel_notheld/relabel_sheet.jsonl")}
rows = rd(prep + "/doc_labels_reused.jsonl")
new = rd("results/p0/eno_doc_labels_notheld.jsonl")
assert len(new) == len(item2doc) == 38, (len(new), len(item2doc))
for x in new:
    rows.append({"doc_id": item2doc[x["item"]], "domain": x["domain"], "tradition": x["tradition"],
                 "confidence": x["confidence"], "multi": x["multi"], "source": "eno_relabel_notheld"})
assert len({r["doc_id"] for r in rows}) == len(rows)
with open(out, "w", encoding="utf-8") as f:
    f.writelines(json.dumps(r) + "\n" for r in rows)
print("EB_LABELS", len(rows))
PY
REV=$(python3 -c "from huggingface_hub import HfApi; print(HfApi().model_info('Qwen/Qwen3-4B').sha)") || fail "base sha"
say "EB_BASE_REV $REV"
python3 -m arcana.enocorpus build --selection "$PREP/selection.jsonl" --doc-labels "$W/doc_labels.jsonl" \
  --heldout-list "$PREP/heldout_docs_k3.txt" --exclude-docs configs/k3/rawc_exclude_items.txt \
  --private-names configs/k3/private_names.txt --base Qwen/Qwen3-4B --base-revision "$REV" --data-seed 42 \
  --out "$W/corpus_pre" || fail "build (rc=$?; rc 3 = leftover contacts or excluded docs)"
mkdir -p "$W/corpus_d2"
python3 -m arcana.decontam --train "$W/corpus_pre/train.jsonl" --eval "$PREP/evalset_full.jsonl" \
  --out "$W/decontam_report.json" --write-clean "$W/corpus_d2/train.jsonl" --embed || fail "decontam"
for f in val.jsonl corpus_ids.jsonl manifest.json; do cp "$W/corpus_pre/$f" "$W/corpus_d2/$f"; done
python3 - "$W" <<'PY' || fail "d2 manifest"
import json, sys
w = sys.argv[1]
n = lambda p: sum(1 for l in open(p, encoding="utf-8") if l.strip())
rep = json.load(open(w + "/decontam_report.json"))
man = json.load(open(w + "/corpus_d2/manifest.json", encoding="utf-8"))
man["D2"] = {"removed_records": n(w + "/corpus_pre/train.jsonl") - n(w + "/corpus_d2/train.jsonl"),
             "report": {k: v for k, v in rep.items() if isinstance(v, (int, float, str))}}
json.dump(man, open(w + "/corpus_d2/manifest.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("EB_D2", json.dumps(man["D2"])[:300])
PY
python3 -m arcana.enocloze build --corpus "$W/corpus_d2" --out-dir "$W/cloze_raw" \
  --private-names configs/k3/private_names.txt --seed 42 || fail "cloze build"
python3 -m arcana.enocorpus tout --corpus "$W/corpus_d2" --cloze-dir "$W/cloze_raw" --out "$W/corpus_final" \
  || fail "tout"
python3 -m arcana.rawcorpus ccsheet --corpus "$W/corpus_final" --out-dir "$W/cc" || fail "cc sheet"
python3 - "$W" <<'PY' || fail "summary"
import json, sys
w = sys.argv[1]
m = json.load(open(w + "/corpus_final/manifest.json", encoding="utf-8"))
c = json.load(open(w + "/cloze_raw/cloze_manifest.json"))
s = {"drops": m["drops"], "domain_records": m["domain_records"], "docs": m["docs"],
     "domain_train_tokens_pre_tout": m["domain_train_tokens"], "c_x_no_label_needed": len(m["c_x_no_label_needed"]),
     "checks": m["checks"], "D2": m.get("D2", {}).get("removed_records"), "cloze_raw": c, "tout": m["tout"]}
json.dump(s, open(w + "/eno_build_summary.json", "w"), indent=1)
print("EB_SUMMARY " + json.dumps(s))
PY
python3 scripts/sync_artifacts_hf.py put "$W" 11_EVALUATION/ENO/build_a_private >/dev/null 2>&1 || fail "push"
say "EB_DONE"
