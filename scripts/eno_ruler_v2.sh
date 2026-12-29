#!/usr/bin/env bash
# Ruler v2 (decisions.jsonl line 27): per-doc cap 5 -> 30 on the SAME build A corpus (after D2); T-out deletion and leak
# check re-applied into new dirs. Nothing overwritten. CPU only. Markers: RV2_DONE / RV2_FAILED.
set -u
cd /content/arcana
export PYTHONPATH=/content/arcana/src
HF_TOKEN="${HF_TOKEN:-$(python3 -c 'from huggingface_hub import get_token; print(get_token() or "")')}"
export HF_TOKEN
A=/content/eno/build_a; W=${RV2_OUT:-/content/eno/build_b_ruler_v2}
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
fail() { say "RV2_FAILED $*"; exit 1; }
[ -e "$W" ] && fail "dir $W exists"
[ -s "$A/corpus_d2/train.jsonl" ] || fail "build A corpus_d2 missing"
mkdir -p "$W"
say "RV2_START $(git rev-parse --short HEAD)"
python3 -m arcana.enocloze build --corpus "$A/corpus_d2" --out-dir "$W/cloze_raw" --per-doc 30 \
  --private-names configs/k3/private_names.txt --seed 42 || fail "cloze build"
python3 -m arcana.enocorpus tout --corpus "$A/corpus_d2" --cloze-dir "$W/cloze_raw" --out "$W/corpus_final" || fail "tout"
python3 - "$A" "$W" <<'PY' || fail "summary"
import collections, json, sys
a, w = sys.argv[1], sys.argv[2]
c = json.load(open(w + "/cloze_raw/cloze_manifest.json"))
m = json.load(open(w + "/corpus_final/manifest.json", encoding="utf-8"))
test = [json.loads(l) for l in open(w + "/corpus_final/cloze_test.jsonl") if l.strip()]
per = collections.Counter(x["doc"] for x in test)
chars = lambda p: sum(len(json.loads(l)["text"]) for l in open(p, encoding="utf-8") if l.strip())
s = {"ruler_version": 2, "per_doc": 30, "cloze_raw": c, "tout": m["tout"],
     "test_docs": len(per), "largest_doc_share_of_test": round(max(per.values()) / max(1, len(test)), 4),
     "train_chars_before_tout": chars(a + "/corpus_d2/train.jsonl"), "train_chars_after_tout": chars(w + "/corpus_final/train.jsonl")}
json.dump(s, open(w + "/eno_build_b_ruler_v2_summary.json", "w"), indent=1)
print("RV2_SUMMARY " + json.dumps(s))
PY
python3 scripts/sync_artifacts_hf.py put "$W" 11_EVALUATION/ENO/build_b_ruler_v2_private >/dev/null 2>&1 || fail "push"
say "RV2_DONE"
