#!/usr/bin/env bash
# Fallback C prep, part 2 (director decision 2026-12-29T03:08:45Z, actions CPU-4 and the CPU-5 sheets). CPU only.
# 1. Expand the committed blind per-document labels (results/p0/k3_rawc_doc_labels.jsonl, keyed by DOC-nnn) to cid
#    level through the private relabel sheet; low-confidence documents listed for exclusion.
# 2. rawcorpus build: C-a, held-out/bench-v3 docs out, C-b, D1, val slice, real Qwen3 token counts, 30% f8fcd87 replay.
# 3. D2: decontam (8-gram + LCS + e5) of train.jsonl against evalset_full (bench v2, bench v3 dev/test, E1 probe,
#    own probe QUESTION text, safety v1/v1b), removed rows written out; manifest updated with the final counts.
# 4. Sheets: C-c (60 corpus chunks) and probe validity (60 probe_test items with full source chunk).
# 5. Push privately (corpus to a NEW private dataset repo, privacy asserted; sheets to eval artifacts).
# Markers: KB2_DONE / KB2_FAILED. Never overwrites: every output dir must be new.
set -u
cd /content/arcana
export PYTHONPATH=/content/arcana/src
HF_TOKEN="${HF_TOKEN:-$(python3 -c 'from huggingface_hub import get_token; print(get_token() or "")')}"
export HF_TOKEN
SRC=/content/p0_src; K3=/content/k3; PREP=${KR_PREP:-$K3/rawc_prep2}; OUT=${KB2_OUT:-$K3/cpt_k3rawc}
SH=${KB2_SHEETS:-$K3/rawc_sheets}; RP=$K3/replay
BASE_REV=40c069824f4251a91eefaf281ebe4c544efd3e18   # Qwen/Qwen3-14B, pinned in the run config
DSREPO=arcana-foundation/magia-dataset-cpt-k3rawc
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
fail() { say "KB2_FAILED $*"; exit 1; }
for d in "$OUT" "$SH"; do [ -e "$d" ] && fail "dir $d exists: use a new dir"; done
say "KB2_START $(git rev-parse --short HEAD)"
LAB=results/p0/k3_rawc_doc_labels.jsonl
for f in "$PREP/selection_v1.jsonl" "$PREP/relabel/relabel_sheet.jsonl" "$LAB" "$K3/heldout_docs_k3.txt" \
         "$K3/evalset_full.jsonl" "$K3/cpt_k3proxy/probe_test.jsonl" "$K3/cpt_k3proxy/probe_dev.jsonl" \
         "$SRC/12_RAG/chunks.jsonl"; do [ -s "$f" ] || fail "missing $f"; done
if [ ! -s "$RP/replay.jsonl" ]; then
  python3 scripts/sync_artifacts_hf.py get 07_DATASETS/cpt_k3proxy_replay "$RP" >/dev/null 2>&1 || fail "replay pull"
fi
[ -s "$RP/replay.jsonl" ] || fail "missing $RP/replay.jsonl"
mkdir -p "$SH"
# 1. labels -> cid level; low-confidence documents -> exclusion list
python3 -m arcana.k3prep relabel_expand --labels "$LAB" --sheet "$PREP/relabel/relabel_sheet.jsonl" \
  --selection "$PREP/selection_v1.jsonl" --out "$SH/cid_labels.jsonl" || fail "expand"
python3 - "$LAB" "$PREP/relabel/relabel_sheet.jsonl" "$SH/low_conf_docs.txt" <<'PY' || fail "low conf"
import json, sys
item2doc = {json.loads(l)["item"]: json.loads(l)["doc_id"] for l in open(sys.argv[2], encoding="utf-8") if l.strip()}
low = [item2doc[x["item"]] for x in map(json.loads, filter(str.strip, open(sys.argv[1], encoding="utf-8")))
       if x.get("domain") == "yes" and x.get("confidence") == "low"]
open(sys.argv[3], "w", encoding="utf-8").write("# C-a reviewer-flagged low-confidence documents\n" + "".join(f"{d}\n" for d in low))
print("KB2_LOWCONF", len(low))
PY
python3 - configs/k3/rawc_exclude_items.txt "$PREP/relabel/relabel_sheet.jsonl" "$SH/exclude_docs.txt" <<'PY' || fail "exclude"
import json, sys
item2doc = {json.loads(l)["item"]: json.loads(l)["doc_id"] for l in open(sys.argv[2], encoding="utf-8") if l.strip()}
items = [x.strip() for x in open(sys.argv[1], encoding="utf-8") if x.strip() and not x.startswith("#")]
open(sys.argv[3], "w", encoding="utf-8").write("# C-e1 (decision line 24)\n" + "".join(f"{item2doc[i]}\n" for i in items))
print("KB2_EXCLUDE", len(items))
PY
python3 -m pytest -q tests/test_rawcorpus.py >/dev/null 2>&1 || fail "pytest rawcorpus"
# 2. build (C-a, C-e1, held-out, C-b with C-e3 deletion, D1, replay)
python3 -m arcana.rawcorpus build --selection "$PREP/selection_v1.jsonl" --labels "$SH/cid_labels.jsonl" \
  --low-confidence-docs "$SH/low_conf_docs.txt" --exclude-docs "$SH/exclude_docs.txt" --redact-contacts \
  --heldout-list "$K3/heldout_docs_k3.txt" \
  --private-names configs/k3/private_names.txt --replay "$RP/replay.jsonl" --base-revision $BASE_REV \
  --cap 0.20 --data-seed 42 --out "$OUT" || fail "build (rc=$?; rc 3 = D1 fail)"
# 3. D2
python3 -m arcana.decontam --train "$OUT/train.jsonl" --eval "$K3/evalset_full.jsonl" --out "$SH/decontam_report.json" \
  --write-clean "$OUT/train.clean.jsonl" --embed || fail "decontam"
mv "$OUT/train.jsonl" "$OUT/train.predecontam.jsonl" && mv "$OUT/train.clean.jsonl" "$OUT/train.jsonl"
python3 - "$OUT" "$SH/decontam_report.json" <<'PY' || fail "manifest"
import hashlib, json, sys
from pathlib import Path
out = Path(sys.argv[1]); rep = json.load(open(sys.argv[2]))
rows = [json.loads(l) for l in (out / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
pre = {json.loads(l)["src"] for l in (out / "train.predecontam.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
man["D2"] = {"removed_records": len(pre) - len({r["src"] for r in rows}),
             "removed_domain": sum(1 for s in pre if s.startswith("cid:")) - sum(1 for r in rows if r["kind"] == "raw_chunk"),
             "report": {k: v for k, v in rep.items() if isinstance(v, (int, float, str))}}
man["final_train_records"] = len(rows)
man["final_train_sha256"] = hashlib.sha256((out / "train.jsonl").read_bytes()).hexdigest()
(out / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
print("KB2_D2", json.dumps(man["D2"])[:400])
PY
# 4. sheets
python3 -m arcana.rawcorpus ccsheet --corpus "$OUT" --out-dir "$SH/cc" || fail "cc sheet"
python3 -m arcana.rawcorpus probesheet --probe "$K3/cpt_k3proxy/probe_test.jsonl" --chunks "$SRC/12_RAG/chunks.jsonl" \
  --out-dir "$SH/pv" || fail "pv sheet"
# 5. push: corpus to a NEW private dataset repo (privacy asserted before upload), sheets to eval artifacts
python3 - "$OUT" "$DSREPO" <<'PY' || fail "dataset push"
import sys
from huggingface_hub import HfApi
api, folder, repo = HfApi(), sys.argv[1], sys.argv[2]
api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
assert api.repo_info(repo, repo_type="dataset").private, "repo not private: refusing to upload"
c = api.upload_folder(folder_path=folder, repo_id=repo, repo_type="dataset",
                      allow_patterns=["train.jsonl", "val.jsonl", "manifest.json", "corpus_ids.jsonl"],
                      commit_message="cpt_k3rawc v1 (fallback C, decision 23)")
print("KB2_DATASET_SHA", c.oid)
PY
python3 scripts/sync_artifacts_hf.py put "$SH" 11_EVALUATION/K3/rawc_sheets_private >/dev/null 2>&1 || fail "sheet push"
cp "$OUT/manifest.json" "$SH/cpt_k3rawc_manifest.json"
python3 scripts/sync_artifacts_hf.py put "$SH" 11_EVALUATION/K3/rawc_sheets_private >/dev/null 2>&1 || fail "manifest push"
say "KB2_DONE"
