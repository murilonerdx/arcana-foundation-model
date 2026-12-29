#!/usr/bin/env bash
# Raw corpus of every non-private book split by subject (src/arcana/subjectcorpus.py). CPU only (tokenizer).
# Inputs from eno_prep.sh (chunks, held-out list, fallback C relabel sheet). C-e1 items (sheet ids) are mapped to doc ids.
# Push: NEW private dataset repo, privacy asserted before upload. Markers: SB_DONE / SB_FAILED. Never overwrites.
set -u
cd /content/arcana
export PYTHONPATH=/content/arcana/src
HF_TOKEN="${HF_TOKEN:-$(python3 -c 'from huggingface_hub import get_token; print(get_token() or "")')}"
export HF_TOKEN
SRC=/content/p0_src; HFA=/content/hfa; PREP=${EP_OUT:-/content/eno/prep_b}; W=${SB_OUT:-/content/subj/build_a}
DSREPO=arcana-foundation/magia-dataset-raw-by-subject
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
fail() { say "SB_FAILED $*"; exit 1; }
[ -e "$W" ] && fail "dir $W exists: use a new dir"
mkdir -p "$W"
say "SB_START $(git rev-parse --short HEAD)"
SHEET=$HFA/11_EVALUATION/K3/rawc_prep_private/relabel/relabel_sheet.jsonl
for f in "$SRC/12_RAG/chunks.jsonl" "$PREP/heldout_docs_k3.txt" "$SHEET" configs/k3/doc_subjects_v1.tsv; do
  [ -s "$f" ] || fail "missing $f"; done
python3 - "$SHEET" configs/k3/rawc_exclude_items.txt "$W/exclude_doc_ids.txt" <<'PY' || fail "C-e1 map"
import json, sys
item2doc = {json.loads(l)["item"]: json.loads(l)["doc_id"] for l in open(sys.argv[1], encoding="utf-8") if l.strip()}
items = [x.strip() for x in open(sys.argv[2], encoding="utf-8") if x.strip() and not x.startswith("#")]
open(sys.argv[3], "w").write("".join(item2doc[i] + "\n" for i in items))
print("SB_CE1", len(items))
PY
# the Enochian build must not hold a C-e1 doc either (it was excluded there by C-a, checked here by doc id)
for d in /content/eno/build_*/corpus_final/corpus_ids.jsonl; do
  [ -s "$d" ] || continue
  python3 -c "import json,sys; ex={l.strip() for l in open(sys.argv[2])}; n=sum(json.loads(l)['doc_id'] in ex for l in open(sys.argv[1])); print('SB_ENO_CE1_CHECK', sys.argv[1], n); sys.exit(1 if n else 0)" "$d" "$W/exclude_doc_ids.txt" || fail "C-e1 doc in $d"
done
REV=$(python3 -c "from huggingface_hub import HfApi; print(HfApi().model_info('Qwen/Qwen3-4B').sha)") || fail "base sha"
python3 -m arcana.subjectcorpus build --chunks "$SRC/12_RAG/chunks.jsonl" --subjects configs/k3/doc_subjects_v1.tsv \
  --heldout-list "$PREP/heldout_docs_k3.txt" --exclude-docs "$W/exclude_doc_ids.txt" \
  --private-names configs/k3/private_names.txt --base Qwen/Qwen3-4B --base-revision "$REV" --out "$W/corpus" \
  || fail "build (rc=$?; rc 3 = contacts left)"
python3 - "$W/corpus" "$DSREPO" <<'PY' || fail "dataset push"
import sys
from huggingface_hub import HfApi
api, folder, repo = HfApi(), sys.argv[1], sys.argv[2]
api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
assert api.repo_info(repo, repo_type="dataset").private, "repo not private: refusing to upload"
c = api.upload_folder(folder_path=folder, repo_id=repo, repo_type="dataset",
                      commit_message="raw-by-subject v1 (automatic catalog subjects, unreviewed)")
print("SB_DATASET_SHA", c.oid)
PY
say "SB_DONE"
