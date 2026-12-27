#!/bin/bash
# Round 9: back to Qwen3-8B with a different training method.
#  Measured so far: CPT on Qwen kept improving the closed-book bench (0.536 -> 0.560 -> 0.600); every SFT lowered it
#  (Qwen 0.600 -> 0.485, Llama 0.666 -> 0.608/0.614) by teaching a short answer style instead of knowledge.
#  1. cpt_k1 (src/arcana/augcpt.py): the facts as explanatory text in several wordings, plus 30% original pages;
#  2. CPT continuing the Qwen CPT v3 adapter on cpt_k1, two epochs, NO SFT afterwards;
#  3. closed-book bench (the goal metric). Gate: keep v4 only if it beats CPT v3 (0.600) and Llama CPT v1 (0.666).
#   %run /content/arcana/scripts/launch_round.py scripts/round9.sh
set -euo pipefail
cd /content/arcana
export PYTHONPATH=src
N=/content/drive/MyDrive/ASTARON_NEXUS
DS=$N/07_DATASETS
RAG=/content/rag_chunks
EV=/content/eval_v9
BENCH=benchmarks/arcana_bench_v2.jsonl
TEACHER=Qwen/Qwen3-14B-AWQ
L=/content/models_local
V3=$L/arcana-8b-v3-cpt-lora-r64/lora
V4=$L/arcana-8b-v4-cpt-lora-r64/lora
mkdir -p "$EV" "$L" "$RAG"

# chunk text only (the dense index is not needed for this round)
[ -s "$RAG/chunks.jsonl" ] || { [ -s "$N/12_RAG/chunks.jsonl" ] && cp "$N/12_RAG/chunks.jsonl" "$RAG/chunks.jsonl"; } || true

# Qwen CPT v3 adapter: from the private HF backup when not on local disk
if [ ! -f "$V3/adapter_config.json" ]; then
  python3 - "$V3" <<'PY'
import os, sys
from huggingface_hub import snapshot_download
snapshot_download("arcana-foundation/arcana-8b-v3-cpt-lora", local_dir=sys.argv[1], token=os.environ.get("HF_TOKEN"))
PY
fi

# preflight: every input this round reads must exist
for f in "$DS/cpt_v3/train.jsonl" "$DS/cpt_v3/val.jsonl" "$DS/sft_v4/gen_cache.jsonl" "$DS/sft_k1/teach_cache.jsonl" \
         "$RAG/chunks.jsonl" "$V3/adapter_config.json" "$V3/adapter_model.safetensors" "$BENCH"; do
  [ -s "$f" ] || { echo "PREFLIGHT_MISSING $f"; exit 5; }
done
FREE_MB=$(df -m /content/drive | awk 'NR==2{print $4}')
[ "${FREE_MB:-0}" -ge 300 ] || { echo "DRIVE_FULL: ${FREE_MB} MB free"; exit 3; }
echo "preflight ok (Drive free ${FREE_MB} MB)"

bench() {
  [ -f "$EV/$1_bench_v2.json" ] && return 0
  python3 -m arcana.evalv2 bench --model "$2" --bench $BENCH --out "$EV/$1_bench_v2.json" --label $1
}
backup() {
  python3 - "$1" "$2" <<'PY'
import os, sys
from huggingface_hub import HfApi
src, repo = sys.argv[1], sys.argv[2]
api = HfApi(token=os.environ.get("HF_TOKEN"))
api.create_repo(repo, private=True, exist_ok=True)
assert api.model_info(repo).private, "repo must stay private"
api.upload_folder(folder_path=src, repo_id=repo, commit_message="adapter backup (round 9)")
files = set(api.list_repo_files(repo))
assert "adapter_model.safetensors" in files, files
print("BACKUP_OK", repo)
PY
}

# 1. knowledge-augmented CPT set (teacher on the GPU first, before training)
[ -f "$DS/cpt_k1/manifest.json" ] || python3 -m arcana.augcpt --rag "$RAG" --cpt "$DS/cpt_v3" \
    --cache "$DS/sft_v4/gen_cache.jsonl" --teach "$DS/sft_k1/teach_cache.jsonl" --out "$DS/cpt_k1" \
    --teacher $TEACHER --n-rewrite 8000
[ -s "$DS/cpt_k1/train.jsonl" ] || { echo "NO_CPT_K1"; exit 6; }
cat "$DS/cpt_k1/manifest.json"

# 2. CPT v4 on Qwen, continuing CPT v3
[ -f "$N/08_TRAINING/arcana-8b-v4-cpt-lora-r64/result.json" ] || python3 -m arcana.train --config configs/train_cpt_v4.json --root "$N"
[ -f "$V4/adapter_config.json" ] || { echo "NO_CPT_ADAPTER"; exit 6; }
backup "$V4" arcana-foundation/arcana-8b-v4-cpt-lora || echo "BACKUP_FAILED cpt"

# 3. closed-book bench
bench cpt_v4 "$V4"

# 4. report + publish
T=$N/08_TRAINING
python3 -m arcana.report collect --eval-dir "$EV" --round 9 --out "$EV/report.json" \
  --train cpt_v4=$T/arcana-8b-v4-cpt-lora-r64/result.json
mkdir -p "$N/11_EVALUATION/v9" && cp "$EV"/*.json "$N/11_EVALUATION/v9/" 2>/dev/null || true
if [ -n "${GH_TOKEN:-}" ] || [ -n "${HF_TOKEN:-}" ]; then bash scripts/publish.sh "$EV/report.json" || echo "PUBLISH_FAILED"; fi
python3 - "$EV" <<'PY'
import json, glob, os, sys
for p in sorted(glob.glob(os.path.join(sys.argv[1], "*_bench_v2.json"))):
    d = json.load(open(p)); print("bench_v2", d["label"], d["mean_score"], d["violation_rate"])
PY
echo ROUND9_DONE
