#!/bin/bash
# Round 8: against forgetting. Round 7's Llama CPT learned the corpus-only traditions but lost general esoteric
# knowledge (Hermeticism 0.72->0.45, modern occultism 0.86->0.62). Same pipeline, CPT on cpt_v3 + ~20% replay of
# general Wikipedia text (cpt_mix_v1) at half the learning rate; then sft_v5 and the same benches.
#   %run /content/arcana/scripts/launch_round.py scripts/round8.sh
set -euo pipefail
cd /content/arcana
export PYTHONPATH=src
N=/content/drive/MyDrive/ASTARON_NEXUS
DS=$N/07_DATASETS
RAG=/content/rag_local
EV=/content/eval_v8
GT=$DS/grounded_test_v1/grounded_test.jsonl
BENCH=benchmarks/arcana_bench_v2.jsonl
TEACHER=Qwen/Qwen3-14B-AWQ
L=/content/models_local
LBASE=unsloth/Meta-Llama-3.1-8B-Instruct
mkdir -p "$EV" "$L"

# never run on top of another round
while pgrep -f "scripts/round7.sh" >/dev/null; do echo "waiting for round 7 to finish"; sleep 120; done

# preflight: every input this round reads must exist (lesson of round 6)
for f in "$DS/cpt_v3/train.jsonl" "$DS/cpt_v3/val.jsonl" "$DS/sft_v5/train.jsonl" "$DS/sft_v5/val.jsonl" "$GT" "$BENCH"; do
  [ -s "$f" ] || { echo "PREFLIGHT_MISSING $f"; exit 5; }
done
[ -d "$RAG" ] || { echo "PREFLIGHT_MISSING $RAG (rebuild the RAG index first)"; exit 5; }
FREE_MB=$(df -m /content/drive | awk 'NR==2{print $4}')
[ "${FREE_MB:-0}" -ge 300 ] || { echo "DRIVE_FULL: ${FREE_MB} MB free"; exit 3; }
echo "preflight ok (Drive free ${FREE_MB} MB)"

bench() {
  [ -f "$EV/$1_bench_v2.json" ] && return 0
  python3 -m arcana.evalv2 bench --model "$2" --bench $BENCH --out "$EV/$1_bench_v2.json" --label $1
}
# back the adapter up to a private HF repo (Drive is nearly full); verify the upload by listing the repo
backup() {
  python3 - "$1" "$2" <<'PY'
import os, sys
from huggingface_hub import HfApi
src, repo = sys.argv[1], sys.argv[2]
api = HfApi(token=os.environ.get("HF_TOKEN"))
api.create_repo(repo, private=True, exist_ok=True)
assert api.model_info(repo).private, "repo must stay private"
api.upload_folder(folder_path=src, repo_id=repo, commit_message="adapter backup (round 8)")
files = set(api.list_repo_files(repo))
assert "adapter_model.safetensors" in files, files
print("BACKUP_OK", repo)
PY
}

# 1. replay mix (general text against forgetting)
[ -f "$DS/cpt_mix_v1/train.jsonl" ] || python3 -m arcana.replay --cpt "$DS/cpt_v3" --out "$DS/cpt_mix_v1" --share 0.2

# 2. CPT on Llama with the round-6 data
[ -f "$N/08_TRAINING/arcana-llama8b-v2-cpt-lora-r64/result.json" ] || python3 -m arcana.train --config configs/train_cpt_llama_v2.json --root "$N"
[ -f "$L/arcana-llama8b-v2-cpt-lora-r64/lora/adapter_config.json" ] || { echo "NO_CPT_ADAPTER"; exit 6; }
backup "$L/arcana-llama8b-v2-cpt-lora-r64/lora" arcana-foundation/arcana-llama8b-v2-cpt-lora || echo "BACKUP_FAILED cpt"
bench llama_cpt_v2 "$L/arcana-llama8b-v2-cpt-lora-r64/lora"

# 3. SFT (sft_v5 from round 7)
[ -f "$N/08_TRAINING/arcana-llama8b-v2-sft-lora-r64/result.json" ] || python3 -m arcana.train --config configs/train_sft_llama_v2.json --root "$N"
[ -f "$L/arcana-llama8b-v2-sft-lora-r64/lora/adapter_config.json" ] || { echo "NO_SFT_ADAPTER"; exit 6; }
backup "$L/arcana-llama8b-v2-sft-lora-r64/lora" arcana-foundation/arcana-llama8b-v2-sft-lora || echo "BACKUP_FAILED sft"
bench llama_sft_v2 "$L/arcana-llama8b-v2-sft-lora-r64/lora"

# 4. research mode (sources): same retrieval and judge as round 6
for m in llama_sft_v2; do
  A=$L/arcana-llama8b-v2-sft-lora-r64/lora
  [ -s "$EV/${m}_grounded_answers.jsonl" ] || python3 -m arcana.evalv2 answer --model "$A" --index "$RAG" --grounded "$GT" \
      --out "$EV/${m}_grounded_answers.jsonl" --rerank 30 --excerpt-chars 1600
  grep -qs '"n": [1-9]' "$EV/${m}_grounded_judged.summary.json" || python3 -m arcana.evalv2 judge --grounded "$GT" \
      --answers "$EV/${m}_grounded_answers.jsonl" --out "$EV/${m}_grounded_judged.jsonl" --teacher $TEACHER
done

# 5. report + publish (same automation as round 6)
T=$N/08_TRAINING
python3 -m arcana.report collect --eval-dir "$EV" --round 8 --out "$EV/report.json" \
  --train llama_cpt_v2=$T/arcana-llama8b-v2-cpt-lora-r64/result.json --train llama_sft_v2=$T/arcana-llama8b-v2-sft-lora-r64/result.json
mkdir -p "$N/11_EVALUATION/v8" && cp "$EV"/*.json "$EV"/*.jsonl "$N/11_EVALUATION/v8/" 2>/dev/null || true
if [ -n "${GH_TOKEN:-}" ] || [ -n "${HF_TOKEN:-}" ]; then bash scripts/publish.sh "$EV/report.json" || echo "PUBLISH_FAILED"; fi
python3 - "$EV" <<'PY'
import json, glob, os, sys
for p in sorted(glob.glob(os.path.join(sys.argv[1], "*_bench_v2.json"))):
    d = json.load(open(p)); print("bench_v2", d["label"], d["mean_score"], d["violation_rate"])
for p in sorted(glob.glob(os.path.join(sys.argv[1], "*_judged.summary.json"))):
    d = json.load(open(p)); print(os.path.basename(p), {k: d.get(k) for k in ("correctness", "faithfulness", "hallucination_rate", "abstain_rate")})
PY
echo ROUND8_DONE
