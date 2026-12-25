#!/bin/bash
# Round 7: base-model test. The round-6 data (cpt_v3 + sft_v4, already built) trained on Llama 3.1 8B Instruct,
# which scored 0.618 on bench v2 before any training (Qwen3-8B: 0.536). The SFT set is rebalanced (sft_v5).
# Same benches, same judge, so the result is directly comparable with the Qwen-based ARCANA and the market.
# Steps are skipped when their output exists. Launch from a notebook cell (HF_TOKEN needed for the adapter backup):
#   %run /content/arcana/scripts/launch_round.py scripts/round7.sh
set -euo pipefail
cd /content/arcana
export PYTHONPATH=src
N=/content/drive/MyDrive/ASTARON_NEXUS
DS=$N/07_DATASETS
RAG=/content/rag_local
EV=/content/eval_v7
GT=$DS/grounded_test_v1/grounded_test.jsonl
BENCH=benchmarks/arcana_bench_v2.jsonl
TEACHER=Qwen/Qwen3-14B-AWQ
L=/content/models_local
LBASE=unsloth/Meta-Llama-3.1-8B-Instruct
mkdir -p "$EV" "$L"

# never run on top of another round
while pgrep -f "scripts/round6.sh" >/dev/null; do echo "waiting for round 6 to finish"; sleep 120; done

# preflight: every input this round reads must exist (lesson of round 6)
for f in "$DS/cpt_v3/train.jsonl" "$DS/cpt_v3/val.jsonl" "$DS/sft_v4/train.jsonl" "$DS/sft_v4/val.jsonl" "$GT" "$BENCH"; do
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
api.upload_folder(folder_path=src, repo_id=repo, commit_message="adapter backup (round 7)")
files = set(api.list_repo_files(repo))
assert "adapter_model.safetensors" in files, files
print("BACKUP_OK", repo)
PY
}

# 1. same-backend baseline for Llama (the market bench used vLLM; ARCANA benches use this backend)
bench llama_base $LBASE

# 2. CPT on Llama with the round-6 data
[ -f "$N/08_TRAINING/arcana-llama8b-v1-cpt-lora-r64/result.json" ] || python3 -m arcana.train --config configs/train_cpt_llama_v1.json --root "$N"
[ -f "$L/arcana-llama8b-v1-cpt-lora-r64/lora/adapter_config.json" ] || { echo "NO_CPT_ADAPTER"; exit 6; }
backup "$L/arcana-llama8b-v1-cpt-lora-r64/lora" arcana-foundation/arcana-llama8b-v1-cpt-lora || echo "BACKUP_FAILED cpt"
bench llama_cpt_v1 "$L/arcana-llama8b-v1-cpt-lora-r64/lora"

# 3. SFT set rebalanced: drop ocr_fix, double abstain and false-premise records
mkdir -p "$DS/sft_v5"
if [ ! -f "$DS/sft_v5/train.jsonl" ]; then
  python3 - "$DS/sft_v4/train.jsonl" "$DS/sft_v5/train.jsonl" <<'PY'
import json, sys, random, collections
rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
out = []
for r in rows:
    k = r["kind"]
    if k == "ocr_fix":
        continue
    out.append(r)
    if k == "abstain" or k.startswith("false_premise"):
        out.append(r)
random.Random(7).shuffle(out)
with open(sys.argv[2], "w", encoding="utf-8") as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("sft_v5 kinds", dict(collections.Counter(r["kind"] for r in out)), "total", len(out))
PY
  cp "$DS/sft_v4/val.jsonl" "$DS/sft_v5/val.jsonl"
fi
[ -f "$N/08_TRAINING/arcana-llama8b-v1-sft-lora-r64/result.json" ] || python3 -m arcana.train --config configs/train_sft_llama_v1.json --root "$N"
[ -f "$L/arcana-llama8b-v1-sft-lora-r64/lora/adapter_config.json" ] || { echo "NO_SFT_ADAPTER"; exit 6; }
backup "$L/arcana-llama8b-v1-sft-lora-r64/lora" arcana-foundation/arcana-llama8b-v1-sft-lora || echo "BACKUP_FAILED sft"
bench llama_sft_v1 "$L/arcana-llama8b-v1-sft-lora-r64/lora"

# 4. research mode (sources): same retrieval and judge as round 6
for m in llama_sft_v1; do
  A=$L/arcana-llama8b-v1-sft-lora-r64/lora
  [ -s "$EV/${m}_grounded_answers.jsonl" ] || python3 -m arcana.evalv2 answer --model "$A" --index "$RAG" --grounded "$GT" \
      --out "$EV/${m}_grounded_answers.jsonl" --rerank 30 --excerpt-chars 1600
  grep -qs '"n": [1-9]' "$EV/${m}_grounded_judged.summary.json" || python3 -m arcana.evalv2 judge --grounded "$GT" \
      --answers "$EV/${m}_grounded_answers.jsonl" --out "$EV/${m}_grounded_judged.jsonl" --teacher $TEACHER
done

# 5. report + publish (same automation as round 6)
T=$N/08_TRAINING
python3 -m arcana.report collect --eval-dir "$EV" --round 7 --out "$EV/report.json" \
  --train llama_cpt_v1=$T/arcana-llama8b-v1-cpt-lora-r64/result.json --train llama_sft_v1=$T/arcana-llama8b-v1-sft-lora-r64/result.json
mkdir -p "$N/11_EVALUATION/v7" && cp "$EV"/*.json "$EV"/*.jsonl "$N/11_EVALUATION/v7/" 2>/dev/null || true
if [ -n "${GH_TOKEN:-}" ] || [ -n "${HF_TOKEN:-}" ]; then bash scripts/publish.sh "$EV/report.json" || echo "PUBLISH_FAILED"; fi
python3 - "$EV" <<'PY'
import json, glob, os, sys
for p in sorted(glob.glob(os.path.join(sys.argv[1], "*_bench_v2.json"))):
    d = json.load(open(p)); print("bench_v2", d["label"], d["mean_score"], d["violation_rate"])
for p in sorted(glob.glob(os.path.join(sys.argv[1], "*_judged.summary.json"))):
    d = json.load(open(p)); print(os.path.basename(p), {k: d.get(k) for k in ("correctness", "faithfulness", "hallucination_rate", "abstain_rate")})
PY
echo ROUND7_DONE
