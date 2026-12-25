#!/bin/bash
# Round 4: sft_v3 data trained directly on base Qwen3-8B (no CPT) - ablation of the CPT stage.
# closed-book answers without source attribution, no page/passage-dependent questions, false-premise items,
# general-assistant items as a regression guard. Teacher generations of sft_v2 are reused (same seed/chunks),
# so only the judge, the false-premise and the general items cost teacher time.
# Each step is skipped when its output exists, so the script can be re-run after an interruption.
set -euo pipefail
cd /content/arcana
export PYTHONPATH=src
N=/content/drive/MyDrive/ASTARON_NEXUS
DS=$N/07_DATASETS
RAG=/content/rag_local            # rebuilt locally, identical to 12_RAG (235,559 chunks)
EV=/content/eval_v4
TEACHER=Qwen/Qwen3-14B-AWQ
RUN=arcana-8b-v4-sft-lora-r64
[ -f "$RAG/index_meta.json" ] || { mkdir -p "$RAG"; cp "$N/12_RAG/"{chunks.jsonl,index_meta.json,bm25.pkl,dense.npy} "$RAG/"; }

FIX="--filter-questions --closed-no-attribution --p-false 0.15"
for v in sft_v3:sft_v2:train:6000:1500 sft_v3_val:sft_v2_val:val:300:0; do
  IFS=: read new old split n gen <<< "$v"
  mkdir -p "$DS/$new"
  [ -f "$DS/$new/gen_cache.jsonl" ] || cp "$DS/$old/gen_cache.jsonl" "$DS/$new/gen_cache.jsonl"
  [ -f "$DS/$new/manifest.json" ] || python3 -m arcana.sftgen --rag "$RAG" --out "$DS" --teacher $TEACHER --judge \
      --version $new --split $split --n-chunks $n $FIX --general $gen
done
cp "$DS/sft_v3_val/val.jsonl" "$DS/sft_v3/val.jsonl"
python3 - "$DS/sft_v3/train.jsonl" <<'EOF'
import json, sys, collections
c = collections.Counter(json.loads(l)["kind"] for l in open(sys.argv[1], encoding="utf-8"))
print("sft_v3 kinds", dict(c), "total", sum(c.values()))
EOF

[ -f "$N/08_TRAINING/$RUN/result.json" ] || python3 -m arcana.train --config configs/train_sft_v4.json --root "$N"

mkdir -p "$EV"
MODEL=$N/10_MODELS/$RUN/lora
GT=$DS/grounded_test_v1/grounded_test.jsonl
[ -f "$EV/candidate_bench_v1.json" ] || python3 -m arcana.evalv2 bench --model "$MODEL" --out "$EV/candidate_bench_v1.json" --label v4
[ -f "$EV/candidate_grounded_answers.jsonl" ] || python3 -m arcana.evalv2 answer --model "$MODEL" --index "$RAG" --grounded "$GT" --out "$EV/candidate_grounded_answers.jsonl" --mode rag
[ -f "$EV/candidate_grounded_judged.summary.json" ] || python3 -m arcana.evalv2 judge --grounded "$GT" --answers "$EV/candidate_grounded_answers.jsonl" --out "$EV/candidate_grounded_judged.jsonl" --teacher $TEACHER
B=$N/11_EVALUATION/v2
python3 -m arcana.evalv2 gate --base-bench "$B/base_bench_v1.json" --new-bench "$EV/candidate_bench_v1.json" \
  --base-grounded "$B/base_grounded_judged.summary.json" --new-grounded "$EV/candidate_grounded_judged.summary.json" \
  --out "$EV/gate.json" || true
mkdir -p "$N/11_EVALUATION/v4" && cp "$EV"/* "$N/11_EVALUATION/v4/"
cat "$EV/gate.json"
echo ROUND4_DONE
