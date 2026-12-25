#!/bin/bash
# Round 5 (evaluation only, no training): retrieval fixes measured on base and v3.
#  - full passages to the model (the eval showed passages cut at 700 chars, often before the answer)
#  - cross-encoder rerank (bge-reranker-v2-m3) of the top-30 fused BM25+dense candidates
set -euo pipefail
cd /content/arcana
export PYTHONPATH=src
N=/content/drive/MyDrive/ASTARON_NEXUS
RAG=/content/rag_local
GT=$N/07_DATASETS/grounded_test_v1/grounded_test.jsonl
EV=/content/eval_v5
TEACHER=Qwen/Qwen3-14B-AWQ
OPT="--rerank 30 --excerpt-chars 1600"
mkdir -p "$EV"
[ -f "$EV/recall_rerank.json" ] || python3 -m arcana.evalv2 recall --index "$RAG" --grounded "$GT" --rerank 30 --out "$EV/recall_rerank.json"
for m in base:unsloth/Qwen3-8B v3:$N/10_MODELS/arcana-8b-v3-sft-lora-r64/lora; do
  tag=${m%%:*}; model=${m#*:}
  [ -f "$EV/${tag}_answers.done" ] || { python3 -m arcana.evalv2 answer --model "$model" --index "$RAG" --grounded "$GT" \
      --out "$EV/${tag}_grounded_answers.jsonl" --mode rag $OPT && touch "$EV/${tag}_answers.done"; }
  [ -f "$EV/${tag}_grounded_judged.summary.json" ] || python3 -m arcana.evalv2 judge --grounded "$GT" \
      --answers "$EV/${tag}_grounded_answers.jsonl" --out "$EV/${tag}_grounded_judged.jsonl" --teacher $TEACHER
done
mkdir -p "$N/11_EVALUATION/v5" && cp "$EV"/*.json "$N/11_EVALUATION/v5/"
for t in base v3; do echo "$t $(tr -d '\n ' < $EV/${t}_grounded_judged.summary.json)"; done
cat "$EV/recall_rerank.json"
echo ROUND5_DONE
