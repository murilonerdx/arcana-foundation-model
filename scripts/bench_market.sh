#!/usr/bin/env bash
# Market comparison: run the same closed-book bench v2 (and research mode for the strongest open models) on
# well-known models, so ARCANA is compared with the market, not only with its base. Colab A100 only.
#
#   bash scripts/bench_market.sh [/content/eval_vN]
#
# Same system prompt, greedy decoding, same scoring as ARCANA. Each model is skipped when its result exists and a
# failure of one model does not stop the others. Gated models (Llama, Gemma) need HF_TOKEN in the environment
# (launch through scripts/launch_round.py) and the license accepted once on the model page by the owner.
# Closed API models (GPT, Claude, Gemini) are NOT run: they are paid services and need the owner's authorization.
set -uo pipefail
cd /content/arcana
export PYTHONPATH=src
N=/content/drive/MyDrive/ASTARON_NEXUS
EV=${1:-/content/eval_v6}
GT=$N/07_DATASETS/grounded_test_v1/grounded_test.jsonl
RAG=/content/rag_local
BENCH=benchmarks/arcana_bench_v2.jsonl
TEACHER=Qwen/Qwen3-14B-AWQ
mkdir -p "$EV"

# label  HF id  [extra vLLM args]   (labels must match results/leaderboard.json -> models)
# The Colab A100 may be the 40 GB card: Mistral Small 24B runs in fp8 (online quantization), noted in the results.
MARKET=(
  "qwen3_14b        Qwen/Qwen3-14B"
  "qwen3_32b        Qwen/Qwen3-32B-AWQ"
  "llama31_8b       meta-llama/Llama-3.1-8B-Instruct"
  "gemma3_12b       google/gemma-3-12b-it"
  "mistral_small_24b mistralai/Mistral-Small-3.2-24B-Instruct-2506 --quantization fp8 --mistral-format"
  "phi4_14b         microsoft/phi-4"
)
for row in "${MARKET[@]}"; do
  set -- $row; lab=$1; hf=$2; shift 2; extra=("$@")
  out="$EV/${lab}_bench_v2.json"
  [ -f "$out" ] && { echo "skip $lab (done)"; continue; }
  echo "== market bench $lab ($hf)"
  python3 -m arcana.evalv2 bench --backend vllm --model "$hf" --bench $BENCH --out "$out" --label "$lab" "${extra[@]}" \
    || echo "MARKET_FAILED $lab"
done

# research mode (with sources) for the strongest open model of comparable size: same retrieval, same judge
# (Mistral Small 24B is left out here: the research-mode runner loads bf16 weights, which do not fit 40 GB)
for row in "qwen3_14b Qwen/Qwen3-14B"; do
  set -- $row; lab=$1; hf=$2
  [ -f "$EV/${lab}_grounded_judged.summary.json" ] && continue
  [ -f "$EV/${lab}_grounded_answers.jsonl" ] || python3 -m arcana.evalv2 answer --model "$hf" --index "$RAG" \
      --grounded "$GT" --out "$EV/${lab}_grounded_answers.jsonl" --rerank 30 --excerpt-chars 1600 \
      || { echo "MARKET_FAILED grounded $lab"; continue; }
  python3 -m arcana.evalv2 judge --grounded "$GT" --answers "$EV/${lab}_grounded_answers.jsonl" \
      --out "$EV/${lab}_grounded_judged.jsonl" --teacher $TEACHER || echo "MARKET_FAILED judge $lab"
done
echo MARKET_DONE
