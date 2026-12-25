#!/bin/bash
# Round 6: (1) bench v2 (149 items) baselines, (2) CPT second pass on clean pages, (3) SFT over 15k chunks,
# (4) evaluation: bench v2 for every model + grounded (rerank, full passages) for the new SFT.
# Steps are skipped when their output exists: safe to re-run after an interruption.
set -euo pipefail
cd /content/arcana
export PYTHONPATH=src
N=/content/drive/MyDrive/ASTARON_NEXUS
R=/content/drive/MyDrive/ASTARON_RAW
DS=$N/07_DATASETS
RAG=/content/rag_local
EV=/content/eval_v6
TEACHER=Qwen/Qwen3-14B-AWQ
BENCH=benchmarks/arcana_bench_v2.jsonl
GT=$DS/grounded_test_v1/grounded_test.jsonl
M=$N/10_MODELS
mkdir -p "$EV"
# Drive writes fail SILENTLY when the quota is full (files stay in the VM cache and are lost with the VM):
# refuse to start without room for datasets + two adapters (~2.5 GB).
FREE_MB=$(df -m /content/drive | awk 'NR==2{print $4}')
if [ "${FREE_MB:-0}" -lt ${MIN_FREE_MB:-600} ]; then echo "DRIVE_FULL: only ${FREE_MB} MB free on Google Drive; free space first"; exit 3; fi
# RAG index: the last full copy lived on the deleted runtime's local disk (Drive copy was incomplete when
# Drive was full). Rebuild (BM25 on CPU + e5 dense on GPU, deterministic) and persist a copy to Drive.
if [ ! -f "$RAG/index_meta.json" ]; then
  if [ -f "$N/12_RAG/index_meta.json" ] && [ -f "$N/12_RAG/dense.npy" ]; then
    mkdir -p "$RAG"; cp "$N/12_RAG/"{chunks.jsonl,index_meta.json,bm25.pkl,dense.npy} "$RAG/"
  else
    python3 -m arcana.rag build --extracted "$N/04_EXTRACTED_TEXT,$R/02_WEB_HARVEST/text" \
      --catalog "$N/02_INVENTORY/catalog.jsonl,$R/02_WEB_HARVEST/catalog.jsonl" --out "$RAG" --dense
    cat "$RAG/index_meta.json"
    # not persisted to Drive: ~0.7 GB on a 15 GB Drive; it is rebuilt in ~25 min when a new VM needs it
  fi
fi
bench() {
  [ -f "$EV/$1_bench_v2.json" ] && return 0
  case "$2" in /*) [ -f "$2/adapter_config.json" ] || { echo "SKIP bench $1: no adapter at $2"; return 0; } ;; esac
  python3 -m arcana.evalv2 bench --model "$2" --bench $BENCH --out "$EV/$1_bench_v2.json" --label $1
}
# copy to Drive and verify the bytes really landed (size check)
persist() { mkdir -p "$2" && cp -r "$1" "$2/" && [ "$(du -sb "$1" | cut -f1)" = "$(du -sb "$2/$(basename "$1")" | cut -f1)" ] \
  || { echo "PERSIST_FAILED: $1 -> $2"; exit 4; }; }

# 1. baselines on the larger bench (cheap: ~5 min each)
bench base unsloth/Qwen3-8B
bench cpt_v2 $M/arcana-8b-v2-cpt-lora-r64/lora
bench sft_v3 $M/arcana-8b-v3-sft-lora-r64/lora

# 2. CPT second pass on clean pages
[ -f "$DS/cpt_v3/manifest.json" ] || python3 -m arcana.datasets cpt --extracted "$N/04_EXTRACTED_TEXT,$R/02_WEB_HARVEST/text" \
    --catalog "$N/02_INVENTORY/catalog.jsonl,$R/02_WEB_HARVEST/catalog.jsonl" --out "$DS" --version cpt_v3 \
    --min-quality 0.7 --exclude-verdicts garbage,empty --holdout-from "$GT" --force
python3 -c "import json;print('cpt_v3', json.load(open('$DS/cpt_v3/manifest.json'))['stats'])"
[ -f "$N/08_TRAINING/arcana-8b-v3-cpt-lora-r64/result.json" ] || python3 -m arcana.train --config configs/train_cpt_v3.json --root "$N"
bench cpt_v3 $M/arcana-8b-v3-cpt-lora-r64/lora

# 3. SFT data over 15k chunks (first 6k reuse the cached teacher generations) + SFT
mkdir -p "$DS/sft_v4"
[ -f "$DS/sft_v4/gen_cache.jsonl" ] || [ ! -f "$DS/sft_v3/gen_cache.jsonl" ] || cp "$DS/sft_v3/gen_cache.jsonl" "$DS/sft_v4/gen_cache.jsonl"
[ -f "$DS/sft_v4/false_cache.jsonl" ] || [ ! -f "$DS/sft_v3/false_cache.jsonl" ] || cp "$DS/sft_v3/false_cache.jsonl" "$DS/sft_v4/false_cache.jsonl"
[ -f "$DS/sft_v4/general_cache.jsonl" ] || [ ! -f "$DS/sft_v3/general_cache.jsonl" ] || cp "$DS/sft_v3/general_cache.jsonl" "$DS/sft_v4/general_cache.jsonl"
[ -f "$DS/sft_v4/manifest.json" ] || python3 -m arcana.sftgen --rag "$RAG" --out "$DS" --teacher $TEACHER --judge \
    --version sft_v4 --split train --n-chunks 15000 --filter-questions --closed-no-attribution --p-false 0.15 --general 1500
# sft_v3 caches/val were lost when the Drive filled (round 5): regenerate, fall back to the v2 validation set
for v in sft_v3_val sft_v2_val; do [ -f "$DS/$v/val.jsonl" ] && { cp "$DS/$v/val.jsonl" "$DS/sft_v4/val.jsonl"; echo "sft_v4 val from $v"; break; }; done
[ -f "$DS/sft_v4/val.jsonl" ] || { echo "NO_VAL_SET"; exit 4; }
python3 - "$DS/sft_v4/train.jsonl" <<'PY'
import json, sys, collections
c = collections.Counter(json.loads(l)["kind"] for l in open(sys.argv[1], encoding="utf-8"))
print("sft_v4 kinds", dict(c), "total", sum(c.values()))
PY
[ -f "$N/08_TRAINING/arcana-8b-v4-sft-lora-r64/result.json" ] || python3 -m arcana.train --config configs/train_sft_v4.json --root "$N"

# 4. evaluation of the new SFT
bench sft_v4 $M/arcana-8b-v4-sft-lora-r64/lora
OPT="--rerank 30 --excerpt-chars 1600"
[ -f "$EV/sft_v4_answers.done" ] || { python3 -m arcana.evalv2 answer --model "$M/arcana-8b-v4-sft-lora-r64/lora" --index "$RAG" \
    --grounded "$GT" --out "$EV/sft_v4_grounded_answers.jsonl" --mode rag $OPT && touch "$EV/sft_v4_answers.done"; }
[ -f "$EV/sft_v4_grounded_judged.summary.json" ] || python3 -m arcana.evalv2 judge --grounded "$GT" \
    --answers "$EV/sft_v4_grounded_answers.jsonl" --out "$EV/sft_v4_grounded_judged.jsonl" --teacher $TEACHER
# 5. answer verifier (drop sentences no retrieved passage supports) on v3 (round-5 answers) and v4
[ -f "$EV/sft_v3_grounded_answers.jsonl" ] || cp "$N/11_EVALUATION/v5/v3_grounded_answers.jsonl" "$EV/sft_v3_grounded_answers.jsonl" || true
for m in sft_v3 sft_v4; do
  [ -f "$EV/${m}_grounded_answers.jsonl" ] || continue
  [ -f "$EV/${m}_verified_answers.jsonl" ] || python3 -m arcana.verify --answers "$EV/${m}_grounded_answers.jsonl" \
      --grounded "$GT" --index "$RAG" --out "$EV/${m}_verified_answers.jsonl" --threshold 0.2
  [ -f "$EV/${m}_verified_judged.summary.json" ] || python3 -m arcana.evalv2 judge --grounded "$GT" \
      --answers "$EV/${m}_verified_answers.jsonl" --out "$EV/${m}_verified_judged.jsonl" --teacher $TEACHER
done
# market comparison (same bench/prompt/judge on well-known open models); skipped per model when done
bash scripts/bench_market.sh "$EV" || echo "MARKET_FAILED"
# round report (aggregate numbers only) -> leaderboard, charts, docs, GitHub, Hugging Face
T=$N/08_TRAINING
python3 -m arcana.report collect --eval-dir "$EV" --round 6 --out "$EV/report.json" \
  --train cpt_v3=$T/arcana-8b-v3-cpt-lora-r64/result.json --train sft_v4=$T/arcana-8b-v4-sft-lora-r64/result.json
mkdir -p "$N/11_EVALUATION/v6" && cp "$EV"/* "$N/11_EVALUATION/v6/"
if [ -n "${GH_TOKEN:-}" ] || [ -n "${HF_TOKEN:-}" ]; then bash scripts/publish.sh "$EV/report.json" || echo "PUBLISH_FAILED"; fi
for f in "$EV"/*_bench_v2.json; do python3 -c "import json;d=json.load(open('$f'));print(d['label'],d['mean_score'],d['violation_rate'],d['by_type'])"; done
for f in "$EV"/*judged.summary.json; do echo "$f"; cat "$f"; done; cat "$EV"/*.verify.json
echo ROUND6_DONE
