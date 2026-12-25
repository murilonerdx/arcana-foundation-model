#!/bin/bash
# Final evaluation on the Colab local disk, for when Google Drive is full (quota 100%: new files on Drive
# are not persisted). Reads inputs from Drive/local safe copy, writes everything to /content/eval_local.
# Same commands and arguments as `arcana.pipeline` final_eval (_eval_model + gate).
set -euo pipefail
cd /content/arcana
export PYTHONPATH=src
D=/content/drive/MyDrive
SAFE=/content/safe
RAG=/content/rag_local
EV=/content/eval_local
MODEL=$SAFE/10_MODELS/arcana-8b-v2-sft-lora-r64/lora
GT=$SAFE/07_DATASETS/grounded_test_v1/grounded_test.jsonl
mkdir -p "$RAG" "$EV"

if [ ! -f "$RAG/index_meta.json" ]; then
  # chunks + BM25 rebuilt locally (CPU, deterministic: same inputs as the 02:12 build); dense vectors reused
  python3 -m arcana.rag build \
    --extracted "$D/ASTARON_NEXUS/04_EXTRACTED_TEXT,$D/ASTARON_RAW/02_WEB_HARVEST/text" \
    --catalog "$D/ASTARON_NEXUS/02_INVENTORY/catalog.jsonl,$D/ASTARON_RAW/02_WEB_HARVEST/catalog.jsonl" \
    --out "$RAG"
  cp "$SAFE/12_RAG/dense.npy" "$RAG/dense.npy"
  python3 - "$RAG" <<'EOF'
import json, sys, numpy as np
from pathlib import Path
d = Path(sys.argv[1]); m = json.loads((d / "index_meta.json").read_text())
n = np.load(d / "dense.npy", mmap_mode="r").shape[0]
assert n == m["chunks"], f"dense rows {n} != chunks {m['chunks']}: rebuild dense"
m.update(dense=True, dense_model="intfloat/multilingual-e5-small")
(d / "index_meta.json").write_text(json.dumps(m, indent=1)); print("index ok", m)
EOF
fi

[ -f "$EV/candidate_bench_v1.json" ] || python3 -m arcana.evalv2 bench --model "$MODEL" --out "$EV/candidate_bench_v1.json" --label candidate
python3 -m arcana.evalv2 answer --model "$MODEL" --index "$RAG" --grounded "$GT" --out "$EV/candidate_grounded_answers.jsonl" --mode rag
[ -f "$EV/candidate_grounded_judged.summary.json" ] || python3 -m arcana.evalv2 judge --grounded "$GT" --answers "$EV/candidate_grounded_answers.jsonl" --out "$EV/candidate_grounded_judged.jsonl" --teacher Qwen/Qwen3-14B-AWQ
B=$SAFE/11_EVALUATION/v2
python3 -m arcana.evalv2 gate --base-bench "$B/base_bench_v1.json" --new-bench "$EV/candidate_bench_v1.json" \
  --base-grounded "$B/base_grounded_judged.summary.json" --new-grounded "$EV/candidate_grounded_judged.summary.json" \
  --out "$EV/gate.json" || true
cat "$EV/gate.json"
echo FINAL_EVAL_LOCAL_DONE
