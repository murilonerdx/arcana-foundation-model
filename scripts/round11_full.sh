#!/bin/bash
# Round 11: full knowledge round with the round-10 recipe, every category (run only after round 10 PASSED).
#  Same steps as round10_eno.sh; sizes come from the environment so they can be set from round-10 measurements:
#   TARGET_TOKENS (kept rendering tokens), MAX_CHUNKS (hard cap on teacher prompts), CATEGORIES ("" = all).
#  Inputs come from Drive when it is mounted, else from the private HF dataset arcana-train-inputs (no Drive click).
#  Below: the round-10 notes, still valid for the recipe.
# Round 10: Enochian probe with the corrected recipe (proxy run before any big spend; rule 9).
#  Why rounds 1-9 stalled (memory/training-recipe-rules, docs/training): checkpoint chosen by eval_loss on unseen
#  documents, LoRA lr 5e-5 with alpha = r, 1-2 epochs, each fact written once as raw text, teacher weaker than student.
#  This round changes all of it at once, on one topic only, and measures recall of the trained facts:
#   1. probe_eno_v1 (arcana.augcpt2): ENOCHIANO chunks only, Mistral-Small-3.2-24B teacher (0.860 on bench v2, fp8),
#      6 renderings per chunk + every kept Q&A pair also in the Qwen chat format, 20% replay; one Q&A pair per chunk
#      is held out -> probe_dev.jsonl / probe_test.jsonl (paraphrased questions about facts the model is trained on);
#   2. fresh LoRA r128 / alpha 256 on all linear modules of Qwen3-8B, lr 2e-4, 5 epochs, a checkpoint per epoch (all
#      kept, pushed to a private HF repo);
#   3. arcana.probe: checkpoint chosen on the dev probe, gate on the test probe + bench v2 regression.
#  Gate (fixed before training): test-probe gain >= 0.15 with paired-bootstrap CI lower bound > 0, and no bench v2
#  regression. PASS -> scale to every category with a measured budget. FAIL -> stop knowledge-training spend.
#  Budget (estimate, A100 80GB, ~13.1 units/h): teacher ~45 min, training ~40 min, probe ~20 min, setup ~15 min
#  -> ~2 h ~ 26 units. Hard caps below stop the run before the teacher if the selection is larger than planned.
#   TARGET_TOKENS=... MAX_CHUNKS=... %run /content/arcana/scripts/launch_round.py scripts/round11_full.sh
set -euo pipefail
cd /content/arcana
export PYTHONPATH=src
N=/content/drive/MyDrive/ASTARON_NEXUS
R=/content/drive/MyDrive/ASTARON_RAW
DS=$N/07_DATASETS
OUT=${OUT:-$DS/cpt_k2_full_v1}
RAG=/content/rag_chunks
EV=/content/eval_v11
BENCH=benchmarks/arcana_bench_v2.jsonl
TEACHER=mistralai/Mistral-Small-3.2-24B-Instruct-2506
CFG=configs/train_full_k2_v1.json
RUN=arcana-qwen3_8b-cpt-k2full-lora128-s42
CKPT=/content/ckpt/$RUN
MAX_CHUNKS=${MAX_CHUNKS:?set MAX_CHUNKS from the round-10 measured teacher throughput}
TARGET_TOKENS=${TARGET_TOKENS:?set TARGET_TOKENS from the round-10 measurements}
CATEGORIES=${CATEGORIES:-}
mkdir -p "$EV" "$RAG" "$OUT"
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
say "ROUND11_START target_tokens=$TARGET_TOKENS max_chunks=$MAX_CHUNKS categories=${CATEGORIES:-all}"

# 0. runtime check: GPU and packages
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python3 -c "import vllm, unsloth, mistral_common" 2>/dev/null || {
  say "installing vllm, unsloth, mistral_common"
  pip install -q vllm unsloth mistral_common >/content/pip_round10.log 2>&1
}

# 1. inputs: RAG chunks (Drive, else private HF backup), catalogs, cpt_v3 (replay + val), bench
if [ ! -s "$RAG/chunks.jsonl" ]; then
  if [ -s "$N/12_RAG/chunks.jsonl" ]; then
    cp "$N/12_RAG/chunks.jsonl" "$RAG/chunks.jsonl"
  else
    python3 - "$RAG" <<'PY'
import os, shutil, sys
from huggingface_hub import HfApi, hf_hub_download
repo = "arcana-foundation/arcana-rag-index"
api = HfApi(token=os.environ["HF_TOKEN"])
assert api.dataset_info(repo).private, "RAG backup repo must be private"
p = hf_hub_download(repo, "12_RAG/chunks.jsonl", repo_type="dataset", token=os.environ["HF_TOKEN"])
shutil.copy(p, os.path.join(sys.argv[1], "chunks.jsonl"))
PY
  fi
fi
if [ ! -s "$N/02_INVENTORY/catalog.jsonl" ] || [ ! -s "$DS/cpt_v3/train.jsonl" ]; then
  say "Drive inputs not available: using the private HF backup arcana-train-inputs"
  HFIN=/content/hf_inputs
  python3 - "$HFIN" <<'PY2'
import os, sys
from huggingface_hub import HfApi, snapshot_download
repo = "arcana-foundation/arcana-train-inputs"
api = HfApi(token=os.environ["HF_TOKEN"])
assert api.dataset_info(repo).private, "inputs repo must be private"
snapshot_download(repo, repo_type="dataset", local_dir=sys.argv[1], token=os.environ["HF_TOKEN"])
PY2
  N=$HFIN; R=$HFIN; DS=$HFIN/07_DATASETS
  OUT=$DS/cpt_k2_full_v1; mkdir -p "$OUT"
fi
CATS="$N/02_INVENTORY/catalog.jsonl"
[ -s "$R/02_WEB_HARVEST/catalog.jsonl" ] && CATS="$CATS,$R/02_WEB_HARVEST/catalog.jsonl"
for f in "$RAG/chunks.jsonl" "$N/02_INVENTORY/catalog.jsonl" "$DS/cpt_v3/train.jsonl" "$DS/cpt_v3/val.jsonl" "$BENCH" "$CFG"; do
  [ -s "$f" ] || { say "PREFLIGHT_MISSING $f"; exit 5; }
done
FREE_MB=$(df -m /content/drive 2>/dev/null | awk 'NR==2{print $4}')
[ -n "${HFIN:-}" ] || [ "${FREE_MB:-0}" -ge 500 ] || { say "DRIVE_FULL: ${FREE_MB} MB free"; exit 3; }
DISK_GB=$(df -BG /content | awk 'NR==2{gsub("G","",$4); print $4}')
[ "${DISK_GB:-0}" -ge 90 ] || { say "LOCAL_DISK_LOW: ${DISK_GB} GB (teacher 48 GB + checkpoints)"; exit 3; }
say "preflight ok (Drive free ${FREE_MB} MB, local ${DISK_GB} GB)"

AUG=(python3 -m arcana.augcpt2 --rag "$RAG" --catalog "$CATS" --out "$OUT" ${CATEGORIES:+--categories "$CATEGORIES"}
     --target-tokens $TARGET_TOKENS --per-chunk-renderings 6 --replay-cpt "$DS/cpt_v3" --replay-share 0.2
     --chat-qa --probe --teacher $TEACHER --backend vllm --max-model-len 6144 --batch 256)

# 2. selection plan (no model) + hard cap
if [ ! -s "$OUT/train.jsonl" ]; then
  "${AUG[@]}" --dry-run
  CH=$(python3 -c "import json;print(json.load(open('$OUT/plan.json'))['chunks'])")
  say "PLAN chunks=$CH (cap $MAX_CHUNKS)"
  [ "$CH" -ge 300 ] || { say "TOO_FEW_CHUNKS $CH: probe would be underpowered, stopping before the teacher"; exit 7; }
  [ "$CH" -le $MAX_CHUNKS ] || { say "OVER_BUDGET chunks=$CH > $MAX_CHUNKS, stopping before the teacher"; exit 7; }
  # 3. teacher generation + filters + mix (resumable: gen_cache.jsonl)
  T0=$(date +%s)
  ARCANA_TEACHER_QUANT=fp8 "${AUG[@]}"
  say "TEACHER_AND_BUILD_SECONDS $(( $(date +%s) - T0 ))"
fi
for f in train.jsonl val.jsonl probe_dev.jsonl probe_test.jsonl manifest.json; do
  [ -s "$OUT/$f" ] || { say "NO_DATASET_FILE $f"; exit 6; }
done
python3 - "$OUT" <<'PY'
import json, sys
m = json.load(open(f"{sys.argv[1]}/manifest.json"))
print("DATASET", json.dumps({k: m[k] for k in ("records", "total_tokens_est", "replay_share_actual", "measured")}))
for s in ("dev", "test"):
    print("PROBE", s, sum(1 for _ in open(f"{sys.argv[1]}/probe_{s}.jsonl")))
PY
# leak check: no probe question may sit in the training records
python3 -m arcana.decontam --train "$OUT/train.jsonl" --eval "$OUT/probe_dev.jsonl" --eval "$OUT/probe_test.jsonl" \
  --out "$EV/decontam_probe.json" || say "DECONTAM_WARN see $EV/decontam_probe.json"

# 4. training (all checkpoints kept, one per epoch, pushed to the private hub repo)
T0=$(date +%s)
[ -f "$N/08_TRAINING/$RUN/result.json" ] || python3 -m arcana.train --config $CFG --root "$N"
say "TRAIN_SECONDS $(( $(date +%s) - T0 ))"
ls "$CKPT"

# 5. probe: select on dev, gate on test + bench v2
T0=$(date +%s)
python3 -m arcana.probe run --base Qwen/Qwen3-8B --ckpt-dir "$CKPT" --dev "$OUT/probe_dev.jsonl" \
  --test "$OUT/probe_test.jsonl" --bench $BENCH --out "$EV" --min-gain 0.15 --max-lora-rank 128
say "PROBE_SECONDS $(( $(date +%s) - T0 ))"

# 6. keep the results: Drive copy + private HF backup of the selected adapter
mkdir -p "$N/11_EVALUATION/v11" && cp "$EV"/*.json "$N/11_EVALUATION/v11/" 2>/dev/null || true
cp "$N/08_TRAINING/$RUN/result.json" "$N/11_EVALUATION/v11/train_result.json" 2>/dev/null || true
python3 - "$EV/selection.json" <<'PY' || say "BACKUP_FAILED"
import json, os, sys
from huggingface_hub import HfApi
sel = json.load(open(sys.argv[1]))
repo = "arcana-foundation/arcana-8b-k2full-v1-lora"
api = HfApi(token=os.environ.get("HF_TOKEN"))
api.create_repo(repo, private=True, exist_ok=True)
assert api.model_info(repo).private, "repo must stay private"
api.upload_folder(folder_path=sel["best_path"], repo_id=repo, commit_message=f"round 11 adapter ({sel['best']})",
                  ignore_patterns=["optimizer.pt", "scheduler.pt", "rng_state*.pth"])
print("BACKUP_OK", repo, sel["best"])
PY
grep -h "PROBE_GATE" /content/round11_full.log 2>/dev/null | tail -1 || true
say "ROUND11_DONE"
