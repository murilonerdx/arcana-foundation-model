#!/usr/bin/env bash
# cpt_k3 generator v2 PILOT (director decision 2026-12-29T01:54:17Z, action GPU-P1). NO TRAINING.
# One variable: generator v2 vs v1 on the SAME chunk pool (the first 130 chunks of the v1 selection: same seed, same
# args), same teacher (Mistral-Small-3.2 fp8), same decoding. Outcome: the D3 ungrounded rate, read by the auditor.
#   1. selection (CPU): the 130 pilot chunks, written to a file
#   2. classifier: chunk-level domain + tradition (fixed taxonomy, arcana.k3classify) -> domain_labels.jsonl
#   3. teacher run, generator v2: no labels in the prompt, anti-gloss, contrast off, NLI on all kinds, non-domain dropped
#      -> pilot_kept.jsonl, S-c printed
#   4. review sheets (private): D3 v2 (60 rows, 12 per kind, full chunks, parts + manifest) and the 60-chunk S-a sheet
# Markers: KP_DONE / KP_FAILED. Hard stop KP_HARD_STOP_S (default 2700 s = 0.75 h).
set -u
cd /content/arcana
export PYTHONPATH=/content/arcana/src
HF_TOKEN="${HF_TOKEN:-$(python3 -c 'from huggingface_hub import get_token; print(get_token() or "")')}"
export HF_TOKEN
SRC=/content/p0_src; K3=/content/k3; OUT=$K3/pilot_v2; LOGS=/content/kp_logs
NLI=MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7
COMMON="--rag $SRC/12_RAG --catalog $SRC/02_INVENTORY/catalog.jsonl --target-tokens 1000000 --heldout-list $K3/heldout_docs_k3.txt --pilot 130"
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
push() { python3 scripts/sync_artifacts_hf.py put "$1" "$2" >/dev/null 2>&1 || say "PUT_FAILED $2"; }
# C1: never overwrite: the whole pilot dir must be new (a rerun goes to a new dir)
[ -e "$OUT" ] && { echo "[$(date -u +%H:%M:%S)] KP_FAILED pilot dir $OUT exists: use a new dir"; exit 1; }
mkdir -p "$OUT" "$LOGS"
( while true; do cp -f /content/k3_pilot.log "$LOGS/" 2>/dev/null; push "$LOGS" 17_LOGS/k3_pilot; sleep 30; done ) &
SYNC=$!
STOPPER=""
finish() { [ -n "$STOPPER" ] && kill "$STOPPER" 2>/dev/null; push "$OUT" 11_EVALUATION/K3/pilot_v2_private
  cp -f /content/k3_pilot.log "$LOGS/"; push "$LOGS" 17_LOGS/k3_pilot; kill $SYNC 2>/dev/null; }
fail() { say "KP_FAILED $*"; finish; exit 1; }
say "KP_START"
( sleep "${KP_HARD_STOP_S:-2700}"; say "KP_HARD_STOP"
  pkill -f "arcana.augcpt2|arcana.k3classify"; sleep 5; pkill -9 -f "VLLM::EngineCore" ) &
STOPPER=$!
say "KP_CODE $(git rev-parse --short HEAD)"
for f in "$SRC/12_RAG/chunks.jsonl" "$SRC/02_INVENTORY/catalog.jsonl" "$K3/heldout_docs_k3.txt"; do
  [ -s "$f" ] || fail "preflight missing $f"; done
[ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" -eq 0 ] || fail "GPU busy (orphan process)"
# C2: the code on the VM must contain generator v2
python3 -c "import arcana.augcpt2 as a; assert hasattr(a, 'GEN_V2') and hasattr(a, 'is_tradition')" || fail "stale code on the VM"
# C3: disk, and the NLI model resolved and recorded by sha
[ "$(df -P /content | tail -1 | awk '{print int($4/1048576)}')" -ge 5 ] || fail "less than 5 GB free disk"
python3 -c "from huggingface_hub import HfApi; print('KP_NLI_SHA', HfApi().model_info('$NLI').sha); print('KP_TEACHER_SHA', HfApi().model_info('mistralai/Mistral-Small-3.2-24B-Instruct-2506').sha)" || fail "model shas"

# 1. the 130 pilot chunks (same selection as v1: same seed and args, first 130)
python3 -m arcana.augcpt2 $COMMON --out "$OUT/sel" --dry-run --write-selection "$OUT/selection.jsonl" || fail "selection"

# 2. chunk-level classifier (teacher model, prompt only, fixed taxonomy committed in arcana.k3classify)
python3 -m arcana.k3classify classify --selection "$OUT/selection.jsonl" --out "$OUT/domain_labels.jsonl" || fail "classify"
push "$OUT" 11_EVALUATION/K3/pilot_v2_private

# 3. teacher run with generator v2 + NLI on all kinds
T=$(date +%s)
python3 -m arcana.augcpt2 $COMMON --out "$OUT/gen" --gen-v2 --no-contrast --domain-labels "$OUT/domain_labels.jsonl" \
  --probe --chat-qa --replay-share 0 --backend vllm --max-model-len 6144 --batch 256 --nli-model $NLI \
  --dataset-name cpt_k3proxyv2_pilot || fail "teacher v2"
say "KP_TEACHER_SECONDS $(( $(date +%s) - T ))"

# 4. private review sheets
python3 -m arcana.k3prep d3sheet --train "$OUT/gen/pilot_kept.jsonl" --chunks "$SRC/12_RAG/chunks.jsonl" \
  --out-dir "$OUT/d3v2" || fail "d3 sheet"
python3 -m arcana.k3classify sheet --selection "$OUT/selection.jsonl" --labels "$OUT/domain_labels.jsonl" \
  --out "$OUT/sa_sheet.jsonl" || fail "S-a sheet"
say "KP_DONE"
finish
