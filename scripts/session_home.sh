#!/bin/bash
# One-shot unattended A100 session, after the owner has mounted Google Drive once (notebook cell 1):
#   1. preflight: Drive mounted, HF_TOKEN present, inputs on Drive, local disk;
#   2. python deps of round 9 (the same installs as notebook cell 2) when missing;
#   3. round 9 (scripts/round9.sh, unchanged) in the background on the GPU -> /content/round9.log;
#   4. in parallel on CPU: the magia-ai knowledge dataset (arcana.conhecimento) built in /content (NOT on Drive)
#      and uploaded to the PRIVATE HF dataset $CONHECIMENTO_HF;
#   5. waits for both and prints the markers. Docs: docs/colab-session.md
# Launch from a notebook cell (Colab Secrets HF_TOKEN / GH_TOKEN are read there):
#   %run /content/arcana/scripts/launch_round.py scripts/session_home.sh
# Log: /content/session_home.log (launch_round.py). Markers: PREFLIGHT_OK, CONHECIMENTO_OK <n_blocos> |
#   CONHECIMENTO_SKIP_EXISTS | CONHECIMENTO_FAILED, ROUND9_DONE | ROUND9_FAILED rc=<n>, SESSION_HOME_DONE.
set -uo pipefail
cd /content/arcana
export PYTHONPATH=src
N=/content/drive/MyDrive/ASTARON_NEXUS
R=/content/drive/MyDrive/ASTARON_RAW
RAG=/content/rag_chunks
KOUT=/content/conhecimento
REPO="${CONHECIMENTO_HF:-arcana-foundation/magia-dataset-conhecimento}"
ts() { date '+%F %T'; }
say() { echo "[$(ts)] $*"; }

say "session_home start (repo dataset: $REPO)"
# --- 1. preflight -----------------------------------------------------------------------------------------------
fail=0
[ -d /content/drive/MyDrive ] || { say "PREFLIGHT_FAIL Drive not mounted: run notebook cell 1 and accept the popup"; fail=1; }
[ -d "$N" ] || { say "PREFLIGHT_FAIL missing $N"; fail=1; }
[ -n "${HF_TOKEN:-}" ] || { say "PREFLIGHT_FAIL HF_TOKEN not set (Colab Secrets, notebook access on)"; fail=1; }
[ -s "$N/02_INVENTORY/catalog.jsonl" ] || { say "PREFLIGHT_FAIL missing $N/02_INVENTORY/catalog.jsonl"; fail=1; }
[ "$fail" = 0 ] || exit 2
# RAG chunks: on Drive, or (after scripts/drive_offload.py freed Drive) in the private HF backup arcana-rag-index
mkdir -p "$RAG"
if [ ! -s "$RAG/chunks.jsonl" ]; then
  if [ -s "$N/12_RAG/chunks.jsonl" ]; then
    cp "$N/12_RAG/chunks.jsonl" "$RAG/chunks.jsonl"
  else
    say "12_RAG not on Drive: downloading chunks.jsonl from the private HF backup"
    python3 - "$RAG" <<'PY' || { say "PREFLIGHT_FAIL RAG chunks neither on Drive nor in arcana-foundation/arcana-rag-index"; exit 2; }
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
[ -s "$RAG/chunks.jsonl" ] || { say "PREFLIGHT_FAIL empty $RAG/chunks.jsonl"; exit 2; }
FREE_LOCAL=$(df -m /content | awk 'NR==2{print $4}')
[ "${FREE_LOCAL:-0}" -ge 20000 ] || { say "PREFLIGHT_FAIL local disk ${FREE_LOCAL} MB free"; exit 3; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | sed 's/^/gpu: /' || say "WARN no GPU visible"
say "PREFLIGHT_OK (local free ${FREE_LOCAL} MB; round 9 runs its own Drive/input preflight)"

# chunks are on local disk now (copied or downloaded in the preflight): round9.sh skips its own copy

# --- 2. knowledge dataset on CPU (starts first: it needs no GPU and no pip install) --------------------------------
CATS="$N/02_INVENTORY/catalog.jsonl"
[ -s "$R/02_WEB_HARVEST/catalog.jsonl" ] && CATS="$CATS,$R/02_WEB_HARVEST/catalog.jsonl"
EST=""
for d in "$N/13_KNOWLEDGE_GRAPH" "$N/06_METADATA"; do
  for t in entidades correspondencias rituais; do
    [ -s "$d/$t.json" ] || [ -s "$d/$t.jsonl" ] && EST="--estruturado $d"
  done
  [ -n "$EST" ] && break
done
(
  if [ -e "$KOUT" ] && [ -n "$(ls -A "$KOUT" 2>/dev/null)" ]; then KOUT="${KOUT}_$(date +%Y%m%d%H%M%S)"; fi
  # shellcheck disable=SC2086
  nice -n 10 python3 -m arcana.conhecimento --chunks "$RAG/chunks.jsonl" --catalog "$CATS" --out "$KOUT" \
      --repo "$REPO" $EST > /content/conhecimento.log 2>&1
  rc=$?
  if [ $rc -eq 0 ] && grep -q '^CONHECIMENTO_OK' /content/conhecimento.log; then
    say "$(grep '^CONHECIMENTO_OK' /content/conhecimento.log | tail -1) (private dataset $REPO, build $KOUT)"
  elif [ $rc -eq 0 ] && grep -q '^CONHECIMENTO_SKIP_EXISTS' /content/conhecimento.log; then
    say "$(grep '^CONHECIMENTO_SKIP_EXISTS' /content/conhecimento.log | tail -1)"
  else
    say "CONHECIMENTO_FAILED rc=$rc (see /content/conhecimento.log)"; tail -5 /content/conhecimento.log
  fi
) &
KPID=$!

# --- 3. round 9 deps (notebook cell 2) and round 9 itself -----------------------------------------------------------
if ! python3 -c "import unsloth, vllm" >/dev/null 2>&1; then
  say "installing round 9 deps (vllm, unsloth, ...)"
  pip install -q vllm >/content/pip_session.log 2>&1
  pip install -q unsloth >>/content/pip_session.log 2>&1
  pip install -q pymupdf python-docx ebooklib rapidocr onnxruntime sentence-transformers >>/content/pip_session.log 2>&1
  python3 -c "import unsloth, vllm" >/dev/null 2>&1 || say "WARN deps import check failed (see /content/pip_session.log)"
fi
say "round 9 started (log /content/round9.log)"
bash scripts/round9.sh >> /content/round9.log 2>&1
R9=$?
if [ $R9 -eq 0 ] && grep -q '^ROUND9_DONE' /content/round9.log; then
  grep '^bench_v2' /content/round9.log | tail -5
  say "ROUND9_DONE"
else
  say "ROUND9_FAILED rc=$R9"; tail -15 /content/round9.log
fi

# --- 4. wait for the dataset job ------------------------------------------------------------------------------------
wait $KPID
say "SESSION_HOME_DONE (GPU idle now: disconnect the runtime to stop billing)"
