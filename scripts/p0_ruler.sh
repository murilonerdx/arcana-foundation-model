#!/usr/bin/env bash
# P0.3 paraphrase probe + P0.2 bench v3 drafts (decision 2026-12-28T18:11:18Z). NO training. Runtime kept on.
# Markers: P0_PARA_DONE / P0_BV3_DONE / P0_DONE / P0_FAILED.
set -u
cd /content/arcana
export PYTHONPATH=/content/arcana/src
CFG=configs/runs/arcana-qwen3_8b-e1-eval-rp30-s42.json
DATA=/content/e1_data; PO=/content/p0_para; BV=/content/p0_bv3; SRC=/content/p0_src; LOGS=/content/p0_logs
MISTRAL=mistralai/Mistral-Small-3.2-24B-Instruct-2506
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
mkdir -p "$PO" "$BV" "$SRC" "$LOGS"
( while true; do cp -f /content/p0_ruler.log "$LOGS/" 2>/dev/null; cp -f "$BV"/gen_cache.jsonl "$LOGS/" 2>/dev/null
    python3 scripts/sync_artifacts_hf.py put "$LOGS" 17_LOGS/p0 >/dev/null 2>&1; sleep 60; done ) &
SYNC=$!
fin() { python3 scripts/sync_artifacts_hf.py put "$PO" 11_EVALUATION/P0/paraprobe || say "PUT_FAILED para"
  python3 scripts/sync_artifacts_hf.py put "$BV" 11_EVALUATION/P0/bench_v3_drafts || say "PUT_FAILED bv3"
  cp -f /content/p0_ruler.log "$LOGS/"; python3 scripts/sync_artifacts_hf.py put "$LOGS" 17_LOGS/p0; kill $SYNC; }
fail() { say "P0_FAILED $*"; fin; exit 1; }
say "P0_START"
AD=/content/e1_adapters/e1-arm
[ -f "$AD/adapter_config.json" ] || fail "E1 adapter missing at $AD"
python3 - <<'PY' || fail "preflight"
from huggingface_hub import HfApi
api = HfApi()
print("P0_PREFLIGHT mistral", api.model_info("mistralai/Mistral-Small-3.2-24B-Instruct-2506").sha,
      "e1_ckpt", api.model_info("arcana-foundation/ckpt-arcana-qwen3_8b-cpt-probeeno_rp30-lora128-s42").sha)
for r in ("arcana-foundation/arcana-rag-index", "arcana-foundation/arcana-train-inputs", "arcana-foundation/arcana-eval-artifacts"):
    assert api.repo_info(r, repo_type="dataset").private, r
n = sum(1 for _ in open("/content/e1_data/probe_test.jsonl"))
print("P0_PREFLIGHT probe_test_lines", n)
PY
[ -f "$PO/paraphrases.jsonl" ] || python3 -m arcana.paraprobe para --cfg $CFG --data $DATA --out $PO || fail "para"
python3 -m arcana.paraprobe gen --cfg $CFG --data $DATA --adapter $AD --out $PO || fail "para gen"
python3 -m arcana.paraprobe judge --cfg $CFG --data $DATA --out $PO || fail "para judge"
python3 -m arcana.paraprobe stats --cfg $CFG --data $DATA --orig /content/e1b_out/judged --out $PO || fail "para stats"
python3 scripts/sync_artifacts_hf.py put "$PO" 11_EVALUATION/P0/paraprobe || say "PUT_FAILED para"
say "P0_PARA_DONE"
python3 - <<'PY' || fail "bv3 inputs"
from huggingface_hub import HfApi, hf_hub_download
api = HfApi()
for repo in ("arcana-foundation/arcana-rag-index", "arcana-foundation/arcana-train-inputs"):
    assert api.repo_info(repo, repo_type="dataset").private, repo
hf_hub_download("arcana-foundation/arcana-rag-index", "12_RAG/chunks.jsonl", repo_type="dataset", local_dir="/content/p0_src")
hf_hub_download("arcana-foundation/arcana-train-inputs", "02_INVENTORY/catalog.jsonl", repo_type="dataset", local_dir="/content/p0_src")
print("P0_BV3_INPUTS ok")
PY
# 2 h cap on the drafts (budget-guard 2026-12-28); gen_cache.jsonl lets a rerun resume
timeout 7200 python3 -m arcana.benchv3 generate --rag "$SRC/12_RAG/chunks.jsonl" --catalog "$SRC/02_INVENTORY/catalog.jsonl" \
  --out "$BV" --teacher $MISTRAL --test 1000 --dev 300 --heldout 0 || fail "bv3 generate (rc $?)"
# decontaminate drafts against every eval set (report; flagged ids listed, nothing deleted)
python3 - "$BV" <<'PY' || fail "bv3 decontam"
import glob, json, sys
from arcana import decontam
bv = sys.argv[1]
tmp = f"{bv}/_decontam_scratch.jsonl"  # outside the drafts_* glob (bug 2026-12-28: self-read loop)
with open(tmp, "w", encoding="utf-8") as f:
    for p in sorted(glob.glob(f"{bv}/drafts_*.jsonl")):
        if p == tmp:
            continue
        for i, l in enumerate(open(p, encoding="utf-8")):
            r = json.loads(l)
            t = " ".join(str(r.get(k, "")) for k in ("question", "gold", "answer", "options"))
            f.write(json.dumps({"id": r.get("id", f"{p}:{i}"), "text": t}, ensure_ascii=False) + "\n")
d = "/content/e1_data"
rep, removed = decontam.run([tmp], [f"{d}/arcana_bench_v2.jsonl", f"{d}/probe_dev.jsonl", f"{d}/probe_test.jsonl"],
                            embed=True, embed_remove=False)
json.dump({"totals": rep["totals"], "flagged": sorted(removed)}, open(f"{bv}/decontam_report.json", "w"), indent=1, default=list)
print("P0_BV3_DECONTAM", json.dumps(rep["totals"], default=list))
PY
say "P0_BV3_DONE"
say "P0_DONE"
fin
