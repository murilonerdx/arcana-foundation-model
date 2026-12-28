#!/usr/bin/env bash
# E0-post - CPU-only analysis of the finished E0 outputs (decision 2026-12-28T09:54Z, results/decisions.jsonl).
# CPU runtime, no Drive: reads 11_EVALUATION/E0 from the private HF dataset, writes 11_EVALUATION/E0_post (new name).
# Commits only numbers (e0_report.json + e0_post_summary.json) to git with GH_TOKEN; no question/answer text.
# Markers: E0_POST_DONE (auto-off) / E0_POST_FAILED.
set -uo pipefail
cd /content/arcana
export PYTHONPATH=/content/arcana/src:${PYTHONPATH:-}
CFG=configs/runs/arcana-qwen3_8b-e0-evalonly-r10-s42.json
HFA=/content/hfa; DATA=/content/e0_data; OUT=/content/e0_post
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
fail() { say "E0_POST_FAILED $*"; exit 1; }
( sleep 3600; echo "E0_POST_HARD_STOP"; pkill -f "arcana.e0_post" ) &
mkdir -p "$DATA" "$OUT"
say "E0_POST_START"
python3 scripts/sync_artifacts_hf.py pull "$HFA" 07_DATASETS/probe_eno_v1 11_EVALUATION/audit_r10_phase2 \
  11_EVALUATION/E0 || fail "pull"
cp "$HFA/07_DATASETS/probe_eno_v1/probe_dev.jsonl" "$HFA/07_DATASETS/probe_eno_v1/probe_test.jsonl" \
   "$HFA/11_EVALUATION/audit_r10_phase2/contaminated_ids.json" benchmarks/arcana_bench_v2.jsonl "$DATA/" || fail "inputs"
python3 -m arcana.e0_post --cfg $CFG --data "$DATA" --e0 "$HFA/11_EVALUATION/E0" --out "$OUT" || fail "analysis"
cp /content/e0_post.log "$OUT/" 2>/dev/null
python3 scripts/sync_artifacts_hf.py put "$OUT" 11_EVALUATION/E0_post || fail "put"
mkdir -p results/reports
cp "$HFA/11_EVALUATION/E0/e0_report.json" results/reports/E0_report.json
cp "$OUT/e0_post_summary.json" results/reports/E0_post_summary.json
python3 - <<'PY' || fail "summary has text fields"
import json
s = json.load(open("results/reports/E0_post_summary.json"))
assert "failures" not in s["calibration"] and "regressions" not in s["bench_regressions"]
PY
if [ -n "${GH_TOKEN:-}" ]; then
  git config user.email "arcana-bot@users.noreply.github.com"; git config user.name "arcana-colab"
  git add results/reports/E0_report.json results/reports/E0_post_summary.json
  git commit -qm "results(e0): E0 report and E0-post summary (numbers only)" || true
  url="https://x-access-token:${GH_TOKEN}@github.com/murilonerdx/arcana-foundation-model.git"
  git pull -q --rebase "$url" main 2>&1 | sed "s/$GH_TOKEN/***/g"
  git push -q "$url" HEAD:main 2>&1 | sed "s/$GH_TOKEN/***/g" && say "GitHub: pushed"
fi
say "E0_POST_DONE"
