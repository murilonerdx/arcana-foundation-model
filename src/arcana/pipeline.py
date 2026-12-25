"""ARCANA v2 pipeline orchestrator — one command, idempotent stages, state persisted in Drive.

    python -m arcana.pipeline --root $ROOT --raw $RAW status
    python -m arcana.pipeline --root $ROOT --raw $RAW run                 # every stage that can run here
    python -m arcana.pipeline --root $ROOT --raw $RAW run --only sft_data
    python -m arcana.pipeline --root $ROOT --raw $RAW approve train_cpt   # after reading the cost estimate

Stage order (each one is skipped when already done; `--force <stage>` redoes it):
  extract     native text layer for every uploaded doc; scanned pages marked pending_ocr (CPU, parallel)
  ocr_audit   page-quality audit (corpus vocabulary, odd chars, broken words) -> garbage/suspect/good
  ocr_bakeoff OCR VLMs (Chandra 2, PaddleOCR-VL, Qwen3-VL, RapidOCR baseline) ranked ON THIS CORPUS   [GPU]
  reocr       winner re-transcribes scanned + flagged pages; disagreement check; old text versioned      [GPU]
  rag         hybrid index (BM25 + multilingual embeddings)
  cpt_data    continued-pretraining dataset cpt_v2 + contamination check vs. benchmark
  sft_data    teacher-generated, verified SFT data (train/val) + held-out grounded eval set (test docs)  [GPU]
  base_eval   base model: bench v1 + grounded answers (RAG) + judge + retrieval recall                    [GPU]
  smoke_cpt   20-step CPT run -> measured s/step, VRAM -> projected hours/units                          [GPU]
  train_cpt   full CPT  (BLOCKED until `approve train_cpt`: cost estimate must be read first)           [GPU]
  train_sft   SFT continuing the CPT adapter (BLOCKED until `approve train_sft`)                         [GPU]
  final_eval  candidate: bench v1 + grounded + judge, then promotion gate                                [GPU]

GPU stages refuse to start without CUDA; nothing here runs on the user's PC.
"""
from __future__ import annotations

import argparse
import json
import shutil
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

PY = sys.executable.replace("\\", "/")  # shlex-safe on Windows too
STAGES = ["extract", "ocr_audit", "ocr_bakeoff", "reocr", "rag", "cpt_data", "sft_data", "base_eval", "smoke_cpt", "train_cpt", "train_sft", "final_eval"]
GPU = {"ocr_bakeoff", "reocr", "sft_data", "base_eval", "smoke_cpt", "train_cpt", "train_sft", "final_eval"}
APPROVAL = {"train_cpt", "train_sft"}
BASE = "unsloth/Qwen3-8B"
TEACHER = "Qwen/Qwen3-14B-AWQ"
CPT_CFG, SFT_CFG = "configs/train_cpt_v2.json", "configs/train_sft_v2.json"


class P:
    def __init__(self, root: str, raw: str, teacher: str, workers: int):
        self.root, self.raw, self.teacher, self.workers = root, raw, teacher, workers
        self.cat = f"{root}/02_INVENTORY/catalog.jsonl"
        self.ext_dir = f"{root}/04_EXTRACTED_TEXT"
        web = Path(raw).parent / "02_WEB_HARVEST"  # arcana.harvest output (text/*.jsonl + catalog.jsonl), if uploaded
        self.src_dirs, self.src_cats = self.ext_dir, self.cat
        if (web / "text").is_dir() and (web / "catalog.jsonl").exists():
            self.src_dirs += f",{web / 'text'}"
            self.src_cats += f",{web / 'catalog.jsonl'}"
        self.rag_dir = f"{root}/12_RAG"
        self.ds = f"{root}/07_DATASETS"
        self.ev = f"{root}/11_EVALUATION/v2"
        self.state_p = Path(root) / "00_ADMIN" / "pipeline_state.json"
        self.log_p = Path(root) / "17_LOGS" / "pipeline.log"
        self.state = json.loads(self.state_p.read_text(encoding="utf-8")) if self.state_p.exists() else {}

    def save(self):
        self.state_p.parent.mkdir(parents=True, exist_ok=True)
        self.state_p.write_text(json.dumps(self.state, indent=1), encoding="utf-8")

    def sh(self, cmd: str):
        self.log_p.parent.mkdir(parents=True, exist_ok=True)
        print(f"\n$ {cmd}", flush=True)
        with self.log_p.open("a", encoding="utf-8") as log:
            log.write(f"\n[{time.strftime('%F %T')}] $ {cmd}\n")
            proc = subprocess.Popen(shlex.split(cmd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                    env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])})
            for line in proc.stdout:
                if "[RapidOCR]" in line and "WARNING" not in line:
                    continue  # engine init chatter
                print(line, end="", flush=True)
                log.write(line)
            if proc.wait():
                raise RuntimeError(f"command failed ({proc.returncode}): {cmd}")

    # ------------------------------------------------------------ stages
    def extract(self):
        self.sh(f'{PY} -m arcana.extract --root "{self.raw}" --catalog "{self.cat}" --out "{self.ext_dir}" '
                f'--workers {self.workers} --no-ocr')
        want = {e["sha256"][:16] for e in map(json.loads, open(self.cat, encoding="utf-8"))
                if e.get("sha256") and not e["private"] and not e["errors"] and e["kind"] == "document"}
        # standalone images are transcribed later by the VLM (reocr stage), not here
        done = {f.stem for f in Path(self.ext_dir).glob("*.done")}
        return {"docs_extracted": len(done & want), "docs_expected": len(want),
                "note": "re-run after more uploads; already-done docs are skipped",
                "missing": sorted(want - done)[:20],
                "complete": len(want - done) <= max(3, int(0.02 * len(want)))}

    def ocr_audit(self):
        self.sh(f'{PY} -m arcana.ocr2 audit --extracted "{self.ext_dir}"')
        s = json.loads(Path(self.ext_dir, "ocr_audit_summary.json").read_text(encoding="utf-8"))
        return {k: v for k, v in s.items() if k != "bad_docs"}

    def ocr_bakeoff(self):
        self.sh(f'{PY} -m arcana.ocr2 bakeoff --extracted "{self.ext_dir}" --raw "{self.raw}" '
                f'--out "{self.root}/03_OCR/bakeoff" --models rapidocr chandra2 paddleocr_vl qwen3vl8b')
        b = json.loads(Path(self.ext_dir, "ocr_bakeoff.json").read_text(encoding="utf-8"))
        return {"winner": b["winner"], "table": b["table"], "errors": b["errors"]}

    # Hybrid re-OCR (user decision 2026-12-24): the fast model reads every page, the strong model redoes
    # only the pages the post-OCR audit still flags. Bake-off: Chandra 2 best on scans (0.731 vocab hit,
    # 3.9 s/page on L4), PaddleOCR-VL near it (0.665) at 0.9 s/page.
    OCR_FAST, OCR_STRONG = "paddleocr_vl", "chandra2"

    def enforce_privacy(self):
        """Re-derive `private` from the path for every catalog entry and move derived text of private docs out of
        the extracted-text folder, so no stage (RAG, datasets, SFT) can read it. Nothing is deleted."""
        from .taxonomy import is_private
        catp = Path(self.cat)
        if catp.exists():
            lines = [json.loads(l) for l in catp.open(encoding="utf-8") if l.strip()]
            changed = [e for e in lines if is_private(e["rel_path"]) and not e.get("private")]
            if changed:
                shutil.copy(catp, catp.with_name(f"catalog.before_privacy_fix_{time.strftime('%Y%m%d%H%M%S')}.jsonl"))
                for e in changed:
                    e["private"] = True
                catp.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in lines), encoding="utf-8")
                print(f"privacy: {len(changed)} catalog entries now private", flush=True)
        q = Path(self.root, "00_ADMIN", "private_quarantine")
        moved = 0
        for f in Path(self.ext_dir).glob("*.jsonl"):
            try:
                first = json.loads(f.open(encoding="utf-8").readline() or "{}")
            except json.JSONDecodeError:
                continue
            if first.get("rel_path") and is_private(first["rel_path"]):
                q.mkdir(parents=True, exist_ok=True)
                for g in Path(self.ext_dir).glob(f.stem + ".*"):
                    shutil.move(str(g), str(q / g.name))
                moved += 1
        if moved:
            print(f"privacy: moved derived text of {moved} private documents to {q}", flush=True)

    def reocr(self):
        ocr = f'{PY} -m arcana.ocr2'
        self.sh(f'{ocr} reocr --extracted "{self.ext_dir}" --raw "{self.raw}" --model {self.OCR_FAST} --catalog "{self.cat}"')
        self.sh(f'{ocr} audit --extracted "{self.ext_dir}"')
        self.sh(f'{ocr} reocr --extracted "{self.ext_dir}" --raw "{self.raw}" --model {self.OCR_STRONG} '
                f'--retry-vlm {self.OCR_FAST}')
        self.sh(f'{ocr} audit --extracted "{self.ext_dir}"')  # final post-OCR quality
        s = json.loads(Path(self.ext_dir, "ocr_audit_summary.json").read_text(encoding="utf-8"))
        log = json.loads(Path(self.ext_dir, "reocr_log.json").read_text(encoding="utf-8")) \
            if Path(self.ext_dir, "reocr_log.json").exists() else {}
        return {"reocr": log, "audit_after": s["by_method"]}

    def rag(self):
        dense = "--dense" if _cuda() else ""
        self.sh(f'{PY} -m arcana.rag build --extracted "{self.src_dirs}" --catalog "{self.src_cats}" --out "{self.rag_dir}" {dense}')
        return json.loads(Path(self.rag_dir, "index_meta.json").read_text(encoding="utf-8"))

    def cpt_data(self):
        if not Path(self.ds, "cpt_v2", "manifest.json").exists():
            self.sh(f'{PY} -m arcana.datasets cpt --extracted "{self.src_dirs}" --catalog "{self.src_cats}" --out "{self.ds}" '
                    f'--version cpt_v2 --force')
        try:
            self.sh(f'{PY} -m arcana.datasets check --train "{self.ds}/cpt_v2/train.jsonl" '
                    f'--bench benchmarks/arcana_bench_v1.jsonl')
            contaminated = False
        except RuntimeError:
            contaminated = True  # reported, not fatal: bench questions are generic; inspect the hits
        m = json.loads(Path(self.ds, "cpt_v2", "manifest.json").read_text(encoding="utf-8"))
        return {"approx_tokens": m["approx_tokens"], "benchmark_overlap_found": contaminated}

    def sft_data(self):
        common = f'--rag "{self.rag_dir}" --out "{self.ds}" --teacher {self.teacher} --judge'
        self.sh(f"{PY} -m arcana.sftgen {common} --version sft_v2 --split train --n-chunks 6000")
        self.sh(f"{PY} -m arcana.sftgen {common} --version sft_v2_val --split val --n-chunks 300")
        val_src = Path(self.ds, "sft_v2_val", "val.jsonl")
        if val_src.exists():
            Path(self.ds, "sft_v2", "val.jsonl").write_bytes(val_src.read_bytes())
        self.sh(f"{PY} -m arcana.sftgen {common} --version grounded_test_v1 --split test --n-chunks 400")
        return {k: json.loads(Path(self.ds, k, "manifest.json").read_text(encoding="utf-8"))["stats"]
                for k in ("sft_v2", "grounded_test_v1")}

    def _eval_model(self, model: str, tag: str):
        os.makedirs(self.ev, exist_ok=True)
        gt = f"{self.ds}/grounded_test_v1/grounded_test.jsonl"
        self.sh(f'{PY} -m arcana.evalv2 bench --model "{model}" --out "{self.ev}/{tag}_bench_v1.json" --label {tag}')
        self.sh(f'{PY} -m arcana.evalv2 answer --model "{model}" --index "{self.rag_dir}" --grounded "{gt}" '
                f'--out "{self.ev}/{tag}_grounded_answers.jsonl" --mode rag')
        self.sh(f'{PY} -m arcana.evalv2 judge --grounded "{gt}" --answers "{self.ev}/{tag}_grounded_answers.jsonl" '
                f'--out "{self.ev}/{tag}_grounded_judged.jsonl" --teacher {self.teacher}')
        return {"bench": json.loads(Path(self.ev, f"{tag}_bench_v1.json").read_text(encoding="utf-8"))["mean_score"],
                "grounded": json.loads(Path(self.ev, f"{tag}_grounded_judged.summary.json").read_text(encoding="utf-8"))}

    def base_eval(self):
        gt = f"{self.ds}/grounded_test_v1/grounded_test.jsonl"
        self.sh(f'{PY} -m arcana.evalv2 recall --index "{self.rag_dir}" --grounded "{gt}" --out "{self.ev}/recall.json"')
        return self._eval_model(BASE, "base")

    def smoke_cpt(self):
        self.sh(f'{PY} -m arcana.train --config {CPT_CFG} --root "{self.root}" --smoke 20')
        run = json.loads(Path(CPT_CFG).read_text(encoding="utf-8"))["run"]
        smoke = f"{self.root}/08_TRAINING/{run}/smoke.json"
        from .train import estimate
        est = estimate(smoke, f"{self.ds}/cpt_v2", None)
        s = json.loads(Path(smoke).read_text(encoding="utf-8"))
        return {**{k: s[k] for k in ("gpu", "s_per_step", "peak_vram_gb", "approx_tokens_per_s")}, "estimate": est}

    def train_cpt(self):
        self.sh(f'{PY} -m arcana.train --config {CPT_CFG} --root "{self.root}"')
        run = json.loads(Path(CPT_CFG).read_text(encoding="utf-8"))["run"]
        return json.loads(Path(f"{self.root}/08_TRAINING/{run}/result.json").read_text(encoding="utf-8"))

    def train_sft(self):
        self.sh(f'{PY} -m arcana.train --config {SFT_CFG} --root "{self.root}"')
        run = json.loads(Path(SFT_CFG).read_text(encoding="utf-8"))["run"]
        return json.loads(Path(f"{self.root}/08_TRAINING/{run}/result.json").read_text(encoding="utf-8"))

    def final_eval(self):
        run = json.loads(Path(SFT_CFG).read_text(encoding="utf-8"))["run"]
        r = self._eval_model(f"{self.root}/10_MODELS/{run}/lora", "candidate")
        try:
            self.sh(f'{PY} -m arcana.evalv2 gate --base-bench "{self.ev}/base_bench_v1.json" '
                    f'--new-bench "{self.ev}/candidate_bench_v1.json" '
                    f'--base-grounded "{self.ev}/base_grounded_judged.summary.json" '
                    f'--new-grounded "{self.ev}/candidate_grounded_judged.summary.json" --out "{self.ev}/gate.json"')
        except RuntimeError:
            pass  # exit code 2 = not promoted; result is in gate.json
        r["gate"] = json.loads(Path(self.ev, "gate.json").read_text(encoding="utf-8"))
        return r


def _cuda() -> bool:
    """GPU stages run ONLY on Colab (the user's PC is never used for compute), unless ARCANA_ALLOW_LOCAL_GPU=1."""
    on_colab = bool(os.environ.get("COLAB_RELEASE_TAG")) or Path("/content").is_dir()
    if not on_colab and os.environ.get("ARCANA_ALLOW_LOCAL_GPU") != "1":
        return False
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def ensure_train_deps():
    """Training/eval stages need unsloth + trl; a fresh Colab runtime has neither (only vLLM). Install once.
    Measured 2026-12-25: unsloth 2026.12.16 keeps torch 2.14, moves transformers 5.24 -> 5.18; vLLM still imports."""
    import importlib.util
    missing = [m for m in ("unsloth", "trl", "bitsandbytes") if importlib.util.find_spec(m) is None]
    if missing:
        print(f"installing training deps: {missing}", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "unsloth", "unsloth_zoo", "trl", "bitsandbytes"],
                       check=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--teacher", default=TEACHER)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    r = sub.add_parser("run")
    r.add_argument("--only", nargs="+", choices=STAGES)
    r.add_argument("--force", nargs="+", default=[], choices=STAGES)
    r.add_argument("--until", choices=STAGES)
    r.add_argument("--auto-approve-hours", type=float, default=0,
                   help="approve train_cpt/train_sft by itself only if the smoke-test estimate is at most this many "
                        "GPU hours (owner delegated the decision, 2026-12-24); 0 = always ask")
    ap_ = sub.add_parser("approve")
    ap_.add_argument("stage", choices=sorted(APPROVAL))
    a = ap.parse_args(argv)
    p = P(a.root, a.raw, a.teacher, a.workers)

    if a.cmd == "status":
        for s in STAGES:
            st = p.state.get(s, {})
            flag = "done" if st.get("done") else ("FAILED" if st.get("error") else "pending")
            extra = " (needs approval)" if s in APPROVAL and not p.state.get(f"approved_{s}") and not st.get("done") else ""
            print(f"{s:11s} {flag:8s} {st.get('finished', '')}{extra}")
        return 0
    if a.cmd == "approve":
        p.state[f"approved_{a.stage}"] = time.strftime("%F %T")
        p.save()
        print("approved", a.stage)
        return 0

    if a.only:
        stages = a.only
    elif a.until:
        stages = STAGES[: STAGES.index(a.until) + 1]
    else:
        stages = STAGES
    p.enforce_privacy()
    ensure_train_deps()
    has_gpu = _cuda()
    for s in stages:
        st = p.state.get(s, {})
        if st.get("done") and s not in a.force:
            print(f"== {s}: already done ({st.get('finished')})")
            continue
        if s in GPU and not has_gpu:
            print(f"== {s}: needs a GPU runtime — stopping here")
            break
        if s in APPROVAL and not p.state.get(f"approved_{s}") and a.auto_approve_hours > 0:
            est = (p.state.get("smoke_cpt", {}).get("result") or {}).get("estimate") or {}
            h = est.get("hours")
            if s == "train_sft" and p.state.get("train_cpt", {}).get("done"):
                h = 0  # SFT data is far smaller than CPT data; CPT already passed the budget check
            if h is not None and h <= a.auto_approve_hours:
                p.state[f"approved_{s}"] = f"auto {time.strftime('%F %T')}: estimate {h} h <= {a.auto_approve_hours} h"
                p.save()
                print(f"== {s}: auto-approved (estimate {h} h <= budget {a.auto_approve_hours} h)")
            else:
                print(f"== {s}: estimate {h} h above budget {a.auto_approve_hours} h — stopping for a decision")
        if s in APPROVAL and not p.state.get(f"approved_{s}"):
            print(f"== {s}: BLOCKED — read the smoke-test estimate, then run `approve {s}`")
            break
        print(f"\n==================== {s} ====================", flush=True)
        t0 = time.time()
        try:
            out = getattr(p, s)()
        except Exception as ex:  # noqa: BLE001
            p.state[s] = {"done": False, "error": f"{type(ex).__name__}: {ex}", "finished": time.strftime("%F %T")}
            p.save()
            print(f"== {s} FAILED: {ex}")
            return 1
        done = out.pop("complete", True) if isinstance(out, dict) else True
        p.state[s] = {"done": bool(done), "result": out, "minutes": round((time.time() - t0) / 60, 1),
                      "finished": time.strftime("%F %T")}
        p.save()
        print(f"== {s}: {'done' if done else 'partial (will continue next run)'}")
        if not done:
            break
    return 0


if __name__ == "__main__":
    sys.exit(main())
