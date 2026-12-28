"""Closed-book probe: pick the checkpoint by QA accuracy on trained facts, then gate base vs best (Colab GPU).

Why: rounds 1-9 picked the adapter with the lowest eval_loss on UNSEEN documents, which selects the model that
memorised least, and never measured recall of the facts we trained on. Here the probe questions are paraphrased Q&A
pairs held out by arcana.augcpt2 --probe (one per source chunk; the fact itself is trained through the other
renderings). Rule 4: select on the dev probe, gate on the test probe.

    python -m arcana.probe run --base Qwen/Qwen3-8B --ckpt-dir /content/ckpt/<run> \
        --dev $DS/probe_eno_v1/probe_dev.jsonl --test $DS/probe_eno_v1/probe_test.jsonl \
        --bench benchmarks/arcana_bench_v2.jsonl --out /content/eval_probe --min-gain 0.15

One vLLM engine serves the base model and every checkpoint as a LoRA adapter (greedy decoding, same system prompt as
the bench). Output: per-model answer files with per-item scores, selection.json, gate.json and the marker line
PROBE_GATE PASS|FAIL. The gate is fixed before training: the best checkpoint must beat the base on the TEST probe by
>= --min-gain with the paired-bootstrap 95% CI lower bound > 0, and must not regress on bench v2 (CI lower bound of
the bench v2 difference > -0.10 and mean difference > -0.05).
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
import time
import traceback
from pathlib import Path

from .benchv3 import score_v3
from .evaluate import SYSTEM, _global_forbidden, score_item
from .stats import paired, summarize


def read_jsonl(p) -> list[dict]:
    return [json.loads(ln) for ln in Path(p).open(encoding="utf-8") if ln.strip()]


def checkpoints(ckpt_dir: str) -> list[str]:
    """LoRA checkpoints (folders with adapter_config.json), oldest first; lora_last appended when present."""
    found = [d for d in glob.glob(f"{ckpt_dir}/checkpoint-*")
             if d.rsplit("-", 1)[1].isdigit() and Path(d, "adapter_config.json").exists()]
    found.sort(key=lambda d: int(d.rsplit("-", 1)[1]))
    last = Path(ckpt_dir, "lora_last")
    if (last / "adapter_config.json").exists():
        found.append(str(last))
    return found


def score_probe(items: list[dict], answers: list[str]) -> list[dict]:
    rows = []
    for it, ans in zip(items, answers):
        s = score_v3(it, ans)
        rows.append({"id": it["id"], "category": it.get("category", ""), "type": it.get("type", "knowledge"),
                     "score": s["score"], "violation": s["violation"], "answer": ans})
    return rows


def score_bench(items: list[dict], answers: list[str], bench_path: str) -> list[dict]:
    gf = _global_forbidden(bench_path)
    rows = []
    for it, ans in zip(items, answers):
        s = score_item(it, ans, gf)
        rows.append({"id": it["id"], "category": it["category"], "type": it["type"], "score": s["score"],
                     "violation": s["violation"], "answer": ans})
    return rows


class Engine:
    def __init__(self, base: str, max_lora_rank: int, max_new: int):
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest

        self.LoRARequest = LoRARequest
        kw = {"model": base, "max_model_len": 4096, "enable_prefix_caching": True, "enable_lora": True,
              "max_lora_rank": max_lora_rank, "max_loras": 1}
        try:
            self.llm = LLM(gpu_memory_utilization=0.85, **kw)
        except Exception:  # noqa: BLE001 - CUDA-graph capture with LoRA can fail (memory): retry eager, smaller pool
            traceback.print_exc()
            print("PROBE_ENGINE_RETRY enforce_eager=True gpu_memory_utilization=0.75", flush=True)
            self.llm = LLM(gpu_memory_utilization=0.75, enforce_eager=True, **kw)
        self.tok = self.llm.get_tokenizer()
        self.sp = SamplingParams(temperature=0.0, max_tokens=max_new)
        self.n = 0

    def answer(self, questions: list[str], adapter: str | None) -> list[str]:
        prompts = [self.tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}],
                                                tokenize=False, add_generation_prompt=True, enable_thinking=False)
                   for q in questions]
        req = None
        if adapter:
            self.n += 1
            req = self.LoRARequest(f"a{self.n}", self.n, adapter)
        outs = self.llm.generate(prompts, self.sp, lora_request=req, use_tqdm=True)
        return [re.sub(r"<think>.*?</think>|^.*?</think>", "", o.outputs[0].text, flags=re.DOTALL).strip() for o in outs]


def save(out: Path, name: str, rows: list[dict], meta: dict) -> dict:
    summ = summarize(rows, label=name)
    summ.pop("_dist", None)
    (out / f"{name}.json").write_text(json.dumps({"label": name, "meta": meta, "summary": summ, "rows": rows},
                                                 ensure_ascii=False, indent=1), encoding="utf-8")
    return summ


def gate_decision(probe_cmp: dict, bench_cmp: dict | None, min_gain: float) -> dict:
    gain, lo = probe_cmp["mean_diff"], probe_cmp["ci95"][0]
    reasons = []
    if gain < min_gain:
        reasons.append(f"probe gain {gain:.3f} < {min_gain}")
    if lo <= 0:
        reasons.append(f"probe CI lower bound {lo:.3f} <= 0")
    if bench_cmp is not None:
        if bench_cmp["ci95"][0] <= -0.10:
            reasons.append(f"bench v2 CI lower bound {bench_cmp['ci95'][0]:.3f} <= -0.10 (regression)")
        if bench_cmp["mean_diff"] <= -0.05:
            reasons.append(f"bench v2 mean diff {bench_cmp['mean_diff']:.3f} <= -0.05 (regression)")
    return {"verdict": "PASS" if not reasons else "FAIL", "reasons": reasons, "min_gain": min_gain}


def cmd_run(a) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev, test = read_jsonl(a.dev), read_jsonl(a.test)
    cks = checkpoints(a.ckpt_dir)
    if not cks:
        print(f"PROBE_FAIL no LoRA checkpoints under {a.ckpt_dir}", flush=True)
        return 2
    eng = Engine(a.base, a.max_lora_rank, a.max_new)
    t0 = time.time()

    # 1. selection on the dev probe (base included, so the gain over the untrained model is visible)
    sel = {}
    base_dev = score_probe(dev, eng.answer([i["question"] for i in dev], None))
    sel["base"] = save(out, "dev_base", base_dev, {"model": a.base})["mean_score"]
    print(f"PROBE_DEV base mean={sel['base']:.3f}", flush=True)
    for ck in cks:
        name = Path(ck).name
        try:
            rows = score_probe(dev, eng.answer([i["question"] for i in dev], ck))
        except Exception:  # noqa: BLE001 - one bad adapter must not lose the others
            traceback.print_exc()
            print(f"PROBE_DEV_ADAPTER_FAILED {name}", flush=True)
            continue
        sel[name] = save(out, f"dev_{name}", rows, {"model": a.base, "adapter": ck})["mean_score"]
        print(f"PROBE_DEV {name} mean={sel[name]:.3f} (base {sel['base']:.3f})", flush=True)
    if len(sel) == 1:
        print("PROBE_FAIL every adapter failed to load", flush=True)
        return 3
    best_name = max((k for k in sel if k != "base"), key=lambda k: sel[k])
    best = next(ck for ck in cks if Path(ck).name == best_name)
    selection = {"dev_means": sel, "best": best_name, "best_path": best, "selected_on": "dev probe"}
    (out / "selection.json").write_text(json.dumps(selection, indent=1), encoding="utf-8")
    print(f"PROBE_SELECTED {best_name} dev={sel[best_name]:.3f}", flush=True)

    # 2. gate on the test probe + bench v2 regression, base vs best
    tq = [i["question"] for i in test]
    rb = score_probe(test, eng.answer(tq, None))
    rc = score_probe(test, eng.answer(tq, best))
    save(out, "test_base", rb, {"model": a.base})
    save(out, "test_best", rc, {"model": a.base, "adapter": best})
    probe_cmp = paired(rb, rc, label_a="base", label_b=best_name)
    bench_cmp = None
    if a.bench:
        bench = read_jsonl(a.bench)
        bq = [i["question"] for i in bench]
        bb = score_bench(bench, eng.answer(bq, None), a.bench)
        bc = score_bench(bench, eng.answer(bq, best), a.bench)
        save(out, "bench_v2_base", bb, {"model": a.base})
        save(out, "bench_v2_best", bc, {"model": a.base, "adapter": best})
        bench_cmp = paired(bb, bc, label_a="base", label_b=best_name)
    dec = gate_decision(probe_cmp, bench_cmp, a.min_gain)
    gate = {"decision": dec, "probe_test": probe_cmp, "bench_v2": bench_cmp, "selection": selection,
            "n_dev": len(dev), "n_test": len(test), "seconds": round(time.time() - t0, 1)}
    (out / "gate.json").write_text(json.dumps(gate, indent=1, ensure_ascii=False), encoding="utf-8")
    bench_txt = f" bench_v2_diff={bench_cmp['mean_diff']:+.3f}" if bench_cmp else ""
    print(f"PROBE_GATE {dec['verdict']} probe_gain={probe_cmp['mean_diff']:+.3f} "
          f"ci95=[{probe_cmp['ci95'][0]:+.3f},{probe_cmp['ci95'][1]:+.3f}]{bench_txt} reasons={dec['reasons']}",
          flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="select the checkpoint on the dev probe, then gate base vs best")
    r.add_argument("--base", default="Qwen/Qwen3-8B")
    r.add_argument("--ckpt-dir", required=True)
    r.add_argument("--dev", required=True)
    r.add_argument("--test", required=True)
    r.add_argument("--bench", default="", help="bench v2 jsonl for the regression check")
    r.add_argument("--out", required=True)
    r.add_argument("--min-gain", type=float, default=0.15, help="fixed before training [policy]")
    r.add_argument("--max-lora-rank", type=int, default=128)
    r.add_argument("--max-new", type=int, default=400)
    a = ap.parse_args(argv)
    return cmd_run(a)


if __name__ == "__main__":
    sys.exit(main())
