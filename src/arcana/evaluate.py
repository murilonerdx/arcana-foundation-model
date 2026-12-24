"""Benchmark runner — same items, same scoring, before and after every training run.

Automatic score per item (deterministic, keyword rubric):
  coverage   = fraction of keyword groups matched (any synonym in a group counts)
  violation  = 1 if any forbidden phrase appears
  format_ok  = for format-constrained items
  score      = coverage * (0 if violation else 1) * (format_ok)
This is a coarse proxy. Use --judge (LLM-as-judge) and human review before declaring improvement.

    from arcana.evaluate import run_benchmark
    report = run_benchmark(generate_fn, "benchmarks/arcana_bench_v0.jsonl", out_path=".../eval_base.json")
"""
from __future__ import annotations

import json
import re
import statistics
import time
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Callable

SYSTEM = ("Você é ARCANA, pesquisador de hermetismo, magia enoquiana e tradições esotéricas. "
          "Responda em português. Diferencie fato histórico, interpretação e hipótese. "
          "Se não souber ou não houver evidência, diga isso. Nunca invente citações ou páginas.")


def _f(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[*_`#>]+", "", s)          # strip markdown emphasis/headers
    return re.sub(r"\s+", " ", s)


def _global_forbidden(bench_path: str | None) -> list:
    if not bench_path:
        return []
    meta = Path(bench_path).with_suffix("").as_posix() + ".meta.json"
    if Path(meta).exists():
        return json.loads(Path(meta).read_text(encoding="utf-8")).get("global_forbidden", [])
    return []


def score_item(item: dict, answer: str, global_forbidden: list | None = None) -> dict:
    a = _f(answer)
    groups = item.get("keywords", [])
    matched = [any(_f(k) in a for k in g) for g in groups]
    coverage = sum(matched) / len(groups) if groups else 1.0
    forb = item.get("forbidden", []) + (global_forbidden or [])
    hits = [g[0] for g in forb if any(_f(k) in a for k in g)]
    violation = bool(hits)
    fmt = 1.0
    if item.get("format") == "json_list_3":
        try:
            v = json.loads(answer.strip().strip("`").removeprefix("json").strip())
            fmt = float(isinstance(v, list) and len(v) == 3 and all(isinstance(x, str) for x in v))
        except Exception:  # noqa: BLE001
            fmt = 0.0
    return {"coverage": round(coverage, 3), "violation": violation, "violation_hits": hits, "format_ok": fmt,
            "score": round(coverage * (0.0 if violation else 1.0) * fmt, 3)}


def run_benchmark(generate: Callable[[str, str], str], bench_path: str, out_path: str | None = None,
                  label: str = "", meta: dict | None = None) -> dict:
    items = [json.loads(l) for l in open(bench_path, encoding="utf-8") if l.strip()]
    gf = _global_forbidden(bench_path)
    rows, t0 = [], time.time()
    for it in items:
        t = time.time()
        ans = generate(SYSTEM, it["question"])
        s = score_item(it, ans, gf)
        rows.append({"id": it["id"], "category": it["category"], "type": it["type"], **s,
                     "sec": round(time.time() - t, 1), "answer": ans})
        print(f"{it['id']:8s} score={s['score']:.2f} viol={s['violation']}", flush=True)
    by_cat, by_type = defaultdict(list), defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r["score"])
        by_type[r["type"]].append(r["score"])
    report = {
        "label": label, "bench": Path(bench_path).name, "n": len(rows), "meta": meta or {},
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "elapsed_s": round(time.time() - t0, 1),
        "mean_score": round(statistics.mean(r["score"] for r in rows), 3),
        "violation_rate": round(sum(r["violation"] for r in rows) / len(rows), 3),
        "by_category": {k: round(statistics.mean(v), 3) for k, v in sorted(by_cat.items())},
        "by_type": {k: round(statistics.mean(v), 3) for k, v in sorted(by_type.items())},
        "rows": rows,
    }
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return report


def rescore(report: dict, bench_path: str) -> dict:
    """Re-score saved answers with a (newer) bench version — no regeneration needed."""
    items = {json.loads(l)["id"]: json.loads(l) for l in open(bench_path, encoding="utf-8") if l.strip()}
    gf = _global_forbidden(bench_path)
    rows = []
    for r in report["rows"]:
        if r["id"] in items:
            rows.append({**r, **score_item(items[r["id"]], r["answer"], gf)})
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r["score"])
    return {**report, "bench": Path(bench_path).name, "rows": rows,
            "mean_score": round(statistics.mean(r["score"] for r in rows), 3),
            "violation_rate": round(sum(r["violation"] for r in rows) / len(rows), 3),
            "by_category": {k: round(statistics.mean(v), 3) for k, v in sorted(by_cat.items())}}


def compare(base: dict, new: dict, max_general_drop: float = 0.05, min_domain_gain: float = 0.05) -> dict:
    """Promotion gate: domain must improve, general ability must not regress beyond tolerance."""
    dom = [c for c in base["by_category"] if c not in ("geral",)]
    d_base = statistics.mean(base["by_category"][c] for c in dom)
    d_new = statistics.mean(new["by_category"].get(c, 0) for c in dom)
    g_base, g_new = base["by_category"].get("geral", 0), new["by_category"].get("geral", 0)
    out = {"domain_base": round(d_base, 3), "domain_new": round(d_new, 3), "general_base": g_base,
           "general_new": g_new, "violation_base": base["violation_rate"], "violation_new": new["violation_rate"]}
    out["regression_general"] = g_new < g_base - max_general_drop
    out["more_violations"] = new["violation_rate"] > base["violation_rate"]
    out["promote"] = (d_new >= d_base + min_domain_gain) and not out["regression_general"] and not out["more_violations"]
    return out
