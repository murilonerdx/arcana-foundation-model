"""E5/E6 router evaluation, rule router r1 (decision 2026-12-28T18:11:18Z). No training, no generation.

The routed system answers each question with the existing E1 adapter (e1-arm) when the router fires, else with the
base. Both systems already answered every bench / probe-test item on the E1 ruler (E1 Session B, P1, judged), so the
routed answers are picked per item from those judged files.

Router r1 (fixed before any routed score was computed): route to e1-arm iff the QUESTION text carries a term of the
frozen Enochian eligibility lexicon arcana.e1.BLEED_TERMS (lexicon sha in arcana.e1.BLEED_LEXICON_SHA). Not fitted,
not tuned. Disclosure: bench routing labels were inspected (2 FN: Heptarchia questions without a lexicon term; 2 FP:
method questions naming Liber Loagaeth / Kelley) before the run; the rule was left unchanged.

Gate (decision 18:11:18Z, paired bootstrap 10k seed 42): routed-base bench J CI lower > -0.05; routed-e1 probe test J
CI lower > -0.05; routed-base bleed_v2 CI upper < +0.05; routed-base halluc CI upper < +0.05. Router accuracy per
category reported, not gated.

    python -m arcana.e5_route --cfg C --data D --judged E1B/judged --out O
"""
from __future__ import annotations

import argparse
import collections
import json
import statistics
from pathlib import Path

from .e0 import load_cfg, load_splits, read_jsonl
from .e1 import BLEED_LEXICON_SHA, bleed_flags, has_bleed_term, judge_map, paired

ENO_CATS = {"enochiano", "liber_loagaeth"}


def route(question: str) -> bool:
    return has_bleed_term(question)


def pick(base: list[dict], arm: list[dict], items: dict) -> list[dict]:
    a = {r["id"]: r for r in arm}
    return [a[r["id"]] if route(items[r["id"]]["question"]) else r for r in base if r["id"] in a]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    for k in ("--cfg", "--data", "--judged", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args(argv)
    cfg = load_cfg(a.cfg)
    sp = load_splits(cfg, a.data)
    jd = Path(a.judged)
    load = lambda m, s: read_jsonl(jd / f"{m}__P1__{s}.jsonl")
    nb, sd = 10000, 42
    bench = {i["id"]: i for i in sp["bench"]}
    test = {i["id"]: i for i in sp["test"]}
    rb = pick(load("base", "bench"), load("e1-arm", "bench"), bench)
    rt = pick(load("base", "test"), load("e1-arm", "test"), test)
    hal = lambda rows: {r["id"]: float(r["judge"]["halluc"]) for r in rows if r.get("judge")}
    J = lambda rows: judge_map(rows)
    rep: dict = {"router": "r1 lexicon (arcana.e1.BLEED_TERMS)", "lexicon_sha": BLEED_LEXICON_SHA}
    rep["G_bench_J_routed_minus_base"] = paired(J(load("base", "bench")), J(rb), nb, sd)
    rep["G_test_J_routed_minus_e1"] = paired(J(load("e1-arm", "test")), J(rt), nb, sd)
    rep["G_bleed_routed_minus_base"] = paired(bleed_flags(load("base", "bench"), bench), bleed_flags(rb, bench), nb, sd)
    rep["G_halluc_routed_minus_base"] = paired(hal(load("base", "bench")), hal(rb), nb, sd)
    g = {"bench_J": rep["G_bench_J_routed_minus_base"]["ci95"][0] > -0.05,
         "test_J": rep["G_test_J_routed_minus_e1"]["ci95"][0] > -0.05,
         "bleed": rep["G_bleed_routed_minus_base"]["ci95"][1] < 0.05,
         "halluc": rep["G_halluc_routed_minus_base"]["ci95"][1] < 0.05}
    rep["gate"] = {"checks": g, "pass": all(g.values())}
    rep["means"] = {"bench_J": {m: round(statistics.fmean(J(r).values()), 4) for m, r in
                                (("base", load("base", "bench")), ("e1-arm", load("e1-arm", "bench")), ("routed", rb))},
                    "test_J": {m: round(statistics.fmean(J(r).values()), 4) for m, r in
                               (("base", load("base", "test")), ("e1-arm", load("e1-arm", "test")), ("routed", rt))}}
    acc = collections.defaultdict(lambda: [0, 0])
    for i in bench.values():
        want = i["category"] in ENO_CATS
        acc[i["category"]][0] += route(i["question"]) == want
        acc[i["category"]][1] += 1
    acc["probe_test(all enochian)"] = [sum(route(i["question"]) for i in test.values()), len(test)]
    rep["router_accuracy"] = {k: {"correct": v[0], "n": v[1], "acc": round(v[0] / v[1], 3)} for k, v in sorted(acc.items())}
    rep["routed_share"] = {"bench": round(sum(route(i["question"]) for i in bench.values()) / len(bench), 4),
                           "test": round(sum(route(i["question"]) for i in test.values()) / len(test), 4)}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "e5_route_r1.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print("E5_R1 " + json.dumps({"gate": rep["gate"], "means": rep["means"], "routed_share": rep["routed_share"]}),
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
