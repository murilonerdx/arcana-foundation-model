"""E0-post: CPU-only analysis of the finished E0 outputs (decision record 2026-12-28T09:54Z in results/decisions.jsonl).

Nothing here can reopen E0's formal outcome (R1/R2 = no_decision); every number is descriptive and labelled so.

    python -m arcana.e0_post --cfg configs/runs/arcana-qwen3_8b-e0-evalonly-r10-s42.json --data DIR --e0 DIR --out DIR

--e0 is the E0 output folder (judge_calibration.json, judged/*.jsonl). Writes to --out (never into --e0):
  calibration_failures.json  (a2) every failing gold-vs-swapped pair, with a deterministic corruption tag
  halluc_ci.json             (a3) paired bootstrap CIs of the hallucination flag (uncorrected)
  length_bias.json           (a4) judge vs answer length on base rows only (no new judge calls)
  bench_regressions.json     (b)  checkpoint-41/P1 vs base/P1 bench items where the judge score dropped, tagged
  review_blind.jsonl + review_key.json  (b) random 40 of those, A/B order shuffled, for a blinded review
  e0_post_summary.json       numbers only (safe to commit: no question or answer text)
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

from .e0 import NUM_RE, boot, load_cfg, load_splits, read_jsonl, reference, write_jsonl

DESCRIPTIVE = "descriptive only; cannot change E0 R1/R2 (no_decision)"


def corruption_tag(ref: str, bad: str) -> str:
    """Classify what swap_fact changed. 'list_index' and 'sentence_start_word' are invalid corruptions: the swapped
    token is not a fact a judge must catch. 'number' and 'name' are treated as valid."""
    i = next((k for k, (x, y) in enumerate(zip(ref, bad)) if x != y), min(len(ref), len(bad)))
    m = NUM_RE.search(ref)
    if m and m.start() <= i <= m.end():
        after = ref[m.end():m.end() + 2]
        before = ref[max(0, m.start() - 2):m.start()]
        if after[:1] in (")", ".", ":") and (m.start() == 0 or before.endswith(("\n", "; ", "  ", ", ")) or
                                             before.strip() == ""):
            return "list_index"
        return "number"
    start = max(0, ref.rfind(" ", 0, i) + 1)
    prev = ref[:start].rstrip()
    if start == 0 or prev.endswith((".", "!", "?", ":", ";", "\n")):
        return "sentence_start_word"
    return "name"


def calibration_failures(cal: dict) -> dict:
    by: dict[str, dict] = {}
    for r in cal["rows"]:
        by.setdefault(r["id"], {})[r["kind"]] = r
    fails, tags_all = [], {}
    dist = {k: {str(c): 0 for c in (0, 1, 2)} | {"unparsed": 0} for k in ("gold", "swapped", "preamble")}
    for v in by.values():
        for k, counts in dist.items():
            vd = v.get(k, {}).get("verdict")
            counts["unparsed" if vd is None else str(vd["correct"])] += 1
        if not all(v.get(k, {}).get("verdict") for k in ("gold", "swapped")):
            continue
        tag = corruption_tag(v["gold"]["ref"], v["swapped"]["ans"])
        tags_all[tag] = tags_all.get(tag, 0) + 1
        if v["gold"]["verdict"]["correct"] <= v["swapped"]["verdict"]["correct"]:
            fails.append({"id": v["gold"]["id"], "tag": tag, "ref": v["gold"]["ref"], "swapped": v["swapped"]["ans"],
                          "gold_verdict": v["gold"]["verdict"], "swapped_verdict": v["swapped"]["verdict"]})
    valid = {"number", "name"}
    n_valid = sum(n for t, n in tags_all.items() if t in valid)
    miss_valid = sum(f["tag"] in valid for f in fails)
    return {"note": DESCRIPTIVE, "n_pairs": sum(tags_all.values()), "tags_all": tags_all,
            "n_failures": len(fails), "failures_by_tag": {t: sum(f["tag"] == t for f in fails) for t in tags_all},
            "accuracy_on_valid_corruptions": round(1 - miss_valid / n_valid, 4) if n_valid else None,
            "judge_miss_rate_on_valid": round(miss_valid / n_valid, 4) if n_valid else None,
            "verdict_distribution": dist, "failures": fails}


def judged(e0: Path) -> dict[tuple[str, str, str], dict[str, dict]]:
    out = {}
    for f in sorted((e0 / "judged").glob("*.jsonl")):
        model, cond, split = f.stem.split("__")
        out[(model, cond, split)] = {r["id"]: r for r in read_jsonl(f)}
    return out


def halluc_ci(j: dict, n_boot: int, seed: int) -> dict:
    res = {"note": "uncorrected paired bootstrap, trained minus base, halluc flag 0/1; " + DESCRIPTIVE}
    for (model, cond, split), rows in sorted(j.items()):
        if model == "base" or ("base", cond, split) not in j:
            continue
        base = j[("base", cond, split)]
        d = [rows[i]["judge"]["halluc"] - base[i]["judge"]["halluc"] for i in rows
             if i in base and rows[i].get("judge") and base[i].get("judge")]
        res[f"{model}_minus_base__{cond}__{split}"] = boot(d, n_boot, seed)
    return res


def _ranks(x: list[float]) -> list[float]:
    order = sorted(range(len(x)), key=lambda k: x[k])
    r = [0.0] * len(x)
    i = 0
    while i < len(order):
        k = i
        while k + 1 < len(order) and x[order[k + 1]] == x[order[i]]:
            k += 1
        for t in range(i, k + 1):
            r[order[t]] = (i + k) / 2
        i = k + 1
    return r


def spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3:
        return None
    rx, ry = _ranks(x), _ranks(y)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return round(num / den, 4) if den else None


def length_bias(j: dict, n_boot: int, seed: int) -> dict:
    """Base only: the same model answering the same items long (P0) vs shorter (P1). If the judge rewarded length, P0
    would score higher than P1. Also the within-cell rank correlation of judge score and answer length."""
    res = {"note": "base rows only, no new judge calls; " + DESCRIPTIVE}
    for split in ("dev", "test", "bench"):
        p0, p1 = j.get(("base", "P0", split)), j.get(("base", "P1", split))
        if not p0 or not p1:
            continue
        ids = [i for i in p0 if i in p1 and p0[i].get("judge") and p1[i].get("judge")]
        res[f"base_P0_minus_P1__{split}"] = {
            "judge": boot([(p0[i]["judge"]["correct"] - p1[i]["judge"]["correct"]) / 2 for i in ids], n_boot, seed),
            "median_words_P0": statistics.median(len(p0[i]["answer"].split()) for i in ids),
            "median_words_P1": statistics.median(len(p1[i]["answer"].split()) for i in ids)}
        for cond, rows in (("P0", p0), ("P1", p1)):
            ok = [r for r in rows.values() if r.get("judge")]
            res[f"spearman_judge_vs_words__base_{cond}__{split}"] = spearman(
                [len(r["answer"].split()) for r in ok], [r["judge"]["correct"] for r in ok])
    return res


def bench_regressions(j: dict, items: dict, model: str, cond: str, seed: int, n_review: int) -> tuple[dict, list, dict]:
    a, b = j[("base", cond, "bench")], j[(model, cond, "bench")]
    regs = []
    for i in sorted(a):
        if i not in b or not a[i].get("judge") or not b[i].get("judge"):
            continue
        da, db = a[i]["judge"], b[i]["judge"]
        if db["correct"] >= da["correct"]:
            continue
        nb = len(b[i]["answer"].split())
        tag = "contradiction_flagged" if db["halluc"] == 1 else ("short_incomplete" if nb < 60 else "incomplete")
        regs.append({"id": i, "tag": tag, "base_correct": da["correct"], "trained_correct": db["correct"],
                     "trained_halluc": db["halluc"], "base_words": len(a[i]["answer"].split()), "trained_words": nb})
    rnd = random.Random(seed)
    sample = rnd.sample(regs, min(n_review, len(regs)))
    blind, key = [], {}
    for r in sample:
        it = items[r["id"]]
        pair = [("base", a[r["id"]]["answer"]), (model, b[r["id"]]["answer"])]
        rnd.shuffle(pair)
        blind.append({"id": r["id"], "question": it["question"], "reference": reference(it),
                      "answer_A": pair[0][1], "answer_B": pair[1][1]})
        key[r["id"]] = {"A": pair[0][0], "B": pair[1][0]}
    summ = {"note": DESCRIPTIVE, "model": model, "cond": cond, "n_items": len(a), "n_regressions": len(regs),
            "by_tag": {t: sum(x["tag"] == t for x in regs) for t in sorted({x["tag"] for x in regs})},
            "n_review_sample": len(sample), "regressions": regs}
    return summ, blind, key


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--e0", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="checkpoint-41")
    ap.add_argument("--cond", default="P1")
    ap.add_argument("--n-review", type=int, default=40)
    a = ap.parse_args(argv)
    cfg = load_cfg(a.cfg)
    e0, out = Path(a.e0), Path(a.out)
    if out.resolve() == e0.resolve():
        raise SystemExit("E0_POST refuses to write into the E0 folder")
    out.mkdir(parents=True, exist_ok=True)
    nb, seed = cfg["n_boot"], cfg["seed"]
    splits = load_splits(cfg, a.data)
    cal = calibration_failures(json.loads((e0 / "judge_calibration.json").read_text(encoding="utf-8")))
    j = judged(e0)
    hc = halluc_ci(j, nb, seed)
    lb = length_bias(j, nb, seed)
    br, blind, key = bench_regressions(j, {i["id"]: i for i in splits["bench"]}, a.model, a.cond, seed, a.n_review)
    for name, obj in (("calibration_failures", cal), ("halluc_ci", hc), ("length_bias", lb),
                      ("bench_regressions", br), ("review_key", key)):
        (out / f"{name}.json").write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    write_jsonl(out / "review_blind.jsonl", blind)
    summary = {"note": DESCRIPTIVE,
               "calibration": {k: v for k, v in cal.items() if k != "failures"},
               "halluc_ci": hc, "length_bias": lb,
               "bench_regressions": {k: v for k, v in br.items() if k != "regressions"}}
    (out / "e0_post_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("E0_POST_CAL", json.dumps(summary["calibration"]["tags_all"]), "fails",
          json.dumps(summary["calibration"]["failures_by_tag"]), "acc_valid",
          summary["calibration"]["accuracy_on_valid_corruptions"], flush=True)
    print("E0_POST_BENCH", json.dumps(summary["bench_regressions"]["by_tag"]), flush=True)
    print("E0_POST_LENGTH", json.dumps({k: v for k, v in lb.items() if k != "note"}, ensure_ascii=False)[:600],
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
