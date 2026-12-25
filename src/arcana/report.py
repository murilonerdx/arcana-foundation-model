"""Round report: collect a round's evaluation numbers and merge them into results/leaderboard.json.

    # on Colab, at the end of a round (numbers only, safe to commit):
    python -m arcana.report collect --eval-dir /content/eval_v6 --round 6 --out $ROOT/11_EVALUATION/v6/report.json
    # wherever the repo is (Colab with GH_TOKEN, or the owner's PC):
    python -m arcana.report merge --report report.json --leaderboard results/leaderboard.json

File names it understands (written by arcana.evalv2 / arcana.verify / arcana.train):
    <label>_bench_v2.json                 bench v2 (mean_score, violation_rate, by_category, by_type)
    <label>_grounded_judged.summary.json  grounded answers judged
    <label>_verified_judged.summary.json  same answers after arcana.verify
    <label>.verify.json / <label>_verified_answers.verify.json  verifier stats
    train results are passed with --train label=path/to/result.json
Only aggregate numbers are copied: no question, answer or document text.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path


def _load(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _r(x, n=3):
    return round(x, n) if isinstance(x, (int, float)) else x


def collect(eval_dir: Path, rnd: int, train: list[str]) -> dict:
    rep = {"round": rnd, "collected": time.strftime("%Y-%m-%d %H:%M:%S"),
           "bench_v2": {}, "grounded": {}, "grounded_verified": {}, "verifier": {}, "train": {}}
    for p in sorted(eval_dir.glob("*_bench_v2.json")):
        d = _load(p)
        if not d or "mean_score" not in d:
            continue
        lab = d.get("label") or p.name[: -len("_bench_v2.json")]
        rep["bench_v2"][lab] = {"mean": _r(d["mean_score"]), "violations": _r(d.get("violation_rate")),
                                "n": d.get("n"),
                                "by_category": {k: _r(v) for k, v in (d.get("by_category") or {}).items()},
                                "by_type": {k: _r(v) for k, v in (d.get("by_type") or {}).items()}}
    for key, suf in (("grounded", "_grounded_judged.summary.json"), ("grounded_verified", "_verified_judged.summary.json")):
        for p in sorted(eval_dir.glob("*" + suf)):
            d = _load(p)
            if not d or not d.get("n"):
                continue
            rep[key][p.name[: -len(suf)]] = {k: d.get(k) for k in
                                             ("n", "correctness", "faithfulness", "hallucination_rate", "abstain_rate")}
    for p in sorted(eval_dir.glob("*.verify.json")):
        d = _load(p)
        if d:
            lab = re.sub(r"(_verified_answers|_verified)?\.verify\.json$", "", p.name)
            rep["verifier"][lab] = {k: v for k, v in d.items() if isinstance(v, (int, float))}
    for spec in train:
        lab, _, path = spec.partition("=")
        d = _load(Path(path))
        if d:
            keep = {k: d.get(k) for k in ("run", "method", "train_loss", "eval_perplexity", "steps", "runtime_s",
                                          "train_records", "train_chars", "finished") if k in d}
            keep["eval_loss"] = (d.get("eval") or {}).get("eval_loss")
            if isinstance(d.get("delivered"), dict):
                keep["delivered"] = d["delivered"]
            rep["train"][lab] = keep
    return rep


def merge(report: dict, lb: dict) -> list[str]:
    """Merge a round report into the leaderboard. Returns the list of changes (for the commit message)."""
    changes = []
    for sec in ("bench_v2", "grounded", "grounded_verified"):
        for lab, v in report.get(sec, {}).items():
            old = lb.setdefault(sec, {}).get(lab)
            if old != v:
                lb[sec][lab] = v
                main = v.get("mean", v.get("correctness"))
                changes.append(f"{sec}:{lab}={main}")
    for sec in ("verifier", "train"):
        for lab, v in report.get(sec, {}).items():
            lb.setdefault(sec, {})[lab] = v
    if changes:
        lb.setdefault("history", []).append({"round": report.get("round"), "collected": report.get("collected"),
                                             "changes": changes})
    return changes


def pick_serving(lb: dict) -> dict:
    """Serving rule (by the numbers): research mode = lowest hallucination among judged models (raw or verified,
    correctness >= 3.5); closed-book = best bench v2 mean among ARCANA models with violations <= the base."""
    out = dict(lb.get("serving", {}))
    # only models whose weights still exist: an adapter marked "lost" can never be served
    ours = {k for k, m in lb.get("models", {}).items() if m.get("kind") in ("cpt", "sft")
            and not str(m.get("adapter", "")).startswith("lost")}
    cands = []
    for sec in ("grounded", "grounded_verified"):
        for lab, v in lb.get(sec, {}).items():
            if lab not in ours or not isinstance(v, dict):
                continue
            if (v.get("correctness") or 0) >= 3.5 and v.get("hallucination_rate") is not None:
                cands.append((v["hallucination_rate"], -v["correctness"], lab + ("+verify" if sec == "grounded_verified" else "")))
    if cands:
        out["research"] = min(cands)[2]
    b2 = {k: v for k, v in lb.get("bench_v2", {}).items() if not k.startswith("_") and isinstance(v, dict)}
    base_viol = (b2.get("base") or {}).get("violations", 1)
    arc = [(v["mean"], k) for k, v in b2.items() if k in ours and (v.get("violations") or 0) <= base_viol]
    if arc:
        out["closed_book"] = max(arc)[1]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--eval-dir", required=True)
    c.add_argument("--round", type=int, required=True)
    c.add_argument("--train", action="append", default=[], help="label=path/to/result.json")
    c.add_argument("--out", required=True)
    m = sub.add_parser("merge")
    m.add_argument("--report", required=True)
    m.add_argument("--leaderboard", default="results/leaderboard.json")
    a = ap.parse_args(argv)
    if a.cmd == "collect":
        rep = collect(Path(a.eval_dir), a.round, a.train)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(rep, ensure_ascii=False))
        return 0
    lb_p = Path(a.leaderboard)
    lb = json.loads(lb_p.read_text(encoding="utf-8"))
    changes = merge(json.loads(Path(a.report).read_text(encoding="utf-8")), lb)
    lb["serving"] = pick_serving(lb)
    lb_p.write_text(json.dumps(lb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n".join(changes) if changes else "no changes")
    print("serving:", lb["serving"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
