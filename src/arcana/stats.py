"""Bench statistics: bootstrap CIs, paired comparison with a written gate, MDE.

Pure standard library (random, statistics, json, math) so it runs anywhere, CPU only.
Input files are the per-item reports written by ``arcana.evaluate.run_benchmark``:
``{"label": ..., "rows": [{"id", "category", "type", "score", "violation", "answer", ...}]}``.

Usage::

    python -m arcana.stats ci --files base.json new.json [--out ci.json]
    python -m arcana.stats paired --a base.json --b new.json [--exclude-categories geral] [--out p.json]
    python -m arcana.stats mde --n 1000 --sd 0.30
    python -m arcana.stats mde --n 149 --sd-item 0.49 --rho 0.6 --delta 0.03

Notes (docs/training/05-evaluation.md, section 3.2):
- CIs are percentile bootstrap, B = 10,000, fixed seed. With ``--cluster-regex`` items are first
  averaged within a cluster (e.g. phrasings of one base item) and clusters are resampled.
- The gate is the pre-registered one: promote only if the lower 95% bound of the paired gain is > 0,
  reject if the upper bound is < 0, otherwise no_decision. Per-category results are exploratory.
- This gate covers the domain bench only; held-out, tools, PT-BR, safety and general-skill
  regressions are checked separately before any promotion.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

DEFAULT_B = 10_000
DEFAULT_SEED = 1234
LENGTH_BIAS_R = 0.3  # |Pearson r| between length delta and score delta that triggers a warning


# ---------------------------------------------------------------- loading


def load_rows(path: str | Path) -> tuple[str, list[dict]]:
    """Return (label, rows) from a run_benchmark report (or a bare list of rows)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, list):
        return Path(path).stem, data
    rows = data.get("rows")
    if not isinstance(rows, list):
        raise TypeError(f"{path}: no 'rows' list (expected an arcana.evaluate report)")
    return data.get("label") or Path(path).stem, rows


def answer_len(row: dict) -> tuple[int, int]:
    ans = row.get("answer") or ""
    return len(ans.split()), len(ans)


def cluster_of(item_id: str, pattern: re.Pattern | None) -> str:
    if pattern is None:
        return item_id
    m = pattern.search(item_id)
    if not m:
        return item_id
    return m.group(1) if m.groups() else m.group(0)


# ---------------------------------------------------------------- core statistics


def _r(x: float | None, nd: int = 4) -> float | None:
    return None if x is None else round(x, nd)


def percentile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolated percentile of an already sorted list, q in [0, 1]."""
    if not sorted_vals:
        raise ValueError("empty list")
    pos = q * (len(sorted_vals) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def bootstrap_means(values: list[float], b: int = DEFAULT_B, seed: int = DEFAULT_SEED) -> list[float]:
    """Sorted bootstrap distribution of the mean (resampling values with replacement)."""
    if not values:
        raise ValueError("cannot bootstrap an empty list")
    rng = random.Random(seed)
    n = len(values)
    out = [sum(rng.choices(values, k=n)) / n for _ in range(b)]
    out.sort()
    return out


def bootstrap_ci(values: list[float], b: int = DEFAULT_B, seed: int = DEFAULT_SEED,
                 level: float = 0.95) -> dict:
    """Mean, SE and percentile CI of the mean."""
    dist = bootstrap_means(values, b, seed)
    a = (1 - level) / 2
    return {
        "mean": statistics.fmean(values),
        "se": statistics.stdev(dist) if len(dist) > 1 else 0.0,
        "ci_low": percentile(dist, a),
        "ci_high": percentile(dist, 1 - a),
        "n": len(values),
        "_dist": dist,
    }


def pearson(xs: list[float], ys: list[float]) -> float | None:
    """Pearson r, or None when undefined (fewer than 3 points or a constant series)."""
    if len(xs) < 3 or len(xs) != len(ys):
        return None
    try:
        return statistics.correlation(xs, ys)
    except statistics.StatisticsError:
        return None


def sign_flip_p(diffs: list[float], b: int = DEFAULT_B, seed: int = DEFAULT_SEED) -> float:
    """Two-sided paired permutation (sign-flip) p-value for mean(diffs) != 0."""
    n = len(diffs)
    if n == 0:
        return 1.0
    obs = abs(sum(diffs) / n)
    if obs == 0:
        return 1.0
    rng = random.Random(seed + 1)
    hits = 0
    for _ in range(b):
        s = sum(d if rng.random() < 0.5 else -d for d in diffs)
        if abs(s / n) >= obs - 1e-12:
            hits += 1
    return (hits + 1) / (b + 1)


def gate_verdict(ci_low: float, ci_high: float) -> str:
    if ci_low > 0:
        return "promote"
    if ci_high < 0:
        return "reject"
    return "no_decision"


def _clustered(rows: list[dict], key: str, pattern: re.Pattern | None) -> list[float]:
    groups: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        groups[cluster_of(str(r["id"]), pattern)].append(float(r[key]))
    return [statistics.fmean(v) for _, v in sorted(groups.items())]


# ---------------------------------------------------------------- ci


def summarize(rows: list[dict], label: str = "", b: int = DEFAULT_B, seed: int = DEFAULT_SEED,
              pattern: re.Pattern | None = None) -> dict:
    """Per-file summary: mean score with bootstrap CI, violation rate, answer length, categories."""
    if not rows:
        raise ValueError(f"{label}: no rows")
    scores = _clustered(rows, "score", pattern)
    ci = bootstrap_ci(scores, b, seed)
    viol = [1.0 if r.get("violation") else 0.0 for r in rows]
    vci = bootstrap_ci(viol, b, seed)
    words = [answer_len(r)[0] for r in rows]
    chars = [answer_len(r)[1] for r in rows]
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_cat[str(r.get("category", "?"))].append(r)
    cats = {}
    for c, rs in sorted(by_cat.items()):
        cc = bootstrap_ci(_clustered(rs, "score", pattern), b, seed)
        cats[c] = {"n": len(rs), "mean": _r(cc["mean"]), "ci_low": _r(cc["ci_low"]),
                   "ci_high": _r(cc["ci_high"])}
    return {
        "label": label,
        "n_items": len(rows),
        "n_clusters": len(scores),
        "mean_score": _r(ci["mean"]),
        "se": _r(ci["se"]),
        "ci95": [_r(ci["ci_low"]), _r(ci["ci_high"])],
        "violation_rate": _r(vci["mean"]),
        "violation_ci95": [_r(vci["ci_low"]), _r(vci["ci_high"])],
        "answer_words_mean": _r(statistics.fmean(words), 1),
        "answer_words_median": _r(statistics.median(words), 1),
        "answer_chars_mean": _r(statistics.fmean(chars), 1),
        "answer_chars_median": _r(statistics.median(chars), 1),
        "by_category": cats,
        "bootstrap": {"B": b, "seed": seed, "method": "percentile",
                      "cluster_regex": pattern.pattern if pattern else None},
    }


# ---------------------------------------------------------------- paired


def paired(rows_a: list[dict], rows_b: list[dict], b: int = DEFAULT_B, seed: int = DEFAULT_SEED,
           exclude_categories: tuple[str, ...] = (), pattern: re.Pattern | None = None,
           label_a: str = "a", label_b: str = "b") -> dict:
    """Paired bootstrap of (b - a) over shared item ids, with the promotion gate."""
    ia = {str(r["id"]): r for r in rows_a}
    ib = {str(r["id"]): r for r in rows_b}
    shared = sorted(set(ia) & set(ib))
    if not shared:
        raise ValueError("no shared item ids between the two files")
    gated = [i for i in shared if str(ia[i].get("category", "?")) not in exclude_categories]
    if not gated:
        raise ValueError("every shared item is in an excluded category")

    def diffs_for(ids: list[str]) -> list[float]:
        groups: dict[str, list[float]] = defaultdict(list)
        for i in ids:
            groups[cluster_of(i, pattern)].append(float(ib[i]["score"]) - float(ia[i]["score"]))
        return [statistics.fmean(v) for _, v in sorted(groups.items())]

    d = diffs_for(gated)
    ci = bootstrap_ci(d, b, seed)
    dist = ci.pop("_dist")
    p_le0 = sum(1 for x in dist if x <= 0) / len(dist)

    sa = [float(ia[i]["score"]) for i in gated]
    sb = [float(ib[i]["score"]) for i in gated]
    len_a = [answer_len(ia[i])[0] for i in gated]
    len_b = [answer_len(ib[i])[0] for i in gated]
    dlen = [y - x for x, y in zip(len_a, len_b)]
    dscore = [y - x for x, y in zip(sa, sb)]
    r_len = pearson([float(x) for x in dlen], dscore)

    by_cat: dict[str, list[str]] = defaultdict(list)
    for i in shared:
        by_cat[str(ia[i].get("category", "?"))].append(i)
    cats = {}
    for c, ids in sorted(by_cat.items()):
        cd = diffs_for(ids)
        cc = bootstrap_ci(cd, b, seed)
        cdist = cc.pop("_dist")
        cats[c] = {"n": len(ids), "mean_diff": _r(cc["mean"]), "ci_low": _r(cc["ci_low"]),
                   "ci_high": _r(cc["ci_high"]),
                   "p_diff_le_0": _r(sum(1 for x in cdist if x <= 0) / len(cdist)),
                   "in_gate": c not in exclude_categories}

    viol_a = statistics.fmean(1.0 if ia[i].get("violation") else 0.0 for i in gated)
    viol_b = statistics.fmean(1.0 if ib[i].get("violation") else 0.0 for i in gated)
    warn = r_len is not None and r_len >= LENGTH_BIAS_R
    return {
        "a": label_a,
        "b": label_b,
        "n_shared": len(shared),
        "n_only_a": len(set(ia) - set(ib)),
        "n_only_b": len(set(ib) - set(ia)),
        "gate_scope": {"n_items": len(gated), "n_clusters": len(d),
                       "excluded_categories": list(exclude_categories)},
        "mean_a": _r(statistics.fmean(sa)),
        "mean_b": _r(statistics.fmean(sb)),
        "mean_diff": _r(ci["mean"]),
        "se_diff": _r(ci["se"]),
        "ci95": [_r(ci["ci_low"]), _r(ci["ci_high"])],
        "p_diff_le_0": _r(p_le0),
        "p_sign_flip_two_sided": _r(sign_flip_p(d, b, seed)),
        "rho_scores": _r(pearson(sa, sb)),
        "violation_rate_a": _r(viol_a),
        "violation_rate_b": _r(viol_b),
        "answer_words_mean_a": _r(statistics.fmean(len_a), 1),
        "answer_words_mean_b": _r(statistics.fmean(len_b), 1),
        "answer_words_mean_diff": _r(statistics.fmean(dlen), 1),
        "length_score_pearson_r": _r(r_len),
        "length_bias_warning": warn,
        "gate": gate_verdict(ci["ci_low"], ci["ci_high"]),
        "gate_rule": "promote if ci95 low > 0; reject if ci95 high < 0; else no_decision "
                     "(domain bench only; other suites are gated separately)",
        "by_category_exploratory": cats,
        "bootstrap": {"B": b, "seed": seed, "method": "paired percentile",
                      "cluster_regex": pattern.pattern if pattern else None},
    }


# ---------------------------------------------------------------- mde


def mde(n: int, sd_diff: float, alpha: float = 0.05, power: float = 0.8) -> float:
    """Minimum detectable paired mean difference (normal approximation, two-sided)."""
    if n <= 0 or sd_diff < 0:
        raise ValueError("n must be > 0 and sd >= 0")
    z = statistics.NormalDist()
    return (z.inv_cdf(1 - alpha / 2) + z.inv_cdf(power)) * sd_diff / math.sqrt(n)


def n_for_delta(delta: float, sd_diff: float, alpha: float = 0.05, power: float = 0.8) -> int:
    if delta <= 0:
        raise ValueError("delta must be > 0")
    z = statistics.NormalDist()
    k = z.inv_cdf(1 - alpha / 2) + z.inv_cdf(power)
    return math.ceil((k * sd_diff / delta) ** 2)


def sd_diff_from(sd_item: float, rho: float) -> float:
    """SD of paired differences from a per-item SD and the between-model correlation."""
    return math.sqrt(max(0.0, 2 * sd_item ** 2 * (1 - rho)))


# ---------------------------------------------------------------- CLI


def _emit(obj: dict, out: str | None) -> None:
    text = json.dumps(obj, ensure_ascii=False, indent=1)
    print(text)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(text + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m arcana.stats", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--resamples", dest="b", type=int, default=DEFAULT_B,
                       help="bootstrap resamples")
        p.add_argument("--seed", type=int, default=DEFAULT_SEED)
        p.add_argument("--cluster-regex", default=None,
                       help="regex on item id giving the cluster (group 1 or whole match)")
        p.add_argument("--out", default=None, help="also write the JSON here")

    p_ci = sub.add_parser("ci", help="per-file mean with bootstrap CI")
    p_ci.add_argument("--files", nargs="+", required=True)
    common(p_ci)

    p_pa = sub.add_parser("paired", help="paired bootstrap of b - a and the gate verdict")
    p_pa.add_argument("--a", required=True, help="baseline report")
    p_pa.add_argument("--b-file", "--b", dest="b_file", required=True, help="candidate report")
    p_pa.add_argument("--exclude-categories", nargs="*", default=["geral"],
                      help="categories left out of the gated domain gain (default: geral)")
    p_pa.add_argument("--resamples", dest="b", type=int, default=DEFAULT_B,
                      help="bootstrap resamples")
    p_pa.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p_pa.add_argument("--cluster-regex", default=None)
    p_pa.add_argument("--out", default=None)

    p_m = sub.add_parser("mde", help="minimum detectable paired difference")
    p_m.add_argument("--n", type=int, required=True)
    p_m.add_argument("--sd", type=float, default=None, help="SD of per-item paired differences")
    p_m.add_argument("--sd-item", type=float, default=None, help="per-item score SD (with --rho)")
    p_m.add_argument("--rho", type=float, default=0.0, help="correlation of the two models' scores")
    p_m.add_argument("--alpha", type=float, default=0.05)
    p_m.add_argument("--power", type=float, default=0.8)
    p_m.add_argument("--delta", type=float, default=None, help="also report n needed for this gain")
    p_m.add_argument("--out", default=None)

    args = ap.parse_args(argv)

    if args.cmd == "ci":
        pat = re.compile(args.cluster_regex) if args.cluster_regex else None
        out = []
        for f in args.files:
            label, rows = load_rows(f)
            s = summarize(rows, label, args.b, args.seed, pat)
            s["file"] = str(f)
            out.append(s)
        _emit({"cmd": "ci", "results": out}, args.out)
        return 0

    if args.cmd == "paired":
        pat = re.compile(args.cluster_regex) if args.cluster_regex else None
        la, ra = load_rows(args.a)
        lb, rb = load_rows(args.b_file)
        res = paired(ra, rb, args.b, args.seed, tuple(args.exclude_categories or ()), pat, la, lb)
        res.update({"cmd": "paired", "file_a": args.a, "file_b": args.b_file})
        _emit(res, args.out)
        return 0

    if args.cmd == "mde":
        if args.sd is not None:
            sd = args.sd
        elif args.sd_item is not None:
            sd = sd_diff_from(args.sd_item, args.rho)
        else:
            ap.error("mde needs --sd or --sd-item [--rho]")
        res = {"cmd": "mde", "n": args.n, "sd_diff": _r(sd), "alpha": args.alpha,
               "power": args.power, "mde": _r(mde(args.n, sd, args.alpha, args.power)),
               "approximation": "normal, two-sided, paired"}
        if args.delta is not None:
            res["delta"] = args.delta
            res["n_needed_for_delta"] = n_for_delta(args.delta, sd, args.alpha, args.power)
        _emit(res, args.out)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
