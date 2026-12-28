"""Read-only experimental audit (CPU only, no GPU, no model calls).

Built after round 10 (Enochian probe: dev/test gain, bench v2 regression, answers ~180 -> ~24 words). It reads
artifacts that already exist and writes new report files; it never modifies its inputs.

    python -m arcana.audit manifest --root <dir> [--root <dir> ...] --out manifest.jsonl
    python -m arcana.audit data --dataset <dir with train.jsonl> [--probe probe_dev.jsonl ...] \
        [--bench benchmarks/arcana_bench_v2.jsonl] [--tokenizer Qwen/Qwen3-8B] --out data_audit.json
    python -m arcana.audit pairs --a dev_base.json --b dev_checkpoint-41.json --items probe_dev.jsonl \
        --scorer v3 --out pairs_dev_ck41.json [--review-csv review.csv --review-key key.json --review-n 60]

`pairs` scores nothing new with a model: it re-applies the same scorer to the saved answers, plus two
counterfactuals that separate style from knowledge:
  * a_trunc: answer A cut to the word length of answer B, re-scored. If a_trunc ~= B, the B drop is explained by
    length alone (A's extra credit came from words B never wrote); if a_trunc > B, B lost content it had room for.
  * keyword groups matched by A, by B, and by A inside its first len(B) words.
The per-item regression category is a heuristic flag, written as such; human or judge review decides.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .benchv3 import score_v3
from .evaluate import _f, _global_forbidden, score_item

HEURISTIC_NOTE = ("category = heuristic flag from saved answers and keyword groups, not a verdict; "
                  "confirm with blinded human/judge review")


def read_jsonl(p) -> list[dict]:
    return [json.loads(ln) for ln in open(p, encoding="utf-8") if ln.strip()]


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def words(s: str) -> list[str]:
    return (s or "").split()


def qstats(xs: list[float]) -> dict:
    if not xs:
        return {"n": 0}
    s = sorted(xs)
    pick = lambda q: s[min(len(s) - 1, int(q * len(s)))]
    return {"n": len(s), "mean": round(statistics.fmean(s), 2), "median": round(statistics.median(s), 2),
            "p10": pick(0.10), "p90": pick(0.90), "min": s[0], "max": s[-1]}


def pearson(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return None
    mx, my = statistics.fmean(x), statistics.fmean(y)
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    den = (sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y)) ** 0.5
    return round(num / den, 3) if den else None


# ---------------------------------------------------------------- manifest

def cmd_manifest(a) -> int:
    n = 0
    with open(a.out, "w", encoding="utf-8") as fo:
        for root in a.root:
            for p in sorted(Path(root).rglob("*")):
                if p.is_file():
                    fo.write(json.dumps({"path": str(p), "bytes": p.stat().st_size, "sha256": sha256(p)}) + "\n")
                    n += 1
    print(f"AUDIT_MANIFEST files={n} out={a.out}")
    return 0


# ---------------------------------------------------------------- dataset

def record_text(r: dict) -> str:
    if "messages" in r:
        return "\n".join(m.get("content", "") for m in r["messages"])
    return r.get("text", "")


def answer_text(r: dict) -> str | None:
    """Assistant part of a chat record, or the text after 'Resposta:' lines in a Q&A rendering."""
    if "messages" in r:
        return "\n".join(m.get("content", "") for m in r["messages"] if m.get("role") == "assistant")
    got = re.findall(r"Resposta:\s*(.+)", r.get("text", ""))
    return "\n".join(got) if got else None


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", _f(s)).strip()


def ngrams(s: str, n: int = 8) -> set:
    w = norm(s).split()
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def data_audit(train: list[dict], eval_sets: dict[str, list[dict]], count_tokens=None) -> dict:
    by_kind = defaultdict(list)
    for r in train:
        by_kind[r.get("kind", "?")].append(r)
    total_chars = sum(len(record_text(r)) for r in train) or 1
    total_tok = None
    kinds = {}
    for k, rs in sorted(by_kind.items()):
        txt = [record_text(r) for r in rs]
        ans = [x for x in (answer_text(r) for r in rs) if x is not None]
        info = {"records": len(rs), "share_records": round(len(rs) / len(train), 3),
                "share_chars": round(sum(map(len, txt)) / total_chars, 3),
                "words": qstats([len(words(t)) for t in txt])}
        if ans:
            aw = [len(words(x)) for x in ans]
            info["answer_words"] = qstats(aw)
            info["answers_le_15_words"] = round(sum(w <= 15 for w in aw) / len(aw), 3)
            info["answers_ge_80_words"] = round(sum(w >= 80 for w in aw) / len(aw), 3)
        if count_tokens:
            info["tokens"] = sum(count_tokens(t) for t in txt)
        kinds[k] = info
    if count_tokens:
        total_tok = sum(v["tokens"] for v in kinds.values()) or 1
        for v in kinds.values():
            v["share_tokens"] = round(v["tokens"] / total_tok, 3)
    # duplicates: exact text and normalised text
    exact = Counter(record_text(r) for r in train)
    normed = Counter(norm(record_text(r)) for r in train)
    dups = {"exact_dup_records": sum(c - 1 for c in exact.values() if c > 1),
            "normalised_dup_records": sum(c - 1 for c in normed.values() if c > 1)}
    # contamination: eval questions/gold whose 8-grams appear in training text
    train_grams = set()
    for r in train:
        train_grams |= ngrams(record_text(r))
    leak = {}
    for name, items in eval_sets.items():
        hits = []
        for it in items:
            g = ngrams(it.get("question", "")) | ngrams(it.get("gold", "") or "")
            if g and len(g & train_grams) / len(g) >= 0.5:
                hits.append(it.get("id"))
        leak[name] = {"items": len(items), "items_8gram_overlap_ge_50pct": len(hits), "ids": hits[:50]}
    return {"records": len(train), "total_tokens": total_tok, "by_kind": kinds, "duplicates": dups,
            "eval_overlap": leak, "srcs_unique": len({r.get("src") for r in train})}


def cmd_data(a) -> int:
    d = Path(a.dataset)
    train = read_jsonl(d / "train.jsonl")
    evals = {Path(p).name: read_jsonl(p) for p in (a.probe or []) + ([a.bench] if a.bench else [])}
    count = None
    if a.tokenizer:
        from transformers import AutoTokenizer  # CPU tokenizer only, no model weights
        tok = AutoTokenizer.from_pretrained(a.tokenizer)
        count = lambda t: len(tok(t, add_special_tokens=False)["input_ids"])
    rep = data_audit(train, evals, count)
    Path(a.out).write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"AUDIT_DATA records={rep['records']} kinds={list(rep['by_kind'])} out={a.out}")
    return 0


# ---------------------------------------------------------------- paired answers

def rescore(scorer: str, item: dict, answer: str, gf: list) -> dict:
    return score_v3(item, answer) if scorer == "v3" else score_item(item, answer, gf)


def ends_mid_sentence(answer: str) -> bool:
    """Proxy for a generation cut by max_tokens (finish_reason was not saved): no closing punctuation."""
    t = (answer or "").rstrip().rstrip("*_`")
    return bool(t) and t[-1] not in ".!?)]\"'\u00bb:;"


def groups_hit(item: dict, answer: str) -> list[int]:
    a = _f(answer or "")
    return [i for i, g in enumerate(item.get("keywords", [])) if any(_f(k) in a for k in g)]


def classify(a_score: float, b_score: float, a_trunc: float, b_words: int, a_words: int, lost_in_room: int,
             cap_hit_b: bool, eps: float = 0.05) -> str:
    if b_score >= a_score - eps:
        return "no_regression"
    if b_words == 0:
        return "empty_answer"
    if cap_hit_b:
        return "truncated_at_max_tokens"
    if a_trunc <= b_score + eps:
        return "length_artifact_candidate"      # A's extra credit lies beyond B's length
    if lost_in_room > 0:
        return "content_loss_candidate"         # A had the concept within B's length, B does not
    return "other"


def pair_audit(rows_a: list[dict], rows_b: list[dict], items: list[dict], scorer: str, gf: list,
               cap_words: int | None = None) -> dict:
    ia = {r["id"]: r for r in rows_a}
    ib = {r["id"]: r for r in rows_b}
    it = {i["id"]: i for i in items}
    out = []
    for qid in sorted(set(ia) & set(ib) & set(it)):
        ra, rb, item = ia[qid], ib[qid], it[qid]
        aa, ab = ra.get("answer", ""), rb.get("answer", "")
        wa, wb = words(aa), words(ab)
        sa = rescore(scorer, item, aa, gf)["score"]
        sb = rescore(scorer, item, ab, gf)["score"]
        a_cut = " ".join(wa[:len(wb)])
        st = rescore(scorer, item, a_cut, gf)["score"]
        ga, gb, gt = set(groups_hit(item, aa)), set(groups_hit(item, ab)), set(groups_hit(item, a_cut))
        cap_b = ends_mid_sentence(ab) and (cap_words is None or len(wb) >= cap_words)
        out.append({"id": qid, "category": item.get("category", ""), "a_words": len(wa), "b_words": len(wb),
                    "a_score": sa, "b_score": sb, "a_trunc_score": st,
                    "saved_a_score": ra.get("score"), "saved_b_score": rb.get("score"),
                    "groups_total": len(item.get("keywords", [])), "groups_a": sorted(ga), "groups_b": sorted(gb),
                    "groups_lost": sorted(ga - gb), "groups_gained": sorted(gb - ga),
                    "lost_within_b_length": len(gt - gb),
                    "a_ends_mid_sentence": ends_mid_sentence(aa), "b_ends_mid_sentence": ends_mid_sentence(ab),
                    "flag": classify(sa, sb, st, len(wb), len(wa), len(gt - gb), cap_b)})
    n = len(out) or 1
    flags = Counter(r["flag"] for r in out)
    reg = [r for r in out if r["flag"] != "no_regression"]
    by_cat = defaultdict(list)
    for r in out:
        by_cat[r["category"]].append(r)
    mismatch = sum(1 for r in out if r["saved_a_score"] is not None and abs(r["saved_a_score"] - r["a_score"]) > 1e-6)
    return {
        "note": HEURISTIC_NOTE, "scorer": scorer, "n_paired": len(out),
        "rescore_mismatch_vs_saved": mismatch,
        "mean_a": round(statistics.fmean(r["a_score"] for r in out), 4) if out else None,
        "mean_b": round(statistics.fmean(r["b_score"] for r in out), 4) if out else None,
        "mean_a_trunc_to_b_length": round(statistics.fmean(r["a_trunc_score"] for r in out), 4) if out else None,
        "words_a": qstats([r["a_words"] for r in out]), "words_b": qstats([r["b_words"] for r in out]),
        "corr_words_score_a": pearson([r["a_words"] for r in out], [r["a_score"] for r in out]),
        "corr_words_score_b": pearson([r["b_words"] for r in out], [r["b_score"] for r in out]),
        "share_a_ends_mid_sentence": round(sum(r["a_ends_mid_sentence"] for r in out) / n, 3),
        "share_b_ends_mid_sentence": round(sum(r["b_ends_mid_sentence"] for r in out) / n, 3),
        "groups_lost_total": sum(len(r["groups_lost"]) for r in out),
        "groups_gained_total": sum(len(r["groups_gained"]) for r in out),
        "flags": dict(flags), "flags_share_of_regressions": {k: round(v / max(len(reg), 1), 3)
                                                             for k, v in flags.items() if k != "no_regression"},
        "regression_rate": round(len(reg) / n, 3),
        "by_category": {c: {"n": len(rs), "mean_a": round(statistics.fmean(r["a_score"] for r in rs), 3),
                            "mean_b": round(statistics.fmean(r["b_score"] for r in rs), 3),
                            "words_a_median": statistics.median(r["a_words"] for r in rs),
                            "words_b_median": statistics.median(r["b_words"] for r in rs)}
                        for c, rs in sorted(by_cat.items())},
        "rows": out,
    }


def write_review(rows: list[dict], ia: dict, ib: dict, it: dict, n: int, seed: int, csv_path: str,
                 key_path: str) -> int:
    """Blinded A/B sheet: stratified on the score difference, sides shuffled, key in a separate file."""
    rnd = random.Random(seed)
    reg = sorted((r for r in rows if r["flag"] != "no_regression"), key=lambda r: r["b_score"] - r["a_score"])
    rest = [r for r in rows if r["flag"] == "no_regression"]
    pick = reg[: n * 2 // 3] + rnd.sample(rest, min(len(rest), n - min(len(reg), n * 2 // 3)))
    rnd.shuffle(pick)
    key = {}
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item", "question", "reference", "answer_1", "answer_2", "better (1/2/tie)",
                    "answer_1_correct (0/1/2)", "answer_2_correct (0/1/2)", "notes"])
        for k, r in enumerate(pick):
            first_is_a = rnd.random() < 0.5
            a1, a2 = (ia[r["id"]]["answer"], ib[r["id"]]["answer"]) if first_is_a else \
                (ib[r["id"]]["answer"], ia[r["id"]]["answer"])
            ref = it[r["id"]].get("gold") or "; ".join(it[r["id"]].get("reference_points", []))
            w.writerow([k, it[r["id"]]["question"], ref, a1, a2, "", "", "", ""])
            key[k] = {"id": r["id"], "answer_1": "a" if first_is_a else "b", "flag": r["flag"]}
    Path(key_path).write_text(json.dumps(key, indent=1), encoding="utf-8")
    return len(pick)


def cmd_pairs(a) -> int:
    ja, jb = json.loads(Path(a.a).read_text(encoding="utf-8")), json.loads(Path(a.b).read_text(encoding="utf-8"))
    items = read_jsonl(a.items)
    gf = _global_forbidden(a.items) if a.scorer == "v2" else []
    rep = pair_audit(ja["rows"], jb["rows"], items, a.scorer, gf, a.cap_words)
    rep.update(a_label=ja.get("label"), b_label=jb.get("label"), a_meta=ja.get("meta"), b_meta=jb.get("meta"))
    Path(a.out).write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"AUDIT_PAIRS {rep['a_label']} vs {rep['b_label']} n={rep['n_paired']} mean_a={rep['mean_a']} "
          f"mean_b={rep['mean_b']} a_trunc={rep['mean_a_trunc_to_b_length']} flags={rep['flags']} "
          f"rescore_mismatch={rep['rescore_mismatch_vs_saved']}")
    if a.review_csv:
        k = write_review(rep["rows"], {r["id"]: r for r in ja["rows"]}, {r["id"]: r for r in jb["rows"]},
                         {i["id"]: i for i in items}, a.review_n, a.seed, a.review_csv, a.review_key)
        print(f"AUDIT_REVIEW items={k} csv={a.review_csv} key={a.review_key}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="arcana.audit")
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("manifest")
    m.add_argument("--root", action="append", required=True)
    m.add_argument("--out", required=True)
    d = sub.add_parser("data")
    d.add_argument("--dataset", required=True)
    d.add_argument("--probe", action="append")
    d.add_argument("--bench")
    d.add_argument("--tokenizer")
    d.add_argument("--out", required=True)
    r = sub.add_parser("pairs")
    r.add_argument("--a", required=True)
    r.add_argument("--b", required=True)
    r.add_argument("--items", required=True)
    r.add_argument("--scorer", choices=["v2", "v3"], required=True)
    r.add_argument("--cap-words", type=int, default=None, help="min words for an answer without closing punctuation to count as cut")
    r.add_argument("--out", required=True)
    r.add_argument("--review-csv")
    r.add_argument("--review-key")
    r.add_argument("--review-n", type=int, default=60)
    r.add_argument("--seed", type=int, default=42)
    a = p.parse_args(argv)
    return {"manifest": cmd_manifest, "data": cmd_data, "pairs": cmd_pairs}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
