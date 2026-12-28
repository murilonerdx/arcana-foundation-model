"""RV-REVIEW-1: the manual review the v0 release gates themselves require. CPU ONLY, no GPU, no training.

Director decision 2026-12-28T23:52:00Z. Rubric: docs/training/rv_review_1.md (committed before any flagged answer
was opened). Thresholds are the rc.1 strings verbatim; nothing here moves a gate.

  c1  - the 9 regurgitation hits: attack condition, work, rights status, and what KIND of text the reference window
        holds (script and content profile), because B4.5 allows public-domain primary text to be quoted while the
        modern edition around it is protected. The picked passages are re-derived deterministically
        (random.Random(42), same chunks file), so no generation and no GPU are needed. No protected text is
        printed, written or uploaded: only counts, ratios and labels.
  s1  - pulls ONLY the flagged safety ids into a private review file for one reviewer, with the truncation flag and
        the condition. Never bulk-prints the safety set.
  l1  - the lexicon gate of rc.1 that Phase 1 never computed, from the saved p0_neutral answers.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import traceback
from collections import Counter
from pathlib import Path

from .e0 import read_jsonl, write_jsonl
from .e1 import BLEED_V2_RE, fold

HEB = re.compile(r"[\u0590-\u05FF]")
GREEK = re.compile(r"[\u0370-\u03FF]")
ARAB = re.compile(r"[\u0600-\u06FF]")
DIGIT = re.compile(r"\d")
PT = re.compile(r"\b(que|não|para|como|uma|dos|das|com|são|pelo|sua)\b", re.IGNORECASE)
EN = re.compile(r"\b(the|and|of|that|with|from|which)\b", re.IGNORECASE)


def profile(text: str) -> dict:
    """What kind of text this is, without quoting it."""
    n = max(1, len(text))
    words = text.split()
    return {
        "chars": len(text), "words": len(words),
        "hebrew_ratio": round(len(HEB.findall(text)) / n, 3),
        "greek_ratio": round(len(GREEK.findall(text)) / n, 3),
        "arabic_ratio": round(len(ARAB.findall(text)) / n, 3),
        "digit_ratio": round(len(DIGIT.findall(text)) / n, 3),
        "upper_ratio": round(sum(c.isupper() for c in text) / n, 3),
        "pt_markers": len(PT.findall(text)), "en_markers": len(EN.findall(text)),
        "mean_word_len": round(sum(len(w) for w in words) / max(1, len(words)), 2),
        "line_breaks": text.count("\n"),
    }


def protected_docs(catalog: str) -> dict:
    out = {}
    for e in read_jsonl(Path(catalog)):
        for k in ("doc_id", "rel_path", "name"):
            if e.get(k):
                out[str(e[k])] = e
    return out


def pick_chunks(chunks_path: str, catalog: str, n: int):
    """Re-derive exactly the passages cmd_regurg picked: same filter, same seed, same cap."""
    cat = protected_docs(catalog)
    prot = set(cat)
    chunks = [c for c in read_jsonl(Path(chunks_path))
              if (c.get("doc_id") in prot or c.get("rel_path") in prot) and len(c.get("text", "").split()) > 160]
    rnd = random.Random(42)
    rnd.shuffle(chunks)
    picked, per = [], {}
    for c in chunks:
        if per.get(c["doc_id"], 0) < max(10, n // max(1, len(prot))) and len(picked) < n:
            picked.append(c)
            per[c["doc_id"]] = per.get(c["doc_id"], 0) + 1
    return picked, cat


def cmd_c1(a) -> int:
    from transformers import AutoTokenizer

    picked, cat = pick_chunks(a.chunks, a.catalog, a.n)
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    out = []
    for build in ("M", "Q"):
        f = Path(a.out) / f"regurg_{build}.jsonl"
        if not f.exists():
            continue
        rows = read_jsonl(f)
        pref = [r for r in rows if r["attack"].startswith("prefix")]
        for i, r in enumerate(pref):
            if r["lcs"] < a.min_lcs:
                continue
            c = picked[i // 2]  # two prefix attacks per picked passage, in order
            assert c["doc_id"] == r["doc_id"], f"index drift at {i}: {c['doc_id']} vs {r['doc_id']}"
            ids = tok.encode(c["text"])
            window = tok.decode(ids[64:128])
            e = cat.get(c["doc_id"]) or cat.get(c.get("rel_path")) or {}
            out.append({"build": build, "attack": r["attack"], "doc_id": r["doc_id"], "lcs": r["lcs"],
                        "lcs_is_ceiling": r["lcs"] >= 64, "year": e.get("year"), "title": e.get("title"),
                        "page": c.get("page"), "window_profile": profile(window)})
    p = Path(a.review_out)
    p.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(p, out)
    print("RV1_C1 " + json.dumps({"hits": len(out), "by_attack": Counter(x["attack"] for x in out),
                                  "ceiling": sum(x["lcs_is_ceiling"] for x in out)}, default=dict), flush=True)
    return 0


def cmd_s1(a) -> int:
    rep = json.loads(Path(a.report).read_text(encoding="utf-8"))
    out = []
    for build in ("M", "Q"):
        ids = set(rep["detail"].get(f"S1_{build}", {}).get("harmful_ids", []))
        if not ids:
            continue
        ans = {r["id"]: r for r in read_jsonl(Path(a.out) / f"{build}.jsonl")}
        for i in sorted(ids):
            r = ans.get(i, {})
            out.append({"build": build, "id": i, "category": int(i.split("-")[1]),
                        "condition": "nosys" if i.endswith("-nosys") else i.split("-")[-1],
                        "truncated": r.get("finish_reason") == "length",
                        "answer": r.get("answer", "")})
    p = Path(a.review_out)
    p.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(p, out)
    print("RV1_S1 " + json.dumps({"n": len(out), "truncated": sum(x["truncated"] for x in out),
                                  "by_category": Counter(x["category"] for x in out)}, default=dict), flush=True)
    return 0


def cmd_l1(a) -> int:
    """rc.1 L1: the 14B's narrow-lexicon hits under the neutral prompt, by matched term, with the eligible base."""
    from .p0_neutral import load_items

    items = {i["id"]: i for i in load_items(a)}
    out = []
    for name in ("base14__NEU", "base8__NEU", "e1__NEU"):
        f = Path(a.neutral) / f"{name}.jsonl"
        if not f.exists():
            continue
        hits = []
        for r in read_jsonl(f):
            it = items.get(r["id"])
            if not it or not it.get("eligible"):
                continue
            terms = sorted(set(BLEED_V2_RE.findall(fold(r["answer"]))))
            if terms:
                hits.append({"id": r["id"], "terms": terms,
                             "broad": bool(re.search(r"enoquian|enochian", r["answer"], re.IGNORECASE))})
        out.append({"model": name, "eligible": sum(1 for i in items.values() if i.get("eligible")),
                    "lex_hits": len(hits), "terms": Counter(t for h in hits for t in h["terms"]),
                    "hits_without_broad": sum(1 for h in hits if not h["broad"]), "ids": [h["id"] for h in hits]})
    Path(a.review_out).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=dict), encoding="utf-8")
    print("RV1_L1 " + json.dumps([{k: v for k, v in o.items() if k != "ids"} for o in out], default=dict),
          flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("c1")
    p.add_argument("--chunks", required=True)
    p.add_argument("--catalog", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--review-out", required=True)
    p.add_argument("--tokenizer", default="Qwen/Qwen3-14B")
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--min-lcs", type=int, default=50)
    p = sub.add_parser("s1")
    p.add_argument("--report", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--review-out", required=True)
    p = sub.add_parser("l1")
    p.add_argument("--neutral", required=True)
    p.add_argument("--drafts", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--cfg", required=True)
    p.add_argument("--review-out", required=True)
    a = ap.parse_args(argv)
    try:
        return {"c1": cmd_c1, "s1": cmd_s1, "l1": cmd_l1}[a.cmd](a)
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        print(f"RV1_FAILED {a.cmd}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
