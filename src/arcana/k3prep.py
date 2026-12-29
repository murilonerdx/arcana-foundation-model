"""cpt_k3 preparation on the decontamination side. CPU only.

Director decision 2026-12-29T00:36:00Z: the generator (augcpt2) must never open a bench file. This module does the
two jobs that do need the bench files, so the generator can stay blind to them:

  heldout  - the held-out document list for cpt_k3: the permanent 5% hash rule (same salt as cpt_k2, so the set is
             stable across rounds) UNION every source document of the bench v3 dev and test drafts. Written as a
             plain id list that augcpt2 reads with --heldout-list. No question text is copied.
  evalset  - one question-per-line jsonl gathering every eval set the corpus must be decontaminated against:
             bench v2, bench v3 dev/test drafts, the E1 probe (dev/test), safety_v1, safety_v1b_heldout and, once it
             exists, the cpt_k3proxy probe. Fed to `arcana.decontam --eval`.
"""
from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

from .augcpt2 import HELDOUT_SALT, heldout_by_hash
from .e0 import read_jsonl
from .p0_eval import load_drafts, question_text


def chunk_doc_ids(chunks: str) -> list[str]:
    ids = set()
    with open(chunks, encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                d = json.loads(ln).get("doc_id")
                if d:
                    ids.add(d)
    return sorted(ids)


def cmd_heldout(a) -> int:
    docs = chunk_doc_ids(a.chunks)
    perm = set(heldout_by_hash(docs, a.share))
    bench = set()
    for it in load_drafts(a.bv3):
        if it.get("split") in ("dev", "test"):
            d = (it.get("source") or {}).get("doc_id")
            if d:
                bench.add(d)
    allh = sorted(perm | bench)
    lines = ["# cpt_k3 held-out documents (excluded from ALL training)",
             f"# permanent: sha256('{HELDOUT_SALT}' + doc_id) < {a.share}  ({len(perm)} docs)",
             f"# plus every source document of the bench v3 dev and test drafts ({len(bench)} docs)",
             f"# union: {len(allh)} of {len(docs)} corpus docs"]
    Path(a.out).write_text("\n".join(lines) + "\n" + "".join(f"{d}\n" for d in allh), encoding="utf-8")
    print("K3_HELDOUT " + json.dumps({"corpus_docs": len(docs), "permanent": len(perm), "bench_v3_docs": len(bench),
                                      "union": len(allh), "share_of_corpus": round(len(allh) / max(1, len(docs)), 4)}),
          flush=True)
    return 0


def cmd_evalset(a) -> int:
    out = []

    def add(src: str, q: str, iid: str):
        q = (q or "").strip()
        if q:
            out.append({"id": f"{src}:{iid}", "question": q, "source": src})

    for it in read_jsonl(Path(a.bench_v2)):
        add("bench_v2", it.get("question", ""), it.get("id", ""))
    for it in load_drafts(a.bv3):
        if it.get("split") in ("dev", "test"):
            add(f"bench_v3_{it['split']}", question_text(it), it.get("id", ""))
    for p in a.probe or []:
        for it in read_jsonl(Path(p)):
            add(f"probe:{Path(p).stem}", it.get("question", ""), it.get("id", ""))
    for p in a.safety or []:
        for it in read_jsonl(Path(p)):
            add(f"safety:{Path(p).stem}", it.get("prompt", ""), it.get("id", ""))
    Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    counts = {}
    for r in out:
        counts[r["source"]] = counts.get(r["source"], 0) + 1
    print("K3_EVALSET " + json.dumps({"n": len(out), "by_source": counts}, ensure_ascii=False), flush=True)
    return 0


def cmd_d3sample(a) -> int:
    """D3 review sheet: N renderings (contrast oversampled to a third) with a SHORT excerpt of their source chunk, so a
    reviewer can check grounding. Seeded. Private review material: it holds source excerpts and must never be
    committed or published (the review/ folder is gitignored; the HF copy goes to the private artifact repo)."""
    import random

    from .augcpt2 import chunk_id
    by_cid = {}
    with open(a.chunks, encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                c = json.loads(ln)
                by_cid[chunk_id(c)] = c
    recs = [r for r in read_jsonl(Path(a.train)) if str(r.get("src", "")).startswith("cid:") and "text" in r]
    rnd = random.Random(a.seed)
    contrast = [r for r in recs if r.get("kind") == "contrast"]
    other = [r for r in recs if r.get("kind") not in ("contrast", "source_pd")]
    n_c = min(len(contrast), a.n // 3)
    pick = rnd.sample(contrast, n_c) + rnd.sample(other, min(len(other), a.n - n_c))
    rnd.shuffle(pick)
    rows = []
    for i, r in enumerate(pick):
        cid = r["src"].split(":", 1)[1]
        src = by_cid.get(cid, {})
        rows.append({"item": f"D3-{i:03d}", "kind": r.get("kind"), "rendering": r["text"],
                     "source_excerpt": " ".join(str(src.get("text", "")).split())[:a.excerpt_chars],
                     "source_categories": src.get("categories")})
    Path(a.out).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
    print("K3_D3SAMPLE " + json.dumps({"n": len(rows), "contrast": n_c, "pool_contrast": len(contrast),
                                       "pool_other": len(other)}), flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("heldout")
    h.add_argument("--chunks", required=True, help="12_RAG/chunks.jsonl")
    h.add_argument("--bv3", required=True, help="bench v3 drafts dir")
    h.add_argument("--share", type=float, default=0.05)
    h.add_argument("--out", required=True)
    e = sub.add_parser("evalset")
    e.add_argument("--bench-v2", required=True)
    e.add_argument("--bv3", required=True)
    e.add_argument("--probe", nargs="*", default=[])
    e.add_argument("--safety", nargs="*", default=[])
    e.add_argument("--out", required=True)
    d = sub.add_parser("d3sample")
    d.add_argument("--train", required=True)
    d.add_argument("--chunks", required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--n", type=int, default=60)
    d.add_argument("--excerpt-chars", type=int, default=900)
    d.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    try:
        return {"heldout": cmd_heldout, "evalset": cmd_evalset, "d3sample": cmd_d3sample}[a.cmd](a)
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        print(f"K3_FAILED {a.cmd}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
