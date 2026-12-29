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


def cmd_d3sheet(a) -> int:
    """D3 sheet v2 (decision 2026-12-29T01:54:17Z): exactly `per_kind` rows of each rendering kind present, each with
    the FULL source chunk (the 900-character excerpt left 9 of 44 v1 rows undecidable), seeded and shuffled. Written
    whole plus in parts packed under `max_part_bytes`, because the browser tool cuts a page at 64 KB; a manifest with
    the row ids and sha256 of every part lets the reviewer confirm that every row arrived. Fewer than per_kind x kinds
    rows reviewed = no decision. Private material (source text): never committed."""
    import hashlib
    import random

    from .augcpt2 import chunk_id
    by_cid = {}
    with open(a.chunks, encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                c = json.loads(ln)
                by_cid[chunk_id(c)] = c
    exclude = set()
    for p in a.exclude or []:
        exclude |= {r.get("rendering", "") for r in read_jsonl(Path(p))}
    recs = [r for r in read_jsonl(Path(a.train)) if str(r.get("src", "")).startswith("cid:") and "text" in r
            and r.get("kind") not in ("source_pd",) and r["text"] not in exclude]
    kinds = sorted({r["kind"] for r in recs})
    rnd = random.Random(a.seed)
    pick = []
    for k in kinds:
        pool = [r for r in recs if r["kind"] == k]
        pick += rnd.sample(pool, min(a.per_kind, len(pool)))
    rnd.shuffle(pick)
    rows = []
    for i, r in enumerate(pick):
        cid = r["src"].split(":", 1)[1]
        rows.append({"item": f"D3v2-{i:03d}", "kind": r["kind"], "rendering": r["text"],
                     "source_chunk": " ".join(str(by_cid.get(cid, {}).get("text", "")).split())})
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(x, ensure_ascii=False) + "\n" for x in rows]
    (out / "d3v2_sheet.jsonl").write_text("".join(lines), encoding="utf-8")
    # balanced parts: as few as fit under max_part_bytes, each filled to about the same size (a small trailing part
    # can come back inline from the browser tool instead of as a saved file)
    import math
    total = sum(len(ln.encode("utf-8")) for ln in lines)
    target = total / max(1, math.ceil(total / a.max_part_bytes))
    parts, cur, size = [], [], 0
    for ln, x in zip(lines, rows):
        b = len(ln.encode("utf-8"))
        if cur and (size + b > a.max_part_bytes or size >= target):
            parts.append(cur)
            cur, size = [], 0
        cur.append((ln, x["item"]))
        size += b
    if cur:
        parts.append(cur)
    man = {"rows": len(rows), "per_kind": a.per_kind, "kinds": kinds, "seed": a.seed, "parts": []}
    for j, part in enumerate(parts, 1):
        data = "".join(ln for ln, _ in part)
        name = f"d3v2_part{j}.jsonl"
        (out / name).write_text(data, encoding="utf-8")
        man["parts"].append({"file": name, "rows": len(part), "items": [i for _, i in part],
                             "bytes": len(data.encode("utf-8")),
                             "sha256": hashlib.sha256(data.encode("utf-8")).hexdigest()})
    (out / "d3v2_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print("K3_D3SHEET " + json.dumps({"rows": len(rows), "kinds": kinds,
                                      "parts": [(p["rows"], p["bytes"]) for p in man["parts"]]}), flush=True)
    return 0


def _parts(lines: list[str], items: list[str], max_bytes: int, stem: str, out: Path) -> list[dict]:
    """Pack lines into as few balanced parts as fit under max_bytes (the browser tool cuts a page at 64 KB)."""
    import hashlib
    import math
    total = sum(len(ln.encode("utf-8")) for ln in lines)
    target = total / max(1, math.ceil(total / max_bytes))
    parts, cur, size = [], [], 0
    for ln, it in zip(lines, items):
        b = len(ln.encode("utf-8"))
        if cur and (size + b > max_bytes or size >= target):
            parts.append(cur)
            cur, size = [], 0
        cur.append((ln, it))
        size += b
    if cur:
        parts.append(cur)
    man = []
    for j, part in enumerate(parts, 1):
        data = "".join(ln for ln, _ in part)
        name = f"{stem}_part{j}.jsonl"
        (out / name).write_text(data, encoding="utf-8")
        man.append({"file": name, "rows": len(part), "items": [i for _, i in part],
                    "bytes": len(data.encode("utf-8")), "sha256": hashlib.sha256(data.encode("utf-8")).hexdigest()})
    return man


def cmd_relabel_sheet(a) -> int:
    """Per-document relabel sheet (director decision 2026-12-29T02:35:12Z, after S-a failed): one row per document of
    the selection with its title and up to `excerpts` raw excerpts of at most `excerpt_chars` characters, seeded.
    Stricter than the decision's wording: the corpus folder categories are left out too, because they ARE the keyword
    strata that mislabelled the v1 corpus. No classifier output, no annotations. Private material: never committed."""
    import random
    sel = read_jsonl(Path(a.selection))
    by_doc: dict[str, list[dict]] = {}
    for r in sel:
        by_doc.setdefault(str(r.get("doc_id")), []).append(r)
    rnd = random.Random(a.seed)
    rows = []
    for i, (doc, rs) in enumerate(sorted(by_doc.items())):
        longs = [x for x in rs if len(" ".join(str(x["text"]).split())) >= a.min_excerpt_chars]
        shorts = [x for x in rs if x not in longs]
        pick = rnd.sample(longs, min(a.excerpts, len(longs)))  # prefer excerpts of >= min_excerpt_chars (decision 23)
        pick += rnd.sample(shorts, min(a.excerpts - len(pick), len(shorts)))
        rows.append({"item": f"DOC-{i:03d}", "doc_id": doc, "title": rs[0].get("title") or "?", "chunks": len(rs),
                     "excerpts": [" ".join(str(x["text"]).split())[:a.excerpt_chars] for x in pick]})
    out = Path(a.out_dir)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: never overwrite, use a new dir")
    out.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(x, ensure_ascii=False) + "\n" for x in rows]
    (out / "relabel_sheet.jsonl").write_text("".join(lines), encoding="utf-8")
    man = {"docs": len(rows), "chunks": len(sel), "excerpts": a.excerpts, "excerpt_chars": a.excerpt_chars,
           "min_excerpt_chars": a.min_excerpt_chars,
           "seed": a.seed, "parts": _parts(lines, [x["item"] for x in rows], a.max_part_bytes, "relabel", out)}
    (out / "relabel_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print("K3_RELABEL_SHEET " + json.dumps({"docs": len(rows), "chunks": len(sel),
                                            "parts": [(p["rows"], p["bytes"]) for p in man["parts"]]}), flush=True)
    return 0


def cmd_relabel_expand(a) -> int:
    """Expand per-document labels ({"doc_id", "domain": "yes"|"no"|"unknown", "tradition", "multi"}) to the cid-level
    --domain-labels file augcpt2 reads. Only domain "yes" becomes domain=True; every document of the selection must be
    labelled (fail closed), and every tradition must be a TAXONOMY key."""
    from .k3classify import TAXONOMY
    raw = read_jsonl(Path(a.labels))
    if a.sheet:  # labels keyed by sheet item (DOC-nnn): map to doc_id through the private relabel sheet
        item2doc = {r["item"]: str(r["doc_id"]) for r in read_jsonl(Path(a.sheet))}
        for x in raw:
            x["doc_id"] = item2doc[x["item"]]
    labels = {str(x["doc_id"]): x for x in raw}
    sel = read_jsonl(Path(a.selection))
    missing = sorted({str(r.get("doc_id")) for r in sel} - set(labels))
    if missing:
        raise SystemExit(f"{len(missing)} documents of the selection have no label, e.g. {missing[:3]}")
    bad = [d for d, x in labels.items() if x.get("domain") == "yes" and x.get("tradition") not in TAXONOMY]
    if bad:
        raise SystemExit(f"tradition not in TAXONOMY for {bad[:3]}")
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwrite")
    n_yes = 0
    with out.open("w", encoding="utf-8") as f:
        for r in sel:
            x = labels[str(r.get("doc_id"))]
            yes = x.get("domain") == "yes"
            n_yes += yes
            f.write(json.dumps({"cid": r["cid"], "doc_id": r.get("doc_id"), "domain": yes,
                                "tradition": x.get("tradition") if yes else "nenhuma",
                                "multi": bool(x.get("multi")), "source": "doc_relabel"}, ensure_ascii=False) + "\n")
    print("K3_RELABEL_EXPAND " + json.dumps({"chunks": len(sel), "domain_chunks": n_yes, "docs": len(labels)}),
          flush=True)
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
    v = sub.add_parser("d3sheet")
    v.add_argument("--train", required=True)
    v.add_argument("--chunks", required=True)
    v.add_argument("--out-dir", required=True)
    v.add_argument("--per-kind", type=int, default=12)
    v.add_argument("--max-part-bytes", type=int, default=58000)
    v.add_argument("--exclude", nargs="*", default=[], help="earlier sheets whose renderings must not be reused")
    v.add_argument("--seed", type=int, default=42)
    rs = sub.add_parser("relabel_sheet")
    rs.add_argument("--selection", required=True)
    rs.add_argument("--out-dir", required=True)
    rs.add_argument("--excerpts", type=int, default=2)
    rs.add_argument("--excerpt-chars", type=int, default=650)
    rs.add_argument("--min-excerpt-chars", type=int, default=0)
    rs.add_argument("--max-part-bytes", type=int, default=56000)
    rs.add_argument("--seed", type=int, default=42)
    rx = sub.add_parser("relabel_expand")
    rx.add_argument("--selection", required=True)
    rx.add_argument("--labels", required=True)
    rx.add_argument("--sheet", default=None, help="relabel_sheet.jsonl, when the labels are keyed by item")
    rx.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        return {"heldout": cmd_heldout, "evalset": cmd_evalset, "d3sample": cmd_d3sample,
                "d3sheet": cmd_d3sheet,
                "relabel_sheet": cmd_relabel_sheet, "relabel_expand": cmd_relabel_expand}[a.cmd](a)
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        print(f"K3_FAILED {a.cmd}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
