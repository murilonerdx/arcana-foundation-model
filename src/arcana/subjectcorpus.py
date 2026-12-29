"""Raw-text corpus of every non-private book, split by subject (owner request 2026-12-29: one dataset per category,
for the one-subject-at-a-time specialist plan). Data asset only: no training decision is attached to it.

  build   chunks.jsonl + configs/k3/doc_subjects_v1.tsv (doc_id -> automatic catalog subject, UNREVIEWED) ->
          held-out docs and C-e1 docs excluded -> the same hygiene as the Enochian corpus (enocorpus.clean_chunk:
          names/bylines, e-mails, URLs, domains, phones, repeated-5gram, markup) -> D-dup per subject (8-gram overlap
          > 0.50 with an earlier-kept chunk, order doc_id then chunk index) -> real Qwen3 token counts ->
          <out>/<subject>/train.jsonl + <out>/manifest.json (per subject: docs, records, tokens, drops).
  The subject label is the automatic catalog label; the Enochian slice used for training is built separately with
  blind document labels (enocorpus). A subject corpus needs the same blind C-a pass before any training run.
Never overwrites an output. Private material: pushed only to a private HF dataset repo (privacy asserted).
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from .enocorpus import DUP8_MAX, clean_chunk, grams8, leftovers, lines
from .rawcorpus import count_tokens, sha256, write_jsonl
from .sftgen import chunk_id


def read_subjects(p) -> dict[str, str]:
    out = {}
    for ln in Path(p).read_text(encoding="utf-8").splitlines():
        if ln.strip() and not ln.startswith("#"):
            d, s = ln.split("\t")
            out[d.strip()] = s.strip()
    return out


def cmd_build(a) -> int:
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: never overwrite")
    out.mkdir(parents=True, exist_ok=True)
    subj = read_subjects(a.subjects)
    held = lines(a.heldout_list)
    excl = lines(a.exclude_docs) if a.exclude_docs else set()
    listed = sorted(lines(a.private_names)) if a.private_names and Path(a.private_names).exists() else []
    by_subj = collections.defaultdict(list)
    drops = collections.defaultdict(collections.Counter)
    with Path(a.chunks).open(encoding="utf-8") as fh:
        for k, ln in enumerate(fh):
            if not ln.strip():
                continue
            c = json.loads(ln)
            doc = str(c.get("doc_id"))
            s = subj.get(doc)
            if s is None:
                drops["_unmapped_or_private"]["chunks"] += 1
                continue
            if doc in held:
                drops[s]["C-x_heldout_or_bench_v3"] += 1
                continue
            if doc in excl:
                drops[s]["C-e1"] += 1
                continue
            by_subj[s].append((doc, k, chunk_id(c), str(c["text"])))
    from transformers import AutoTokenizer  # noqa: F401  (fail early if missing)
    man = {"source": "owner request 2026-12-29; labels = automatic catalog subjects (unreviewed)",
           "subjects_file_sha256": sha256(a.subjects), "tokenizer": f"{a.base}@{a.base_revision}",
           "excluded_docs": {"heldout": len(held), "c_e1": len(excl)}, "subjects": {}}
    for s in sorted(by_subj):
        rows, index, per = [], collections.defaultdict(list), collections.Counter()
        for doc, _k, cid, raw in sorted(by_subj[s]):
            text, counts, why = clean_chunk(raw, listed)
            per.update(counts)
            if why:
                drops[s][why] += 1
                continue
            g = grams8(text)
            hits = collections.Counter(j for x in g for j in index.get(x, ()))
            if g and hits and max(hits.values()) / len(g) > DUP8_MAX:
                drops[s]["D-dup"] += 1
                continue
            for x in g:
                index[x].append(len(rows))
            rows.append({"text": text, "src": f"cid:{cid}", "kind": "raw_chunk", "doc_id": doc})
        if not rows:
            continue
        toks = count_tokens([r["text"] for r in rows], a.base, a.base_revision)
        left = sum(leftovers(r["text"]) for r in rows)
        d = out / s
        d.mkdir()
        write_jsonl(d / "train.jsonl", rows)
        man["subjects"][s] = {"docs": len({r["doc_id"] for r in rows}), "records": len(rows), "tokens": sum(toks),
                              "drops": dict(drops[s]), "matches": dict(per), "contacts_left": left,
                              "train_sha256": sha256(d / "train.jsonl")}
        print(f"SUBJ {s} " + json.dumps({k: man["subjects"][s][k] for k in ("docs", "records", "tokens")}), flush=True)
    man["unmapped_or_private_chunks"] = drops["_unmapped_or_private"]["chunks"]
    man["total_tokens"] = sum(v["tokens"] for v in man["subjects"].values())
    (out / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
    bad = sum(v["contacts_left"] for v in man["subjects"].values())
    print("SUBJ_BUILD " + json.dumps({"subjects": len(man["subjects"]), "total_tokens": man["total_tokens"],
                                      "contacts_left": bad}), flush=True)
    return 0 if not bad else 3


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--chunks", required=True)
    b.add_argument("--subjects", required=True)
    b.add_argument("--heldout-list", required=True)
    b.add_argument("--exclude-docs", default=None)
    b.add_argument("--private-names", default=None)
    b.add_argument("--base", default="Qwen/Qwen3-4B")
    b.add_argument("--base-revision", required=True)
    b.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"build": cmd_build}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
