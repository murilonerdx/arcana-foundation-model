"""Enochian-only raw-text CPT corpus for the Qwen3-4B specialist (decision 2026-12-29T04:16:47Z, decisions.jsonl line 25).

Commands (Colab, CPU except where noted):
  select  every chunk of the candidate docs (configs/k3/eno_docs_v1.txt) from chunks.jsonl, in file order
  build   C-a (doc labels: domain=yes, confidence=high, tradition enochiano/liber_loagaeth) -> C-x (held-out list and
          bench v3 dev/test source docs) -> C-e1 (excluded docs) -> C-b (private names + bylines, C-b5 'por/by Name
          Name' anywhere) -> C-e3 (e-mails, URLs deleted) -> C-b4 (scheme-less domains deleted) -> C-b
          (repeated-5gram > 0.50, markup/JSON dropped) -> D-dup (8-gram overlap > 0.50 with an earlier-kept chunk, order
          doc_id then chunk index) -> 6M-token cap by whole documents (seed 42) -> chunk-disjoint val slice ->
          train.jsonl, val.jsonl, corpus_ids.jsonl, manifest.json (domain only; replay is mixed in later)
  tout    delete the T-out cloze sentences from the training text, drop T-out items that leak through any remaining
          chunk (> 0.50 of the sentence's 8-grams), write a NEW corpus dir and the final cloze files
  mix     add Qwen3-4B self-replay (selfreplay gen output with n_tokens) at 0.30 of training tokens -> NEW dir
Never overwrites an output. Private material: nothing here is committed or published.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
import shutil
from pathlib import Path

from .enocloze import norm
from .rawcorpus import (
    REDACT,
    count_tokens,
    is_markup,
    read_jsonl,
    redact,
    redact_contacts,
    rep5_share,
    sha256,
    write_jsonl,
)
from .selfreplay import select_by_budget
from .sftgen import chunk_id

ENO_TRADS = {"enochiano", "liber_loagaeth"}
# C-b4 (line 25): scheme-less domains, deleted
_DOMAIN = re.compile(r"\b[a-z0-9-]+(\.[a-z0-9-]+)*\.(com|org|net|br|info|io)(\.br)?\b(/[^\s]*)?", re.IGNORECASE)
# C-b5 (line 25): 'por/by <Capitalised Name> <Capitalised Name>' anywhere, redacted
_CAP = r"[A-ZÁÉÍÓÚÂÊÔÃÕÇ][a-záéíóúâêôãõç'-]+"
_BYLINE2 = re.compile(rf"\b(?:[Pp]or|[Bb]y)\s+({_CAP}\s+{_CAP})")
# C-b6 (stricter-only hygiene after the line-25 relabel flagged a phone number): phone numbers deleted. Conservative so
# Enochian number tables and year ranges survive: keyword-led numbers, +country numbers, (area) numbers, BR mobiles.
_PHONE = re.compile(r"(?i)\b(?:tel|fone|telefone|whats(?:app)?|zap|cel|celular|phone)\b[\s:.]*[\d\s().+-]{8,}\d"
                    r"|\+\d{1,3}[\s.-]?\(?\d{2,3}\)?[\s.-]?\d{4,5}[\s.-]?\d{4}\b"
                    r"|\(\d{2,3}\)\s?\d{4,5}[\s.-]?\d{4}\b"
                    r"|\b9\d{4}-\d{4}\b")
DUP8_MAX = 0.50
MAX_DOMAIN_TOKENS = 6_000_000
REPLAY_SHARE = 0.30


def clean_chunk(text: str, listed: list[str]) -> tuple[str, dict, str | None]:
    """C-b names/bylines, C-b5, C-e3, C-b4, C-b6 then the C-b drop rules. Returns (text, match counts, drop reason)."""
    text = " ".join(text.split())
    text, n = redact(text, listed)
    text, n5 = _BYLINE2.subn(lambda m: m.group(0)[: m.start(1) - m.start(0)] + REDACT, text)
    text, gone = redact_contacts(text)
    n4 = len(_DOMAIN.findall(text))
    text = " ".join(_DOMAIN.sub("", text).split())
    n6 = len(_PHONE.findall(text))
    text = " ".join(_PHONE.sub("", text).split())
    counts = {"names": n, "C-b5": n5, "C-e3": len(gone), "C-b4": n4, "C-b6_phone": n6}
    if rep5_share(text) > 0.50:
        return text, counts, "C-b_repeated_5gram"
    if is_markup(text):
        return text, counts, "C-b_markup_json"
    return text, counts, None


def leftovers(text: str) -> int:
    return len(_DOMAIN.findall(text)) + len(redact_contacts(text)[1]) + len(_PHONE.findall(text))


def lines(p) -> set[str]:
    return {x.strip() for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip() and not x.startswith("#")}


def grams8(text: str) -> set[int]:
    w = norm(text).split()
    return {hash(" ".join(w[i:i + 8])) for i in range(max(0, len(w) - 7))}


def cmd_select(a) -> int:
    docs = lines(a.docs)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwrite")
    n = 0
    with out.open("w", encoding="utf-8") as f, Path(a.chunks).open(encoding="utf-8") as fh:
        for k, ln in enumerate(fh):
            if not ln.strip():
                continue
            c = json.loads(ln)
            if str(c.get("doc_id")) in docs:
                f.write(json.dumps({"cid": chunk_id(c), "doc_id": c["doc_id"], "idx": k, "title": c.get("title"),
                                    "text": c["text"]}, ensure_ascii=False) + "\n")
                n += 1
    print("ENO_SELECT " + json.dumps({"candidate_docs": len(docs), "chunks": n}), flush=True)
    return 0


def cmd_build(a) -> int:
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: never overwrite")
    out.mkdir(parents=True, exist_ok=True)
    sel = sorted(read_jsonl(a.selection), key=lambda c: (str(c["doc_id"]), c["idx"]))
    labels = {str(x["doc_id"]): x for x in read_jsonl(a.doc_labels)}
    excl = lines(a.exclude_docs) if a.exclude_docs else set()
    held = lines(a.heldout_list)
    listed = sorted(lines(a.private_names)) if a.private_names and Path(a.private_names).exists() else []
    drops, per_doc = collections.Counter(), collections.defaultdict(collections.Counter)
    # fail closed, except docs C-x removes anyway (their label cannot change the corpus; director decision required)
    missing = sorted({str(c["doc_id"]) for c in sel} - set(labels) - held)
    if missing:
        raise SystemExit(f"{len(missing)} candidate docs have no label (fail closed), e.g. {missing[:3]}")
    recs, gram_index = [], collections.defaultdict(list)
    for c in sel:
        doc = str(c["doc_id"])
        if doc not in labels:          # held-out by construction (checked above)
            drops["C-x_unlabelled_heldout"] += 1
            continue
        lab = labels[doc]
        if not (lab.get("domain") == "yes" and lab.get("confidence") == "high" and lab.get("tradition") in ENO_TRADS):
            drops["C-a"] += 1
            continue
        if doc in held:
            drops["C-x_heldout_or_bench_v3"] += 1
            continue
        if doc in excl:
            drops["C-e1"] += 1
            continue
        text, counts, why = clean_chunk(str(c["text"]), listed)
        per_doc[doc].update(counts)
        if why:
            drops[why] += 1
            continue
        g = grams8(text)
        hits = collections.Counter(j for x in g for j in gram_index.get(x, ()))
        if g and hits and max(hits.values()) / len(g) > DUP8_MAX:
            drops["D-dup"] += 1
            continue
        k = len(recs)
        for x in g:
            gram_index[x].append(k)
        recs.append({"text": text, "src": f"cid:{c['cid']}", "kind": "raw_chunk", "_doc": doc,
                     "_trad": lab["tradition"]})
    toks = count_tokens([r["text"] for r in recs], a.base, a.base_revision)
    for r, n in zip(recs, toks):
        r["n_tokens"] = n
    total = sum(toks)
    downsampled = None
    if total > MAX_DOMAIN_TOKENS:
        by = collections.defaultdict(list)
        for r in recs:
            by[r["_doc"]].append(r)
        order = sorted(by)
        random.Random(a.data_seed).shuffle(order)
        keep, t = set(), 0
        for d in order:
            s = sum(r["n_tokens"] for r in by[d])
            if t + s <= MAX_DOMAIN_TOKENS:
                keep.add(d)
                t += s
        downsampled = {"before_tokens": total, "docs_before": len(by), "docs_kept": len(keep)}
        recs = [r for r in recs if r["_doc"] in keep]
    rnd = random.Random(a.data_seed)
    val_ids = {r["src"] for r in rnd.sample(recs, max(1, len(recs) // 50))}
    train = [r for r in recs if r["src"] not in val_ids]
    val = [r for r in recs if r["src"] in val_ids]
    left = sum(len(_DOMAIN.findall(r["text"])) + len(redact_contacts(r["text"])[1]) + len(_PHONE.findall(r["text"]))
               for r in recs)
    bad_docs = sum(1 for r in recs if r["_doc"] in held or r["_doc"] in excl)
    write_jsonl(out / "train.jsonl", [{"text": r["text"], "src": r["src"], "kind": r["kind"]} for r in train])
    write_jsonl(out / "val.jsonl", [{"text": r["text"], "src": r["src"], "kind": r["kind"]} for r in val])
    write_jsonl(out / "corpus_ids.jsonl", [{"cid": r["src"].split(":", 1)[1], "doc_id": r["_doc"], "tradition": r["_trad"],
                                            "split": "val" if r["src"] in val_ids else "train",
                                            "n_tokens": r["n_tokens"]} for r in recs])
    man = {"decision": "2026-12-29T04:16:47Z (decisions.jsonl line 25)", "selection_chunks": len(sel),
           "drops": dict(drops), "domain_records": len(recs), "train_records": len(train), "val_records": len(val),
           "domain_train_tokens": sum(r["n_tokens"] for r in train), "docs": len({r["_doc"] for r in recs}),
           "downsampled": downsampled,
           "c_x_no_label_needed": sorted({str(c["doc_id"]) for c in sel} - set(labels)),
           "tokenizer": f"{a.base}@{a.base_revision}",
           "per_doc_matches": {d: dict(v) for d, v in per_doc.items() if sum(v.values())},
           "checks": {"contacts_domains_left": left, "excluded_or_heldout_docs_left": bad_docs},
           "train_sha256": sha256(out / "train.jsonl")}
    (out / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
    print("ENO_BUILD " + json.dumps({k: man[k] for k in ("drops", "domain_records", "domain_train_tokens", "docs",
                                                          "downsampled", "checks")}), flush=True)
    return 0 if not left and not bad_docs else 3


def cmd_tout(a) -> int:
    """T-out: delete each T-out sentence (term restored) from its training chunk; drop leaking items."""
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: never overwrite")
    out.mkdir(parents=True, exist_ok=True)
    src, cz = Path(a.corpus), Path(a.cloze_dir)
    train = read_jsonl(src / "train.jsonl")
    items = {sp: read_jsonl(cz / f"cloze_{sp}.jsonl") for sp in ("dev", "test")}
    by_cid = collections.defaultdict(list)
    for xs in items.values():
        for x in xs:
            if x["subset"] == "out":
                by_cid[x["cid"]].append(x)
    deleted = 0
    for r in train:
        if r.get("kind") != "raw_chunk":
            continue
        for x in by_cid.get(r["src"].split(":", 1)[1], ()):
            s = x["passage"].replace("____", x["answer"])
            if s in r["text"]:
                r["text"] = " ".join(r["text"].replace(s, " ").split())
                deleted += 1
            else:
                x["_missing"] = True
    gram_index = collections.defaultdict(set)
    for k, r in enumerate(train):
        if r.get("kind") == "raw_chunk":
            for g in grams8(r["text"]):
                gram_index[g].add(k)
    rep = {"deleted_sentences": deleted}
    for sp, xs in items.items():
        kept, leak, miss = [], 0, 0
        for x in xs:
            if x["subset"] == "out":
                if x.get("_missing"):
                    miss += 1
                    continue
                g = grams8(x["passage"].replace("____", x["answer"]))
                hits = collections.Counter(k for y in g for k in gram_index.get(y, ()))
                if g and hits and max(hits.values()) / len(g) > 0.50:
                    leak += 1
                    continue
            kept.append({k: v for k, v in x.items() if not k.startswith("_")})
        write_jsonl(out / f"cloze_{sp}.jsonl", kept)
        rep[sp] = {"in": sum(x["subset"] == "in" for x in kept), "out": sum(x["subset"] == "out" for x in kept),
                   "out_leak_dropped": leak, "out_sentence_not_found": miss}
    write_jsonl(out / "train.jsonl", train)
    shutil.copyfile(src / "val.jsonl", out / "val.jsonl")
    shutil.copyfile(src / "corpus_ids.jsonl", out / "corpus_ids.jsonl")
    man = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
    man["tout"] = rep
    man["train_sha256"] = sha256(out / "train.jsonl")
    (out / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
    print("ENO_TOUT " + json.dumps(rep), flush=True)
    return 0


def cmd_mix(a) -> int:
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: never overwrite")
    out.mkdir(parents=True, exist_ok=True)
    src = Path(a.corpus)
    dom = read_jsonl(src / "train.jsonl")
    toks = count_tokens([r["text"] for r in dom], a.base, a.base_revision)
    dom_tokens = sum(toks)
    replay_all = read_jsonl(a.replay)
    target = int(dom_tokens * REPLAY_SHARE / (1 - REPLAY_SHARE))
    replay, rep_tokens = select_by_budget(replay_all, target)
    docs = dom + [{k: v for k, v in r.items() if k != "n_tokens"} for r in replay]
    random.Random(a.data_seed).shuffle(docs)
    write_jsonl(out / "train.jsonl", docs)
    for f in ("val.jsonl", "corpus_ids.jsonl"):
        shutil.copyfile(src / f, out / f)
    man = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
    man["mix"] = {"domain_train_tokens_after_tout": dom_tokens, "replay_records": len(replay), "replay_tokens": rep_tokens,
                  "replay_share": round(rep_tokens / max(1, dom_tokens + rep_tokens), 4),
                  "train_tokens": dom_tokens + rep_tokens, "replay_source": str(a.replay),
                  "replay_sha256": sha256(a.replay)}
    man["train_sha256"] = sha256(out / "train.jsonl")
    man["val_sha256"] = sha256(out / "val.jsonl")
    (out / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
    print("ENO_MIX " + json.dumps(man["mix"]), flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--chunks", required=True)
    s.add_argument("--docs", required=True)
    s.add_argument("--out", required=True)
    b = sub.add_parser("build")
    b.add_argument("--selection", required=True)
    b.add_argument("--doc-labels", required=True, help="doc-level labels {doc_id, domain, tradition, confidence}")
    b.add_argument("--heldout-list", required=True)
    b.add_argument("--exclude-docs", default=None)
    b.add_argument("--private-names", default=None)
    b.add_argument("--base", default="Qwen/Qwen3-4B")
    b.add_argument("--base-revision", required=True)
    b.add_argument("--data-seed", type=int, default=42)
    b.add_argument("--out", required=True)
    t = sub.add_parser("tout")
    t.add_argument("--corpus", required=True)
    t.add_argument("--cloze-dir", required=True)
    t.add_argument("--out", required=True)
    m = sub.add_parser("mix")
    m.add_argument("--corpus", required=True)
    m.add_argument("--replay", required=True)
    m.add_argument("--base", default="Qwen/Qwen3-4B")
    m.add_argument("--base-revision", required=True)
    m.add_argument("--data-seed", type=int, default=42)
    m.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"select": cmd_select, "build": cmd_build, "tout": cmd_tout, "mix": cmd_mix}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
