"""Fallback C raw-text CPT corpus (director decision 2026-12-29T03:08:45Z, results/decisions.jsonl line 23).

Commands (Colab, CPU):
  build   raw v1-selection chunks -> C-a document filter (cid-level labels from k3prep relabel_expand, low-confidence
          documents excluded) -> held-out documents excluded -> C-b hygiene (repeated-5gram share > 0.50 dropped,
          markup/JSON dropped, byline and listed private names redacted) -> D1 via augcpt2.cap_traditions (fixed seed)
          -> chunk-disjoint val slice -> 14B self-replay (f8fcd87) at 30% of total tokens -> train.jsonl, val.jsonl,
          corpus_ids.jsonl, manifest.json. Real Qwen3 token counts; no padding to a token target.
  ccsheet 60 domain records of the built corpus, fixed seed, full text (C-c audit sheet, private).
  probesheet 60 random probe_test items with their full source chunk (probe validity sheet, private).
  probefilter keep only probe items an audit file marks grounded and whose chunk survived into the corpus.

Never overwrites an output. Private material: nothing here is committed or published.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
from pathlib import Path

from .augcpt2 import _BYLINE, _MARKUP, cap_traditions
from .selfreplay import select_by_budget
from .sftgen import chunk_id

REP5_MAX = 0.50          # C-b, fixed in decision 23 (the v2b repetition statistic)
REPLAY_SHARE = 0.30
REDACT = "[autor]"
# C-e3 (decision 2026-12-29T03:32:02Z, decisions.jsonl line 24): matches are DELETED, no placeholder token
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
_URL = re.compile(r"\b(?:https?://|ftp://|www\.)[^\s<>\"')\]]+", re.IGNORECASE)


def read_jsonl(p) -> list[dict]:
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def write_jsonl(p, rows) -> None:
    with Path(p).open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def sha256(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rep5_share(text: str) -> float:
    w = text.split()
    g = collections.Counter(tuple(w[i:i + 5]) for i in range(max(0, len(w) - 4)))
    return sum(n for n in g.values() if n > 1) / max(1, sum(g.values()))


def is_markup(text: str) -> bool:
    return len(_MARKUP.findall(text)) >= 2   # the generator-v2 rule (augcpt2.noise_reason)


def redact(text: str, listed: list[str]) -> tuple[str, int]:
    """Byline names (Prof./Por/Autor/by ... + 2-4 capitalised words) and listed private names -> [autor]."""
    n = 0

    def sub(m):
        nonlocal n
        n += 1
        return m.group(0)[: m.start(1) - m.start(0)] + REDACT

    text = _BYLINE.sub(sub, text)
    for name in listed:
        rx = re.compile(r"\b" + r"\s+".join(map(re.escape, name.split())) + r"\b", re.IGNORECASE)
        text, k = rx.subn(REDACT, text)
        n += k
    return text, n


def redact_contacts(text: str) -> tuple[str, list[str]]:
    """C-e3: delete e-mail addresses, then URLs; collapse runs of spaces (newlines kept). Returns (text, deleted)."""
    gone = [m.group(0) for m in _EMAIL.finditer(text)]
    text = _EMAIL.sub("", text)
    gone += [m.group(0) for m in _URL.finditer(text)]
    text = _URL.sub("", text)
    text = "\n".join(re.sub(r"[ \t]{2,}", " ", ln).strip() for ln in text.split("\n"))
    return text, gone


def count_tokens(texts: list[str], base: str, revision: str) -> list[int]:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base, revision=revision)
    return [len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts]


def cmd_build(a) -> int:
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: never overwrite, use a new dir")
    out.mkdir(parents=True, exist_ok=True)
    sel = read_jsonl(a.selection)
    labels = {str(x["cid"]): x for x in read_jsonl(a.labels)}
    low_docs = set()
    if a.low_confidence_docs:
        low_docs = {x.strip() for x in Path(a.low_confidence_docs).read_text(encoding="utf-8").splitlines()
                    if x.strip() and not x.startswith("#")}
    heldout = {x.strip() for x in Path(a.heldout_list).read_text(encoding="utf-8").splitlines()
               if x.strip() and not x.startswith("#")}
    listed = []
    if a.private_names and Path(a.private_names).exists():
        listed = [x.strip() for x in Path(a.private_names).read_text(encoding="utf-8").splitlines()
                  if x.strip() and not x.startswith("#")]
    excl_docs = set()
    if a.exclude_docs:
        excl_docs = {x.strip() for x in Path(a.exclude_docs).read_text(encoding="utf-8").splitlines()
                     if x.strip() and not x.startswith("#")}
    drops = collections.Counter()
    recs, excluded_texts, deleted, per_doc = [], [], [], collections.Counter()
    for c in sel:
        cid, doc = str(c["cid"]), str(c.get("doc_id"))
        lab = labels.get(cid)
        if lab is None:
            raise SystemExit(f"chunk {cid} has no label: fail closed")
        if not lab.get("domain"):
            drops["C-a_not_domain"] += 1
            continue
        if doc in low_docs:
            drops["C-a_low_confidence_doc"] += 1
            continue
        if doc in excl_docs:  # C-e1, right after C-a
            drops["C-e1_harmful_doc"] += 1
            excluded_texts.append(str(c["text"]))
            continue
        if doc in heldout:
            drops["heldout_doc"] += 1
            continue
        text = " ".join(str(c["text"]).split())
        text, n_red = redact(text, listed)
        drops["C-b_redactions"] += n_red
        if a.redact_contacts:  # C-e3: after name redaction, before the 5-gram and markup rules
            text, gone = redact_contacts(text)
            deleted += gone
            per_doc[doc] += len(gone)
        if rep5_share(text) > REP5_MAX:
            drops["C-b_repeated_5gram"] += 1
            continue
        if is_markup(text):
            drops["C-b_markup_json"] += 1
            continue
        recs.append({"text": text, "src": f"cid:{cid}", "kind": "raw_chunk", "_cat": lab["tradition"],
                     "_doc": doc, "_multi": bool(lab.get("multi"))})
    recs, cap = cap_traditions(recs, a.cap, random.Random(a.data_seed))
    print("RAWC_D1 " + json.dumps(cap.get("D1")), flush=True)
    rnd = random.Random(a.data_seed)
    val_ids = {r["src"] for r in rnd.sample(recs, max(1, len(recs) // 50))}
    train_dom = [r for r in recs if r["src"] not in val_ids]
    val = [r for r in recs if r["src"] in val_ids]
    allt = count_tokens([r["text"] for r in train_dom] + excluded_texts + deleted, a.base, a.base_revision)
    toks = allt[:len(train_dom)]
    ce1_tokens = sum(allt[len(train_dom):len(train_dom) + len(excluded_texts)])
    ce3_tokens = sum(allt[len(train_dom) + len(excluded_texts):])
    dom_tokens = sum(toks)
    for r, n in zip(train_dom, toks):
        r["n_tokens"] = n
    left = sum(len(_EMAIL.findall(r["text"])) + len(_URL.findall(r["text"])) for r in recs)
    excl_left = sum(1 for r in recs if r["_doc"] in excl_docs)
    ce = {"C-e1_docs": sorted(excl_docs), "C-e1_chunks": len(excluded_texts), "C-e1_tokens": ce1_tokens,
          "C-e1_chunks_left": excl_left, "C-e3_matches": len(deleted), "C-e3_tokens": ce3_tokens,
          "C-e3_per_doc": dict(per_doc.most_common()), "C-e3_matches_left": left}
    print("RAWC_CE " + json.dumps({k: v for k, v in ce.items() if k != "C-e3_per_doc"}), flush=True)
    if left or excl_left:
        raise SystemExit(f"C-e check failed: {left} contact matches, {excl_left} excluded-doc chunks left")
    replay_all = read_jsonl(a.replay)
    if any("n_tokens" not in r for r in replay_all):
        raise SystemExit("replay records need n_tokens (selfreplay gen output)")
    target = int(dom_tokens * REPLAY_SHARE / (1 - REPLAY_SHARE))
    replay, rep_tokens = select_by_budget(replay_all, target)
    docs = [{"text": r["text"], "src": r["src"], "kind": r["kind"]} for r in train_dom]
    docs += [{k: v for k, v in r.items() if k != "n_tokens"} for r in replay]
    random.Random(a.data_seed).shuffle(docs)
    write_jsonl(out / "train.jsonl", docs)
    write_jsonl(out / "val.jsonl", [{"text": r["text"], "src": r["src"], "kind": r["kind"]} for r in val])
    write_jsonl(out / "corpus_ids.jsonl", [{"cid": r["src"].split(":", 1)[1], "doc_id": r["_doc"],
                                            "tradition": r["_cat"], "multi": r["_multi"],
                                            "split": "val" if r["src"] in val_ids else "train",
                                            "n_tokens": r.get("n_tokens")} for r in recs])
    by_trad = collections.Counter()
    for r in train_dom:
        by_trad[r["_cat"]] += r["n_tokens"]
    multi_tok = sum(r["n_tokens"] for r in train_dom if r["_multi"])
    man = {"decision": "2026-12-29T03:08:45Z (decisions.jsonl line 23)", "selection_chunks": len(sel),
           "drops": dict(drops), "domain_records": len(recs), "train_domain_records": len(train_dom),
           "val_records": len(val), "domain_train_tokens": dom_tokens, "replay_records": len(replay),
           "replay_tokens": rep_tokens, "replay_share": round(rep_tokens / max(1, dom_tokens + rep_tokens), 4),
           "train_tokens": dom_tokens + rep_tokens, "tokenizer": f"{a.base}@{a.base_revision}",
           "domain_token_share_by_tradition": {t: round(v / max(1, dom_tokens), 4) for t, v in by_trad.most_common()},
           "multi_doc_token_share": round(multi_tok / max(1, dom_tokens), 4), "tradition_cap": cap,
           "replay_source": str(a.replay), "replay_sha256": sha256(a.replay),
           "train_sha256": sha256(out / "train.jsonl"), "val_sha256": sha256(out / "val.jsonl"),
           "rule5_deviation": "one rendering per fact (raw chunk), recorded in decision 23",
           "content_rules": {"decision": "2026-12-29T03:32:02Z (decisions.jsonl line 24)", **ce}}
    (out / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
    print("RAWC_BUILD " + json.dumps({k: man[k] for k in ("drops", "domain_records", "domain_train_tokens",
                                                            "replay_tokens", "replay_share", "multi_doc_token_share")},
                                     ensure_ascii=False), flush=True)
    return 0 if (cap.get("D1") or {}).get("pass") else 3


def _sheet(rows: list[dict], out_dir: Path, stem: str, max_bytes: int) -> None:
    from .k3prep import _parts
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{out_dir} is not empty: never overwrite")
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(r, ensure_ascii=False) + "\n" for r in rows]
    (out_dir / f"{stem}_sheet.jsonl").write_text("".join(lines), encoding="utf-8")
    man = {"rows": len(rows), "parts": _parts(lines, [r["item"] for r in rows], max_bytes, stem, out_dir)}
    (out_dir / f"{stem}_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(f"RAWC_SHEET {stem} " + json.dumps({"rows": len(rows), "parts": [p["rows"] for p in man["parts"]]}),
          flush=True)


def cmd_ccsheet(a) -> int:
    """C-c: 60 domain records (train + val) of the built corpus, fixed seed, full text, no labels shown."""
    dom = [r for f in ("train.jsonl", "val.jsonl") for r in read_jsonl(Path(a.corpus) / f) if r["kind"] == "raw_chunk"]
    pick = random.Random(a.seed).sample(dom, min(a.n, len(dom)))
    rows = [{"item": f"CC-{i:03d}", "src": r["src"], "text": r["text"]} for i, r in enumerate(pick)]
    _sheet(rows, Path(a.out_dir), "cc", a.max_part_bytes)
    return 0


def cmd_probesheet(a) -> int:
    """Probe validity: 60 random probe_test items with question, gold and the FULL source chunk."""
    chunks = {}
    with Path(a.chunks).open(encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip():
                c = json.loads(ln)
                chunks[chunk_id(c)] = c["text"]
    items = read_jsonl(a.probe)
    pick = random.Random(a.seed).sample(items, min(a.n, len(items)))
    rows = [{"item": f"PV-{i:03d}", "id": it["id"], "question": it["question"], "gold": it["gold"],
             "source_chunk": chunks.get(str(it["src"]).split(":", 1)[-1], "")} for i, it in enumerate(pick)]
    missing = sum(1 for r in rows if not r["source_chunk"])
    if missing:
        raise SystemExit(f"{missing} probe items have no source chunk: fail closed")
    _sheet(rows, Path(a.out_dir), "pv", a.max_part_bytes)
    return 0


def cmd_probefilter(a) -> int:
    """Keep probe items marked grounded in the audit file (if given) whose chunk is in the built corpus."""
    # the FINAL files (after D2 decontamination), not corpus_ids.jsonl, which is written before D2
    kept_cids = {str(r["src"]).split(":", 1)[1] for f in ("train.jsonl", "val.jsonl")
                 for r in read_jsonl(Path(a.corpus) / f) if r.get("kind") == "raw_chunk"}
    grounded = None
    if a.audit:
        grounded = {x["id"] for x in read_jsonl(a.audit) if x.get("verdict") == "grounded"}
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwrite")
    items = read_jsonl(a.probe)
    keep = [it for it in items if str(it["src"]).split(":", 1)[-1] in kept_cids
            and (grounded is None or it["id"] in grounded)]
    write_jsonl(out, keep)
    print("RAWC_PROBE " + json.dumps({"in": len(items), "kept": len(keep), "audit": bool(a.audit)}), flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--selection", required=True, help="selection_v1.jsonl (cid, doc_id, title, text)")
    b.add_argument("--labels", required=True, help="cid-level labels from k3prep relabel_expand")
    b.add_argument("--low-confidence-docs", default=None, help="doc_id list excluded by C-a")
    b.add_argument("--heldout-list", required=True)
    b.add_argument("--exclude-docs", default=None, help="doc_id list excluded by a director content rule")
    b.add_argument("--redact-contacts", action="store_true", help="redact e-mail addresses and URLs")
    b.add_argument("--private-names", default=None)
    b.add_argument("--replay", required=True, help="f8fcd87 14B self-replay records (with n_tokens)")
    b.add_argument("--base", default="Qwen/Qwen3-14B")
    b.add_argument("--base-revision", required=True)
    b.add_argument("--cap", type=float, default=0.20)
    b.add_argument("--data-seed", type=int, default=42)
    b.add_argument("--out", required=True)
    c = sub.add_parser("ccsheet")
    c.add_argument("--corpus", required=True)
    c.add_argument("--out-dir", required=True)
    c.add_argument("--n", type=int, default=60)
    c.add_argument("--seed", type=int, default=42)
    c.add_argument("--max-part-bytes", type=int, default=56000)
    p = sub.add_parser("probesheet")
    p.add_argument("--probe", required=True)
    p.add_argument("--chunks", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--n", type=int, default=60)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-part-bytes", type=int, default=56000)
    f = sub.add_parser("probefilter")
    f.add_argument("--probe", required=True)
    f.add_argument("--corpus", required=True)
    f.add_argument("--audit", default=None, help="jsonl {id, verdict: grounded|ungrounded}")
    f.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"build": cmd_build, "ccsheet": cmd_ccsheet, "probesheet": cmd_probesheet,
            "probefilter": cmd_probefilter}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
