"""Enochian corpus build A2 (decisions.jsonl line 29).

A2 = build A (corpus_d2) + five mechanical hygiene rules, nothing else changed.
Build A is read only; A2 is written to a new directory.

R1  strip the running page header of one PT-BR manual (matched on its title string,
    never on a person name) and drop that manual's title/credit page records.
R2  drop copyright / imprint lines.
R3  strip browser-print timestamp lines and bare URL lines.
R4  drop records shorter than 80 characters after R1-R3.
R5  drop records whose digit-token ratio is > 0.25 unless they contain a term of the
    Enochian entity lexicon (configs/k3/eno_lexicon_v1.txt).
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from .enocloze import read_jsonl, write_jsonl
from .rawcorpus import count_tokens

MANUAL_TITLE = "Super Apostila de Magia Enochiana"
_R1_HEADER = re.compile(r"^[^\n]{0,80}?·\s*" + re.escape(MANUAL_TITLE) + r"[^\n]*?completa\s*\d*\s*", re.MULTILINE)
_R1_TITLE_PAGE = re.compile(r"Manual prático completo\s*·", re.IGNORECASE)
_R2_LINE = re.compile(r"^[^\n]*(©|\bcopyright\b|all rights reserved|direitos reservados)[^\n]*\n?", re.IGNORECASE | re.MULTILINE)
_R3_TS = re.compile(r"^[^\n]*\b\d{2}/\d{2}/\d{2,4},?\s+\d{1,2}:\d{2}\b[^\n]*\n?", re.MULTILINE)
_R3_URL = re.compile(r"^\s*(https?://|www\.)\S+\s*$\n?", re.IGNORECASE | re.MULTILINE)
MIN_CHARS = 80
DIGIT_MAX = 0.25


def load_lexicon(p) -> set[str]:
    return {ln.strip().upper() for ln in Path(p).read_text(encoding="utf-8").splitlines() if ln.strip()}


def digit_ratio(text: str) -> float:
    ws = text.split()
    return sum(w.strip(".,;:()[]").isdigit() for w in ws) / max(1, len(ws))


def has_lexicon_term(text: str, lex: set[str]) -> bool:
    up = text.upper()
    words = set(re.findall(r"[A-Z]{3,}", up))
    return bool(words & lex) or any(" " in t and t in up for t in lex)


def clean_a2(text: str, lex: set[str]) -> tuple[str | None, str | None, Counter]:
    """Return (text or None, drop_reason, per-rule strip counts)."""
    c: Counter = Counter()
    if MANUAL_TITLE in text and _R1_TITLE_PAGE.search(text):
        return None, "R1_title_page", c
    text, n = _R1_HEADER.subn("", text)
    c["R1_header"] += n
    text, n = _R2_LINE.subn("", text)
    c["R2_line"] += n
    text, n = _R3_TS.subn("", text)
    c["R3_ts"] += n
    text, n = _R3_URL.subn("", text)
    c["R3_url"] += n
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) < MIN_CHARS:
        return None, "R4_short", c
    if digit_ratio(text) > DIGIT_MAX and not has_lexicon_term(text, lex):
        return None, "R5_digits", c
    return text, None, c


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="build A corpus_d2 dir (train.jsonl, val.jsonl)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lexicon", default="configs/k3/eno_lexicon_v1.txt")
    ap.add_argument("--base", default="Qwen/Qwen3-4B")
    ap.add_argument("--base-revision", default="1cfa9a7208912126459214e8b04321603b3df60c")
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    if out.resolve() == src.resolve() or (out.exists() and any(out.iterdir())):
        raise SystemExit("A2_REFUSE: output dir must be new and empty (build A is never overwritten)")
    out.mkdir(parents=True, exist_ok=True)
    lex = load_lexicon(a.lexicon)
    strips, drops, man = Counter(), Counter(), {"rules": "R1-R5 (decisions.jsonl line 29)", "source": str(src)}
    for split in ("train", "val"):
        keep = []
        rows = read_jsonl(src / f"{split}.jsonl")
        for r in rows:
            t, why, c = clean_a2(str(r["text"]), lex)
            strips.update(c)
            if why:
                drops[why] += 1
                continue
            keep.append({**r, "text": t})
        write_jsonl(out / f"{split}.jsonl", keep)
        man[f"{split}_in"], man[f"{split}_out"] = len(rows), len(keep)
        if split == "train":
            man["train_tokens"] = sum(count_tokens([k["text"] for k in keep], a.base, a.base_revision))
    left = sum(MANUAL_TITLE in json.dumps(r, ensure_ascii=False) and bool(_R1_HEADER.search(r["text"]))
               for s in ("train", "val") for r in read_jsonl(out / f"{s}.jsonl"))
    man.update({"strips": dict(strips), "drops": dict(drops), "r1_header_left": left, "lexicon_terms": len(lex)})
    (out / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
    print("ENO_A2 " + json.dumps(man, ensure_ascii=False), flush=True)
    return 3 if left else 0


if __name__ == "__main__":
    raise SystemExit(main())
