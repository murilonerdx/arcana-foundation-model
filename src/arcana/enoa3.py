"""Enochian corpus build A3 (decisions.jsonl line 30; attempt 2 = A3b per line 31: whole-word adverts, anchored credit lines).

A3 = build A2 + mechanical rules R6-R9, then R4 again. A2 and A are read only.
Rules are fixed before the seed-44 C-c sample is drawn.

R6  strip 'Frater/Soror/Fr.' plus the 1-3 capitalised words after it; drop translator/editor credit lines.
R7  strip the surname that follows the '[autor]' placeholder.
R8  drop lines shaped like bibliographic citations, and ISBN lines.
R9a strip '<hr/>' tags.   R9b drop records containing a phrase from a fixed advert list.
R4  drop records shorter than 80 characters after R6-R9.
Guards: tokens removed by R6-R9 <= 5% of A2 train tokens, else rc 4 (no decision);
post-build scan must find 0 hits for the four targeted patterns, else rc 3.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from .enoa2 import has_lexicon_term, load_lexicon
from .enocloze import read_jsonl, write_jsonl
from .rawcorpus import count_tokens

_CAPW = r"[A-ZÀ-Ý][\w'’.-]*"
R6_NAME = re.compile(r"\b(?:Frater|Soror|Fr\.)\s+" + _CAPW + r"(?:\s+" + _CAPW + r"){0,2}")
R6_CREDIT = re.compile(r"^[ \t]*(?i:tradu[çc][ãa]o|traduzido por|tradutor|translated by|translator|edited by|"
                       r"editado por|revisado por|revis[ãa]o de texto)[ \t]*(?:(?i::|de\b|por\b|by\b))?[ \t]*"
                       r"[A-ZÀ-Ý][^\n]*\n?", re.MULTILINE)
R7_SURNAME = re.compile(r"(\[autor\])\s+[A-ZÀ-Ý][a-zà-ÿ]{2,}(?:\s+[A-ZÀ-Ý][a-zà-ÿ]{2,})?")
R8_CITATION = re.compile(r"^[^\n]*\b[A-ZÀ-Ý][a-zà-ÿ]+,\s+[A-ZÀ-Ý][a-zà-ÿ]+\.?,?\s+[^.\n]{3,80}\.\s*(?:\(?\d{4}|[A-ZÀ-Ý][a-zà-ÿ]+:)"
                         r"[^\n]*\n?", re.MULTILINE)
R8_ISBN = re.compile(r"^[^\n]*\bISBN\b[^\n]*\n?", re.IGNORECASE | re.MULTILINE)
R9_HR = re.compile(r"<hr\s*/?>", re.IGNORECASE)
ADVERTS = ("Neste livro", "Você aprenderá", "Voce aprendera", "In this book you", "Order now", "Compre", "Adquira já",
           "Garanta já", "available from", "disponível em nossa loja")
R9_ADVERT = re.compile("|".join(r"\b" + re.escape(a) + r"\b" for a in ADVERTS), re.IGNORECASE)
MIN_CHARS = 80
TOKEN_GUARD = 0.05
SCAN = {"frater": R6_NAME, "autor_surname": R7_SURNAME, "citation": R8_CITATION, "hr": re.compile(r"(<hr\s*/?>\s*){1,}", re.IGNORECASE),
        "advert": R9_ADVERT}


def clean_a3(text: str) -> tuple[str | None, str | None, Counter]:
    c: Counter = Counter()
    if R9_ADVERT.search(text):
        return None, "R9b_advert", c
    for key, rx, rep in (("R6_name", R6_NAME, ""), ("R6_credit", R6_CREDIT, ""), ("R7_surname", R7_SURNAME, r"\1"),
                         ("R8_citation", R8_CITATION, ""), ("R8_isbn", R8_ISBN, ""), ("R9a_hr", R9_HR, "")):
        text, n = rx.subn(rep, text)
        c[key] += n
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) < MIN_CHARS:
        return None, "R4_short", c
    return text, None, c


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="build A2 corpus dir (train.jsonl, val.jsonl)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lexicon", default="configs/k3/eno_lexicon_v1.txt")
    ap.add_argument("--base", default="Qwen/Qwen3-4B")
    ap.add_argument("--base-revision", default="1cfa9a7208912126459214e8b04321603b3df60c")
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    if out.resolve() == src.resolve() or (out.exists() and any(out.iterdir())):
        raise SystemExit("A3_REFUSE: output dir must be new and empty (A2/A are never overwritten)")
    out.mkdir(parents=True, exist_ok=True)
    lex = load_lexicon(a.lexicon)
    strips, drops, lex_dropped = Counter(), Counter(), 0
    advert_hits, r4_split, lex_list = Counter(), Counter(), []
    man: dict = {"rules": "R6-R9 + R4 (decisions.jsonl line 30)", "source": str(src)}
    for split in ("train", "val"):
        rows, keep = read_jsonl(src / f"{split}.jsonl"), []
        for r in rows:
            t, why, c = clean_a3(str(r["text"]))
            strips.update(c)
            if why:
                drops[why] += 1
                if why == "R9b_advert":
                    advert_hits.update(a for a in ADVERTS
                                       if re.search(r"\b" + re.escape(a) + r"\b", str(r["text"]), re.IGNORECASE))
                if why == "R4_short":
                    r4_split["already_short" if len(str(r["text"]).strip()) < MIN_CHARS else "emptied_by_strip"] += 1
                if has_lexicon_term(str(r["text"]), lex):
                    lex_dropped += 1
                    lex_list.append({"src": r.get("src"), "why": why})
                continue
            keep.append({**r, "text": t})
        write_jsonl(out / f"{split}.jsonl", keep)
        man[f"{split}_in"], man[f"{split}_out"] = len(rows), len(keep)
        if split == "train":
            before = sum(count_tokens([str(r["text"]) for r in rows], a.base, a.base_revision))
            after = sum(count_tokens([k["text"] for k in keep], a.base, a.base_revision))
            man.update({"train_tokens_a2": before, "train_tokens": after,
                        "removed_frac": round((before - after) / max(1, before), 4)})
    scan = {k: sum(bool(rx.search(r["text"])) for s in ("train", "val") for r in read_jsonl(out / f"{s}.jsonl"))
            for k, rx in SCAN.items()}
    man.update({"strips": dict(strips), "drops": dict(drops), "dropped_with_lexicon_term": lex_dropped,
                "dropped_lexicon_records": lex_list, "advert_phrase_hits": dict(advert_hits), "r4_split": dict(r4_split),
                "scan_hits": scan, "token_guard": TOKEN_GUARD})
    (out / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
    print("ENO_A3 " + json.dumps(man, ensure_ascii=False), flush=True)
    if man["removed_frac"] > TOKEN_GUARD:
        return 4
    return 3 if any(scan.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
