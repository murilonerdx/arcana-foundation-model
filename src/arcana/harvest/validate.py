"""Validation agent: decides whether a fetched Document enters the archive, and under which rights.

Checks, in order (first failure rejects, reason recorded in state):
    size -> block/login wall -> spam/commercial -> language -> quality -> relevance
    -> exact dedupe (sha256 of normalized text) -> near-dupe (MinHash of 5-word shingles vs past harvests)
    -> corpus duplicate (normalized title vs data/inventory/catalog.jsonl, book-like sources only)
License classes: public_domain | cc_by_sa | copyrighted_unknown.
copyrighted_unknown is accepted for RAG only (cited, never trained on): train_eligible=False.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..rag import fold
from ..textutil import guess_language, jaccard, normalize_title, quality_score, shingles
from .config import BLOCK_SIGNALS, LEXICON, SPAM_PATTERNS, Limits
from .sources import Document, topic_words

TRAINABLE = {"public_domain", "cc_by_sa"}
LANGS = {"en", "pt", "es", "la", "fr"}
BOOK_SOURCES = {"archive", "gutenberg"}

_P = 4294967311  # prime > 2^32
_rng = np.random.default_rng(20261224)
_A = _rng.integers(1, 2**32 - 1, size=64, dtype=np.uint64)
_B = _rng.integers(0, 2**32 - 1, size=64, dtype=np.uint64)


def normalize_text(t: str) -> str:
    return re.sub(r"\s+", " ", fold(t)).strip()


def text_sha(t: str) -> str:
    return hashlib.sha256(normalize_text(t).encode("utf-8")).hexdigest()


def minhash(t: str, k: int = 5, max_chars: int = 300_000) -> list[int]:
    toks = re.findall(r"[^\W_]+", fold(t[:max_chars]))
    if len(toks) < k:
        toks = toks + [""] * (k - len(toks))
    hs = {int.from_bytes(hashlib.md5(" ".join(toks[i:i + k]).encode()).digest()[:4], "little")
          for i in range(len(toks) - k + 1)}
    h = np.fromiter(hs, dtype=np.uint64)
    sig = ((_A[:, None] * h[None, :] + _B[:, None]) % _P).min(axis=1)
    return [int(x) for x in sig]


def minhash_sim(a: list[int], b: list[int]) -> float:
    return sum(1 for x, y in zip(a, b) if x == y) / max(len(a), 1)


def relevance(text: str, title: str, topic: str, query: str) -> dict:
    f = fold(text[:400_000])
    words = max(len(f.split()), 1)
    tw = [w[:6] for w in topic_words(topic, query)]
    t_hits = sum(len(re.findall(r"\b" + re.escape(w), f)) for w in tw)
    ftopic = fold(topic + " " + query)
    # the head word of the topic NAME (last one: surname / main noun) must occur as a word-prefix match:
    # "Dee" must not match "deep"/"deer"; first names may be spelled old-style ("Iohn Dee")
    name_words = topic_words(topic)
    name_ok = not name_words or re.search(r"\b" + re.escape(name_words[-1]), f) is not None
    # lexicon stems that merely repeat the topic name ("john dee" for topic John Dee) do not count
    lex = [s for s in LEXICON if s not in ftopic and not any(s in w or w in s for w in tw)]
    distinct = [s for s in lex if s in f]
    l_hits = sum(f.count(s) for s in distinct)
    ft = fold(title or "")
    t = min(1.0, t_hits * 1000 / words / 3)
    lx = min(1.0, l_hits * 1000 / words / 10)
    title_bonus = 0.2 if any(w in ft for w in tw) else 0.0
    return {"score": round(min(1.0, 0.45 * t + 0.35 * lx + title_bonus), 3), "topic_hits": t_hits,
            "lexicon_hits": l_hits, "lexicon_distinct": len(distinct), "words": words, "name_ok": name_ok,
            "lexicon_per_1k": round(l_hits * 1000 / words, 2)}


def spam_score(doc: Document) -> dict:
    f = fold(doc.text[:200_000])
    hits = [p for p in SPAM_PATTERNS if p in f]
    phones = len(re.findall(r"\+\d{2,3}[\s-]?\d{3}[\s-]?\d{3,4}[\s-]?\d{3,4}", doc.text[:200_000]))
    return {"hits": hits, "phones": phones, "link_density": round(doc.link_density, 3)}


class CorpusIndex:
    """Normalized-title shingles of the private corpus catalog (to avoid re-harvesting books we already have)."""

    def __init__(self, catalog: Path | None):
        self.items: list[tuple[str, set]] = []
        self.shas: set[str] = set()
        if catalog and Path(catalog).exists():
            for line in open(catalog, encoding="utf-8"):
                e = json.loads(line)
                if e.get("sha256"):
                    self.shas.add(e["sha256"])
                key = normalize_title(e.get("title") or e.get("name") or "")
                if len(key) >= 8:
                    self.items.append((e.get("rel_path") or e.get("url") or "", shingles(key, 2)))

    def title_match(self, title: str, threshold: float = 0.85) -> str | None:
        s = shingles(normalize_title(title), 2)
        if len(s) < 2:
            return None
        for rel, sh in self.items:
            if jaccard(s, sh) >= threshold:
                return rel
        return None


@dataclass
class Verdict:
    accepted: bool
    reason: str
    language: str = "unk"
    quality: float = 0.0
    relevance: dict = field(default_factory=dict)
    spam: dict = field(default_factory=dict)
    license: str = "copyrighted_unknown"
    license_basis: str = ""
    train_eligible: bool = False
    rag_only: bool = True
    sha256: str = ""
    minhash: list[int] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)


class ValidationAgent:
    def __init__(self, limits: Limits, state, corpus: CorpusIndex):
        self.limits, self.state, self.corpus = limits, state, corpus

    def validate(self, doc: Document, topic: str, query: str) -> Verdict:
        L = self.limits
        text = doc.text or ""
        v = Verdict(False, "")
        if len(text) < L.min_text_chars:
            v.reason = f"too_short:{len(text)}"
            return v
        trusted = bool(doc.meta.get("trusted_source"))  # user-designated priority site
        if len(text) > L.max_text_chars * (4 if trusted else 1):
            v.reason = f"too_long:{len(text)}"
            return v
        f_head = fold(text[:5000]) + " " + doc.raw_html_signals
        if len(text) < 6000 and any(s in f_head for s in BLOCK_SIGNALS) or "password" in doc.raw_html_signals:
            v.reason = "blocked_or_login_wall"
            return v
        v.spam = spam_score(doc)
        if not trusted and len(v.spam["hits"]) >= 3 or v.spam["phones"] >= 2 or (v.spam["hits"] and doc.link_density > 0.45):
            v.reason = f"spam_commercial:{','.join(v.spam['hits'][:3])}"
            return v
        v.language = guess_language(text)
        if trusted and v.language not in LANGS:  # e.g. Enochian word lists, Loagaeth letter tables
            v.flags.append(f"language_{v.language}_kept_priority_source")
        elif v.language not in LANGS:
            v.reason = f"language:{v.language}"
            return v
        sample = text[:20000] if len(text) <= 60000 else (text[:10000] + "\n" + text[len(text) // 2:][:10000])
        v.quality = quality_score(sample)
        if trusted and v.quality < L.min_quality:  # letter grids / tables score low but are primary sources
            v.flags.append("low_quality_score_kept_priority_source")
        elif v.quality < L.min_quality:
            v.reason = f"low_quality:{v.quality}"
            return v
        v.relevance = relevance(text, doc.title, topic, query)
        if trusted:
            v.flags.append("priority_source_relevance_not_filtered")
        elif not v.relevance["name_ok"]:
            v.reason = "off_topic_name"
            return v
        elif v.relevance["lexicon_per_1k"] < L.min_lexicon_per_1k:  # long unrelated books pick up stray words
            v.reason = f"off_topic_density:{v.relevance['lexicon_per_1k']}"
            return v
        elif v.relevance["lexicon_distinct"] < L.min_lexicon_distinct:  # e.g. a blues musician named John Dee
            v.reason = f"off_topic_lexicon:{v.relevance['lexicon_distinct']}"
            return v
        elif v.relevance["score"] < L.min_relevance:
            v.reason = f"off_topic:{v.relevance['score']}"
            return v
        v.sha256 = text_sha(text)
        if v.sha256 in self.corpus.shas or self.state.sha_known(v.sha256):
            v.reason = "duplicate_exact"
            return v
        v.minhash = minhash(text)
        for doc_id, mh in self.state.minhashes():
            if minhash_sim(v.minhash, mh) >= L.near_dup_threshold:
                v.reason = f"duplicate_near:{doc_id}"
                return v
        match = self.corpus.title_match(doc.title)
        if match:
            if doc.source in BOOK_SOURCES:
                v.reason = f"duplicate_corpus_title:{match[:80]}"
                return v
            v.flags.append(f"corpus_title_match:{match[:80]}")
        v.license = doc.license_hint or "copyrighted_unknown"
        v.license_basis = doc.license_basis or "none"
        v.train_eligible = v.license in TRAINABLE
        v.rag_only = not v.train_eligible
        if doc.link_density > 0.35:
            v.flags.append("high_link_density")
        v.accepted, v.reason = True, "accepted"
        return v
