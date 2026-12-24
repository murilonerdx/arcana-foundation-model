"""Small text helpers without heavy deps: language guess, quality score, normalization."""
from __future__ import annotations

import re
import unicodedata

_STOP = {
    "pt": set("de a o que e do da em um para é com não uma os no se na por mais as dos como mas foi ao ele das tem à seu sua ou ser quando muito há nos já está também só pelo pela até isso ela entre era depois sem mesmo aos ter seus quem nas me esse eles estão você tinha foram essa num nem suas meu às minha têm numa pelos elas havia seja qual será nós".split()),
    "en": set("the of and to in a is that for it as was with be by on not he this are or his from at which but have an they you were her she there been one all their has would will its if more when who so what can no out up into than them only other then".split()),
    "es": set("de la que el en y a los se del las un por con no una su para es al lo como más pero sus le ya o fue este ha sí porque esta son entre está cuando muy sin sobre ser también me hasta hay donde quien desde todo nos durante".split()),
    "la": set("et in est non ad cum quod qui quae ut sed per ex de sunt esse enim autem vel atque etiam nec hoc sicut ab quam eius ipse omnia".split()),
    "fr": set("de la le et les des en un une du est que pour qui dans par pas plus sur au ne se ce il sont avec mais comme ou nous vous aux".split()),
}

_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)


def guess_language(text: str, min_words: int = 30) -> str:
    """Stopword-vote language guess. Returns 'unk' if too little text."""
    words = [w.lower() for w in _WORD.findall(text[:20000])]
    if len(words) < min_words:
        return "unk"
    scores = {lang: sum(1 for w in words if w in sw) for lang, sw in _STOP.items()}
    best = max(scores, key=scores.get)
    if scores[best] / max(len(words), 1) < 0.05:
        return "unk"
    return best


def quality_score(text: str) -> float:
    """Heuristic 0..1 for extracted text quality (not a validation of content).

    Penalizes: low letter ratio, replacement chars, very short/long 'words', no spaces.
    """
    if not text or len(text.strip()) < 20:
        return 0.0
    n = len(text)
    letters = sum(c.isalpha() for c in text)
    spaces = text.count(" ") + text.count("\n")
    bad = text.count("\ufffd") + text.count("�")
    words = _WORD.findall(text)
    if not words:
        return 0.0
    avg = sum(len(w) for w in words) / len(words)
    single = sum(1 for w in words if len(w) == 1) / len(words)
    letter_ratio = letters / n
    space_ratio = spaces / n
    s = 1.0
    s *= min(1.0, letter_ratio / 0.6)
    s *= 1.0 if 0.08 <= space_ratio <= 0.35 else 0.5
    s *= 1.0 if 3.0 <= avg <= 9.0 else 0.5
    s *= 1.0 - min(0.6, max(0.0, single - 0.15))
    s *= 1.0 - min(1.0, bad / max(n, 1) * 50)
    return round(max(0.0, min(1.0, s)), 3)


def normalize_title(name: str) -> str:
    """Normalize a filename into a title key for near-duplicate detection."""
    name = re.sub(r"\.[A-Za-z0-9]{2,5}$", "", name)
    name = unicodedata.normalize("NFKD", name)
    name = "".join(c for c in name if not unicodedata.combining(c)).lower()
    name = re.sub(r"(ilide\.info-|pdfcoffee\.com_|_oceanofpdf\.com_|z-library|welib\.org|pdfdrive\.com|-pr_[0-9a-f]+|\(\d+\)|\bpdf\b|\bfree\b|\bcompress\b|\boriginal\w*)", " ", name)
    name = re.sub(r"[^a-z0-9]+", " ", name)
    return re.sub(r"\s+", " ", name).strip()


def shingles(s: str, k: int = 3) -> set[str]:
    toks = s.split()
    if len(toks) < k:
        return {s} if s else set()
    return {" ".join(toks[i:i + k]) for i in range(len(toks) - k + 1)}


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)
