"""Train/eval decontamination: drop training records that contain a bench *question*.

Policy (docs/training/01-data.md, A6/B7): contamination means the bench item itself leaked
(its question wording), not that the fact appears. Records that merely state a fact the bench
asks about are kept; only records carrying an eval question are removed.

Checks, all on the same normalization (lowercase, optional accent strip, punctuation removed,
whitespace collapsed, word tokens):

1. n-gram: a record is flagged for an eval question when it shares >= 1 question n-gram
   (default n = 8) and those shared n-grams cover >= ``--coverage`` (default 0.5) of the
   question's tokens. Questions shorter than n but at least ``--min-question-tokens`` long are
   matched as one whole-question gram.
2. LCS: longest common contiguous word run between question and record, computed only for
   records that share a question n-gram (so n must be <= the LCS threshold). Flagged when the
   run is >= ``--lcs-min`` (default 12) words, or, for questions shorter than that, when it is
   >= max(n_eff, ``--lcs-frac`` x question length).
3. Embedding (``--embed``, Colab only): cosine between bench questions and record windows with a
   multilingual embedder (default intfloat/multilingual-e5-small, threshold 0.9). Hits are
   reported as review candidates; they are removed only with ``--embed-remove``.
   sentence_transformers is imported lazily, never at module import.

Reference points and forbidden strings are indexed too but only reported ("answer_side"):
they are facts, and facts are not removed.

Large files are streamed line by line. Reports never contain full training text: snippets are
truncated to 80 characters.

Usage::

    python -m arcana.decontam --train data/cpt.jsonl --eval benchmarks/arcana_bench_v2.jsonl \\
        --out decontam_report.json [--write-clean data/cpt.clean.jsonl] [--fail-on-hits]
    python -m arcana.decontam --train data/sft_dir/ --eval b1.jsonl --eval b2.jsonl \\
        --out report.json --write-clean data/sft_clean_dir/ --embed
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import unicodedata
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

SNIPPET_CHARS = 80
_NON_WORD = re.compile(r"[^\w]+", re.UNICODE)


# ---------------------------------------------------------------- normalization


def normalize(text: str, strip_accents: bool = True) -> str:
    """Lowercase, optionally strip accents, replace punctuation with spaces, collapse spaces."""
    t = (text or "").lower()
    if strip_accents:
        t = "".join(c for c in unicodedata.normalize("NFKD", t) if not unicodedata.combining(c))
    t = _NON_WORD.sub(" ", t).replace("_", " ")
    return " ".join(t.split())


def tokens(text: str, strip_accents: bool = True) -> list[str]:
    return normalize(text, strip_accents).split()


def ngrams(toks: list[str], n: int) -> Iterator[tuple[str, ...]]:
    for i in range(len(toks) - n + 1):
        yield tuple(toks[i:i + n])


def snippet(text: str, limit: int = SNIPPET_CHARS) -> str:
    t = " ".join((text or "").split())
    return t if len(t) <= limit else t[: limit - 1] + "…"


# ---------------------------------------------------------------- record text


def record_text(rec: dict) -> str:
    """Auto-detect the text of a training record (text / messages / Q&A style fields)."""
    if not isinstance(rec, dict):
        return ""
    parts: list[str] = []
    if isinstance(rec.get("text"), str):
        parts.append(rec["text"])
    msgs = rec.get("messages") or rec.get("conversations")
    if isinstance(msgs, list):
        for m in msgs:
            if isinstance(m, dict):
                c = m.get("content", m.get("value"))
                if isinstance(c, str):
                    parts.append(c)
                elif isinstance(c, list):  # multimodal-style content blocks
                    parts.extend(b.get("text", "") for b in c if isinstance(b, dict))
    for k in ("question", "instruction", "prompt", "input", "answer", "output", "response",
              "completion", "chosen"):
        v = rec.get(k)
        if isinstance(v, str):
            parts.append(v)
    return "\n".join(p for p in parts if p)


def record_id(rec: dict, fname: str, lineno: int) -> str:
    rid = rec.get("id") if isinstance(rec, dict) else None
    return f"{fname}:{rid}" if rid is not None else f"{fname}:L{lineno}"


def iter_train_files(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for p in paths:
        pp = Path(p)
        if pp.is_dir():
            files.extend(sorted(pp.rglob("*.jsonl")))
        elif pp.is_file():
            files.append(pp)
        else:
            raise FileNotFoundError(p)
    return files


def iter_records(path: Path) -> Iterator[tuple[int, str, dict | None]]:
    """Yield (lineno, raw_line, parsed_or_None) streaming the file."""
    with path.open("r", encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            if not line.strip():
                yield i, line, None
                continue
            try:
                yield i, line, json.loads(line)
            except json.JSONDecodeError:
                yield i, line, None


# ---------------------------------------------------------------- eval index


class EvalIndex:
    """n-gram index over eval questions (removal) and answer-side strings (report only)."""

    def __init__(self, n: int = 8, min_question_tokens: int = 6, strip_accents: bool = True):
        self.n = n
        self.min_q = min_question_tokens
        self.strip = strip_accents
        self.questions: list[dict] = []  # {set, id, tokens, n_eff, text}
        self.q_grams: dict[tuple[str, ...], list[tuple[int, int]]] = defaultdict(list)
        self.a_grams: dict[tuple[str, ...], set[int]] = defaultdict(set)
        self.first_tokens: set[str] = set()
        self.too_short: dict[str, int] = defaultdict(int)
        self.items: dict[str, int] = defaultdict(int)

    def add_item(self, set_name: str, item: dict) -> None:
        self.items[set_name] += 1
        qtext = str(item.get("question", ""))
        qt = tokens(qtext, self.strip)
        qi = len(self.questions)
        if len(qt) >= self.n:
            n_eff = self.n
        elif len(qt) >= self.min_q:
            n_eff = len(qt)
        else:
            self.too_short[set_name] += 1
            n_eff = 0
        self.questions.append({"set": set_name, "id": str(item.get("id", qi)), "tokens": qt,
                               "n_eff": n_eff, "text": qtext})
        if n_eff:
            for j, g in enumerate(ngrams(qt, n_eff)):
                self.q_grams[g].append((qi, j))
                self.first_tokens.add(g[0])
        answer_side = list(item.get("reference_points") or [])
        for grp in item.get("forbidden") or []:
            answer_side.extend(grp if isinstance(grp, list) else [grp])
        for s in answer_side:
            for g in ngrams(tokens(str(s), self.strip), self.n):
                self.a_grams[g].add(qi)
                self.first_tokens.add(g[0])

    def load(self, path: str) -> str:
        name = Path(path).name
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    self.add_item(name, json.loads(line))
        return name

    # lengths of n-grams used by questions (n, plus shorter whole-question grams)
    def gram_lengths(self) -> list[int]:
        return sorted({q["n_eff"] for q in self.questions if q["n_eff"]})


def longest_run(q: list[str], r: list[str], seeds: list[tuple[int, int]]) -> tuple[int, int]:
    """Longest common contiguous run between q and r, extended from seed matches.

    seeds: (question_pos, record_pos) of matching grams. Returns (length, record_start)."""
    best, best_start = 0, -1
    seen: set[tuple[int, int]] = set()  # (question start, record start) of runs already measured
    for qj, ri in seeds:
        a, b = qj, ri
        while a > 0 and b > 0 and q[a - 1] == r[b - 1]:
            a, b = a - 1, b - 1
        if (a, b) in seen:
            continue
        seen.add((a, b))
        k = 0
        while a + k < len(q) and b + k < len(r) and q[a + k] == r[b + k]:
            k += 1
        if k > best:
            best, best_start = k, b
    return best, best_start


def scan_record(toks: list[str], idx: EvalIndex, coverage: float, lcs_min: int,
                lcs_frac: float) -> tuple[list[dict], set[int]]:
    """Return (question hits, answer-side question indices) for one tokenized record."""
    lengths = idx.gram_lengths()
    seeds: dict[int, list[tuple[int, int]]] = defaultdict(list)
    answer_hits: set[int] = set()
    first = idx.first_tokens
    for i, tok in enumerate(toks):
        if tok not in first:
            continue
        for n in lengths:
            if i + n > len(toks):
                break
            g = tuple(toks[i:i + n])
            for qi, j in idx.q_grams.get(g, ()):
                if idx.questions[qi]["n_eff"] == n:
                    seeds[qi].append((j, i))
        if i + idx.n <= len(toks):
            g = tuple(toks[i:i + idx.n])
            if g in idx.a_grams:
                answer_hits |= idx.a_grams[g]
    hits = []
    for qi, ss in seeds.items():
        q = idx.questions[qi]
        qt, n_eff = q["tokens"], q["n_eff"]
        covered: set[int] = set()
        for j, _ in ss:
            covered.update(range(j, j + n_eff))
        cov = len(covered) / len(qt)
        run, start = longest_run(qt, toks, ss)
        if len(qt) >= lcs_min:
            lcs_flag = run >= lcs_min
        else:
            lcs_flag = run >= max(n_eff, math.ceil(lcs_frac * len(qt)))
        ngram_flag = cov >= coverage
        hits.append({"qi": qi, "coverage": cov, "lcs": run, "start": max(start, 0),
                     "ngram": ngram_flag, "lcs_flag": lcs_flag})
    return hits, answer_hits


# ---------------------------------------------------------------- embedding (Colab only)


def _windows(toks: list[str], size: int, stride: int) -> Iterator[str]:
    if len(toks) <= size:
        if toks:
            yield " ".join(toks)
        return
    for i in range(0, len(toks) - size + stride, stride):
        yield " ".join(toks[i:i + size])


def embed_scan(files: list[Path], idx: EvalIndex, model_name: str, threshold: float,
               window: int, stride: int, batch: int, strip: bool) -> dict[str, dict]:
    """Return {record_key: {"qi", "cos"}} for records whose best window cosine >= threshold."""
    import numpy as np  # lazy: only on Colab
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    prefix = "query: " if "e5" in model_name.lower() else ""
    qtexts = [prefix + " ".join(q["tokens"]) for q in idx.questions]
    qemb = model.encode(qtexts, batch_size=batch, normalize_embeddings=True,
                        convert_to_numpy=True)
    hits: dict[str, dict] = {}
    buf_txt: list[str] = []
    buf_key: list[str] = []

    def flush() -> None:
        if not buf_txt:
            return
        emb = model.encode(buf_txt, batch_size=batch, normalize_embeddings=True,
                           convert_to_numpy=True)
        sims = emb @ qemb.T
        best_q = sims.argmax(axis=1)
        best = sims[np.arange(len(buf_txt)), best_q]
        for key, qi, cos in zip(buf_key, best_q.tolist(), best.tolist()):
            if cos >= threshold and cos > hits.get(key, {}).get("cos", -1.0):
                hits[key] = {"qi": int(qi), "cos": float(cos)}
        buf_txt.clear()
        buf_key.clear()

    for f in files:
        for lineno, _raw, rec in iter_records(f):
            if rec is None:
                continue
            key = f"{f}:{lineno}"
            for w in _windows(tokens(record_text(rec), strip), window, stride):
                buf_txt.append(prefix + w)
                buf_key.append(key)
                if len(buf_txt) >= batch * 8:
                    flush()
    flush()
    return hits


# ---------------------------------------------------------------- driver


def run(train: list[str], evals: list[str], coverage: float = 0.5, n: int = 8,
        min_question_tokens: int = 6, lcs_min: int = 12, lcs_frac: float = 0.8,
        strip_accents: bool = True, embed: bool = False, embed_model: str =
        "intfloat/multilingual-e5-small", embed_threshold: float = 0.9,
        embed_remove: bool = False, embed_window: int = 64, embed_stride: int = 32,
        embed_batch: int = 64, max_samples: int = 50) -> tuple[dict, set[str]]:
    """Scan training files against eval sets. Returns (report, removed record keys)."""
    if n > lcs_min:
        raise ValueError("n must be <= lcs_min (LCS candidates come from shared n-grams)")
    idx = EvalIndex(n, min_question_tokens, strip_accents)
    set_names = [idx.load(e) for e in evals]
    files = iter_train_files(train)

    per_set = {s: {"items": idx.items[s], "too_short_questions": idx.too_short[s],
                   "records_flagged": {"ngram": 0, "lcs": 0, "embed": 0},
                   "leaked_item_ids": set(), "answer_side_records": 0} for s in set_names}
    totals = {"records_checked": 0, "unparsed_lines": 0, "flagged_ngram": 0, "flagged_lcs": 0,
              "flagged_embed": 0, "removed": 0}
    file_stats = []
    samples: list[dict] = []
    removed: set[str] = set()

    for f in files:
        fs = {"path": str(f), "records": 0, "removed": 0}
        for lineno, raw, rec in iter_records(f):
            if rec is None:
                if raw.strip():
                    totals["unparsed_lines"] += 1
                continue
            fs["records"] += 1
            totals["records_checked"] += 1
            text = record_text(rec)
            toks = tokens(text, strip_accents)
            hits, ans = scan_record(toks, idx, coverage, lcs_min, lcs_frac)
            for s in {idx.questions[qi]["set"] for qi in ans}:
                per_set[s]["answer_side_records"] += 1
            key = f"{f}:{lineno}"
            flagged_ng = flagged_lcs = False
            for h in hits:
                if not (h["ngram"] or h["lcs_flag"]):
                    continue
                q = idx.questions[h["qi"]]
                st = per_set[q["set"]]
                st["leaked_item_ids"].add(q["id"])
                if h["ngram"]:
                    st["records_flagged"]["ngram"] += 1
                    flagged_ng = True
                if h["lcs_flag"]:
                    st["records_flagged"]["lcs"] += 1
                    flagged_lcs = True
                if len(samples) < max_samples:
                    samples.append({
                        "record": record_id(rec, f.name, lineno), "eval_set": q["set"],
                        "item_id": q["id"], "coverage": round(h["coverage"], 3),
                        "lcs_words": h["lcs"],
                        "checks": [c for c, ok in (("ngram", h["ngram"]),
                                                   ("lcs", h["lcs_flag"])) if ok],
                        "snippet": snippet(" ".join(toks[h["start"]:h["start"] + 40])),
                    })
            totals["flagged_ngram"] += flagged_ng
            totals["flagged_lcs"] += flagged_lcs
            if flagged_ng or flagged_lcs:
                removed.add(key)
                fs["removed"] += 1
        file_stats.append(fs)

    embed_candidates = []
    if embed:
        ehits = embed_scan(files, idx, embed_model, embed_threshold, embed_window,
                           embed_stride, embed_batch, strip_accents)
        for key, h in sorted(ehits.items()):
            q = idx.questions[h["qi"]]
            per_set[q["set"]]["records_flagged"]["embed"] += 1
            totals["flagged_embed"] += 1
            if len(embed_candidates) < max_samples:
                embed_candidates.append({"record": key, "eval_set": q["set"], "item_id": q["id"],
                                         "cos": round(h["cos"], 4)})
            if embed_remove and key not in removed:
                removed.add(key)
                fpath = key.rsplit(":", 1)[0]
                for fs in file_stats:
                    if fs["path"] == fpath:
                        fs["removed"] += 1

    totals["removed"] = len(removed)
    for s in per_set.values():
        s["leaked_items"] = len(s["leaked_item_ids"])
        s["leaked_item_ids"] = sorted(s["leaked_item_ids"])[:max_samples]
    report = {
        "config": {"n": n, "coverage": coverage, "min_question_tokens": min_question_tokens,
                   "lcs_min": lcs_min, "lcs_frac": lcs_frac, "strip_accents": strip_accents,
                   "embed": embed, "embed_model": embed_model if embed else None,
                   "embed_threshold": embed_threshold if embed else None,
                   "embed_remove": embed_remove,
                   "policy": "remove training records containing an eval question; keep facts"},
        "eval_sets": per_set,
        "train_files": file_stats,
        "totals": totals,
        "samples": samples,
        "embed_candidates": embed_candidates,
    }
    return report, removed


def write_clean(train: list[str], removed: set[str], out: str) -> dict:
    """Copy kept lines verbatim. Single input file -> out file; several -> out directory."""
    files = iter_train_files(train)
    outp = Path(out)
    if outp.exists():
        raise FileExistsError(f"{out} exists; clean outputs get a new name (never overwrite)")
    inputs = {f.resolve() for f in files}
    single = len(files) == 1 and not Path(train[0]).is_dir()
    targets = {}
    for f in files:
        if single:
            t = outp
        else:
            base = Path(train[0]) if len(train) == 1 and Path(train[0]).is_dir() else f.parent
            try:
                rel = f.relative_to(base)
            except ValueError:
                rel = Path(f.name)
            t = outp / rel
        if t.resolve() in inputs:
            raise ValueError(f"refusing to overwrite input {t}")
        targets[f] = t
    written = {}
    for f, t in targets.items():
        t.parent.mkdir(parents=True, exist_ok=True)
        kept = 0
        with t.open("w", encoding="utf-8", newline="") as oh:
            for lineno, raw, _rec in iter_records(f):
                if f"{f}:{lineno}" in removed:
                    continue
                oh.write(raw)
                kept += 1
        written[str(t)] = kept
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m arcana.decontam",
                                 description="Remove training records that contain eval questions.")
    ap.add_argument("--train", nargs="+", required=True, help="jsonl file(s) or dir(s) of jsonl")
    ap.add_argument("--eval", action="append", required=True, help="bench jsonl (repeatable)")
    ap.add_argument("--out", required=True, help="report JSON path")
    ap.add_argument("--write-clean", default=None, help="output jsonl (or dir for several inputs)")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--coverage", type=float, default=0.5)
    ap.add_argument("--min-question-tokens", type=int, default=6)
    ap.add_argument("--lcs-min", type=int, default=12)
    ap.add_argument("--lcs-frac", type=float, default=0.8)
    ap.add_argument("--keep-accents", action="store_true", help="do not strip accents")
    ap.add_argument("--embed", action="store_true", help="embedding check (Colab only)")
    ap.add_argument("--embed-model", default="intfloat/multilingual-e5-small")
    ap.add_argument("--embed-threshold", type=float, default=0.9)
    ap.add_argument("--embed-remove", action="store_true", help="also remove embedding hits")
    ap.add_argument("--embed-window", type=int, default=64)
    ap.add_argument("--embed-stride", type=int, default=32)
    ap.add_argument("--embed-batch", type=int, default=64)
    ap.add_argument("--max-samples", type=int, default=50)
    ap.add_argument("--fail-on-hits", action="store_true", help="exit 1 if any record is removed")
    a = ap.parse_args(argv)

    report, removed = run(a.train, a.eval, a.coverage, a.n, a.min_question_tokens, a.lcs_min,
                          a.lcs_frac, not a.keep_accents, a.embed, a.embed_model,
                          a.embed_threshold, a.embed_remove, a.embed_window, a.embed_stride,
                          a.embed_batch, a.max_samples)
    if a.write_clean:
        report["clean_outputs"] = write_clean(a.train, removed, a.write_clean)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n",
                           encoding="utf-8")
    t = report["totals"]
    print(f"checked={t['records_checked']} ngram={t['flagged_ngram']} lcs={t['flagged_lcs']} "
          f"embed={t['flagged_embed']} removed={t['removed']} -> {a.out}")
    return 1 if (a.fail_on_hits and removed) else 0


if __name__ == "__main__":
    sys.exit(main())
