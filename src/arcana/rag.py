"""RAG — chunking + hybrid retrieval (BM25 + optional dense embeddings) with page-level citations.

Build:
    python -m arcana.rag build --extracted data/extracted --catalog data/inventory/catalog.jsonl --out data/rag
Query:
    python -m arcana.rag query --index data/rag "o que são os 30 aethyrs?" -k 5

Every hit carries: doc_id, title, author, rel_path, page, excerpt. If the best score is below
--min-score the result says insufficient evidence instead of returning weak passages.
Dense embeddings (sentence-transformers, default intfloat/multilingual-e5-small) are optional: --dense.
"""
from __future__ import annotations

from .taxonomy import excluded, is_ritual_template
import argparse
import json
import math
import pickle
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

_TOK = re.compile(r"[^\W_]+", re.UNICODE)
STOP = set("de a o que e do da em um para é com não uma os no se na por mais as dos como mas ao das à ou "
           "the of and to in is that for it as was with be by on not this are or from at which an".split())


def fold(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.lower())
    return "".join(c for c in s if not unicodedata.combining(c))


def tokenize(s: str) -> list[str]:
    return [t for t in _TOK.findall(fold(s)) if t not in STOP and len(t) > 1]


def chunk_pages(pages: list[dict], max_chars: int = 1200, overlap: int = 150) -> list[dict]:
    """Chunks never cross pages, so each chunk cites exactly one page."""
    chunks = []
    for p in pages:
        text = re.sub(r"[ \t]+", " ", p["text"]).strip()
        if len(text) < 60:
            continue
        start = 0
        while start < len(text):
            end = min(len(text), start + max_chars)
            if end < len(text):
                cut = text.rfind("\n", start + max_chars // 2, end)
                cut = cut if cut > 0 else text.rfind(". ", start + max_chars // 2, end)
                end = cut + 1 if cut > 0 else end
            chunks.append({"doc_id": p["doc_id"], "rel_path": p["rel_path"], "page": p["page"],
                           "method": p["method"], "quality": p["quality"], "text": text[start:end].strip()})
            if end >= len(text):
                break
            start = max(end - overlap, start + 1)
    return chunks


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.N = len(docs)
        self.len = [len(d) for d in docs]
        self.avg = sum(self.len) / max(self.N, 1)
        self.post: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, d in enumerate(docs):
            for t, c in Counter(d).items():
                self.post[t].append((i, c))
        self.idf = {t: math.log(1 + (self.N - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.post.items()}

    def search(self, q: list[str], k: int = 50) -> list[tuple[int, float]]:
        sc: dict[int, float] = defaultdict(float)
        for t in set(q):
            for i, c in self.post.get(t, ()):
                den = c + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)
                sc[i] += self.idf[t] * c * (self.k1 + 1) / den
        return sorted(sc.items(), key=lambda x: -x[1])[:k]


def build(args) -> int:
    cat = {e["sha256"][:16]: e for c in args.catalog.split(",") if Path(c).exists()
           for e in (json.loads(l) for l in open(c, encoding="utf-8") if l.strip()) if e.get("sha256")}
    pages = []
    for f in sorted(f for d in args.extracted.split(",") for f in Path(d).glob("*.jsonl")):  # corpus + web harvest
        if f.name in ("extract_log.jsonl", "ocr_audit.jsonl"):  # logs, not pages
            continue
        for l in f.open(encoding="utf-8"):
            r = json.loads(l)
            if "text" in r:  # page records only
                pages.append(r)
    # private documents (personal readings of real people) never enter the index
    # (the Astral/Rituais folder only with --allow-ritual-templates, and only name-scrubbed pages)
    allow = getattr(args, "allow_ritual_templates", False)

    def _ok(p: dict) -> bool:
        e = cat.get(p["doc_id"])
        rel = p.get("rel_path", "")
        if e is None or excluded(rel, e.get("private", True), allow):
            return False
        return not is_ritual_template(rel) or bool(p.get("names_scrubbed"))

    pages = [p for p in pages if _ok(p)]
    chunks = chunk_pages(pages)
    for c in chunks:
        e = cat.get(c["doc_id"], {})
        c["title"], c["author"], c["categories"] = e.get("title"), e.get("author"), e.get("categories", [])
        if is_ritual_template(c.get("rel_path") or e.get("rel_path", "")):
            c["ritual_template"] = True
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    from arcana.rag import BM25 as _BM25  # canonical class path, even when run as __main__
    bm = _BM25([tokenize(c["text"] + " " + (c["title"] or "")) for c in chunks])
    with (out / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    with (out / "bm25.pkl").open("wb") as f:
        pickle.dump(bm, f)
    meta = {"chunks": len(chunks), "pages": len(pages), "docs": len({c["doc_id"] for c in chunks}), "dense": False}
    if args.dense:
        import numpy as np
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(args.dense_model)
        emb = model.encode(["passage: " + c["text"] for c in chunks], batch_size=64, show_progress_bar=True,
                           normalize_embeddings=True)
        np.save(out / "dense.npy", emb.astype("float16"))
        meta.update(dense=True, dense_model=args.dense_model)
    (out / "index_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(meta)
    return 0


class _Unpickler(pickle.Unpickler):
    """Loads indexes pickled as __main__.BM25 by older builds."""

    def find_class(self, module, name):
        if name == "BM25":
            return BM25
        return super().find_class(module, name)


class Retriever:
    def __init__(self, index_dir: str | Path):
        d = Path(index_dir)
        self.chunks = [json.loads(l) for l in (d / "chunks.jsonl").open(encoding="utf-8")]
        with (d / "bm25.pkl").open("rb") as f:
            self.bm = _Unpickler(f).load()
        self.meta = json.loads((d / "index_meta.json").read_text(encoding="utf-8"))
        self.dense = None
        if self.meta.get("dense"):
            import numpy as np
            from sentence_transformers import SentenceTransformer

            self.dense = np.load(d / "dense.npy").astype("float32")
            self.enc = SentenceTransformer(self.meta["dense_model"])

    reranker = None
    RERANK_MODEL = "BAAI/bge-reranker-v2-m3"

    def search(self, query: str, k: int = 5, min_score: float = 3.0, category: str | None = None,
               rerank: int = 0, excerpt_chars: int = 700) -> dict:
        """rerank=N: re-order the top-N fused candidates with a cross-encoder (GPU); excerpt_chars: passage length
        given to the LLM (700 truncated ~half of the 450-1600 char chunks, often cutting the answer off)."""
        bm = self.bm.search(tokenize(query), k=100)
        fused: dict[int, float] = defaultdict(float)
        for r, (i, _) in enumerate(bm):  # reciprocal-rank fusion
            fused[i] += 1 / (60 + r)
        if self.dense is not None:
            q = self.enc.encode(["query: " + query], normalize_embeddings=True)[0]
            sims = self.dense @ q
            for r, i in enumerate(sims.argsort()[::-1][:100]):
                fused[int(i)] += 1 / (60 + r)
        order = sorted(fused, key=lambda i: -fused[i])
        if category:
            order = [i for i in order if any(c.startswith(category) for c in self.chunks[i]["categories"])]
        if rerank:
            if self.reranker is None:
                from sentence_transformers import CrossEncoder
                Retriever.reranker = CrossEncoder(self.RERANK_MODEL, max_length=512)
            cand = order[:rerank]
            scores = self.reranker.predict([(query, self.chunks[i]["text"][:1500]) for i in cand], batch_size=32)
            order = [i for _, i in sorted(zip(scores, cand), key=lambda t: -t[0])]
        best_bm = bm[0][1] if bm else 0.0
        hits = []
        for i in order[:k]:
            c = self.chunks[i]
            hits.append({"doc_id": c["doc_id"], "title": c["title"], "author": c["author"], "page": c["page"],
                         "rel_path": c["rel_path"], "extraction": c["method"], "quality": c["quality"],
                         "score": round(fused[i], 4), "excerpt": c["text"][:excerpt_chars]})
        return {"query": query, "evidence": "sufficient" if best_bm >= min_score and hits else "insufficient",
                "best_bm25": round(best_bm, 2), "hits": hits}


def build_context(result: dict, max_chars: int = 6000) -> str:
    """Context block for the LLM, each passage tagged with a citation key [n]."""
    parts, used = [], 0
    for n, h in enumerate(result["hits"], 1):
        block = f"[{n}] {h['title']} — {h['author'] or 'autor desconhecido'}, p. {h['page']} (doc {h['doc_id']})\n{h['excerpt']}"
        if used + len(block) > max_chars:
            break
        parts.append(block)
        used += len(block)
    return "\n\n".join(parts)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--extracted", default="data/extracted")
    b.add_argument("--catalog", default="data/inventory/catalog.jsonl")
    b.add_argument("--out", default="data/rag")
    b.add_argument("--dense", action="store_true")
    b.add_argument("--allow-ritual-templates", action="store_true",
                   help="index name-scrubbed pages of the private Astral/Rituais folder (default: excluded)")
    b.add_argument("--dense-model", default="intfloat/multilingual-e5-small")
    q = sub.add_parser("query")
    q.add_argument("text")
    q.add_argument("--index", default="data/rag")
    q.add_argument("-k", type=int, default=5)
    q.add_argument("--category")
    args = ap.parse_args(argv)
    if args.cmd == "build":
        return build(args)
    r = Retriever(args.index).search(args.text, k=args.k, category=args.category)
    print(json.dumps(r, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
