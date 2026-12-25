"""Answer verifier: drop sentences that no retrieved passage supports (research mode, post-generation).

Each sentence of a RAG answer is scored against the passages the model was given, with the same
cross-encoder used for reranking (BAAI/bge-reranker-v2-m3, sigmoid score). A sentence whose best
support is below --threshold is removed; a sentence citing [n] is checked against passage n first.
If nothing survives, the answer becomes an explicit abstention. The output has the same format as
`evalv2 answer`, so it is judged with `evalv2 judge` and compared like any other model.

    python -m arcana.verify --answers A.jsonl --grounded G.jsonl --index RAG --out A.verified.jsonl \
        --rerank 30 --excerpt-chars 1600 --threshold 0.2

The support score is a relevance proxy, not entailment: measure it (judge) before using it in serving.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ABSTAIN = "As fontes recuperadas não trazem informação suficiente para responder com segurança."
SENT = re.compile(r"(?<=[.!?])\s+(?=[A-ZÁÉÍÓÚÂÊÔÃÕÇ\"“(\[])")
CITE = re.compile(r"\[(\d+)\]")


def split_sentences(text: str) -> list[str]:
    out = []
    for para in text.split("\n"):
        out.extend(s for s in SENT.split(para.strip()) if s.strip())
    return out


def is_structural(s: str) -> bool:
    """Headings, list labels and very short connective lines carry no checkable claim."""
    t = CITE.sub("", s).strip(" -*#:•")
    return len(t) < 25 or t.endswith(":")


def verify_answer(ce, answer: str, passages: list[str], threshold: float) -> tuple[str, dict]:
    sents = split_sentences(answer)
    check = [(i, s) for i, s in enumerate(sents) if not is_structural(s)]
    if not check or not passages:
        return answer, {"sentences": len(sents), "checked": 0, "dropped": 0}
    pairs, owners = [], []
    for i, s in check:
        claim = CITE.sub("", s).strip()
        cited = [int(n) - 1 for n in CITE.findall(s) if 0 < int(n) <= len(passages)]
        for j in (cited or range(len(passages))):
            pairs.append((claim, passages[j][:1500]))
            owners.append(i)
    # single-label CrossEncoder: predict() already applies the sigmoid -> scores are probabilities in [0, 1]
    scores = ce.predict(pairs, batch_size=64, show_progress_bar=False)
    best = {}
    for i, p in zip(owners, scores):
        best[i] = max(best.get(i, 0.0), float(p))
    drop = {i for i, p in best.items() if p < threshold}
    kept = [s for i, s in enumerate(sents) if i not in drop]
    substantive = [s for s in kept if not is_structural(s)]
    text = " ".join(kept).strip() if substantive else ABSTAIN
    return text, {"sentences": len(sents), "checked": len(check), "dropped": len(drop),
                  "min_support": round(min(best.values()), 3)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True)
    ap.add_argument("--grounded", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--rerank", type=int, default=30)
    ap.add_argument("--excerpt-chars", type=int, default=1600)
    ap.add_argument("--threshold", type=float, default=0.2)
    a = ap.parse_args(argv)
    from .rag import Retriever

    r = Retriever(a.index)
    items = {json.loads(l)["id"]: json.loads(l) for l in open(a.grounded, encoding="utf-8")}
    rows = [json.loads(l) for l in open(a.answers, encoding="utf-8")]
    stats = {"answers": 0, "sentences": 0, "checked": 0, "dropped": 0, "abstained_by_verifier": 0}
    out = Path(a.out)
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            q = items[row["id"]]["question"]
            hits = r.search(q, k=a.k, rerank=a.rerank, excerpt_chars=a.excerpt_chars)["hits"]  # same as answer time
            text, st = verify_answer(Retriever.reranker, row["answer"], [h["excerpt"] for h in hits], a.threshold)
            stats["answers"] += 1
            for k in ("sentences", "checked", "dropped"):
                stats[k] += st[k]
            stats["abstained_by_verifier"] += text == ABSTAIN and row["answer"] != ABSTAIN
            f.write(json.dumps({**row, "answer": text, "verify": st, "answer_raw": row["answer"]},
                               ensure_ascii=False) + "\n")
    stats["threshold"] = a.threshold
    out.with_suffix(".verify.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps(stats, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
