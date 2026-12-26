"""Knowledge-augmented CPT set (cpt_k1): teach facts as explanatory TEXT, not as chat answers.

Why (measured, rounds 4-8):
  - every SFT lowered the closed-book bench (Qwen CPT v3 0.600 -> SFT v4 0.485, traps 0.81 -> 0.19; Llama CPT 0.666 ->
    SFT 0.608 / 0.614). SFT taught a short, confident answer style, not knowledge;
  - CPT on Qwen3-8B kept improving pass after pass (0.536 -> 0.560 -> 0.600) and kept the instruct behaviour;
  - a fact is recalled far better when the model has read it several times in different wordings and in explanatory
    prose (synthetic continued pretraining: rewrite the source into many explanations, train on them as plain text).

So this set is plain text for the CPT loss, continuing the Qwen CPT v3 adapter, with no SFT afterwards:
  A. free: every verified question/answer of the sft_v4 generation cache and every didactic answer of the sft_k1
     teach cache, written as study notes (question then explanation) grouped by source chunk;
  B. teacher rewrites: per chunk, one encyclopedic entry and one lesson for a student, in Portuguese, about the same
     content (two wordings of the same facts), checked by word support against the chunk;
  C. a share of the original corpus pages (not Wikipedia: round 8's Wikipedia replay lowered the bench 0.666 -> 0.608).
The cpt_v3 val set is copied unchanged, so eval_loss stays comparable with CPT v3.

    python -m arcana.augcpt --rag /content/rag_local --cpt $DS/cpt_v3 --cache $DS/sft_v4/gen_cache.jsonl \
        --teach $DS/sft_k1/teach_cache.jsonl --out $DS/cpt_k1 --n-rewrite 8000
"""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from .datasets import split_of
from .knowgen import SRC_WORDS, strip_attr
from .sftgen import BAD_Q, chunk_id, closed_answer, make_backend, select_chunks, support

REWRITE = """Você escreve material de estudo sobre tradições esotéricas ocidentais.
Obra: "{title}"{author}. Categoria: {cats}.

FONTE:
\"\"\"
{text}
\"\"\"

Escreva DOIS textos em português sobre o conteúdo ensinável da fonte (conceitos, figuras, nomes, símbolos, práticas,
correspondências, datas e relações):

### VERBETE
Um verbete de enciclopédia, 7 a 12 frases, começando pelo nome do tema principal. Explique o que é, a que tradição
pertence, quem o formulou ou usou e como se liga aos outros elementos citados.

### LIÇÃO
Uma explicação de professor para um estudante, 6 a 10 frases, com outras palavras e outra ordem: comece por uma pergunta
que o estudante faria sobre o tema e responda com clareza, dando o sentido de cada termo.

Regras obrigatórias:
- Use somente o que a fonte sustenta; não acrescente fatos externos, datas ou nomes.
- Não mencione "o texto", "a fonte", "o trecho", "a passagem", páginas nem a obra como documento; escreva como quem
  conhece o assunto, atribuindo doutrinas a seus autores e tradições.
- Preserve grafias de nomes próprios e termos em latim, hebraico, grego ou enoquiano.
- Se a fonte não tiver conteúdo ensinável (índice, sumário, lista solta, texto truncado ou ilegível), responda só: NADA"""
PART = re.compile(r"###\s*(VERBETE|LI[ÇC][ÃA]O)\s*\n(.*?)(?=\n###\s*(?:VERBETE|LI[ÇC][ÃA]O)|\Z)", re.S | re.I)


def parse_rewrite(raw: str) -> list[str]:
    raw = re.sub(r"(?s)<think>.*?</think>", "", raw or "")
    return [m.group(2).strip() for m in PART.finditer(raw) if m.group(2).strip()]


def clean(t: str) -> str:
    """Drop source attributions and meta-sentences about the source, keep the rest."""
    t = strip_attr(t)
    sents = re.split(r"(?<=[.!?])\s+", t)
    return " ".join(s for s in sents if not re.search(r"(?i)\b(fonte|documento)\b", s)).strip()


def note(items: list[tuple[str, str]]) -> str:
    return "\n\n".join(f"{q}\n{a}" for q, a in items)


def run(a) -> int:
    rnd = random.Random(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    chunks = [json.loads(l) for l in (Path(a.rag) / "chunks.jsonl").open(encoding="utf-8")]
    chunks = [c for c in chunks if not c.get("private") and not c.get("ritual_template")]
    by_cid = {chunk_id(c): c for c in chunks}
    stats, docs = Counter(), []

    # A1. verified sft_v4 question/answer pairs, grouped per chunk as study notes
    for l in open(a.cache, encoding="utf-8"):
        r = json.loads(l)
        c = by_cid.get(r["cid"])
        if c is None or split_of(c["doc_id"]) != "train":
            stats["qa_no_chunk"] += 1
            continue
        items = []
        for it in r["items"]:
            q, ans = it["question"].strip(), it["answer"].strip()
            if not (15 <= len(q) <= 400 and 40 <= len(ans) <= 1500) or BAD_Q.search(q):
                continue
            if support(ans, c["text"]) < a.min_support:
                continue
            ca = closed_answer(ans)
            if ca:
                items.append((q, ca))
        if items:
            docs.append({"text": note(items), "kind": "qa_note", "doc_id": c["doc_id"]})
            stats["qa_pairs"] += len(items)
    stats["qa_notes"] = sum(d["kind"] == "qa_note" for d in docs)

    # A2. didactic answers already generated for sft_k1 (both phrasings of the question, one explanation)
    if a.teach and Path(a.teach).exists():
        for l in open(a.teach, encoding="utf-8"):
            r = json.loads(l)
            c = by_cid.get(r["cid"])
            if c is None or split_of(c["doc_id"]) != "train":
                continue
            for it in r.get("items", [])[:1]:
                ans = strip_attr(it.get("answer", ""))
                qs = [q.strip() for q in it.get("questions", []) if 15 <= len(q.strip()) <= 400 and not BAD_Q.search(q)]
                if not qs or not 200 <= len(ans) <= 2500 or SRC_WORDS.search(ans) or support(ans, c["text"]) < a.teach_support:
                    stats["teach_rej"] += 1
                    continue
                docs.append({"text": note([(q, ans) for q in qs]), "kind": "teach_note", "doc_id": c["doc_id"]})
        stats["teach_notes"] = sum(d["kind"] == "teach_note" for d in docs)

    # B. teacher rewrites: two wordings (encyclopedic entry + lesson) per chunk, cached and resumable
    cache_p = out / "rewrite_cache.jsonl"
    cache = {}
    if cache_p.exists():
        for l in cache_p.open(encoding="utf-8"):
            r = json.loads(l)
            cache[r["cid"]] = r
    sel = select_chunks(chunks, "train", a.n_rewrite, a.per_doc, a.seed)
    jobs = [(chunk_id(c), c) for c in sel if chunk_id(c) not in cache]
    if jobs:
        backend = make_backend(a.backend, a.teacher, a.max_model_len)
        with cache_p.open("a", encoding="utf-8") as f:
            for i in range(0, len(jobs), a.batch):
                part = jobs[i:i + a.batch]
                prompts = [REWRITE.format(title=c.get("title") or "?", author=f" ({c['author']})" if c.get("author") else "",
                                          cats=", ".join((c.get("categories") or [])[:3]) or "—", text=c["text"])
                           for _, c in part]
                for (cid, _), raw in zip(part, backend.generate(prompts, max_tokens=1400, temperature=a.temperature)):
                    cache[cid] = {"cid": cid, "texts": parse_rewrite(raw)}
                    f.write(json.dumps(cache[cid], ensure_ascii=False) + "\n")
                f.flush()
                print(f"rewrite generated {min(i + a.batch, len(jobs))}/{len(jobs)}", flush=True)
    for c in sel:
        for t in cache.get(chunk_id(c), {}).get("texts", [])[:2]:
            t = clean(t)
            if not 300 <= len(t) <= 3500 or SRC_WORDS.search(t):
                stats["rewrite_rej_form"] += 1
                continue
            if support(t, c["text"]) < a.rewrite_support:
                stats["rewrite_rej_support"] += 1
                continue
            docs.append({"text": t, "kind": "rewrite", "doc_id": c["doc_id"]})
    stats["rewrites"] = sum(d["kind"] == "rewrite" for d in docs)

    # C. original corpus pages, so the new text does not crowd out the source wording
    aug_chars = sum(len(d["text"]) for d in docs)
    corpus = [json.loads(l) for l in open(Path(a.cpt) / "train.jsonl", encoding="utf-8") if l.strip()]
    rnd.shuffle(corpus)
    target, got = int(aug_chars * a.corpus_share / (1 - a.corpus_share)), 0
    for r in corpus:
        if got >= target:
            break
        docs.append({"text": r["text"], "kind": "corpus", "doc_id": r.get("doc_id")})
        got += len(r["text"])
    rnd.shuffle(docs)
    with open(out / "train.jsonl", "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    shutil.copy(Path(a.cpt) / "val.jsonl", out / "val.jsonl")
    chars = defaultdict(int)
    for d in docs:
        chars[d["kind"]] += len(d["text"])
    meta = {"records": dict(Counter(d["kind"] for d in docs)), "chars": dict(chars),
            "total_chars": sum(chars.values()), "stats": dict(stats), "source": str(a.cpt)}
    (out / "manifest.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print("CPT_K1", json.dumps(meta, ensure_ascii=False), flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rag", required=True)
    ap.add_argument("--cpt", required=True, help="cpt_v3 dir (corpus pages and val set)")
    ap.add_argument("--cache", required=True, help="sft_v4 gen_cache.jsonl")
    ap.add_argument("--teach", default=None, help="sft_k1 teach_cache.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--teacher", default="Qwen/Qwen3-14B-AWQ")
    ap.add_argument("--backend", default="auto", choices=["auto", "vllm", "hf", "mock"])
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--n-rewrite", type=int, default=8000)
    ap.add_argument("--per-doc", type=int, default=20)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--min-support", type=float, default=0.55)
    ap.add_argument("--teach-support", type=float, default=0.45)
    ap.add_argument("--rewrite-support", type=float, default=0.45)
    ap.add_argument("--corpus-share", type=float, default=0.3, help="original pages, share of the mix in characters")
    ap.add_argument("--seed", type=int, default=31)
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
