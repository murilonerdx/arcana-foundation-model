"""Knowledge SFT set (sft_k1): teach the model to KNOW and EXPLAIN from memory, without sources or citations.

Why: rounds 5-7 trained mostly retrieval answers ("answer from the passages, cite [n]"); only ~27% of the SFT records
were closed-book, with short 2-6 sentence answers. The owner's goal is a model that has learned the traditions and
explains them on its own. Knowledge is extracted from memory far better when each fact is seen through several
different questions and in explanatory prose, so this set is:

  A. reuse: every verified question/answer of the sft_v4 generation cache as a closed-book record (no sources in the
     prompt, no "according to the text" in the answer)  - no GPU needed;
  B. teach: new teacher generations on other chunks - two differently phrased questions (direct and as a student
     would ask) sharing one didactic answer (meaning, context in the tradition, relations), grounded in the passage and
     checked by word support plus the teacher as judge;
  C. guards from sft_v5: general-assistant and closed-book false-premise records, and a small share of retrieval
     records so the research mode is not lost.

    python -m arcana.knowgen --rag /content/rag_local --cache $DS/sft_v4/gen_cache.jsonl --sft $DS/sft_v5 \
        --out $DS/sft_k1 --n-teach 6000 --judge
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from .datasets import split_of
from .rag import fold
from .sftgen import ATTR, BAD_Q, JUDGE, closed_answer, chunk_id, make_backend, qkey, select_chunks, support

SYSTEM_TEACH = ("Você é ARCANA, especialista e professor de tradições esotéricas ocidentais (hermetismo, alquimia, "
                "teurgia, magia cerimonial, grimórios, Cabala, Golden Dawn, sistema enoquiano, astrologia, tarô). "
                "Responda em português, de memória, explicando com clareza e profundidade: o que é, de onde vem, como "
                "se relaciona com o resto da tradição. Atribua doutrinas a seus autores e tradições, distinga história "
                "de doutrina e não invente citações, datas ou nomes. Se não souber, diga.")
TEACH = """Você é um professor de tradições esotéricas criando material de estudo.
Obra: "{title}"{author}. Categoria: {cats}.

TRECHO:
\"\"\"
{text}
\"\"\"

Escolha o conceito, figura, símbolo, prática ou ideia MAIS importante do trecho e crie:
1. duas perguntas diferentes sobre ele: uma direta e objetiva, outra como um estudante curioso perguntaria;
2. UMA resposta didática que sirva para as duas: explique o que é, o sentido dentro da tradição e como se liga a
   outros elementos citados no trecho, em 5 a 9 frases, em português claro.
Regras obrigatórias:
- Tudo na resposta precisa estar sustentado pelo trecho; não acrescente fatos externos.
- Não mencione "o texto", "o trecho", "a passagem", páginas nem a obra; escreva como quem sabe o assunto.
- Preserve grafias de nomes próprios e termos (latim, hebraico, enoquiano).
- As perguntas precisam fazer sentido sozinhas (nomeie o tema).
- Se o trecho não tiver conteúdo ensinável (índice, sumário, lista solta, texto truncado), responda [].
Responda SOMENTE com JSON: [{{"questions": ["...", "..."], "answer": "..."}}]"""
SRC_WORDS = re.compile(r"(?i)\b(trecho|passagem)\b|\bp[áa]gina\b|\b(o|este|neste|no)\s+texto\b")
LEAD = re.compile(r"(?i)^(segundo|de acordo com|conforme)\s+(o|a|este|esta)\s+(texto|trecho|passagem|fonte)\s*,?\s*")


def strip_attr(a: str) -> str:
    """Drop 'according to the text' lead-ins and whole meta-sentences ("The passage also stresses...", "The most
    important concept in the excerpt is...") that the teacher writes despite the rules; keep the teaching content."""
    for r in (LEAD, *ATTR):
        a = r.sub("", a)
    sents = re.split(r"(?<=[.!?])\s+", a.strip())
    a = " ".join(x for x in sents if not SRC_WORDS.search(x) and not re.search(r"(?i)\btexto\b", x)).strip()
    return a[:1].upper() + a[1:] if a else a


def parse_teach(raw: str) -> list[dict]:
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
    m = re.search(r"\[.*\]", raw, re.S)
    if not m:
        return []
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    out = []
    for d in data if isinstance(data, list) else []:
        qs = d.get("questions") if isinstance(d, dict) else None
        if isinstance(qs, list) and isinstance(d.get("answer"), str):
            qs = [q.strip() for q in qs if isinstance(q, str) and q.strip()]
            if qs:
                out.append({"questions": qs[:2], "answer": d["answer"].strip()})
    return out


def rec(q: str, a: str, kind: str) -> dict:
    return {"messages": [{"role": "system", "content": SYSTEM_TEACH}, {"role": "user", "content": q},
                         {"role": "assistant", "content": a}], "kind": kind}


def run(a) -> int:
    rnd = random.Random(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    chunks = [json.loads(l) for l in (Path(a.rag) / "chunks.jsonl").open(encoding="utf-8")]
    chunks = [c for c in chunks if not c.get("private") and not c.get("ritual_template")]
    by_cid = {chunk_id(c): c for c in chunks}
    stats, seen, recs = Counter(), set(), []

    # A. reuse the sft_v4 generations as closed-book knowledge
    used = set()
    for l in open(a.cache, encoding="utf-8"):
        r = json.loads(l)
        c = by_cid.get(r["cid"])
        if c is None or split_of(c["doc_id"]) != "train":
            stats["reuse_no_chunk"] += 1
            continue
        used.add(r["cid"])
        for it in r["items"]:
            q, ans = it["question"].strip(), it["answer"].strip()
            if not (15 <= len(q) <= 400 and 40 <= len(ans) <= 1500) or BAD_Q.search(q):
                stats["reuse_rej_form"] += 1
                continue
            if support(ans, c["text"]) < a.min_support:
                stats["reuse_rej_support"] += 1
                continue
            ca = closed_answer(ans)
            k = qkey(q)
            if not ca or k in seen:
                stats["reuse_rej_attr_or_dup"] += 1
                continue
            seen.add(k)
            recs.append(rec(q, ca, "closed_k"))
    stats["reuse_kept"] = sum(r["kind"] == "closed_k" for r in recs)
    print("reuse", dict(stats), flush=True)

    # B. new didactic generations (two phrasings, one explanatory answer), cached and resumable
    cache_p = out / "teach_cache.jsonl"
    cache = {}
    if cache_p.exists():
        for l in cache_p.open(encoding="utf-8"):
            r = json.loads(l)
            cache[r["cid"]] = r
    pool = [c for c in chunks if chunk_id(c) not in used]
    sel = select_chunks(pool, "train", a.n_teach, a.per_doc, a.seed)
    jobs = [(chunk_id(c), c) for c in sel if chunk_id(c) not in cache]
    backend = None
    if jobs:
        backend = make_backend(a.backend, a.teacher, a.max_model_len)
        with cache_p.open("a", encoding="utf-8") as f:
            for i in range(0, len(jobs), a.batch):
                part = jobs[i:i + a.batch]
                prompts = [TEACH.format(title=c.get("title") or "?", author=f" ({c['author']})" if c.get("author") else "",
                                        cats=", ".join((c.get("categories") or [])[:3]) or "—", text=c["text"])
                           for _, c in part]
                for (cid, _), raw in zip(part, backend.generate(prompts, max_tokens=1100, temperature=a.temperature)):
                    cache[cid] = {"cid": cid, "items": parse_teach(raw)}
                    f.write(json.dumps(cache[cid], ensure_ascii=False) + "\n")
                f.flush()
                print(f"teach generated {min(i + a.batch, len(jobs))}/{len(jobs)}", flush=True)
    cands = []
    for c in sel:
        for it in cache.get(chunk_id(c), {}).get("items", [])[:1]:
            ans = strip_attr(it["answer"])
            if not 200 <= len(ans) <= 2500 or SRC_WORDS.search(ans):
                stats["teach_rej_form"] += 1
                continue
            if support(ans, c["text"]) < a.teach_support:
                stats["teach_rej_support"] += 1
                continue
            qs = [q for q in it["questions"] if 15 <= len(q) <= 400 and not BAD_Q.search(q) and qkey(q) not in seen]
            if not qs:
                stats["teach_rej_questions"] += 1
                continue
            cands.append((c, qs, ans))
    if a.judge and cands:
        backend = backend or make_backend(a.backend, a.teacher, a.max_model_len)
        v = []
        for i in range(0, len(cands), a.batch):
            v += backend.generate([JUDGE.format(text=c["text"], q=qs[0], a=ans) for c, qs, ans in cands[i:i + a.batch]],
                                  max_tokens=4, temperature=0.0)
        kept = [x for x, s in zip(cands, v) if fold(s).strip().startswith("sim")]
        stats["teach_rej_judge"] = len(cands) - len(kept)
        cands = kept
    for c, qs, ans in cands:
        for q in qs:
            seen.add(qkey(q))
            recs.append(rec(q, ans, "teach"))
    stats["teach_items"] = len(cands)

    # C. guards from sft_v5
    v5 = [json.loads(l) for l in open(Path(a.sft) / "train.jsonl", encoding="utf-8")]
    dedup = {}
    for r in v5:
        dedup.setdefault(json.dumps(r["messages"], ensure_ascii=False), r)
    v5 = list(dedup.values())  # sft_v5 doubled some kinds; keep one copy here
    for kind in ("general", "false_premise_closed"):
        recs += [r for r in v5 if r["kind"] == kind]
    rag = [r for r in v5 if r["kind"] in ("raft", "abstain", "false_premise_rag")]
    rnd.shuffle(rag)
    recs += rag[: int(len(recs) * a.rag_share)]
    rnd.shuffle(recs)
    with open(out / "train.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "val.jsonl").write_bytes((Path(a.sft) / "val.jsonl").read_bytes())
    stats["total"] = len(recs)
    meta = {"kinds": dict(Counter(r["kind"] for r in recs)), "stats": dict(stats)}
    (out / "manifest.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print("SFT_K1", json.dumps(meta, ensure_ascii=False), flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rag", required=True)
    ap.add_argument("--cache", required=True, help="sft_v4 gen_cache.jsonl")
    ap.add_argument("--sft", required=True, help="sft_v5 dir (guards and val set)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--teacher", default="Qwen/Qwen3-14B-AWQ")
    ap.add_argument("--backend", default="auto", choices=["auto", "vllm", "hf", "mock"])
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--n-teach", type=int, default=6000)
    ap.add_argument("--per-doc", type=int, default=12)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.4)
    ap.add_argument("--min-support", type=float, default=0.55)
    ap.add_argument("--teach-support", type=float, default=0.45)
    ap.add_argument("--rag-share", type=float, default=0.12)
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--seed", type=int, default=21)
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
