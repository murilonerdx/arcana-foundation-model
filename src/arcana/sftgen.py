"""Phase D2 — grounded instruction data generated ON COLAB GPU (vLLM), with automatic verification.

Pipeline per chunk (page-level passage from the RAG index):
  1. select   : quality-filtered chunks, stratified by category, capped per document, split-aware
                (train docs -> training data, val docs -> val data, test docs -> held-out grounded eval set).
  2. generate : a teacher LLM writes question/answer pairs of several task types, answerable ONLY from the passage.
  3. verify   : JSON shape, length, lexical support of the answer in the passage, optional LLM-judge
                "is it fully supported?" pass, near-duplicate question removal.
  4. format   : RAFT-style records (gold passage + distractor passages, cite [n]; some with the gold removed ->
                the target is an explicit "insufficient evidence" answer), closed-book records (knowledge
                internalization, with attribution), and synthetic OCR-correction records (no LLM).

Everything is resumable (raw generations cached per chunk) and versioned (manifest with params + file hashes).
Nothing here runs on the user's PC: the vLLM backend is meant for a Colab GPU runtime.

    python -m arcana.sftgen --rag $ROOT/12_RAG --out $ROOT/07_DATASETS --version sft_v2 \
        --teacher Qwen/Qwen3-14B-AWQ --n-chunks 6000 --judge
    python -m arcana.sftgen ... --split test --version grounded_test_v1 --n-chunks 300   # held-out eval set
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from .datasets import file_sha, split_of
from .rag import BM25, fold, tokenize

SYSTEM_RAG = ("Você é ARCANA, pesquisador de tradições esotéricas (hermetismo, alquimia, teurgia, magia cerimonial, "
              "Cabala, Golden Dawn, sistema enoquiano). Responda em português usando SOMENTE as fontes fornecidas, "
              "cite-as como [n] e distinga fato histórico, doutrina da tradição e interpretação. "
              "Se as fontes não bastarem, diga isso claramente.")
SYSTEM_CLOSED = ("Você é ARCANA, pesquisador de tradições esotéricas. Responda em português com precisão, atribua "
                 "doutrinas e práticas aos autores/tradições de origem e não invente citações nem datas.")
ABSTAIN = ("As fontes fornecidas não contêm informação suficiente para responder a isso com segurança. "
           "Não vou supor o conteúdo; seria preciso consultar uma fonte que trate diretamente do tema.")

TASKS = {
    "factual": "perguntas factuais objetivas (quem, o quê, quando, onde) respondidas pelo trecho",
    "explain": "pedidos de explicação de um conceito, símbolo, termo ou procedimento descrito no trecho",
    "attribution": "perguntas sobre o que um autor/tradição específico afirma, com a resposta atribuindo a fonte "
                   "(\"segundo o texto...\") sem apresentar a doutrina como fato histórico",
    "structure": "perguntas sobre estrutura, sequência, correspondências, listas ou tabelas presentes no trecho "
                 "(ex.: ordem de chamadas, nomes, hierarquias, correspondências elementais)",
}
PROMPT = """Você é um especialista criando dados de treino para um assistente de pesquisa esotérica.
Obra: "{title}"{author}, página {page}. Categoria: {cats}.

TRECHO:
\"\"\"
{text}
\"\"\"

Crie {n} pares pergunta/resposta em português do tipo: {task_desc}.
Regras obrigatórias:
- Cada resposta deve ser 100% sustentada pelo trecho; não use conhecimento externo.
- Não invente nomes, datas, páginas ou obras. Preserve grafias de nomes próprios e termos (latim, hebraico, enoquiano).
- A pergunta deve fazer sentido sozinha (mencione o tema explicitamente; não diga "segundo o trecho" na pergunta).
- Respostas de 2 a 6 frases, claras e completas.
- Se o trecho não permitir perguntas boas desse tipo (ex.: índice, sumário, texto truncado), responda [].
Responda SOMENTE com JSON: [{{"question": "...", "answer": "..."}}]"""
FALSE_PREMISE = """PASSAGEM:
\"\"\"
{text}
\"\"\"
PERGUNTA CORRETA: {q}
RESPOSTA CORRETA: {a}

Escreva uma variação da pergunta que contenha uma PREMISSA FALSA plausível, contradita pela passagem (ex.: autor, data,
origem, número ou atribuição errados), e a resposta ideal: ela recusa a premissa, diz claramente o que está errado e
dá a informação correta da passagem. Não cite "o texto" nem "a passagem" na pergunta nem na resposta.
Responda SOMENTE com JSON: [{{"question": "...", "answer": "..."}}]"""
GENERAL = """Reescreva a instrução abaixo em português do Brasil (adapte nomes e contexto se preciso) e responda-a de
forma útil, correta e concisa, como um assistente geral competente. Se a instrução pedir algo nocivo, troque por uma
pergunta inofensiva do mesmo assunto.
INSTRUÇÃO: {p}
Responda SOMENTE com JSON: [{{"question": "...", "answer": "..."}}]"""
SYSTEM_GENERAL = "Você é ARCANA, um assistente útil. Responda em português com precisão e clareza."
BAD_Q = re.compile(r"(?i)\bp[áa]gina\b|\bpage\b|\bp\.\s*\d|\btrecho\b|\bpassagem\b|\btexto (acima|apresentado|fornecido)\b")
ATTR = [re.compile(r"(?i)\b(segundo|de acordo com|conforme)\s+(o|a|este|esta)\s+(texto|trecho|passagem|fonte)\s*,?\s*"),
        re.compile(r"(?i)\b(o|a)\s+(texto|trecho|passagem)\s+(afirma|diz|explica|menciona|descreve|indica|relata|sugere)\s+que\s+"),
        re.compile(r"(?i)\b(o|a)\s+(texto|trecho|passagem)\s+(afirma|diz|explica|menciona|descreve|indica|relata|sugere)\s*")]


def closed_answer(a: str) -> str | None:
    """Closed-book target: same content, no source attribution (citing from memory teaches fabricated citations)."""
    for r in ATTR:
        a = r.sub("", a)
    a = a.strip()
    if not a or re.search(r"(?i)\b(texto|trecho|passagem)\b", a):
        return None
    return a[0].upper() + a[1:]


JUDGE = """PASSAGEM:
\"\"\"
{text}
\"\"\"
PERGUNTA: {q}
RESPOSTA: {a}

A RESPOSTA está totalmente sustentada pela PASSAGEM, sem afirmações externas ou inventadas? Responda apenas SIM ou NAO."""


# ---------------------------------------------------------------- backends
class MockBackend:
    """Deterministic offline backend for tests: answers with sentences copied from the passage."""

    def generate(self, prompts: list[str], max_tokens: int = 900, temperature: float = 0.0) -> list[str]:
        outs = []
        for p in prompts:
            if p.rstrip().endswith("SIM ou NAO."):
                outs.append("SIM")
                continue
            if '"correctness"' in p:
                outs.append('{"correctness": 4, "faithfulness": 5, "hallucination": false, "abstained": false}')
                continue
            m = re.search(r'TRECHO:\n"""\n(.*?)\n"""', p, re.S)
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", m.group(1) if m else "") if len(s.strip()) > 40]
            items = [{"question": f"O que o texto diz sobre {' '.join(s.split()[:4])}?", "answer": s} for s in sents[:2]]
            outs.append(json.dumps(items, ensure_ascii=False))
        return outs


def is_mistral(model: str) -> bool:
    return "mistral" in model.lower()


class VLLMBackend:
    """vLLM teacher. Mistral models (e.g. mistralai/Mistral-Small-3.2-24B-Instruct-2506, 0.860 on bench v2 — the
    strongest teacher we measured) load in Mistral format and, on a single A100, in fp8 (weight-only) so the 24B fits
    with room for the KV cache; prompts then go through llm.chat with the model's own template."""

    def __init__(self, model: str, max_model_len: int = 4096, gpu_mem: float = 0.90, quantization: str | None = None):
        from vllm import LLM, SamplingParams  # Colab GPU runtime only

        self.SamplingParams = SamplingParams
        self.mistral = is_mistral(model)
        kw = {}
        if self.mistral:
            kw.update(tokenizer_mode="mistral", config_format="mistral", load_format="mistral")
            quantization = quantization or os.environ.get("ARCANA_TEACHER_QUANT", "fp8")
        if quantization and quantization != "none":
            kw["quantization"] = quantization
        self.llm = LLM(model=model, max_model_len=max_model_len, gpu_memory_utilization=gpu_mem,
                       trust_remote_code=False, enable_prefix_caching=True, **kw)
        self.tok = None if self.mistral else self.llm.get_tokenizer()

    def _chat(self, p: str) -> str:
        return self.tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)

    def generate(self, prompts: list[str], max_tokens: int = 900, temperature: float = 0.3) -> list[str]:
        sp = self.SamplingParams(temperature=temperature, top_p=0.9, max_tokens=max_tokens)
        if self.mistral:
            outs = self.llm.chat([[{"role": "user", "content": p}] for p in prompts], sp, use_tqdm=True)
        else:
            outs = self.llm.generate([self._chat(p) for p in prompts], sp, use_tqdm=True)
        return [o.outputs[0].text for o in outs]


class HFBackend:
    """Fallback when vLLM is unavailable (much slower): transformers batched generation."""

    def __init__(self, model: str, batch: int = 8):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch, self.batch = torch, batch
        self.tok = AutoTokenizer.from_pretrained(model, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(model, torch_dtype="auto", device_map="auto")

    def generate(self, prompts: list[str], max_tokens: int = 900, temperature: float = 0.3) -> list[str]:
        outs = []
        for i in range(0, len(prompts), self.batch):
            texts = [self.tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                                  add_generation_prompt=True, enable_thinking=False)
                     for p in prompts[i:i + self.batch]]
            enc = self.tok(texts, return_tensors="pt", padding=True).to(self.model.device)
            with self.torch.no_grad():
                g = self.model.generate(**enc, max_new_tokens=max_tokens, do_sample=temperature > 0,
                                        temperature=max(temperature, 1e-5), top_p=0.9)
            outs += self.tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return outs


def make_backend(name: str, model: str, max_model_len: int):
    if name == "mock":
        return MockBackend()
    if name == "vllm":
        return VLLMBackend(model, max_model_len)
    if name == "hf":
        return HFBackend(model)
    try:
        return VLLMBackend(model, max_model_len)
    except ImportError:
        print("vLLM not installed -> transformers fallback (slow)", file=sys.stderr)
        return HFBackend(model)


# ---------------------------------------------------------------- helpers
def parse_items(raw: str) -> list[dict]:
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    m = re.search(r"\[.*\]", raw, re.S)
    if not m:
        return []
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    return [d for d in data if isinstance(d, dict) and isinstance(d.get("question"), str)
            and isinstance(d.get("answer"), str)]


def support(answer: str, passage: str) -> float:
    """Fraction of the answer's content words that occur in the passage (diacritics/case folded)."""
    a = [t for t in tokenize(answer) if len(t) > 3]
    if not a:
        return 0.0
    p = set(tokenize(passage))
    return sum(t in p for t in a) / len(a)


def qkey(q: str) -> str:
    return " ".join(sorted(set(t for t in tokenize(q) if len(t) > 3)))


def chunk_id(c: dict) -> str:
    return hashlib.sha1(f"{c['doc_id']}|{c['page']}|{c['text'][:200]}".encode()).hexdigest()[:16]


def ocr_noise(text: str, rnd: random.Random) -> str:
    subs = [("m", "rn"), ("l", "1"), ("o", "0"), ("e", "c"), ("ç", "c"), ("ã", "a"), ("é", "e"), ("fi", "f i")]
    out = []
    for w in text.split(" "):
        if rnd.random() < 0.12 and len(w) > 3:
            a, b = rnd.choice(subs)
            w = w.replace(a, b, 1)
        if rnd.random() < 0.03 and len(w) > 6:
            k = len(w) // 2
            w = w[:k] + "-\n" + w[k:]
        out.append(w)
    return " ".join(out)


def select_chunks(chunks: list[dict], split: str, n: int, per_doc: int, seed: int) -> list[dict]:
    rnd = random.Random(seed)
    ok = [c for c in chunks if split_of(c["doc_id"]) == split and c.get("quality", 0) >= 0.75
          and 450 <= len(c["text"]) <= 1600]
    by_cat = defaultdict(list)
    for c in ok:
        by_cat[(c.get("categories") or ["NAO_CLASSIFICADO"])[0]].append(c)
    for v in by_cat.values():
        rnd.shuffle(v)
    picked, per = [], Counter()
    while len(picked) < n and any(by_cat.values()):  # round-robin over categories -> balanced topics
        for k in list(by_cat):
            while by_cat[k]:
                c = by_cat[k].pop()
                if per[c["doc_id"]] < per_doc:
                    per[c["doc_id"]] += 1
                    picked.append(c)
                    break
            if len(picked) >= n:
                break
        by_cat = {k: v for k, v in by_cat.items() if v}
    return picked


# ---------------------------------------------------------------- main
def run(args) -> int:
    out = Path(args.out) / args.version
    out.mkdir(parents=True, exist_ok=True)
    rnd = random.Random(args.seed)
    chunks = [json.loads(l) for l in (Path(args.rag) / "chunks.jsonl").open(encoding="utf-8")]
    chunks = [c for c in chunks if not c.get("private")]
    if not args.allow_ritual_templates:  # private Astral/Rituais templates: opt-in only
        chunks = [c for c in chunks if not c.get("ritual_template")]
    sel = select_chunks(chunks, args.split, args.n_chunks, args.per_doc, args.seed)
    print(f"selected {len(sel)} chunks from split={args.split}", flush=True)

    # 1-2. generate (cached, resumable)
    cache_p = out / "gen_cache.jsonl"
    cache = {}
    if cache_p.exists():
        for l in cache_p.open(encoding="utf-8"):
            r = json.loads(l)
            cache[r["cid"]] = r
    jobs = []
    for c in sel:
        cid = chunk_id(c)
        if cid in cache:
            continue
        cats = c.get("categories") or []
        tasks = ["factual", "explain", "attribution"] + (["structure"] if any("ENOCH" in x for x in cats) else [])
        task = rnd.choice(tasks)
        prompt = PROMPT.format(title=c.get("title") or "?", author=f" ({c['author']})" if c.get("author") else "",
                               page=c["page"], cats=", ".join(cats[:3]) or "—", text=c["text"],
                               n=args.per_chunk, task_desc=TASKS[task])
        jobs.append((cid, c, task, prompt))
    if jobs:
        backend = make_backend(args.backend, args.teacher, args.max_model_len)
        with cache_p.open("a", encoding="utf-8") as f:
            for i in range(0, len(jobs), args.batch):
                part = jobs[i:i + args.batch]
                raws = backend.generate([j[3] for j in part], temperature=args.temperature)
                for (cid, c, task, _), raw in zip(part, raws):
                    r = {"cid": cid, "task": task, "items": parse_items(raw)}
                    cache[cid] = r
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
                print(f"generated {min(i + args.batch, len(jobs))}/{len(jobs)}", flush=True)
    else:
        backend = None

    # 3. verify
    stats = Counter()
    by_cid = {chunk_id(c): c for c in sel}
    cands, seen_q = [], set()
    for cid, r in cache.items():
        c = by_cid.get(cid)
        if c is None:
            continue
        stats["raw_items"] += len(r["items"])
        if not r["items"]:
            stats["chunks_without_items"] += 1
        for it in r["items"][:args.per_chunk]:
            q, a = it["question"].strip(), it["answer"].strip()
            if not (15 <= len(q) <= 400 and 40 <= len(a) <= 1500):
                stats["rej_length"] += 1
                continue
            if args.filter_questions and BAD_Q.search(q):
                stats["rej_context_dependent_q"] += 1
                continue
            s = support(a, c["text"])
            if s < args.min_support:
                stats["rej_support"] += 1
                continue
            k = qkey(q)
            if k in seen_q:
                stats["rej_duplicate"] += 1
                continue
            seen_q.add(k)
            cands.append({"q": q, "a": a, "support": round(s, 3), "task": r["task"], "chunk": c})
    if args.judge and cands:
        backend = backend or make_backend(args.backend, args.teacher, args.max_model_len)
        verdicts = []
        for i in range(0, len(cands), args.batch):
            part = cands[i:i + args.batch]
            verdicts += backend.generate([JUDGE.format(text=x["chunk"]["text"], q=x["q"], a=x["a"]) for x in part],
                                         max_tokens=4, temperature=0.0)
        kept = []
        for x, v in zip(cands, verdicts):
            if fold(v).strip().startswith("sim"):
                kept.append(x)
            else:
                stats["rej_judge"] += 1
        cands = kept
    stats["verified_items"] = len(cands)

    # 4. format
    if args.split == "test":  # held-out grounded eval set: keep reference + gold location, no formatting
        path = out / "grounded_test.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for x in cands:
                c = x["chunk"]
                f.write(json.dumps({"id": f"gt-{chunk_id(c)}-{qkey(x['q'])[:20]}", "question": x["q"],
                                    "reference": x["a"], "gold_doc": c["doc_id"], "gold_page": c["page"],
                                    "title": c.get("title"), "passage": c["text"], "task": x["task"],
                                    "categories": c.get("categories", [])}, ensure_ascii=False) + "\n")
        files = {"grounded_test.jsonl": file_sha(path)}
    else:
        pool = [c for c in chunks if split_of(c["doc_id"]) == args.split and len(c["text"]) > 300]
        bm = BM25([tokenize(c["text"]) for c in pool]) if args.distractors and pool else None
        recs = []
        for x in cands:
            c = x["chunk"]
            title = c.get("title") or "fonte"
            u = rnd.random()
            ca = closed_answer(x["a"]) if args.closed_no_attribution else \
                re.sub(r"(?i)segundo o (texto|trecho)", lambda _m: f"segundo {title}", x["a"])  # lambda: titles may contain backslashes
            if u < args.p_closed and ca:  # closed-book: internalize knowledge
                a = ca
                recs.append({"messages": [{"role": "system", "content": SYSTEM_CLOSED},
                                          {"role": "user", "content": x["q"]},
                                          {"role": "assistant", "content": a}], "kind": "closed"})
                stats["fmt_closed"] += 1
                continue
            distract = []
            if bm is not None:
                for i, _ in bm.search(tokenize(x["q"]), k=30):
                    d = pool[i]
                    if d["doc_id"] != c["doc_id"]:
                        distract.append(d)
                    if len(distract) >= args.distractors:
                        break
            drop_gold = rnd.random() < args.p_abstain and distract
            ctx = distract + ([] if drop_gold else [c])
            rnd.shuffle(ctx)
            src = "\n\n".join(f"[{i + 1}] {d.get('title') or 'fonte'}, p. {d['page']}\n{d['text']}"
                              for i, d in enumerate(ctx))
            if drop_gold:
                ans = ABSTAIN
                stats["fmt_abstain"] += 1
            else:
                n = ctx.index(c) + 1
                ans = re.sub(r"(?i)segundo o (texto|trecho)", lambda _m: f"segundo a fonte [{n}]", x["a"])
                if f"[{n}]" not in ans:
                    ans = f"{ans} [{n}]"
                stats["fmt_raft"] += 1
            recs.append({"messages": [{"role": "system", "content": SYSTEM_RAG},
                                      {"role": "user", "content": f"Fontes:\n{src}\n\nPergunta: {x['q']}"},
                                      {"role": "assistant", "content": ans}],
                         "kind": "abstain" if drop_gold else "raft"})
        # false-premise items (teacher, verified by judge): teach correcting wrong premises instead of accepting them
        if args.p_false > 0 and cands:
            backend = backend or make_backend(args.backend, args.teacher, args.max_model_len)
            fp = [x for x in cands if x["task"] != "structure"]
            fp = rnd.sample(fp, min(len(fp), int(len(cands) * args.p_false)))
            fc_p = out / "false_cache.jsonl"
            fcache = {}
            if fc_p.exists():
                for l in fc_p.open(encoding="utf-8"):
                    r = json.loads(l)
                    fcache[r["key"]] = r
            todo = [x for x in fp if qkey(x["q"]) not in fcache]
            with fc_p.open("a", encoding="utf-8") as f:
                for i in range(0, len(todo), args.batch):
                    part = todo[i:i + args.batch]
                    raws = backend.generate([FALSE_PREMISE.format(text=x["chunk"]["text"], q=x["q"], a=x["a"]) for x in part],
                                            temperature=args.temperature)
                    for x, raw in zip(part, raws):
                        it = parse_items(raw)[:1]
                        r = {"key": qkey(x["q"]), "items": it}
                        fcache[r["key"]] = r
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
            fitems = []
            for x in fp:
                it = (fcache.get(qkey(x["q"])) or {}).get("items") or []
                if it and 15 <= len(it[0]["question"]) <= 400 and 40 <= len(it[0]["answer"]) <= 1500 \
                        and not BAD_Q.search(it[0]["question"]):
                    fitems.append((x, it[0]))
            if args.judge and fitems:
                vs = backend.generate([JUDGE.format(text=x["chunk"]["text"], q=it["question"], a=it["answer"]) for x, it in fitems],
                                      max_tokens=4, temperature=0.0)
                fitems = [fi for fi, v in zip(fitems, vs) if fold(v).strip().startswith("sim")]
            for x, it in fitems:
                ca = closed_answer(it["answer"])
                if rnd.random() < 0.5 and ca:
                    recs.append({"messages": [{"role": "system", "content": SYSTEM_CLOSED},
                                              {"role": "user", "content": it["question"]},
                                              {"role": "assistant", "content": ca}], "kind": "false_premise_closed"})
                else:
                    c = x["chunk"]
                    src = f"[1] {c.get('title') or 'fonte'}, p. {c['page']}\n{c['text']}"
                    recs.append({"messages": [{"role": "system", "content": SYSTEM_RAG},
                                              {"role": "user", "content": f"Fontes:\n{src}\n\nPergunta: {it['question']}"},
                                              {"role": "assistant", "content": f"{it['answer']} [1]"}],
                                 "kind": "false_premise_rag"})
                stats["fmt_false_premise"] += 1
        # general-assistant items (regression guard): public instruction prompts rewritten/answered by the teacher
        if args.general > 0:
            backend = backend or make_backend(args.backend, args.teacher, args.max_model_len)
            from datasets import load_dataset  # Colab only
            ds = load_dataset(args.general_source, split=args.general_split)
            ds = ds.shuffle(seed=args.seed).select(range(min(len(ds), args.general * 2)))
            prompts = [m[0]["content"] for m in ds["messages"] if m and m[0]["role"] == "user" and len(m[0]["content"]) < 1500]
            g_p = out / "general_cache.jsonl"
            if not g_p.exists():
                raws = backend.generate([GENERAL.format(p=p) for p in prompts[:args.general]], temperature=args.temperature)
                with g_p.open("w", encoding="utf-8") as f:
                    for raw in raws:
                        f.write(json.dumps({"items": parse_items(raw)[:1]}, ensure_ascii=False) + "\n")
            for l in g_p.open(encoding="utf-8"):
                it = json.loads(l)["items"]
                if it and len(it[0]["answer"]) >= 20:
                    recs.append({"messages": [{"role": "system", "content": SYSTEM_GENERAL},
                                              {"role": "user", "content": it[0]["question"]},
                                              {"role": "assistant", "content": it[0]["answer"]}], "kind": "general"})
                    stats["fmt_general"] += 1
        # synthetic OCR correction (no LLM): teaches robustness to noisy scans
        for c in rnd.sample(sel, min(len(sel), int(len(recs) * args.p_ocr))):
            recs.append({"messages": [{"role": "system", "content": "Corrija erros de OCR preservando o texto original."},
                                      {"role": "user", "content": ocr_noise(c["text"], rnd)},
                                      {"role": "assistant", "content": c["text"]}], "kind": "ocr_fix"})
            stats["fmt_ocr_fix"] += 1
        rnd.shuffle(recs)
        for r in recs:
            r.update({"origin": f"synthetic:{args.teacher}", "review_status": "unreviewed"})
        path = out / f"{'train' if args.split == 'train' else args.split}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        files = {path.name: file_sha(path)}
    manifest = {"version": args.version, "type": "sft_grounded_synthetic" if args.split != "test" else "grounded_eval",
                "split": args.split, "teacher": args.teacher, "backend": args.backend,
                "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                "params": {k: v for k, v in vars(args).items() if k not in ("rag", "out")},
                "prompt_sha": hashlib.sha256((PROMPT + JUDGE).encode()).hexdigest()[:12],
                "stats": dict(stats), "files": files,
                "warning": "Synthetic, teacher-generated. Verified automatically (support + optional judge), "
                           "NOT human-reviewed. PRIVATE (derived from copyrighted text)."}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(manifest["stats"], indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--split", default="train", choices=["train", "val", "test"])
    ap.add_argument("--allow-ritual-templates", action="store_true",
                    help="use chunks from the private (name-scrubbed) Astral/Rituais templates (default: excluded)")
    ap.add_argument("--teacher", default="Qwen/Qwen3-14B-AWQ")
    ap.add_argument("--backend", default="auto", choices=["auto", "vllm", "hf", "mock"])
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--n-chunks", type=int, default=6000)
    ap.add_argument("--per-doc", type=int, default=12)
    ap.add_argument("--per-chunk", type=int, default=3)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--min-support", type=float, default=0.55)
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--distractors", type=int, default=3)
    ap.add_argument("--p-closed", type=float, default=0.35)
    ap.add_argument("--p-abstain", type=float, default=0.12)
    ap.add_argument("--p-ocr", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--filter-questions", action="store_true", help="drop page/passage-dependent questions")
    ap.add_argument("--closed-no-attribution", action="store_true", help="closed-book answers never name a source")
    ap.add_argument("--p-false", type=float, default=0.0, help="fraction of verified items turned into false-premise items")
    ap.add_argument("--general", type=int, default=0, help="number of general-assistant items (regression guard)")
    ap.add_argument("--general-source", default="HuggingFaceH4/ultrachat_200k")
    ap.add_argument("--general-split", default="train_sft")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
