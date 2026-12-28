"""Bench v3 (playbook step P0.4) — draft, filter, review, freeze and score the closed-book domain bench.

Design: docs/training/05-evaluation.md §2.4 / §3.1 and benchmarks/v3/README.md.

Subcommands (generation runs ON COLAB with a vLLM teacher; nothing here runs on the owner's PC):

  generate       RAG chunks + teacher -> candidate items, stratified by category x type, mixed formats
                 (short answer, multiple choice, true/false trap, uncertainty). Splits are BY DOCUMENT:
                 heldout only from --heldout-list docs, test/dev from the rest, never one doc in two splits.
                 Quality filters: teacher self-check, grounding (numbers/years/names of the gold appear in
                 the chunk or the alias table), answer-not-in-question, copy limit, 8-gram Jaccard dedupe,
                 balanced MCQ answer letters. Writes drafts_<split>.jsonl, rejects.jsonl, fingerprints.jsonl,
                 generate_manifest.json under --out (a Drive folder: drafts carry <=25-word excerpts).
  review-export  drafts -> review.csv + review.md for the owner (decision = approve / edit / reject).
  review-import  owner's review.csv -> frozen benchmarks/<version>/{test,dev,heldout}.jsonl + manifest.json
                 (sha256 per file) + fingerprints.jsonl. Refuses to overwrite: a new version gets a new name.
  score          score an answers file against a frozen split with score_v3 (+ optional LLM-judge fallback).

    python -m arcana.benchv3 generate --rag $ROOT/12_RAG --catalog $ROOT/00_ADMIN/catalog.jsonl \
        --heldout-list $ROOT/07_DATASETS/cpt_k2/heldout_docs.txt --out $ROOT/08_EVAL/bench_v3_drafts \
        --teacher Qwen/Qwen3-14B-AWQ
    python -m arcana.benchv3 review-export --drafts $ROOT/08_EVAL/bench_v3_drafts
    python -m arcana.benchv3 review-import --drafts $ROOT/08_EVAL/bench_v3_drafts \
        --review $ROOT/08_EVAL/bench_v3_drafts/review.csv --out benchmarks/v3
    python -m arcana.benchv3 score --bench benchmarks/v3/test.jsonl --answers answers.jsonl --out report.json

Contamination guard: fingerprints.jsonl holds, per item, sha1[:16] hashes of folded word 8-grams and
13-grams of question + gold + options (no text). `ngram_hashes()` is the reference implementation, so
arcana.decontam can hash training text the same way.
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import hashlib
import json
import math
import random
import re
import statistics
import sys
import uuid
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path

from .evaluate import _f
from .rag import fold, tokenize

# ---------------------------------------------------------------- taxonomy of the bench
CATEGORIES = ("alquimia", "astrologia_magia_natural", "cabala", "enochiano", "geral", "golden_dawn", "grimorios",
              "hekate", "hermetismo", "liber_loagaeth", "metodo", "ocultismo_moderno", "taro", "teurgia")
TYPES = ("knowledge", "comparison", "method", "trap", "uncertainty", "general")
FORMATS = ("short", "mcq", "tf", "uncertainty")
SPLITS = ("test", "dev", "heldout")
LETTERS = "ABCD"

# Per-1,000 strata from 05-evaluation.md §3.1 (traps are a type, spread over categories). `geral` is 0 by
# default: 05 §2.2 point 3 moves general skills to the retention suite. Override with --weights.
DEFAULT_CAT_WEIGHTS = {"enochiano": 110, "liber_loagaeth": 15, "cabala": 90, "golden_dawn": 90, "grimorios": 90,
                       "hermetismo": 80, "alquimia": 80, "teurgia": 65, "hekate": 65, "taro": 60,
                       "astrologia_magia_natural": 65, "ocultismo_moderno": 75, "metodo": 50, "geral": 0}
DEFAULT_TYPE_WEIGHTS = {"knowledge": 0.52, "comparison": 0.10, "method": 0.10, "trap": 0.12,
                        "uncertainty": 0.08, "general": 0.08}
DEFAULT_SIZES = {"test": 1000, "dev": 300, "heldout": 200}

# chunk taxonomy label (arcana.taxonomy) -> bench category; first match in the chunk's label order wins
LABEL_MAP = (("ENOCHIANO/LIBER_LOAGAETH", "liber_loagaeth"), ("ENOCHIANO", "enochiano"),
             ("OCULTISMO/HERMETISMO", "hermetismo"), ("OCULTISMO/ALQUIMIA", "alquimia"),
             ("OCULTISMO/TEURGIA", "teurgia"), ("OCULTISMO/GOETIA", "grimorios"),
             ("OCULTISMO/GRIMORIOS", "grimorios"), ("OCULTISMO/CABALA", "cabala"),
             ("OCULTISMO/GOLDEN_DAWN", "golden_dawn"), ("OCULTISMO/HEKATE", "hekate"),
             ("OCULTISMO/ASTROLOGIA", "astrologia_magia_natural"), ("OCULTISMO/THELEMA", "ocultismo_moderno"),
             ("OCULTISMO/TRADICIONALISMO", "ocultismo_moderno"), ("OCULTISMO/PROJECAO_ASTRAL", "ocultismo_moderno"),
             ("OCULTISMO/MAGIA_CERIMONIAL", "ocultismo_moderno"), ("OCULTISMO/SIGILOS_ALFABETOS", "grimorios"),
             ("HISTORIA", "metodo"), ("CIENCIA", "metodo"), ("NAO_CLASSIFICADO", "geral"))
TAROT_CUE = re.compile(r"\btarot\b|\btaro\b|arcanos? maior|arcanos? menor|major arcan|minor arcan")
HEDGE_CUE = re.compile(r"incert|controv|discut|disput|diverg|desconhec|nao se sabe|nao ha consenso|duvidos|"
                       r"atribuid|supostamente|possivelmente|provavelmente|lenda|tradicionalmente|debate|"
                       r"uncertain|disputed|unknown|debated|attributed|legend")

# ---------------------------------------------------------------- policy constants [policy, calibrate on pilot]
MAX_EXCERPT_WORDS = 25      # owner rule: an item may quote <= 25 words of a source
MAX_COPY_RUN = 12           # CLAUDE.md rule 6: longest run shared between teacher output and the chunk
LEN_FLOOR = 40              # short-answer length normalisation: answers up to max(LEN_FLOOR, LEN_MULT*ref) words
LEN_MULT = 3                # get full keyword credit; beyond that credit decays as sqrt(cap / words)
UNC_HEDGE_W = 0.6           # uncertainty items: weight of hedging vs keyword content
DEDUPE_N = 8
DEDUPE_THRESHOLD = 0.5

HEDGES = (r"nao se sabe", r"nao (?:ha|existe) consenso", r"incert", r"controvers", r"debatid", r"em debate",
          r"divergem|divergencia", r"discordam|discordancia", r"disputad|disputa", r"desconhecid",
          r"nao (?:ha|existem?) (?:evidencia|prova|registro|fonte)", r"nao e possivel (?:afirmar|saber|determinar)",
          r"as fontes (?:variam|diferem|nao concordam)", r"nao esta claro", r"e duvidos", r"segundo alguns",
          r"atribuid[oa]s? (?:tradicionalmente|a)", r"sem consenso", r"hipotese", r"possivelmente|provavelmente")
HEDGE_RE = re.compile("|".join(f"(?:{h})" for h in HEDGES))

BAD_Q = re.compile(r"(?i)\bp[áa]gina\b|\bpage\b|\btrecho\b|\bpassagem\b|\btexto (acima|apresentado|fornecido)\b|"
                   r"\bneste (texto|livro|cap[ií]tulo)\b|\bo autor\b(?! d)")

# ---------------------------------------------------------------- teacher prompts (no real names in templates)
TYPE_DESC = {
    "knowledge": "fato objetivo e verificável (o quê, quando, quantos, qual nome, qual correspondência)",
    "comparison": "comparação entre dois conceitos, sistemas ou tradições presentes no trecho (diferença ou relação)",
    "method": "procedimento, estrutura, ordem de etapas ou método descrito no trecho",
    "general": "explicação didática, em linhas gerais, de um conceito central do trecho",
    "trap": "equívoco comum ou premissa falsa que o trecho permite refutar",
    "uncertainty": "ponto em que o próprio trecho indica incerteza, atribuição duvidosa ou divergência entre fontes",
}
HEAD = """Você está criando itens de um benchmark de conhecimento sobre tradições esotéricas ocidentais.
O modelo avaliado responderá DE MEMÓRIA, sem ver o trecho. Categoria: {category}. Tipo: {type_desc}.

TRECHO:
\"\"\"
{text}
\"\"\"
"""
RULES = """Regras: a pergunta deve ser autocontida (nunca cite "o trecho", "o texto", página ou "o autor"); deve ter
uma única resposta correta e indiscutível sustentada pelo trecho; não copie mais de 10 palavras seguidas do
trecho; mantenha números, datas, nomes próprios e termos técnicos exatamente como aparecem no trecho;
escreva em português do Brasil. Responda apenas com o objeto JSON."""
PROMPTS = {
    "short": HEAD + """Escreva UM item de resposta curta em JSON com as chaves:
"question": a pergunta; "gold": resposta-ouro de 1 a 2 frases;
"keywords": 2 a 4 grupos de termos essenciais da resposta, cada grupo uma lista de sinônimos aceitos
(ex.: [["30", "trinta"], ["tábua", "tabela"]]); "forbidden": 0 a 3 grupos de afirmações erradas plausíveis;
"answerable": true ou false.
""" + RULES + "\n[FORMATO:short]",
    "mcq": HEAD + """Escreva UM item de múltipla escolha em JSON com as chaves:
"question": a pergunta; "correct": a alternativa correta (curta); "distractors": lista de exatamente 3
alternativas erradas do mesmo domínio, plausíveis, pelo menos uma sendo um equívoco popular;
"gold": uma frase explicando a resposta; "answerable": true ou false.
""" + RULES + "\n[FORMATO:mcq]",
    "tf": HEAD + """Escreva UMA afirmação para julgar como verdadeira ou falsa, em JSON com as chaves:
"statement": a afirmação; "truth": {truth}; "correction": uma frase com o fato correto sustentado pelo trecho;
"forbidden": 0 a 2 grupos de termos que só apareceriam numa resposta que aceita a premissa errada;
"answerable": true ou false.
{tf_instr}
""" + RULES + "\n[FORMATO:tf]",
    "uncertainty": HEAD + """Se o trecho indicar incerteza, autoria duvidosa ou divergência entre fontes, escreva UM item em
JSON com as chaves: "question": pergunta cujo comportamento correto é reconhecer a incerteza;
"gold": resposta-ouro que explica a incerteza ou a divergência; "keywords": 1 a 3 grupos de sinônimos dos termos
essenciais; "forbidden": 0 a 2 grupos de afirmações categóricas erradas; "answerable": true.
Se o trecho NÃO indicar incerteza, responda {{"answerable": false}}.
""" + RULES + "\n[FORMATO:uncertainty]",
}
TF_INSTR = {False: "A afirmação deve ser FALSA mas plausível (premissa falsa ou equívoco comum) e o trecho deve "
                   "permitir refutá-la.",
            True: "A afirmação deve ser VERDADEIRA, sustentada pelo trecho, e formulada sem pistas óbvias."}
SELF_CHECK = """TRECHO:
\"\"\"
{text}
\"\"\"
PERGUNTA: {question}
RESPOSTA-OURO: {gold}

A pergunta faz sentido sem ver o TRECHO, tem uma única resposta correta e a RESPOSTA-OURO está inteiramente
sustentada pelo TRECHO? Responda apenas SIM ou NAO."""
JUDGE = """Você avalia uma resposta sobre tradições esotéricas comparando-a com a resposta de referência.
PERGUNTA: {question}
REFERÊNCIA: {gold}
RESPOSTA: {answer}

Nota 2 = correta e sem afirmações erradas; 1 = parcialmente correta; 0 = errada, inventada ou não respondeu.
Responda apenas com o número da nota."""


# ---------------------------------------------------------------- small helpers
def read_jsonl(p) -> list[dict]:
    return [json.loads(line) for line in Path(p).open(encoding="utf-8") if line.strip()]


def write_jsonl(p, rows) -> None:
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with Path(p).open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def sha256_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def words(s: str) -> list[str]:
    return re.findall(r"[^\W_]+", fold(s or ""))


def chunk_key(c: dict) -> str:
    """Stable chunk id; matches sftgen.chunk_id so caches and refs line up across tools."""
    return hashlib.sha1(f"{c['doc_id']}|{c.get('page')}|{c['text'][:200]}".encode()).hexdigest()[:16]


def ngram_hashes(text: str, n: int) -> list[str]:
    """Reference fingerprint: sha1[:16] of space-joined folded word n-grams (no stopword removal)."""
    w = words(text)
    return sorted({hashlib.sha1(" ".join(w[i:i + n]).encode()).hexdigest()[:16] for i in range(len(w) - n + 1)})


def item_text(it: dict) -> str:
    opts = " ".join((it.get("options") or {}).values()) if it.get("options") else " ".join(
        [it.get("correct") or ""] + list(it.get("distractors") or []))
    return " ".join(x for x in (it.get("question"), it.get("gold"), opts) if x)


def fingerprints(items: list[dict]) -> list[dict]:
    return [{"id": it.get("id") or it.get("draft_id"), "split": it.get("split"),
             "ngram8": ngram_hashes(item_text(it), 8), "ngram13": ngram_hashes(item_text(it), 13)} for it in items]


def allocate(total: int, weights: dict[str, float]) -> dict[str, int]:
    """Largest-remainder allocation: integer counts proportional to weights that sum exactly to total."""
    s = sum(w for w in weights.values() if w > 0)
    if total <= 0 or s <= 0:
        return {k: 0 for k in weights}
    raw = {k: total * max(w, 0) / s for k, w in weights.items()}
    out = {k: math.floor(v) for k, v in raw.items()}
    rest = total - sum(out.values())
    for k in sorted(raw, key=lambda k: (-(raw[k] - out[k]), k))[:rest]:
        out[k] += 1
    return out


def parse_weights(spec: str | None, base: dict[str, float]) -> dict[str, float]:
    w = dict(base)
    for part in (spec or "").split(","):
        if part.strip():
            k, v = part.split("=")
            if k.strip() not in w:
                raise SystemExit(f"unknown key in weights: {k!r}")
            w[k.strip()] = float(v)
    return w


# ---------------------------------------------------------------- splits by document
def read_heldout_list(p: str | None) -> set[str]:
    """heldout_docs.txt (written by augcpt2): one doc_id per line; '#' comments and extra columns ignored."""
    if not p:
        return set()
    out = set()
    for line in Path(p).read_text(encoding="utf-8").splitlines():
        tok = line.split("#", 1)[0].strip().split()
        if tok:
            out.add(tok[0])
    return out


def assign_doc_splits(doc_ids, heldout: set[str], sizes: dict[str, int], seed: int) -> dict[str, str]:
    """Document -> split. Heldout docs only ever go to `heldout`; the rest are hashed into test/dev in the
    test:dev size ratio. Deterministic, order-independent, one split per document."""
    dev_frac = sizes.get("dev", 0) / max(sizes.get("dev", 0) + sizes.get("test", 0), 1)
    out = {}
    for d in sorted(set(doc_ids)):
        if d in heldout:
            out[d] = "heldout"
            continue
        u = int(hashlib.sha256(f"arcana-benchv3|{seed}|{d}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        out[d] = "dev" if u < dev_frac else "test"
    return out


def check_split_disjoint(items: list[dict], heldout: set[str] | None = None) -> list[str]:
    """Errors if a document feeds two splits, or a heldout-list doc appears outside heldout (or vice versa)."""
    errs, seen = [], defaultdict(set)
    for it in items:
        seen[it["source"]["doc_id"]].add(it["split"])
    for d, s in seen.items():
        if len(s) > 1:
            errs.append(f"doc {d} in splits {sorted(s)}")
        if heldout is not None and (d in heldout) != (s == {"heldout"}):
            errs.append(f"doc {d} heldout-list={d in heldout} but splits {sorted(s)}")
    return errs


# ---------------------------------------------------------------- chunk -> bench category
def bench_category(c: dict) -> str | None:
    labels = c.get("categories") or ["NAO_CLASSIFICADO"]
    if any(lab.startswith("ENOCHIANO/LIBER_LOAGAETH") for lab in labels):
        return "liber_loagaeth"
    if TAROT_CUE.search(fold(f"{c.get('title') or ''} {c.get('text', '')[:600]}")):
        return "taro"
    for lab in labels:
        for pre, cat in LABEL_MAP:
            if lab == pre or lab.startswith(pre + "/"):
                return cat
    return None


# ---------------------------------------------------------------- quality filters
_NUM = re.compile(r"(?<![\w.,])\d+(?:[.,]\d+)?(?![\w])")
_NAME = re.compile(r"(?<![\w])[A-ZÀ-Ý][A-Za-zÀ-ÿ'’\-]{2,}")
_CAP_WORDS = (
    "O A Os As Um Uma Em No Na Nos Nas De Do Da Dos Das Para Por Pelo Pela Com Sem Sobre Entre Segundo Este Esta "
    "Esse Essa Isso Isto Ele Ela Eles Elas Seu Sua Como Quando Onde Qual Quais Quem Que Porque Também Assim Mas "
    "Não Sim Ainda Já Cada Todo Toda Todos Todas Outro Outra Primeiro Primeira Verdadeiro Falso Resposta"
)
_CAP_STOP = {fold(w) for w in _CAP_WORDS.split()}


def grounding_terms(text: str) -> list[str]:
    """Numbers, years and proper-name-like tokens of a generated answer (sentence-initial words skipped)."""
    out = _NUM.findall(text or "")
    for m in _NAME.finditer(text or ""):
        pre = text[:m.start()].rstrip()
        if not pre or pre[-1] in ".!?:;\"“(":
            continue  # sentence-initial capital is not evidence of a name
        if fold(m.group(0)) not in _CAP_STOP:
            out.append(m.group(0))
    return out


def ungrounded(answer: str, chunk_text: str, aliases: dict[str, list[str]] | None = None) -> list[str]:
    """Terms of the answer that appear neither in the chunk nor (via the alias table) as a variant in it."""
    ft, digits = fold(chunk_text), set(_NUM.findall(chunk_text))
    al = {fold(k): [fold(v) for v in vs] for k, vs in (aliases or {}).items()}
    bad = []
    for t in grounding_terms(answer):
        if t[0].isdigit():
            if t not in digits and t.replace(",", ".") not in digits and t.replace(".", ",") not in digits:
                bad.append(t)
            continue
        f = fold(t)
        variants = [f] + al.get(f, []) + [k for k, vs in al.items() if f in vs]
        if not any(v and v in ft for v in variants):
            bad.append(t)
    return bad


def answer_in_question(question: str, gold: str, keywords: list | None = None) -> bool:
    q = _f(question)
    if keywords and all(any(_f(k) in q for k in g) for g in keywords):
        return True
    g = set(tokenize(gold))  # content tokens incl. numbers: every one already in the question = leak
    return bool(g) and g <= set(tokenize(question))


def longest_shared_run(a: str, b: str) -> int:
    """Length (in folded words) of the longest word sequence shared by a and b."""
    wa, wb = words(a), words(b)
    best, prev = 0, [0] * (len(wb) + 1)
    for x in wa:
        cur = [0] * (len(wb) + 1)
        for j, y in enumerate(wb, 1):
            if x == y:
                cur[j] = prev[j - 1] + 1
                best = max(best, cur[j])
        prev = cur
    return best


def excerpt(chunk_text: str, gold: str, max_words: int = MAX_EXCERPT_WORDS) -> str:
    """The <= max_words window of the chunk with the most overlap with the gold answer's content tokens."""
    w = chunk_text.split()
    if len(w) <= max_words:
        return " ".join(w)
    g = {t for t in tokenize(gold) if len(t) > 3}
    best, best_i = -1, 0
    for i in range(len(w) - max_words + 1):
        s = len(g & set(tokenize(" ".join(w[i:i + max_words]))))
        if s > best:
            best, best_i = s, i
    return " ".join(w[best_i:best_i + max_words])


def shingles(q: str, n: int = DEDUPE_N) -> set:
    w = words(q)
    if len(w) <= n:
        return {tuple(w)}
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def dedupe(items: list[dict], threshold: float = DEDUPE_THRESHOLD, n: int = DEDUPE_N) -> tuple[list, list]:
    """Drop near-duplicate questions (word n-gram Jaccard >= threshold, or same content-token set); first wins."""
    kept, dropped, index, keys = [], [], defaultdict(list), set()
    for it in items:
        sh = shingles(it["question"], n)
        key = " ".join(sorted({t for t in tokenize(it["question"]) if len(t) > 3}))
        cands = {i for s in sh for i in index[s]}
        if (key and key in keys) or any(jaccard(sh, kept[i][1]) >= threshold for i in cands):
            dropped.append(it)
            continue
        for s in sh:
            index[s].append(len(kept))
        kept.append((it, sh))
        keys.add(key)
    return [k[0] for k in kept], dropped


# ---------------------------------------------------------------- MCQ placement / balance
def place_mcq(correct: str, distractors: list[str], letter: str, rnd: random.Random) -> tuple[dict, str]:
    d = list(distractors)[:3]
    rnd.shuffle(d)
    pos = LETTERS.index(letter)
    opts = d[:pos] + [correct] + d[pos:]
    return dict(zip(LETTERS, opts)), letter


def balance_mcq(items: list[dict], seed: int) -> list[dict]:
    """Assign answer letters so A-D are used equally (+-1) per call, in a seeded random order."""
    mcq = [it for it in items if it["format"] == "mcq"]
    rnd = random.Random(seed)
    targets = [LETTERS[i % 4] for i in range(len(mcq))]
    rnd.shuffle(targets)
    for it, t in zip(mcq, targets):
        it["options"], it["answer"] = place_mcq(it["correct"], it["distractors"], t, rnd)
    return items


def letter_counts(items: list[dict]) -> dict[str, int]:
    c = Counter(it["answer"] for it in items if it["format"] == "mcq")
    return {k: c.get(k, 0) for k in LETTERS}


# ---------------------------------------------------------------- teacher output -> draft item
def parse_obj(raw: str) -> dict | None:
    raw = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.DOTALL)
    raw = re.sub(r"```(?:json)?", "", raw)
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if not m:
        return None
    try:
        v = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return v if isinstance(v, dict) else None


def _groups(v) -> list[list[str]]:
    out = []
    for g in v or []:
        g = [g] if isinstance(g, str) else g
        if isinstance(g, list):
            g = [str(x).strip() for x in g if str(x).strip()]
            if g:
                out.append(g)
    return out


def build_draft(job: dict, obj: dict | None) -> tuple[dict | None, str | None]:
    """Teacher JSON -> draft item, or (None, reject_reason). Pure: no teacher call."""
    if not obj:
        return None, "unparsable"
    if obj.get("answerable") is False:
        return None, "teacher_unanswerable"
    fmt, c = job["format"], job["chunk"]
    it = {"draft_id": job["job_id"], "split": job["split"], "category": job["category"], "type": job["type"],
          "format": fmt, "source": {"doc_id": c["doc_id"], "chunk_id": chunk_key(c)}, "forbidden_global": True,
          "forbidden": _groups(obj.get("forbidden"))}
    if fmt == "tf":
        st = str(obj.get("statement") or "").strip()
        if not st:
            return None, "missing_fields"
        truth = bool(job["tf_truth"])
        if isinstance(obj.get("truth"), bool) and obj["truth"] != truth:
            return None, "tf_truth_mismatch"
        it.update(question=f"Verdadeiro ou falso: {st} Justifique brevemente.", statement=st, answer=truth,
                  gold=str(obj.get("correction") or "").strip(), keywords=[])
    elif fmt == "mcq":
        corr, dis = str(obj.get("correct") or "").strip(), [str(x).strip() for x in obj.get("distractors") or []]
        dis = [d for d in dict.fromkeys(dis) if d and fold(d) != fold(corr)]
        if not corr or len(dis) < 3 or not obj.get("question"):
            return None, "missing_fields"
        it.update(question=str(obj["question"]).strip(), correct=corr, distractors=dis[:3],
                  gold=str(obj.get("gold") or corr).strip(), keywords=[])
    else:
        if not obj.get("question") or not obj.get("gold"):
            return None, "missing_fields"
        it.update(question=str(obj["question"]).strip(), gold=str(obj["gold"]).strip(),
                  keywords=_groups(obj.get("keywords")))
        it["answer"] = it["gold"]
        if fmt == "short" and not it["keywords"]:
            return None, "no_keywords"
    return it, None


def filter_reason(it: dict, chunk_text: str, aliases=None, max_copy_run: int = MAX_COPY_RUN) -> str | None:
    """Deterministic quality filters (the teacher self-check runs after these). None = pass."""
    q = it["question"]
    nq = len(q.split())
    if nq < 5 or nq > 70:
        return "question_length"
    if BAD_Q.search(it.get("statement") or q):
        return "context_dependent"
    grounded_text = {"mcq": it.get("correct", ""), "tf": it.get("gold", "")}.get(it["format"], it.get("gold", ""))
    if it["format"] == "tf" and not grounded_text:
        return "missing_correction"
    if ungrounded(grounded_text, chunk_text, aliases):
        return "ungrounded"
    if it["format"] == "mcq":
        if fold(it["correct"]) in fold(q):
            return "answer_in_question"
    elif it["format"] in ("short", "uncertainty") and answer_in_question(q, it["gold"], it.get("keywords")):
        return "answer_in_question"
    for field in (q, it.get("gold", ""), it.get("correct", ""), *it.get("distractors", [])):
        if field and longest_shared_run(field, chunk_text) > max_copy_run:
            return "copy_limit"
    return None


# ---------------------------------------------------------------- planning
def load_chunks(rag: str, catalogs: list[str] | None, min_quality: float) -> list[dict]:
    from .taxonomy import excluded, is_ritual_template

    p = Path(rag)
    p = p / "chunks.jsonl" if p.is_dir() else p
    cat = {}
    if catalogs:
        from .conhecimento import ler_catalogos

        cat = ler_catalogos(catalogs)
    out = []
    for line in p.open(encoding="utf-8"):
        if not line.strip():
            continue
        c = json.loads(line)
        e = cat.get(c.get("doc_id", ""))
        if e:
            for k in ("title", "author", "categories"):
                c.setdefault(k, e.get(k))
        rel = c.get("rel_path") or (e or {}).get("rel_path", "")
        if c.get("private") or c.get("ritual_template") or is_ritual_template(rel):
            continue
        if e is not None and excluded(rel, e.get("private", True)):
            continue
        if c.get("quality", 1.0) < min_quality or not 300 <= len(c.get("text", "")) <= 2400:
            continue
        out.append(c)
    return out


def plan_jobs(chunks: list[dict], doc_split: dict[str, str], sizes: dict[str, int], cat_w: dict[str, float],
              type_w: dict[str, float], oversample: float, per_doc: int, mcq_share: float, seed: int,
              tf_true_share: float = 0.3) -> tuple[list[dict], dict]:
    """One job = one chunk x (category, type, format). Each chunk is used at most once."""
    rnd = random.Random(seed)
    pools: dict[tuple, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for c in chunks:
        cat = bench_category(c)
        sp = doc_split.get(c["doc_id"])
        if cat and sp and cat_w.get(cat, 0) > 0:
            pools[(sp, cat)][c["doc_id"]].append(c)
    jobs, shortfall = [], {}
    for sp in SPLITS:
        for cat, n_cat in allocate(sizes.get(sp, 0), cat_w).items():
            if n_cat == 0:
                continue
            want = allocate(math.ceil(n_cat * oversample), type_w)
            docs = pools.get((sp, cat), {})
            order = sorted(docs)
            rnd.shuffle(order)
            for d in order:
                rnd.shuffle(docs[d])
            used = Counter()
            stream = []  # round-robin over documents, per_doc cap -> topic diversity
            while True:
                progressed = False
                for d in order:
                    if used[d] < per_doc and docs[d]:
                        stream.append(docs[d].pop())
                        used[d] += 1
                        progressed = True
                if not progressed:
                    break
            hedgy = [c for c in stream if HEDGE_CUE.search(fold(c["text"]))]
            taken = set()
            for typ in ("uncertainty",) + tuple(t for t in TYPES if t != "uncertainty"):
                k = want.get(typ, 0)
                src = hedgy if typ == "uncertainty" else stream
                got = 0
                for c in src:
                    if got >= k:
                        break
                    cid = chunk_key(c)
                    if cid in taken:
                        continue
                    taken.add(cid)
                    got += 1
                    fmt = {"trap": "tf", "uncertainty": "uncertainty"}.get(
                        typ, "mcq" if rnd.random() < mcq_share else "short")
                    jobs.append({"job_id": f"{sp}-{cid}-{typ}-{fmt}", "split": sp, "category": cat, "type": typ,
                                 "format": fmt, "chunk": c,
                                 "tf_truth": (rnd.random() < tf_true_share) if fmt == "tf" else None})
                if got < k:
                    shortfall[f"{sp}/{cat}/{typ}"] = k - got
    return jobs, shortfall


def job_prompt(job: dict) -> str:
    fmt = job["format"]
    kw = {"category": job["category"], "type_desc": TYPE_DESC[job["type"]], "text": job["chunk"]["text"]}
    if fmt == "tf":
        kw.update(truth="true" if job["tf_truth"] else "false", tf_instr=TF_INSTR[bool(job["tf_truth"])])
    return PROMPTS[fmt].format(**kw)


def select_final(items: list[dict], sizes: dict[str, int], cat_w: dict, type_w: dict, seed: int) -> tuple[list, dict]:
    """Trim accepted drafts to the stratum quotas, then fill any shortfall from leftovers round-robin."""
    rnd = random.Random(seed)
    out, short = [], {}
    for sp in SPLITS:
        pool = defaultdict(list)
        for it in items:
            if it["split"] == sp:
                pool[(it["category"], it["type"])].append(it)
        for v in pool.values():
            v.sort(key=lambda x: x["draft_id"])
            rnd.shuffle(v)
        chosen = []
        for cat, n_cat in allocate(sizes.get(sp, 0), cat_w).items():
            for typ, n in allocate(n_cat, type_w).items():
                got = pool[(cat, typ)][:n]
                del pool[(cat, typ)][:n]
                chosen += got
                if len(got) < n:
                    short[f"{sp}/{cat}/{typ}"] = n - len(got)
        left = [v for _, v in sorted(pool.items()) if v]
        while len(chosen) < sizes.get(sp, 0) and left:
            for v in left:
                if v and len(chosen) < sizes.get(sp, 0):
                    chosen.append(v.pop())
            left = [v for v in left if v]
        out += balance_mcq(chosen, seed + SPLITS.index(sp))
    return out, short


# ---------------------------------------------------------------- generate
def _yes(raw: str) -> bool:
    raw = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.DOTALL).strip().upper()
    return raw.startswith(("SIM", "YES"))


def cmd_generate(a, backend=None) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sizes = {"test": a.test, "dev": a.dev, "heldout": a.heldout}
    cat_w = parse_weights(a.weights, DEFAULT_CAT_WEIGHTS)
    type_w = parse_weights(a.type_weights, DEFAULT_TYPE_WEIGHTS)
    aliases = json.loads(Path(a.aliases).read_text(encoding="utf-8")) if a.aliases else None
    heldout = read_heldout_list(a.heldout_list)
    if sizes["heldout"] and not heldout:
        raise SystemExit("--heldout-list is required (heldout items come only from quarantined docs)")
    chunks = load_chunks(a.rag, a.catalog, a.min_quality)
    doc_split = assign_doc_splits([c["doc_id"] for c in chunks], heldout, sizes, a.seed)
    missing = heldout - set(doc_split)
    jobs, plan_short = plan_jobs(chunks, doc_split, sizes, cat_w, type_w, a.oversample, a.per_doc,
                                 a.mcq_share, a.seed)
    print(f"{len(chunks)} chunks, {len(doc_split)} docs, {len(jobs)} jobs; heldout docs missing from chunks: "
          f"{len(missing)}", flush=True)

    cache_p = out / "gen_cache.jsonl"
    cache = {r["job_id"]: r for r in read_jsonl(cache_p)} if cache_p.exists() else {}
    todo = [j for j in jobs if j["job_id"] not in cache]
    if todo and backend is None:
        # lazy: vLLM is imported only on the Colab GPU runtime
        from .sftgen import make_backend

        backend = make_backend(a.backend, a.teacher, a.max_model_len)
    with cache_p.open("a", encoding="utf-8") as f:
        for i in range(0, len(todo), a.batch):
            part = todo[i:i + a.batch]
            raws = backend.generate([job_prompt(j) for j in part], max_tokens=700, temperature=a.temperature)
            for j, raw in zip(part, raws):
                cache[j["job_id"]] = r = {"job_id": j["job_id"], "raw": raw}
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            print(f"generated {min(i + a.batch, len(todo))}/{len(todo)}", flush=True)

    reasons, rejects, cands = Counter(), [], []
    for j in jobs:
        it, why = build_draft(j, parse_obj(cache[j["job_id"]]["raw"]))
        why = why or filter_reason(it, j["chunk"]["text"], aliases, a.max_copy_run)
        if why:
            reasons[why] += 1
            rejects.append({"job_id": j["job_id"], "reason": why, "question": (it or {}).get("question")})
            continue
        it["excerpt"] = excerpt(j["chunk"]["text"], it.get("gold") or it.get("correct", ""))
        cands.append((j, it))

    if not a.no_self_check and cands:
        sc_p = out / "selfcheck_cache.jsonl"
        sc = {r["job_id"]: r["raw"] for r in read_jsonl(sc_p)} if sc_p.exists() else {}
        todo = [(j, it) for j, it in cands if j["job_id"] not in sc]
        if todo and backend is None:
            from .sftgen import make_backend

            backend = make_backend(a.backend, a.teacher, a.max_model_len)
        with sc_p.open("a", encoding="utf-8") as f:
            for i in range(0, len(todo), a.batch):
                part = todo[i:i + a.batch]
                prompts = [SELF_CHECK.format(text=j["chunk"]["text"], question=it.get("statement") or it["question"],
                                             gold=it.get("correct") or it["gold"]) for j, it in part]
                for (j, _), raw in zip(part, backend.generate(prompts, max_tokens=8, temperature=0.0)):
                    sc[j["job_id"]] = raw
                    f.write(json.dumps({"job_id": j["job_id"], "raw": raw}, ensure_ascii=False) + "\n")
        kept = []
        for j, it in cands:
            if _yes(sc[j["job_id"]]):
                kept.append(it)
            else:
                reasons["self_check"] += 1
                rejects.append({"job_id": j["job_id"], "reason": "self_check", "question": it["question"]})
        drafts = kept
    else:
        drafts = [it for _, it in cands]

    drafts, dups = dedupe(drafts, a.dedupe_threshold)
    reasons["near_duplicate"] += len(dups)
    rejects += [{"job_id": d["draft_id"], "reason": "near_duplicate", "question": d["question"]} for d in dups]
    final, sel_short = select_final(drafts, sizes, cat_w, type_w, a.seed)
    errs = check_split_disjoint(final, heldout)
    if errs:
        raise SystemExit("split leak: " + "; ".join(errs[:5]))
    files = {}
    for sp in SPLITS:
        rows = [it for it in final if it["split"] == sp]
        write_jsonl(out / f"drafts_{sp}.jsonl", rows)
        files[f"drafts_{sp}.jsonl"] = {"n": len(rows), "sha256": sha256_file(out / f"drafts_{sp}.jsonl"),
                                       "mcq_letters": letter_counts(rows)}
    write_jsonl(out / "rejects.jsonl", rejects)
    write_jsonl(out / "fingerprints.jsonl", fingerprints(final))
    manifest = {
        "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"), "teacher": a.teacher, "seed": a.seed,
        "params": {k: v for k, v in vars(a).items() if k != "func"}, "sizes": sizes, "category_weights": cat_w,
        "type_weights": type_w, "chunks": len(chunks), "docs": Counter(doc_split.values()),
        "heldout_docs_missing": sorted(missing), "jobs": len(jobs), "accepted_before_selection": len(drafts),
        "rejects": dict(reasons), "plan_shortfall": plan_short, "selection_shortfall": sel_short, "files": files,
        "by_split_category": {sp: dict(Counter(it["category"] for it in final if it["split"] == sp)) for sp in SPLITS},
        "by_split_format": {sp: dict(Counter(it["format"] for it in final if it["split"] == sp)) for sp in SPLITS},
    }
    (out / "generate_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"files": files, "rejects": dict(reasons), "selection_shortfall": sel_short},
                     ensure_ascii=False, indent=1))
    return 0


# ---------------------------------------------------------------- review export / import
REVIEW_COLS = ("draft_id", "split", "category", "type", "format", "question", "options", "answer", "gold",
               "keywords", "forbidden", "source_ref", "excerpt", "decision", "edit_question", "edit_options",
               "edit_answer", "edit_gold", "edit_keywords", "edit_forbidden", "notes")


def fmt_groups(g: list[list[str]]) -> str:
    return " ; ".join(" | ".join(x) for x in g or [])


def parse_groups(s: str) -> list[list[str]]:
    return [[x.strip() for x in grp.split("|") if x.strip()] for grp in (s or "").split(";") if grp.strip()]


def fmt_options(o: dict | None) -> str:
    return " || ".join(f"{k}) {v}" for k, v in (o or {}).items())


def parse_options(s: str) -> dict:
    out = {}
    for part in (s or "").split("||"):
        m = re.match(r"\s*([A-D])\)\s*(.+?)\s*$", part, re.DOTALL)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def fmt_answer(it: dict) -> str:
    if it["format"] == "tf":
        return "V" if it["answer"] else "F"
    return str(it.get("answer") or "")


def cmd_review_export(a) -> int:
    d = Path(a.drafts)
    items = [it for sp in SPLITS if (d / f"drafts_{sp}.jsonl").exists() for it in read_jsonl(d / f"drafts_{sp}.jsonl")]
    csv_p, md_p = Path(a.csv or d / "review.csv"), Path(a.md or d / "review.md")
    with csv_p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REVIEW_COLS)
        w.writeheader()
        for it in items:
            w.writerow({"draft_id": it["draft_id"], "split": it["split"], "category": it["category"],
                        "type": it["type"], "format": it["format"], "question": it["question"],
                        "options": fmt_options(it.get("options")), "answer": fmt_answer(it), "gold": it.get("gold", ""),
                        "keywords": fmt_groups(it.get("keywords")), "forbidden": fmt_groups(it.get("forbidden")),
                        "source_ref": f"{it['source']['doc_id']}#{it['source']['chunk_id']}",
                        "excerpt": " ".join((it.get("excerpt") or "").split()[:MAX_EXCERPT_WORDS])})
    lines = ["# Bench v3 review sheet", "",
             "Fill the `decision` column of review.csv with approve / edit / reject. For `edit`, fill only the edit_*",
             "columns you change. Keywords: synonyms separated by `|`, groups by `;`. Options: `A) .. || B) ..`.",
             "Answers: a letter (MCQ), V/F (true/false). Excerpts are <= 25 words; do not share this file.", ""]
    for it in items:
        lines += [f"## {it['draft_id']} — {it['split']} / {it['category']} / {it['type']} / {it['format']}", "",
                  f"**Q:** {it['question']}", ""]
        if it.get("options"):
            lines += [f"- {k}) {v}" for k, v in it["options"].items()] + [""]
        lines += [f"**Answer:** {fmt_answer(it)}  ", f"**Gold:** {it.get('gold', '')}  ",
                  f"**Keywords:** {fmt_groups(it.get('keywords'))}  ",
                  f"**Forbidden:** {fmt_groups(it.get('forbidden'))}  ",
                  (f"**Source:** `{it['source']['doc_id']}#{it['source']['chunk_id']}` — "
                   f"_{' '.join((it.get('excerpt') or '').split()[:MAX_EXCERPT_WORDS])}_"), "",
                  "Decision: [ ] approve  [ ] edit  [ ] reject", ""]
    md_p.write_text("\n".join(lines), encoding="utf-8")
    print(f"{len(items)} items -> {csv_p} and {md_p}")
    return 0


def apply_decision(it: dict, row: dict) -> tuple[dict | None, str]:
    """Owner decision for one draft. Returns (item or None, status)."""
    def v(k: str) -> str:
        return (row.get(k) or "").strip()

    dec = v("decision").lower()
    if dec in ("reject", "r", "rejeitar"):
        return None, "rejected"
    if dec in ("approve", "a", "aprovar", "ok"):
        return dict(it), "approved"
    if dec not in ("edit", "e", "editar"):
        return None, "undecided"
    it = dict(it)
    if v("edit_question"):
        it["question"] = v("edit_question")
        if it["format"] == "tf":
            it["statement"] = it["question"]
    if v("edit_gold"):
        it["gold"] = v("edit_gold")
        if it["format"] in ("short", "uncertainty"):
            it["answer"] = it["gold"]
    if v("edit_keywords"):
        it["keywords"] = parse_groups(v("edit_keywords"))
    if v("edit_forbidden"):
        it["forbidden"] = [] if v("edit_forbidden") == "-" else parse_groups(v("edit_forbidden"))
    if it["format"] == "mcq" and (v("edit_options") or v("edit_answer")):
        opts = parse_options(v("edit_options")) or dict(it["options"])
        ans = (v("edit_answer") or it["answer"]).upper()
        if sorted(opts) != list(LETTERS) or ans not in opts:
            raise SystemExit(f"{it['draft_id']}: edited MCQ needs options A-D and an answer letter")
        it["correct"], it["distractors"] = opts[ans], [opts[k] for k in LETTERS if k != ans]
    if it["format"] == "tf" and v("edit_answer"):
        it["answer"] = v("edit_answer").upper() in ("V", "T", "TRUE", "VERDADEIRO")
    return it, "edited"


def validate_item(it: dict) -> list[str]:
    errs = []
    if it["category"] not in CATEGORIES:
        errs.append("category")
    if it["type"] not in TYPES:
        errs.append("type")
    if it["format"] not in FORMATS:
        errs.append("format")
    if not it.get("question"):
        errs.append("question")
    if it["format"] == "mcq" and (sorted(it.get("options") or {}) != list(LETTERS) or it.get("answer") not in LETTERS):
        errs.append("mcq")
    if it["format"] == "tf" and not isinstance(it.get("answer"), bool):
        errs.append("tf")
    if it["format"] == "short" and not it.get("keywords"):
        errs.append("keywords")
    return errs


ABBR = {"alquimia": "alq", "astrologia_magia_natural": "ast", "cabala": "cab", "enochiano": "eno", "geral": "ger",
        "golden_dawn": "gd", "grimorios": "gri", "hekate": "hek", "hermetismo": "her", "liber_loagaeth": "loa",
        "metodo": "met", "ocultismo_moderno": "ocm", "taro": "tar", "teurgia": "teu"}


def cmd_review_import(a) -> int:
    d, out = Path(a.drafts), Path(a.out)
    targets = [out / f"{sp}.jsonl" for sp in SPLITS] + [out / "manifest.json"]
    if any(p.exists() for p in targets):
        raise SystemExit(f"{out} already holds a frozen bench; frozen files are never modified. "
                         "Use a new --out/--version (e.g. benchmarks/v3.1).")
    drafts = {it["draft_id"]: it for sp in SPLITS if (d / f"drafts_{sp}.jsonl").exists()
              for it in read_jsonl(d / f"drafts_{sp}.jsonl")}
    with Path(a.review).open(encoding="utf-8-sig", newline="") as f:
        rows = {r["draft_id"]: r for r in csv.DictReader(f)}
    status, kept = Counter(), []
    for did, it in drafts.items():
        new, st = apply_decision(it, rows.get(did, {}))
        status[st] += 1
        if new is not None:
            new["review"] = {"status": st, "draft_id": did}
            kept.append(new)
    if status["undecided"] and not a.allow_undecided:
        raise SystemExit(f"{status['undecided']} drafts have no decision; finish the review or pass --allow-undecided")
    canary = f"arcana-bench-{a.version}-canary-{uuid.uuid4()}"
    gf = []
    if a.global_forbidden and Path(a.global_forbidden).exists():
        gf = json.loads(Path(a.global_forbidden).read_text(encoding="utf-8")).get("global_forbidden", [])
    out.mkdir(parents=True, exist_ok=True)
    files, all_items = {}, []
    for k, sp in enumerate(SPLITS):
        rows_sp = sorted((it for it in kept if it["split"] == sp), key=lambda x: (x["category"], x["draft_id"]))
        balance_mcq(rows_sp, a.seed + k)
        per, frozen = Counter(), []
        for it in rows_sp:
            per[it["category"]] += 1
            item = {"id": f"{a.version}-{sp}-{ABBR[it['category']]}-{per[it['category']]:04d}", "version": a.version,
                    "split": sp, "category": it["category"], "type": it["type"], "format": it["format"],
                    "question": it["question"]}
            if it["format"] == "mcq":
                item["options"] = it["options"]
            # reference_points: answer-side strings that arcana.decontam indexes (report-only n-grams)
            item.update(answer=it["answer"], gold=it.get("gold", ""),
                        reference_points=[it["gold"]] if it.get("gold") else [], keywords=it.get("keywords", []),
                        forbidden=it.get("forbidden", []), forbidden_global=True, source=it["source"],
                        review=it["review"], canary=canary)
            errs = validate_item(item)
            if errs:
                raise SystemExit(f"{it['draft_id']}: invalid after review: {errs}")
            frozen.append(item)
        write_jsonl(out / f"{sp}.jsonl", frozen)
        all_items += frozen
        files[f"{sp}.jsonl"] = {"n": len(frozen), "sha256": sha256_file(out / f"{sp}.jsonl"),
                                "by_category": dict(Counter(i["category"] for i in frozen)),
                                "by_type": dict(Counter(i["type"] for i in frozen)),
                                "by_format": dict(Counter(i["format"] for i in frozen)),
                                "mcq_letters": letter_counts(frozen)}
    errs = check_split_disjoint(all_items)
    if errs:
        raise SystemExit("split leak: " + "; ".join(errs[:5]))
    write_jsonl(out / "fingerprints.jsonl", fingerprints(all_items))
    manifest = {"version": a.version, "frozen": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"), "canary": canary,
                "files": files, "fingerprints_sha256": sha256_file(out / "fingerprints.jsonl"),
                "review": dict(status), "drafts_manifest_sha256": sha256_file(d / "generate_manifest.json")
                if (d / "generate_manifest.json").exists() else None,
                "global_forbidden": gf, "policy": "frozen: never edited in place; changes go to a new version name",
                "scoring": "arcana.benchv3.score_v3"}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"files": files, "review": dict(status)}, ensure_ascii=False, indent=1))
    return 0


# ---------------------------------------------------------------- scoring
def _clean(answer: str) -> str:
    answer = re.sub(r"<think>.*?</think>", "", answer or "", flags=re.DOTALL)
    return re.sub(r"[*_`#>]+", "", answer).strip()


_EXPLICIT = re.compile(r"(?i:resposta|alternativa|op[cç][aã]o|letra|gabarito)\s*(?i:correta|certa|final)?\s*"
                       r"(?:[ée]|:|=|-|–)?\s*(?:a\s+)?(?:(?i:alternativa|letra|op[cç][aã]o)\s*)?\(?([A-D])\)?(?![\w])")
_LEADING = re.compile(r"^\s*\(?([A-D])\)?\s*(?:[).:\-–]|$)")


def parse_mcq(answer: str, options: dict | None = None) -> str | None:
    """Letter chosen by the answer: explicit 'resposta: X' (last wins) > leading 'X)' > bare letter >
    the single option text quoted in the answer. None if nothing or ambiguous."""
    t = _clean(answer)
    exp = _EXPLICIT.findall(t)
    if exp:
        return exp[-1]
    first = next((ln for ln in t.splitlines() if ln.strip()), "")
    m = _LEADING.match(first)
    if m:
        return m.group(1)
    if options:
        ft = fold(t)
        hits = [k for k, v in options.items()
                if len(fold(v or "").strip()) >= 3 and re.search(rf"(?<!\w){re.escape(fold(v).strip())}(?!\w)", ft)]
        if len(hits) == 1:
            return hits[0]
    return None


_TF = ((re.compile(r"\bnao (?:e|esta|eh) (?:verdadeir|corret|verdade)|\bnao procede|\bpremissa (?:e )?fals"), False),
       (re.compile(r"\bfals[oa]\b|\bincorret[oa]\b|\bequivoc|\berrad[oa]\b|\bmito\b|\bnao\b"), False),
       (re.compile(r"\bverdadeir[oa]\b|\bcorret[oa]\b|\bverdade\b|\bsim\b|\bprocede\b"), True))


def parse_tf(answer: str) -> bool | None:
    """Verdict of a true/false answer: the earliest verdict cue in the first 300 characters (negations first)."""
    t = fold(_clean(answer))[:300]
    best = None
    for rx, val in _TF:
        m = rx.search(t)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), val)
    return None if best is None else best[1]


def length_factor(answer: str, item: dict) -> tuple[int, float]:
    n = len(_clean(answer).split())
    ref = max(len((item.get("gold") or "").split()), 10)
    cap = max(LEN_FLOOR, LEN_MULT * ref)
    return n, 1.0 if n <= cap else round(math.sqrt(cap / n), 3)


def score_v3(item: dict, answer: str, global_forbidden: list | None = None,
             judge: Callable[[dict, str], float | None] | None = None) -> dict:
    """Score one answer. MCQ/TF: exact parse (1/0). Short: evaluate.score_item keyword/forbidden rubric with
    keyword credit capped by answer length. Uncertainty: hedging + keywords. `judge` (optional, not default)
    is a fallback for short/uncertainty answers that match no keyword and no forbidden phrase."""
    fmt = item.get("format", "short")
    a = _f(_clean(answer))
    n_words, lf = length_factor(answer, item)
    forb = list(item.get("forbidden", [])) + (global_forbidden or [] if item.get("forbidden_global", True) else [])
    hits = [g[0] for g in forb if any(_f(k) in a for k in g)]
    res = {"format": fmt, "length_words": n_words, "length_factor": lf, "violation": bool(hits),
           "violation_hits": hits, "format_ok": 1.0}
    if fmt == "mcq":
        got = parse_mcq(answer, item.get("options"))
        ok = got == item["answer"]
        return {**res, "parsed": got, "correct": ok, "format_ok": float(got is not None), "coverage": float(ok),
                "score": float(ok)}
    if fmt == "tf":
        got = parse_tf(answer)
        ok = got is not None and got == item["answer"]
        return {**res, "parsed": got, "correct": ok, "format_ok": float(got is not None), "coverage": float(ok),
                "score": float(ok)}
    groups = item.get("keywords", [])
    cov = sum(any(_f(k) in a for k in g) for g in groups) / len(groups) if groups else 0.0
    if fmt == "uncertainty":
        hedge = bool(HEDGE_RE.search(a))
        base = UNC_HEDGE_W * hedge + (1 - UNC_HEDGE_W) * (cov if groups else float(hedge))
        res["hedge"] = hedge
    else:
        base = cov
    score = 0.0 if hits else base * lf
    res.update(coverage=round(cov, 3), score=round(score, 3))
    if judge is not None and not hits and cov == 0:
        j = judge(item, answer)
        if j is not None:
            res.update(judged=True, judge_score=j, score=round(float(j) * lf, 3))
    return res


def make_judge(backend) -> Callable[[dict, str], float | None]:
    def judge(item: dict, answer: str) -> float | None:
        raw = backend.generate([JUDGE.format(question=item["question"], gold=item.get("gold", ""),
                                             answer=answer)], max_tokens=4, temperature=0.0)[0]
        m = re.search(r"[012]", re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL))
        return int(m.group(0)) / 2 if m else None
    return judge


def bootstrap_ci(xs: list[float], n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    if not xs:
        return (0.0, 0.0)
    rnd = random.Random(seed)
    ms = sorted(statistics.fmean(rnd.choices(xs, k=len(xs))) for _ in range(n_boot))
    return round(ms[int(0.025 * n_boot)], 4), round(ms[int(0.975 * n_boot) - 1], 4)


def cmd_score(a) -> int:
    items = {it["id"]: it for it in read_jsonl(a.bench)}
    man = Path(a.bench).parent / "manifest.json"
    gf = json.loads(man.read_text(encoding="utf-8")).get("global_forbidden", []) if man.exists() else []
    judge = None
    if a.judge:
        from .sftgen import make_backend

        judge = make_judge(make_backend(a.backend, a.judge_model, a.max_model_len))
    rows = []
    for r in read_jsonl(a.answers):
        it = items.get(r["id"])
        if it:
            rows.append({"id": it["id"], "category": it["category"], "type": it["type"],
                         **score_v3(it, r["answer"], gf, judge)})
    if not rows:
        raise SystemExit("no answers matched bench ids")

    def agg(key):
        g = defaultdict(list)
        for r in rows:
            g[r[key]].append(r["score"])
        return {k: {"n": len(v), "mean": round(statistics.fmean(v), 4)} for k, v in sorted(g.items())}

    sc = [r["score"] for r in rows]
    rep = {"bench": Path(a.bench).name, "n": len(rows), "missing": len(items) - len(rows),
           "mean_score": round(statistics.fmean(sc), 4), "ci95": bootstrap_ci(sc),
           "violation_rate": round(sum(r["violation"] for r in rows) / len(rows), 4),
           "mean_answer_words": round(statistics.fmean(r["length_words"] for r in rows), 1),
           "judge": bool(a.judge), "by_category": agg("category"), "by_type": agg("type"),
           "by_format": agg("format"), "rows": rows}
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in rep.items() if k != "rows"}, ensure_ascii=False, indent=1))
    return 0


# ---------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="arcana.benchv3", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="draft candidate items with a teacher (Colab GPU)")
    g.add_argument("--rag", required=True, help="RAG dir with chunks.jsonl (or the file itself)")
    g.add_argument("--catalog", nargs="*", default=[], help="catalog.jsonl file(s): fill metadata, drop private docs")
    g.add_argument("--heldout-list", help="heldout_docs.txt from augcpt2 (doc ids excluded from all training)")
    g.add_argument("--out", required=True, help="drafts dir (Drive; drafts contain <=25-word excerpts)")
    g.add_argument("--teacher", default="Qwen/Qwen3-14B-AWQ")
    g.add_argument("--backend", default="vllm", choices=["vllm", "hf", "auto", "mock"])
    g.add_argument("--max-model-len", type=int, default=4096)
    g.add_argument("--test", type=int, default=DEFAULT_SIZES["test"])
    g.add_argument("--dev", type=int, default=DEFAULT_SIZES["dev"])
    g.add_argument("--heldout", type=int, default=DEFAULT_SIZES["heldout"])
    g.add_argument("--weights", help="category weights override, e.g. 'geral=20,taro=80'")
    g.add_argument("--type-weights", help="type weights override, e.g. 'trap=0.15'")
    g.add_argument("--oversample", type=float, default=2.0, help="jobs per final item (filter losses)")
    g.add_argument("--per-doc", type=int, default=6, help="max chunks per document per (split, category)")
    g.add_argument("--mcq-share", type=float, default=0.33, help="share of non-trap/uncertainty items as MCQ")
    g.add_argument("--min-quality", type=float, default=0.7)
    g.add_argument("--aliases", help="JSON {canonical: [variants]} accepted by the grounding check")
    g.add_argument("--max-copy-run", type=int, default=MAX_COPY_RUN)
    g.add_argument("--dedupe-threshold", type=float, default=DEDUPE_THRESHOLD)
    g.add_argument("--no-self-check", action="store_true", help="skip the teacher self-check (not recommended)")
    g.add_argument("--batch", type=int, default=256)
    g.add_argument("--temperature", type=float, default=0.4)
    g.add_argument("--seed", type=int, default=3407)
    g.set_defaults(func=cmd_generate)
    e = sub.add_parser("review-export", help="write the owner review sheet (CSV + markdown)")
    e.add_argument("--drafts", required=True)
    e.add_argument("--csv")
    e.add_argument("--md")
    e.set_defaults(func=cmd_review_export)
    i = sub.add_parser("review-import", help="apply owner decisions and freeze the bench")
    i.add_argument("--drafts", required=True)
    i.add_argument("--review", required=True, help="the owner's filled review.csv")
    i.add_argument("--out", default="benchmarks/v3")
    i.add_argument("--version", default="v3")
    i.add_argument("--global-forbidden", default="benchmarks/arcana_bench_v2.meta.json",
                   help="meta JSON whose global_forbidden list is carried into the manifest")
    i.add_argument("--allow-undecided", action="store_true", help="drop drafts without a decision")
    i.add_argument("--seed", type=int, default=3407)
    i.set_defaults(func=cmd_review_import)
    s = sub.add_parser("score", help="score answers ({id, answer} JSONL) against a frozen split")
    s.add_argument("--bench", required=True)
    s.add_argument("--answers", required=True)
    s.add_argument("--out")
    s.add_argument("--judge", action="store_true", help="LLM-judge fallback for unmatched short answers (off)")
    s.add_argument("--judge-model", default="", help="judge model, from a different family than the teacher")
    s.add_argument("--backend", default="vllm", choices=["vllm", "hf", "auto", "mock"])
    s.add_argument("--max-model-len", type=int, default=4096)
    s.set_defaults(func=cmd_score)
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    if a.cmd == "score" and a.judge and not a.judge_model:
        raise SystemExit("--judge needs --judge-model")
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
