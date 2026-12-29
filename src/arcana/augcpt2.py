"""Knowledge-augmented CPT set v2 (cpt_k2): every fact in 5-10 renderings, grounded, copy-limited, balanced.

Why (docs/training/02-continued-pretraining.md, 07-synthetic-data.md): round 9 trained `cpt_k1` (~8.6k records,
7.6M chars; two rewrites per chunk + study notes + pages) and scored 0.580 vs 0.600 for CPT v3, i.e. no gain. The
literature says a fact is recalled closed-book when it was read in many DIFFERENT wordings (Physics of LMs 3.1:
one wording ~10% QA accuracy, five varied rewrites ~97%), including reverse statements (reversal curse) and
entity-relation text (EntiGraph). cpt_k1 had two wordings, no reverse text, no relation text, a flat per-doc cap
(Enochian over-represented) and only a lexical support check (admits invented names and dates).

This module, per selected chunk, asks the teacher ONE prompt that returns JSON with K renderings:
  entry (encyclopedic), lesson (beginner), relations (entity pairs, EntiGraph-style), reverse (direct + attribute-first
  statement of the same fact), qa (4-6 study Q&A written inline), contrast (comparison or "common misconception"),
  lesson_adv (advanced lesson), why (causal/symbolic explanation). K = --per-chunk-renderings picks the first K.
Plus, for public-domain sources only, the original chunk text (protected text: renderings only, never the raw text).

Pipeline:
  1. eligibility (train split, not private / ritual template / held-out / excluded page, length, quality, OCR noise)
  2. near-duplicate removal (bottom-k MinHash on word 5-grams; train chunks that duplicate a held-out chunk are
     dropped too, so another edition of a held-out book does not leak into training)
  3. stratified selection under an output-token budget (stratum = the chunk's RAREST category; water-filling with a
     per-category cap; per-document cap scaled by document size; round-robin over documents)
  4. teacher generation (vLLM via sftgen.make_backend), resumable cache keyed by chunk id, retry list for bad JSON
  5. grounding filter (rule 6): numbers, years, Roman numerals and capitalised names of each sentence must occur in
     the chunk or the alias table; failing sentences are dropped, a rendering that loses > 40% is dropped;
     optional sentence-level NLI (--nli-model, Colab GPU only, lazy import)
  6. copy limits: longest shared word run with the chunk and share of shared word 8-grams, per licence tier
  7. near-duplicate removal among renderings, then mixing with cpt_v3 replay (heldout docs filtered out);
     val.jsonl copied unchanged from cpt_v3 so eval_loss stays comparable
  8. manifest.json (counts per kind/category/tier, drop reasons, token estimates chars/2.9, seeds, args)

Rule 7: the generator never reads benchmark files. Every input path goes through `guard_path`, which refuses any
path under a `benchmarks/` directory or named like a bench file. Bench gold pages (+-1) are excluded only through a
precomputed `--exclude-pages` list made by the decontamination step.

Nothing here runs on the owner's PC. Dry run (CPU, no model) -> pilot -> full, all on Colab:
    python -m arcana.augcpt2 --rag /content/rag_local --catalog $INV/catalog.jsonl --out $DS/cpt_k2 \
        --target-tokens 20000000 --dry-run
    python -m arcana.augcpt2 ... --pilot 300
    python -m arcana.augcpt2 ... --replay-cpt $DS/cpt_v3 --replay-share 0.2
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import heapq
import json
import math
import random
import re
import shutil
import sys
import time
import zlib
from collections import Counter, defaultdict
from pathlib import Path

from .conhecimento import ler_catalogos, prova_dominio_publico
from .datasets import split_of
from .rag import STOP, fold
from .sftgen import chunk_id, make_backend
from .taxonomy import excluded, is_ritual_template
from .textutil import quality_score

PROMPT_VERSION = "k2-v1"
CHARS_PER_TOKEN = 2.9  # measured 2.84-3.08 on our corpus (docs/training/README.md)
HELDOUT_SALT = "arcana-heldout-v1"

# rendering kinds, in the order --per-chunk-renderings takes them; JSON key the teacher writes for each
KINDS = ("entry", "lesson", "relations", "reverse", "qa", "contrast", "lesson_adv", "why")
JSON_KEY = {"entry": "verbete", "lesson": "licao", "relations": "relacoes", "reverse": "inversos",
            "qa": "perguntas", "contrast": "contraste", "lesson_adv": "licao_avancada", "why": "porque"}
# planning estimate of output tokens per rendering [policy, replace with pilot measurements]
EST_TOKENS = {"entry": 260, "lesson": 260, "relations": 220, "reverse": 160, "qa": 380, "contrast": 180,
              "lesson_adv": 260, "why": 220}
# rendered text length bounds in characters [policy, calibrate on pilot]
MIN_CHARS = {"entry": 300, "lesson": 250, "relations": 150, "reverse": 120, "qa": 250, "contrast": 200,
             "lesson_adv": 250, "why": 200}
MAX_CHARS = 4000
# copy limits per licence tier: (longest shared word run, share of shared word 8-grams)  [policy, calibrate on pilot]
COPY_LIMITS = {"PROT": (12, 0.10), "PD": (40, 0.35)}
GROUND_MAX_LOSS = 0.40  # a rendering that loses more than this share of its units is dropped [policy]

BLOCKS = {
    "entry": '- "verbete": verbete de enciclopédia, 7 a 12 frases, começando pelo nome do tema principal: o que é, '
             'a que tradição pertence, quem o formulou ou usou e como se liga aos outros elementos citados.',
    "lesson": '- "licao": explicação de professor para um estudante iniciante, 6 a 10 frases, com outras palavras e '
              'outra ordem; comece pela pergunta que o estudante faria e dê o sentido de cada termo.',
    "relations": '- "relacoes": lista de 3 a 6 objetos {"a": entidade, "b": outra entidade, "frase": 1 ou 2 frases '
                 'completas que nomeiam as duas entidades e dizem como se relacionam (papel, origem, '
                 'correspondência, oposição, hierarquia)}. Use pares diferentes de entidades presentes na fonte.',
    "reverse": '- "inversos": lista de 3 a 5 objetos {"direta": frase no formato "X é/tem/rege Y", "inversa": o '
               'mesmo fato começando pelo atributo, no formato "Aquele que ... é X"}. As duas frases de cada par '
               'dizem exatamente o mesmo fato.',
    "qa": '- "perguntas": lista de 4 a 6 objetos {"pergunta": ..., "resposta": ...}: perguntas de estudo variadas '
          '(definição, relação, função, "por quê" e pelo menos uma pergunta inversa, que parte do atributo para '
          'chegar ao nome); cada pergunta nomeia o tema; respostas de 2 a 5 frases completas que façam sentido '
          'sem a pergunta.',
    "contrast": '- "contraste": objeto {"tipo": "comparacao" ou "equivoco", "texto": 4 a 7 frases}. "comparacao": '
                'compare dois elementos da fonte (semelhanças e diferenças). "equivoco": comece com "Uma confusão '
                'comum é pensar que..." e corrija a confusão usando somente a fonte.',
    "lesson_adv": '- "licao_avancada": explicação para um estudante avançado, 6 a 10 frases: relações, terminologia '
                  'e posições dos autores ou tradições presentes na fonte; termine com uma síntese.',
    "why": '- "porque": 5 a 8 frases explicando passo a passo a relação causal ou simbólica mais importante da fonte '
           '(por que X corresponde a Y, por que a prática exige Z), apenas com o que a fonte diz.',
}
SCHEMA = {"entry": '"verbete": "..."', "lesson": '"licao": "..."',
          "relations": '"relacoes": [{"a": "...", "b": "...", "frase": "..."}]',
          "reverse": '"inversos": [{"direta": "...", "inversa": "..."}]',
          "qa": '"perguntas": [{"pergunta": "...", "resposta": "..."}]',
          "contrast": '"contraste": {"tipo": "comparacao", "texto": "..."}',
          "lesson_adv": '"licao_avancada": "..."', "why": '"porque": "..."'}
HEADER = """Você escreve material de estudo sobre tradições esotéricas ocidentais.
Obra: "<<TITLE>>". Tradição/categoria: <<CATS>>.

FONTE:
\"\"\"
<<TEXT>>
\"\"\"

Regras obrigatórias:
- Use SOMENTE o que a fonte sustenta. Não acrescente nomes, datas, números, obras, correspondências ou relações que
  não estejam na fonte, nem "conhecimento geral".
- Atribua doutrinas a quem as formula (autor, escola, tradição), como a fonte faz; opinião relatada é opinião, não fato.
- Não mencione "o texto", "a fonte", "o trecho", "a passagem", páginas nem a obra como documento; escreva como quem
  conhece o assunto.
- Escreva com suas próprias palavras: não copie frases da fonte; no máximo termos técnicos, nomes e fórmulas curtas.
- Preserve a grafia de nomes próprios e de termos em latim, hebraico, grego ou enoquiano exatamente como na fonte.
- Escreva em português, mesmo que a fonte esteja em outra língua (mantenha os termos originais).
- Se a fonte não tiver conteúdo ensinável (índice, sumário, lista solta, texto truncado ou ilegível), responda só:
  {"nada": true}

Sobre o conteúdo ensinável da fonte, produza:
<<BLOCKS>>

Responda SOMENTE com um objeto JSON válido, sem texto fora do JSON, com estas chaves:
<<SCHEMA>>"""

_TOK = re.compile(r"[^\W_]+", re.UNICODE)
_SENT = re.compile(r"(?<=[.!?;])\s+|\n+")
_NUM = re.compile(r"\d+(?:[.,]\d+)*")
_ROMAN = re.compile(r"^(?=[MDCLXVI]{2,}$)M{0,4}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})$")
_ENUM = re.compile(r"^\s*(?:\d{1,2}[.)]|[-*•])\s+")
META = re.compile(r"(?i)\b(trecho|passagem|fonte|documento)\b|\bp[áa]gina\b|\b(o|este|neste|no)\s+texto\b")
FRAMED = re.compile(r"(?i)^\W*(uma?\s+(confus[ãa]o|equ[íi]voco|erro|engano)\s+comum|[ée]\s+comum\s+(pensar|supor|"
                    r"acreditar)|muitos\s+(pensam|acreditam|sup[õo]em))")


def _wset(s: str) -> set[str]:
    return set(s.split())


# capitalised words that are not names to check (folded) [policy, extend on pilot]
COMMON = set(STOP) | _wset("""deus deuses igreja ceu terra fogo agua ar sol lua universo natureza espirito alma criador
senhor idade media renascimento antiguidade ocidente oriente tradicao magia pergunta resposta verbete licao""")
STARTERS = _wset("""trata assim portanto segundo essa esse este esta esses essas estes estas isso isto ele ela eles elas para por quando como
embora alem tambem entre cada todo toda todos todas seu sua seus suas outro outra outros outras nesse nessa neste
nesta desse dessa deste desta ao aos na no nas nos os as um uma uns umas ha existe existem qual quais quem onde
porque sim nao muitos muitas alguns algumas ainda ja depois antes durante desde contudo entretanto porem logo
entao diferentemente ou mas se comparado enquanto apesar mesmo somente apenas ambos ambas tal tais aqui aquele
aquela aqueles aquelas relacao confusao equivoco erro engano exemplo primeiro terceiro finalmente em com sem sobre
sob ate apos contra sao foi foram era eram pode podem deve devem significa representa funciona considera diz dizem
chama chamado chamada chamados chamadas conhecido conhecida conhecidos conhecidas nele nela dele dela cujo cuja
pois inclusive outrossim enfim sendo tendo estando visto dado uma""")


class BenchPathError(ValueError):
    """Raised when a generator input points at benchmark files (rule 7)."""


def guard_path(p) -> Path:
    """Refuse any path under a `benchmarks/` directory or named like a bench file: generators never see bench data."""
    path = Path(p)
    parts = [x.lower() for x in path.resolve().parts] + [x.lower() for x in path.parts]
    if "benchmarks" in parts or any("arcana_bench" in x for x in parts):
        raise BenchPathError(f"refusing to read benchmark path {p} (rule 7: generators never see bench files)")
    return path


def words(t: str) -> list[str]:
    """Folded word tokens, stopwords kept (for n-gram copy metrics and shingles)."""
    return _TOK.findall(fold(t or ""))


def sentences(t: str) -> list[str]:
    return [s.strip() for s in _SENT.split(t or "") if s and s.strip()]


def rec_text(r: dict) -> str:
    """Text of a record for size accounting: plain text, or the joined turns of a chat record."""
    if "messages" in r:
        return "\n".join(m.get("content", "") for m in r["messages"])
    return r.get("text", "")


def est_tokens(chars: int) -> int:
    return round(chars / CHARS_PER_TOKEN)


# ---------------------------------------------------------------- eligibility, held-out, dedup
_MARKUP = re.compile(r"</?[a-zA-Z_][\w-]*>|\{\s*\"[\w ]+\"\s*:|\[\s*\{")


def noise_reason(text: str) -> str | None:
    """OCR-garbage / non-prose heuristics; None when the chunk looks like teachable prose. [policy]"""
    # generator v2 (decision 2026-12-29T01:54:17Z): JSON or markup leftovers (an image-analysis JSON reached the teacher)
    if len(_MARKUP.findall(text)) >= 2:
        return "markup_or_json"
    toks = _TOK.findall(text)
    if len(toks) < 60:
        return "too_few_words"
    if quality_score(text) < 0.6:
        return "low_text_quality"
    alpha = [t for t in toks if t.isalpha()]
    if len(alpha) / len(toks) < 0.8:
        return "digits_or_symbols"
    vowelless = sum(1 for t in alpha if len(t) > 2 and not re.search(r"[aeiouyáéíóúâêôãõàü]", t.lower()))
    if alpha and vowelless / len(alpha) > 0.12:
        return "garbled_words"
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 6:
        numbered_end = sum(1 for ln in lines if re.search(r"(\.{3,}|\s)\d{1,4}$", ln))
        if numbered_end / len(lines) > 0.4:
            return "index_or_toc"
        if sum(len(ln) for ln in lines) / len(lines) < 25:
            return "list_like"
    if re.search(r"(.)\1{7,}", text):
        return "char_runs"
    return None


def heldout_by_hash(doc_ids, share: float = 0.05, salt: str = HELDOUT_SALT) -> set[str]:
    """Deterministic ~share of doc ids, independent of corpus order and of the train/val/test split."""
    out = set()
    for d in doc_ids:
        x = int(hashlib.sha256((salt + d).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        if x < share:
            out.add(d)
    return out


def read_id_list(p) -> set[str]:
    return {ln.strip().split()[0] for ln in guard_path(p).open(encoding="utf-8") if ln.strip() and not ln.startswith("#")}


def read_exclude_pages(p) -> set[tuple[str, str]]:
    """Lines `doc_id<TAB or |>page` (bench gold pages +-1, precomputed by the decontamination step)."""
    out = set()
    for ln in guard_path(p).open(encoding="utf-8"):
        ln = ln.strip()
        if ln and not ln.startswith("#"):
            parts = re.split(r"[\t|]", ln, maxsplit=1) + [""]
            out.add((parts[0].strip(), parts[1].strip()))
    return out


class NearDup:
    """Near-duplicate index: bottom-k MinHash (one hash) over folded word n-grams, candidates through the k_index
    smallest hashes, confirmed when the estimated Jaccard >= threshold. Stdlib only, deterministic."""

    def __init__(self, threshold: float = 0.8, k: int = 32, k_index: int = 8, ngram: int = 5):
        self.threshold, self.k, self.k_index, self.ngram = threshold, k, k_index, ngram
        self.index: dict[int, list[str]] = defaultdict(list)
        self.sigs: dict[str, tuple[int, ...]] = {}

    def signature(self, text: str) -> tuple[int, ...]:
        w = words(text)
        n = self.ngram
        grams = {" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1))} if w else set()
        return tuple(heapq.nsmallest(self.k, {zlib.crc32(g.encode("utf-8")) for g in grams}))

    def similarity(self, a: tuple[int, ...], b: tuple[int, ...]) -> float:
        if not a or not b:
            return 0.0
        sa, sb = set(a), set(b)
        union_k = heapq.nsmallest(self.k, sa | sb)
        return sum(1 for x in union_k if x in sa and x in sb) / len(union_k)

    def match(self, sig: tuple[int, ...]) -> str | None:
        seen = set()
        for h in sig[:self.k_index]:
            for key in self.index.get(h, ()):
                if key in seen:
                    continue
                seen.add(key)
                if self.similarity(sig, self.sigs[key]) >= self.threshold:
                    return key
        return None

    def add(self, key: str, sig: tuple[int, ...]) -> None:
        self.sigs[key] = sig
        for h in sig[:self.k_index]:
            self.index[h].append(key)


# ---------------------------------------------------------------- selection
def norm_cat(c: str) -> str:
    return "ENOCHIANO" if c.startswith("ENOCHIANO") else c


def doc_cap(n_doc_chunks: int, per_doc_min: int, per_doc_frac: float) -> int:
    return max(per_doc_min, math.ceil(per_doc_frac * n_doc_chunks))


def allocate(sizes: dict[str, int], n: int, cap_share: float) -> dict[str, int]:
    """Water-filling: every stratum gets an equal share of n; strata smaller than their share give everything they
    have (rare categories are fully used = upweighted) and the rest is redistributed; no stratum exceeds
    cap_share * n. The sum is < n only when the eligible pool is too small (a reported shortfall)."""
    cap = max(1, int(cap_share * n))
    active = sorted(sizes, key=lambda s: (min(sizes[s], cap), s))
    alloc, remaining = {}, n
    while active:
        share = remaining / len(active)
        s = active[0]
        avail = min(sizes[s], cap)
        if avail <= share:
            alloc[s] = avail
            remaining -= avail
            active.pop(0)
            continue
        base = int(share)
        extra = remaining - base * len(active)
        for i, s2 in enumerate(active):
            alloc[s2] = min(min(sizes[s2], cap), base + (1 if i < extra else 0))
        break
    return alloc


def eligible(chunks: list[dict], catalog: dict, heldout: set[str], excl_pages: set[tuple[str, str]],
             min_quality: float, min_chars: int, max_chars: int) -> tuple[list[dict], list[dict], Counter]:
    """(eligible train chunks, held-out chunks used as dedup blockers, drop reasons)."""
    ok, blockers, why = [], [], Counter()
    for c in chunks:
        d = c.get("doc_id") or ""
        e = catalog.get(d)
        rel = c.get("rel_path") or (e or {}).get("rel_path", "")
        text = c.get("text") or ""
        if c.get("private") or c.get("ritual_template") or is_ritual_template(rel) or \
                excluded(rel, bool(e.get("private", False)) if e else False):
            why["private_or_ritual"] += 1
            continue
        if d in heldout:
            why["heldout_doc"] += 1
            if len(text) >= 200:
                blockers.append(c)
            continue
        if split_of(d) != "train":
            why["split_not_train"] += 1
            continue
        if (d, str(c.get("page"))) in excl_pages:
            why["excluded_page"] += 1
            continue
        if not min_chars <= len(text) <= max_chars:
            why["length"] += 1
            continue
        if c.get("quality", 1.0) < min_quality:
            why["low_quality"] += 1
            continue
        r = noise_reason(text)
        if r:
            why[f"noise_{r}"] += 1
            continue
        ok.append(c)
    return ok, blockers, why


def tier_of(c: dict, catalog: dict, year: int) -> str:
    e = catalog.get(c.get("doc_id") or "")
    return "PD" if e is not None and prova_dominio_publico(e, year)[0] else "PROT"


def dedupe(chunks: list[dict], blockers: list[dict], tiers: dict[str, str], threshold: float) -> tuple[list[dict], Counter]:
    """Drop near-identical chunks (keep PD first, then higher quality) and train chunks that duplicate held-out ones."""
    nd, why = NearDup(threshold=threshold), Counter()
    for b in blockers:
        nd.add("H:" + chunk_id(b), nd.signature(b["text"]))
    order = sorted(chunks, key=lambda c: (tiers[chunk_id(c)] != "PD", -c.get("quality", 1.0), chunk_id(c)))
    kept = []
    for c in order:
        cid = chunk_id(c)
        sig = nd.signature(c["text"])
        hit = nd.match(sig)
        if hit is not None:
            why["near_dup_heldout" if hit.startswith("H:") else "near_dup"] += 1
            continue
        nd.add(cid, sig)
        kept.append(c)
    return kept, why


def stratify(chunks: list[dict], n: int, cap_share: float, per_doc_min: int, per_doc_frac: float,
             seed: int) -> tuple[list[dict], dict]:
    """Select n chunks: stratum = rarest (normalized) category of the chunk; water-filling allocation with a
    per-category cap; per-doc cap scaled by doc size; round-robin over shuffled docs inside a stratum. The returned
    list interleaves strata so any prefix (e.g. --pilot N) is itself balanced."""
    rnd = random.Random(seed)
    cat_count = Counter()
    for c in chunks:
        for k in {norm_cat(x) for x in (c.get("categories") or ["NAO_CLASSIFICADO"])}:
            cat_count[k] += 1

    def stratum(c):
        cats = {norm_cat(x) for x in (c.get("categories") or ["NAO_CLASSIFICADO"])}
        return min(cats, key=lambda k: (cat_count[k], k))

    by_doc = defaultdict(list)
    for c in sorted(chunks, key=chunk_id):
        by_doc[c["doc_id"]].append(c)
    strata = defaultdict(list)  # stratum -> [doc chunk lists]
    for d in sorted(by_doc):
        lst = by_doc[d]
        rnd.shuffle(lst)
        cap = doc_cap(len(lst), per_doc_min, per_doc_frac)
        for c in lst:
            c["_stratum"] = stratum(c)
        # a document's categories are document-level, so all its chunks share one stratum
        strata[lst[0]["_stratum"]].append(lst[:cap])
    sizes = {s: sum(len(x) for x in docs) for s, docs in strata.items()}
    alloc = allocate(sizes, n, cap_share)
    picked_by = {}
    for s, docs in strata.items():
        rnd.shuffle(docs)
        queues = [list(x) for x in docs]
        out = []
        while len(out) < alloc.get(s, 0) and queues:
            for q in queues:
                if q and len(out) < alloc[s]:
                    out.append(q.pop())
            queues = [q for q in queues if q]
        picked_by[s] = out
    inter, iters = [], {s: iter(v) for s, v in sorted(picked_by.items())}
    while iters:
        for s in list(iters):
            c = next(iters[s], None)
            if c is None:
                del iters[s]
            else:
                inter.append(c)
    info = {"strata_available": dict(sorted(sizes.items())), "allocation": dict(sorted(alloc.items())),
            "category_counts": dict(sorted(cat_count.items())), "requested": n, "selected": len(inter),
            "shortfall": max(0, n - len(inter))}
    return inter, info


# ---------------------------------------------------------------- teacher prompt and parser
# cpt_k3 (director decision 2026-12-29T00:36:00Z): the contrast rendering denies a RANDOMLY drawn other tradition,
# never always Enochian. Writing "not Enochian" on every chunk would itself teach the model to name Enochian magic
# everywhere, which is the exact failure of E1. The rendering only DENIES membership; it must not describe the other
# tradition, because nothing about it is in the source and the grounding check would (rightly) drop invented claims.
CONTRAST_OTHER = ('- "contraste": objeto {"tipo": "equivoco", "texto": 4 a 6 frases}. Comece com "Uma confusão comum '
                  'é atribuir isto à tradição <<OTHER>>." Depois explique, usando somente a fonte, a que tradição o '
                  'assunto realmente pertence e por quê. Não descreva a tradição <<OTHER>>: apenas diga que o assunto '
                  'não pertence a ela.')


def trad_label(cat: str) -> str:
    """Readable tradition name for a stratum: last path segment ("OCULTISMO/GOLDEN_DAWN" -> "golden dawn")."""
    return str(cat).split("/")[-1].replace("_", " ").strip().lower()


def _cat_key(cat: str) -> str:
    """Case-insensitive, path-aware key: "OCULTISMO/LIBER_LOAGAETH" and "liber_loagaeth" -> "LIBER_LOAGAETH"."""
    return str(cat).strip().split("/")[-1].upper()


def is_tradition(cat: str) -> bool:
    """Only esoteric traditions can be denied in a contrast rendering; general strata (history, philosophy,
    linguistics, unclassified) are not traditions and would produce nonsense like 'attributed to unclassified'."""
    return str(cat).strip().upper().startswith("OCULTISMO/") or _cat_key(cat) in ENOCHIAN_GROUP


# generator v2 (decision 2026-12-29T01:54:17Z). The corpus category labels are keyword/book-level tags, wrong for the
# chunk in 12 of 44 D3 rows, and the teacher copied them as facts. v2 never shows them, asks for a tradition or author
# only when the source names one, and forbids added functions, effects or interpretations (17 of 30 non-contrast rows
# embellished in v1).
HEADER_V2_TRAD_LINE = "Tradição/categoria: <<CATS>>."
ENTRY_V2 = ('- "verbete": verbete de enciclopédia, 7 a 12 frases, começando pelo nome do tema principal: o que é e como '
            'se liga aos outros elementos citados. Diga a que tradição ou autor pertence SOMENTE se a fonte disser '
            'explicitamente; se não disser, não atribua.')
ANTI_GLOSS = ('- Não acrescente funções, efeitos, usos, finalidades, simbolismos ou interpretações que a fonte não afirme. '
              'Se a fonte apenas menciona algo, apenas mencione; não explique "para que serve" nem "o que representa".\n'
              '- Não atribua o assunto a nenhuma tradição, escola, sistema ou autor que a fonte não nomeie.\n')
GEN_V2 = {"on": False}  # set from --gen-v2 in main(); build_prompt reads it


def build_prompt(c: dict, kinds: tuple[str, ...]) -> str:
    cats = ", ".join((c.get("categories") or [])[:3]) or "—"
    other = c.get("_other")
    v2 = GEN_V2["on"]
    blocks = [ENTRY_V2 if (v2 and k == "entry") else
              CONTRAST_OTHER.replace("<<OTHER>>", trad_label(other)) if (k == "contrast" and other) else BLOCKS[k]
              for k in kinds]
    header = HEADER.replace(HEADER_V2_TRAD_LINE, "").replace('".  \n', '".\n') if v2 else HEADER
    if v2:
        header = header.replace("Regras obrigatórias:\n", "Regras obrigatórias:\n" + ANTI_GLOSS)
    return (header.replace("<<TITLE>>", (c.get("title") or "?").replace('"', "'"))
            .replace("<<CATS>>", cats)
            .replace("<<BLOCKS>>", "\n".join(blocks))
            .replace("<<SCHEMA>>", "{" + ", ".join(SCHEMA[k] for k in kinds) + "}")
            .replace("<<TEXT>>", c["text"]))


def _str(x) -> str:
    return x.strip() if isinstance(x, str) else ""


def _normalize(d: dict, kinds: tuple[str, ...]) -> dict:
    out = {}
    for k in kinds:
        v = d.get(JSON_KEY[k])
        if k in ("entry", "lesson", "lesson_adv", "why"):
            if _str(v):
                out[k] = _str(v)
        elif k == "contrast":
            if isinstance(v, dict) and _str(v.get("texto")):
                out[k] = {"tipo": _str(v.get("tipo")) or "comparacao", "texto": _str(v.get("texto"))}
            elif _str(v):
                out[k] = {"tipo": "comparacao", "texto": _str(v)}
        elif isinstance(v, list):
            fields = {"relations": ("a", "b", "frase"), "reverse": ("direta", "inversa"),
                      "qa": ("pergunta", "resposta")}[k]
            items = [{f: _str(it.get(f)) for f in fields} for it in v if isinstance(it, dict)]
            items = [it for it in items if all(it.values())]
            if items:
                out[k] = items
    return out


def parse_renderings(raw: str, kinds: tuple[str, ...] = KINDS) -> tuple[str, dict | None]:
    """-> ("ok", {kind: payload}) | ("empty", None) for NADA | ("fail", None) for unparseable/empty JSON."""
    raw = re.sub(r"(?s)<think>.*?</think>", "", raw or "").strip()
    raw = re.sub(r"(?m)^```(?:json)?\s*$", "", raw).strip()
    if re.fullmatch(r"\W*NADA\W*", raw, re.IGNORECASE):
        return "empty", None
    i, j = raw.find("{"), raw.rfind("}")
    if i < 0 or j <= i:
        return "fail", None
    s = raw[i:j + 1]
    data = None
    for cand in (s, re.sub(r",\s*([}\]])", r"\1", s)):
        try:
            data = json.loads(cand, strict=False)
            break
        except json.JSONDecodeError:
            continue
    if not isinstance(data, dict):
        return "fail", None
    if data.get("nada") is True:
        return "empty", None
    out = _normalize(data, kinds)
    return ("ok", out) if out else ("fail", None)


# ---------------------------------------------------------------- grounding and copy limits
class Ground:
    """Lexical grounding context for one chunk: folded tokens, 5-char prefixes, numbers, alias tokens."""

    def __init__(self, chunk_text: str, alias_tokens: set[str] | frozenset = frozenset()):
        self.tokens = set(_TOK.findall(fold(chunk_text)))
        self.prefixes = {t[:5] for t in self.tokens if len(t) >= 5}
        self.numbers = {re.sub(r"[.,]", "", n) for n in _NUM.findall(chunk_text)}
        self.aliases = set(alias_tokens)

    def known(self, f: str) -> bool:
        return f in self.tokens or f in self.aliases or f in COMMON or (len(f) >= 6 and f[:5] in self.prefixes)


def sentence_issue(s: str, g: Ground, render_lower: set[str]) -> str | None:
    """None if every number, Roman numeral and capitalised name of the sentence is grounded, else the reason."""
    if META.search(s):
        return "meta"
    s2 = _ENUM.sub("", s)
    for n in _NUM.findall(s2):
        if re.sub(r"[.,]", "", n) not in g.numbers:
            return f"number:{n}"
    toks = _TOK.findall(s2)
    for i, w in enumerate(toks):
        if w.isdigit() or len(w) < 2 or not w[0].isupper():
            continue
        f = fold(w)
        if _ROMAN.match(w):
            if f not in g.tokens:
                return f"roman:{w}"
            continue
        if g.known(f):
            continue
        if i == 0 and (f in STARTERS or f in render_lower):
            continue  # an ordinary word capitalised because it opens the sentence
        return f"name:{w}"
    return None


def _units(kind: str, payload) -> tuple[list[dict], str]:
    """Rendering -> filterable units (each with its sentences and its rendered text) and the join separator."""
    if kind in ("entry", "lesson", "lesson_adv", "why", "contrast"):
        text = payload["texto"] if kind == "contrast" else payload
        return [{"sents": [s], "text": s} for s in sentences(text)], " "
    if kind == "relations":
        return [{"sents": sentences(it["frase"]), "text": it["frase"], "ents": [it["a"], it["b"]]}
                for it in payload], "\n"
    if kind == "reverse":
        return [{"sents": sentences(it["direta"]) + sentences(it["inversa"]),
                 "text": f"{it['direta']}\n{it['inversa']}"} for it in payload], "\n"
    if kind == "qa":
        return [{"sents": sentences(it["pergunta"]) + sentences(it["resposta"]),
                 "text": f"Pergunta: {it['pergunta']}\nResposta: {it['resposta']}"} for it in payload], "\n\n"
    raise ValueError(kind)


# ---- generator v2b hooks (decision 2026-12-29T02:27:17Z) ----
# Private persons never enter a rendering, even when their name is in the source chunk: authors of course handouts,
# students, any living non-public person. Published historical figures of the domain literature stay allowed.
PRIVATE_NAMES: set[str] = set()           # folded names from --private-names
_BYLINE = re.compile(r"(?:\bProf(?:essor|essora|\.)?|\bPor|\bAutor(?:a)?:?|\bby|©\s*\d{4}[^.\n]{0,40}?\bby)\s+"
                     r"([A-ZÁÉÍÓÚÂÊÔÃÕÇ][\wáéíóúâêôãõç'-]+(?:\s+[A-ZÁÉÍÓÚÂÊÔÃÕÇ][\wáéíóúâêôãõç'-]+){1,3})")
SENT_LOG: list[dict] | None = None        # set to [] by --sentence-log; one row per evaluated unit
_CUR = {"cid": None, "lang": None}
_LANG = {"pt": re.compile(r"\b(que|não|para|como|uma|dos|das|com|são|pelo|sua|de|do|da|em|e|é|está|os|as)\b",
                          re.IGNORECASE),
         "en": re.compile(r"\b(the|and|of|that|with|from|which|is|are|to)\b", re.IGNORECASE),
         "la": re.compile(r"\b(et|est|in|ad|cum|quod|non|sunt|per|qui|quae)\b", re.IGNORECASE)}


def source_lang(text: str) -> str:
    counts = {k: len(rx.findall(text)) for k, rx in _LANG.items()}
    return max(counts, key=counts.get) if any(counts.values()) else "?"


def private_names_in(text: str) -> set[str]:
    """Byline names in a chunk (Prof. X Y, Por X Y, Autor: X Y, by X Y, (c) ... by X Y), folded. The capture can run
    into a capitalised title word ("Por Nathy Rocha Encantamento"), so the first two words are blocked as well: a
    rendering that names the person with first and last name is caught either way."""
    out = set()
    for m in _BYLINE.finditer(text or ""):
        words = fold(m.group(1)).split()
        out.add(" ".join(words))
        if len(words) > 2:
            out.add(" ".join(words[:2]))
    return out


def ground_rendering(kind: str, payload, g: Ground, nli=None, chunk_text: str = "",
                     block_names: set[str] | None = None) -> dict:
    """Drop units whose sentences fail grounding (and NLI when given); drop the rendering when > 40% of its units go.
    Returns {"text": str|None, "units": n, "dropped": [(text, reason)], "reason": str|None}."""
    units, sep = _units(kind, payload)
    if not units:
        return {"text": None, "units": 0, "dropped": [], "reason": "empty"}
    all_text = " ".join(u["text"] for u in units)
    render_lower = {fold(w) for w in _TOK.findall(all_text) if w[:1].islower()}
    kept, dropped = [], []
    for u in units:
        reason = None
        if block_names:
            ut = fold(u["text"])
            if any(n and n in ut for n in block_names):
                reason = "private_name"
        for e in u.get("ents", []):
            if fold(e) not in fold(u["text"]):
                reason = "relation_missing_entity"
                break
            for w in _TOK.findall(e):
                if w[:1].isupper() and not w.isdigit() and not g.known(fold(w)):
                    reason = f"entity:{w}"
                    break
            if reason:
                break
        for s in u["sents"]:
            if reason:
                break
            reason = sentence_issue(s, g, render_lower)
        lexical = reason
        nli_reason = "not_run"
        if reason is None and nli is not None:
            # framed misconceptions state a false belief on purpose; questions assert nothing
            checks = [s for s in u["sents"] if not FRAMED.search(s) and not s.rstrip().endswith("?")]
            if checks:
                reason = next((r for r in nli.issues(checks, chunk_text) if r), None)
                nli_reason = reason
        if SENT_LOG is not None:
            SENT_LOG.append({"cid": _CUR["cid"], "src_lang": _CUR["lang"], "kind": kind, "unit": u["text"],
                             "lexical": lexical, "nli": nli_reason})
        if reason:
            dropped.append((u["text"], reason))
        else:
            kept.append(u["text"])
    if len(dropped) / len(units) > GROUND_MAX_LOSS:
        return {"text": None, "units": len(units), "dropped": dropped, "reason": "grounding_lost_gt40"}
    return {"text": sep.join(kept).strip(), "units": len(units), "dropped": dropped, "reason": None}


def longest_shared_run(out_w: list[str], src_w: list[str]) -> int:
    """Length of the longest word sequence shared with the source (binary search over n-gram set membership)."""
    if not out_w or not src_w:
        return 0

    def has(k: int) -> bool:
        src = {tuple(src_w[i:i + k]) for i in range(len(src_w) - k + 1)}
        return any(tuple(out_w[i:i + k]) in src for i in range(len(out_w) - k + 1))

    lo, hi = 0, min(len(out_w), len(src_w))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if has(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


def ngram_share(out_w: list[str], src_w: list[str], n: int = 8) -> float:
    grams = [tuple(out_w[i:i + n]) for i in range(len(out_w) - n + 1)]
    if not grams:
        return 0.0
    src = {tuple(src_w[i:i + n]) for i in range(len(src_w) - n + 1)}
    return sum(1 for x in grams if x in src) / len(grams)


def copy_check(text: str, source: str, tier: str) -> tuple[bool, dict]:
    """Copy limits for the tier (PROT: run <= 12 words and <= 10% shared 8-grams) [policy, calibrate on pilot]."""
    ow, sw = words(text), words(source)
    run, share = longest_shared_run(ow, sw), ngram_share(ow, sw)
    max_run, max_share = COPY_LIMITS[tier]
    ok = run <= max_run and share <= max_share
    return ok, {"lcs_words": run, "ngram8_ratio": round(share, 4)}


def nli_verdict(labs: list[dict], agg: str, min_entail: float, max_contra: float) -> str | None:
    """Turn per-window NLI scores into a sentence verdict.
    max (v1): max entailment and max contradiction over ALL windows, contradiction tested first - any unrelated window
      can veto a sentence (70% of the pilot's NLI drops were correct sentences, decision 2026-12-29T02:27:17Z).
    best_window (v2b): take the window that entails the sentence best; drop as not-entailed if that score is below
      min_entail, as contradiction only if the SAME window's contradiction score reaches max_contra (SummaC-style).
      Thresholds are unchanged."""
    if not labs:
        return None
    if agg == "best_window":
        best = max(labs, key=lambda d: d.get("entailment", 0.0))
        if best.get("entailment", 0.0) < min_entail:
            return "nli_contradiction" if best.get("contradiction", 0.0) >= max_contra else "nli_not_entailed"
        return None
    ent = max(d.get("entailment", 0.0) for d in labs)
    con = max(d.get("contradiction", 0.0) for d in labs)
    return "nli_contradiction" if con >= max_contra else "nli_not_entailed" if ent < min_entail else None


class NLIFilter:
    """Optional sentence-level NLI (SummaC-style) on the Colab GPU. Lazy import: never loaded in dry-run or tests."""

    def __init__(self, model: str, min_entail: float = 0.5, max_contra: float = 0.5, batch: int = 64):
        import torch  # Colab GPU runtime only
        from transformers import pipeline

        self.pipe = pipeline("text-classification", model=model, top_k=None, device=0 if torch.cuda.is_available() else -1)
        self.min_entail, self.max_contra, self.batch = min_entail, max_contra, batch

    agg = "max"  # set from --nli-agg; "max" is the v1 behaviour

    def issues(self, hyps: list[str], premise_text: str) -> list[str | None]:
        ss = sentences(premise_text)
        windows = [" ".join(ss[i:i + 2]) for i in range(max(1, len(ss) - 1))] or [premise_text]
        pairs = [{"text": w, "text_pair": h} for h in hyps for w in windows]
        scores = self.pipe(pairs, batch_size=self.batch, truncation=True)
        out = []
        for i, _ in enumerate(hyps):
            labs = [{r["label"].lower(): r["score"] for r in res}
                    for res in scores[i * len(windows):(i + 1) * len(windows)]]
            out.append(nli_verdict(labs, self.agg, self.min_entail, self.max_contra))
        return out


def load_aliases(p) -> set[str]:
    """--aliases json: {"canonical": ["alias", ...]} or [{"canonical": ..., "aliases": [...]}]. -> folded tokens."""
    if not p:
        return set()
    data = json.loads(guard_path(p).read_text(encoding="utf-8"))
    names = []
    if isinstance(data, dict):
        for k, v in data.items():
            names.append(k)
            names += [x for x in (v if isinstance(v, list) else [v]) if isinstance(x, str)]
    elif isinstance(data, list):
        for e in data:
            if isinstance(e, dict):
                names += [e.get("canonical") or ""] + [x for x in e.get("aliases", []) if isinstance(x, str)]
    return {t for n in names for t in _TOK.findall(fold(n))}


# ---------------------------------------------------------------- cache
def load_cache(p: Path) -> dict[str, dict]:
    cache = {}
    if p.exists():
        for ln in p.open(encoding="utf-8"):
            if ln.strip():
                try:
                    r = json.loads(ln)
                except json.JSONDecodeError:
                    continue  # a line cut by a disconnect
                cache[r["cid"]] = r  # later lines (retries) win
    return cache


def needs_generation(entry: dict | None, kinds: tuple[str, ...], max_retries: int) -> bool:
    if entry is None or entry.get("v") != PROMPT_VERSION or tuple(entry.get("kinds", ())) != kinds:
        return True
    return entry.get("status") == "fail" and entry.get("attempts", 1) <= max_retries


def generate(sel: list[dict], cache: dict, cache_p: Path, kinds: tuple[str, ...], a, backend=None) -> tuple[object, dict]:
    """Resumable teacher generation with a retry list (bad JSON is retried up to --max-retries, warmer)."""
    gen = {"prompts": 0, "out_chars": 0, "seconds": 0.0}
    max_tokens = min(a.max_new_tokens, 350 * len(kinds) + 300)
    with cache_p.open("a", encoding="utf-8") as f:
        for attempt in range(a.max_retries + 1):
            jobs = [c for c in sel if needs_generation(cache.get(chunk_id(c)), kinds, a.max_retries)]
            if not jobs:
                break
            if backend is None:
                backend = make_backend(a.backend, a.teacher, a.max_model_len)
            temp = a.temperature + 0.1 * attempt
            for i in range(0, len(jobs), a.batch):
                part = jobs[i:i + a.batch]
                t0 = time.time()
                outs = backend.generate([build_prompt(c, kinds) for c in part], max_tokens=max_tokens, temperature=temp)
                gen["seconds"] += time.time() - t0
                gen["prompts"] += len(part)
                for c, raw in zip(part, outs):
                    cid = chunk_id(c)
                    prev = cache.get(cid)
                    same = prev is not None and prev.get("v") == PROMPT_VERSION and tuple(prev.get("kinds", ())) == kinds
                    status, data = parse_renderings(raw, kinds)
                    gen["out_chars"] += len(raw or "")
                    e = {"cid": cid, "v": PROMPT_VERSION, "kinds": list(kinds), "status": status, "data": data,
                         "attempts": (prev.get("attempts", 1) + 1) if same else 1}
                    if status == "fail":
                        e["raw"] = (raw or "")[:4000]
                    cache[cid] = e
                    f.write(json.dumps(e, ensure_ascii=False) + "\n")
                f.flush()
                print(f"cpt_k2 attempt {attempt} generated {min(i + a.batch, len(jobs))}/{len(jobs)}", flush=True)
    return backend, gen


# ---------------------------------------------------------------- filtering and mixing
def probe_index(cid: str, n: int) -> int:
    """Deterministic choice of the Q&A pair held out from training for the probe (same chunk -> same pair)."""
    return int(hashlib.sha256(f"probe:{cid}".encode()).hexdigest(), 16) % n


def probe_keywords(answer: str, chunk_text: str, k: int = 4) -> list[list[str]]:
    """Up to k key terms of the gold answer that also occur in the source chunk (content words, longest first):
    the closed-book probe scores an answer by how many of them it recalls."""
    src = {w.lower() for w in words(chunk_text)}
    seen, out = set(), []
    for w in sorted(words(answer), key=len, reverse=True):
        lw = w.lower()
        if len(lw) < 5 or lw in COMMON or lw in seen or lw not in src:
            continue
        seen.add(lw)
        out.append([lw])
        if len(out) == k:
            break
    return out


def filter_chunk(c: dict, entry: dict | None, tier: str, alias_tokens: set[str], nli=None,
                 review: bool = False, chat: bool = False,
                 probe: list | None = None) -> tuple[list[dict], Counter, list[dict]]:
    """Cached teacher output for one chunk -> kept records, drop reasons, per-rendering decisions (pilot review).

    chat=True also emits every kept Q&A pair as a chat record ({"messages": [user, assistant]}): facts in the
    student's own chat format (Knowledge-Instruct, Ovadia et al. 2025: 8B instruct closed-book 4.2 -> 81.8).
    probe (a list) receives ONE Q&A pair per chunk that is removed from all training records: a paraphrased
    question about a fact the model is trained on through the other renderings, used to select the checkpoint."""
    why, recs, decisions = Counter(), [], []
    if entry is None:
        why["not_generated"] += 1
        return recs, why, decisions
    if entry.get("status") != "ok":
        why[f"teacher_{entry.get('status')}"] += 1
        return recs, why, decisions
    extra = {fold(t) for t in re.findall(r"\w+", trad_label(c["_other"]))} if c.get("_other") else set()
    g = Ground(c["text"], set(alias_tokens) | extra)
    cid = chunk_id(c)
    _CUR["cid"], _CUR["lang"] = cid, source_lang(c["text"])
    block = (PRIVATE_NAMES | private_names_in(c["text"])) if (PRIVATE_NAMES or GEN_V2.get("private")) else set()
    data = dict(entry["data"])
    if probe is not None and isinstance(data.get("qa"), list) and len(data["qa"]) >= 3:
        qa = list(data["qa"])
        held = qa.pop(probe_index(cid, len(qa)))
        r = ground_rendering("qa", [held], g, nli=nli, chunk_text=c["text"], block_names=block)
        kw = probe_keywords(held.get("resposta", ""), c["text"])
        if r["reason"] is None and not r["dropped"] and len(kw) >= 2:
            probe.append({"id": f"probe-{cid}", "src": f"cid:{cid}", "question": held["pergunta"],
                          "gold": held["resposta"], "keywords": kw, "forbidden": [], "forbidden_global": False,
                          "category": c.get("_stratum", ""), "type": "knowledge", "format": "short"})
            data["qa"] = qa
        else:
            why["probe_candidate_rejected"] += 1
    for kind, payload in data.items():
        r = ground_rendering(kind, payload, g, nli=nli, chunk_text=c["text"], block_names=block)
        dec = {"kind": kind, "units": r["units"], "dropped": [(t, why_) for t, why_ in r["dropped"]]}
        why["units_dropped"] += len(r["dropped"])
        reason, metrics = r["reason"], {}
        text = r["text"]
        if reason is None and not MIN_CHARS[kind] <= len(text) <= MAX_CHARS:
            reason = "length"
        if reason is None:
            ok, metrics = copy_check(text, c["text"], tier)
            if not ok:
                reason = f"copy_limit_{tier}"
        dec.update(metrics)
        dec["kept"], dec["reason"] = reason is None, reason
        if review:
            dec["text"] = text if text else None
        decisions.append(dec)
        if reason:
            why[f"rendering_{reason}"] += 1
            continue
        recs.append({"text": text, "src": f"cid:{cid}", "kind": kind})
        if chat and kind == "qa":
            for u in _units("qa", payload)[0]:
                q, _, ans = u["text"].partition("\nResposta: ")
                q = q.removeprefix("Pergunta: ").strip()
                if q and ans.strip() and u["text"] in text:  # only pairs that survived the grounding filter
                    recs.append({"messages": [{"role": "user", "content": q},
                                              {"role": "assistant", "content": ans.strip()}],
                                 "src": f"cid:{cid}", "kind": "chat_qa"})
    return recs, why, decisions


def read_replay(cpt_dir, heldout: set[str], rnd: random.Random) -> tuple[list[dict], Counter]:
    why = Counter()
    rows = []
    for ln in guard_path(Path(cpt_dir) / "train.jsonl").open(encoding="utf-8"):
        if not ln.strip():
            continue
        r = json.loads(ln)
        d = r.get("doc_id")
        if d is None:
            why["replay_no_doc_id"] += 1
        elif d in heldout:
            why["replay_heldout_dropped"] += 1
            continue
        rows.append({"text": r["text"], "src": f"cpt_v3:{d or '?'}", "kind": "replay_cpt_v3"})
    rnd.shuffle(rows)
    return rows, why


ENOCHIAN_GROUP = {"ENOCHIANO", "LIBER_LOAGAETH"}  # compared against _cat_key (upper-case last path segment)


def tradition_of(cat: str) -> str:
    """Traditions for the cap: Enochian and Liber Loagaeth count as ONE tradition (director decision). The real
    corpus categories are upper-case paths ("ENOCHIANO", "OCULTISMO/LIBER_LOAGAETH"), so the match is on _cat_key."""
    return "ENOCHIANO" if _cat_key(cat) in ENOCHIAN_GROUP else norm_cat(cat)


def cap_traditions(recs: list[dict], cap: float, rnd: random.Random) -> tuple[list[dict], dict]:
    """Drop records at random from any tradition above `cap` of kept characters, until every tradition is at or below
    it. A tradition's ceiling is cap/(1-cap) times the characters of all the others, which stays correct while the
    total shrinks. Records without a category (none in practice) are never dropped."""
    if not cap or cap >= 1:
        return recs, {"applied": False}
    by = defaultdict(list)
    for r in recs:
        by[tradition_of(r.get("_cat", "")) if "_cat" in r else "_none"].append(r)
    for lst in by.values():
        rnd.shuffle(lst)
    size = {t: sum(len(rec_text(r)) for r in lst) for t, lst in by.items()}
    dropped = Counter()
    for _ in range(100):
        over = [t for t in by if t != "_none" and size[t] > cap / (1 - cap) * (sum(size.values()) - size[t]) + 1]
        if not over:
            break
        t = max(over, key=lambda k: size[k])
        allowed = cap / (1 - cap) * (sum(size.values()) - size[t])
        while by[t] and size[t] > allowed:
            r = by[t].pop()
            size[t] -= len(rec_text(r))
            dropped[t] += 1
    kept = [r for lst in by.values() for r in lst]
    total = max(1, sum(size.values()))
    shares = {t: round(v / total, 4) for t, v in sorted(size.items(), key=lambda kv: -kv[1])}
    d1 = {"max_share": max((v for t, v in shares.items() if t != "_none"), default=0.0),
          "traditions_at_3pct": sum(1 for t, v in shares.items() if t != "_none" and v >= 0.03)}
    d1["pass"] = bool(d1["max_share"] <= cap + 1e-9 and d1["traditions_at_3pct"] >= 8)
    return kept, {"applied": True, "cap": cap, "dropped_records": dict(dropped), "shares": shares, "D1": d1}


def plan_numbers(sel: list[dict], kinds: tuple[str, ...], tiers: dict[str, str], a) -> dict:
    per_chunk = a.est_out_tokens or sum(EST_TOKENS[k] for k in kinds)
    header_chars = len(build_prompt({"text": "", "title": "", "categories": []}, kinds))
    prompt_tokens = sum(est_tokens(header_chars + len(c["text"]) + len(c.get("title") or "")) for c in sel)
    pd_chars = sum(len(c["text"]) for c in sel if tiers[chunk_id(c)] == "PD") if a.pd_source else 0
    gen_out = per_chunk * len(sel)
    kept = int(gen_out * a.est_keep)
    syn_total = kept + est_tokens(pd_chars)
    replay = int(syn_total * a.replay_share / (1 - a.replay_share)) if a.replay_share < 1 else 0
    return {"chunks": len(sel), "renderings_per_chunk": len(kinds), "kinds": list(kinds),
            "est_out_tokens_per_chunk": per_chunk, "est_keep_rate": a.est_keep,
            "teacher_prompt_tokens": prompt_tokens, "teacher_output_tokens": gen_out,
            "kept_rendering_tokens": kept, "pd_source_tokens": est_tokens(pd_chars),
            "replay_tokens": replay, "train_tokens": syn_total + replay,
            "tiers": dict(Counter(tiers[chunk_id(c)] for c in sel)),
            "note": "estimates: chars/2.9 per token; per-chunk output and keep rate are [policy] until the pilot "
                    "measures them; teacher throughput is NOT measured yet - cost with arcana.budget after the pilot"}


def write_review(out: Path, rows: list[dict]) -> None:
    with (out / "pilot_review.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    md = ["# cpt_k2 pilot review (PRIVATE: contains excerpts of protected sources; never publish)\n",
          ("Thresholds under review: grounding max loss 40%, copy limits PROT 12 words / 10% 8-grams, PD 40 / 35% "
           "[policy, calibrate on pilot].\n")]
    for r in rows:
        md.append(f"\n## {r['cid']} · {r['category']} · {r['tier']} · teacher={r['teacher_status']}\n")
        md.append(f"> {r['source_excerpt']}\n")
        for d in r["decisions"]:
            flag = "KEPT" if d["kept"] else f"DROPPED ({d['reason']})"
            md.append(f"\n### {d['kind']} — {flag} · units {d['units']} · lcs {d.get('lcs_words', '-')} · "
                      f"8gram {d.get('ngram8_ratio', '-')}\n")
            if d.get("text"):
                md.append(d["text"] + "\n")
            for t, why in d["dropped"]:
                md.append(f"- dropped unit ({why}): {t}\n")
    (out / "pilot_review.md").write_text("".join(md), encoding="utf-8")


def run(a, backend=None) -> int:
    for p in [a.rag, a.out] + [x for x in (a.catalog or "").split(",") if x] + \
             [x for x in (a.heldout_list, a.aliases, a.replay_cpt, a.exclude_pages) if x]:
        guard_path(p)
    if not 1 <= a.per_chunk_renderings <= len(KINDS):
        raise SystemExit(f"--per-chunk-renderings must be 1..{len(KINDS)}")
    kinds = KINDS[:a.per_chunk_renderings]
    GEN_V2["on"] = bool(a.gen_v2)
    GEN_V2["private"] = bool(a.private_names)
    if a.private_names and Path(a.private_names).exists():
        PRIVATE_NAMES.update(fold(x.strip()) for x in guard_path(Path(a.private_names)).read_text(encoding="utf-8")
                             .splitlines() if x.strip() and not x.startswith("#"))
    global SENT_LOG
    SENT_LOG = [] if a.sentence_log else None
    if a.no_contrast:
        kinds = tuple(k for k in kinds if k != "contrast")
    full = not a.dry_run and not a.pilot
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if full and (out / "train.jsonl").exists():
        raise SystemExit(f"{out}/train.jsonl exists: refusing to overwrite a dataset (use a new --out version)")
    if full and not a.replay_cpt and a.replay_share > 0:
        # cpt_k3 builds with --replay-share 0: no page replay (it carries the corpus imbalance) and a chunk-disjoint
        # val slice; the 30% replay is the 14B's own chat, mixed in afterwards by arcana.selfreplay.
        raise SystemExit("--replay-cpt is required when --replay-share > 0 (cpt_v3 val.jsonl and replay)")
    year = a.ano or _dt.datetime.now(_dt.timezone.utc).year

    chunks = [json.loads(ln) for ln in (Path(a.rag) / "chunks.jsonl").open(encoding="utf-8") if ln.strip()]
    catalog = ler_catalogos([x for x in (a.catalog or "").split(",") if x])
    if not catalog:
        print("WARNING: no catalog -> every chunk is PROT (raw text never used, strict copy limits)", file=sys.stderr)
    doc_ids = sorted({c["doc_id"] for c in chunks if c.get("doc_id")})
    if a.heldout_list:
        heldout, heldout_src = read_id_list(a.heldout_list), f"given:{a.heldout_list}"
    else:
        heldout, heldout_src = heldout_by_hash(doc_ids, a.heldout_share), f"hash:{HELDOUT_SALT}:{a.heldout_share}"
        (out / "heldout_docs.txt").write_text(
            "# cpt_k2 held-out documents (excluded from all training; for bench v3 held-out split)\n"
            f"# rule: sha256('{HELDOUT_SALT}' + doc_id) < {a.heldout_share}\n" + "".join(f"{d}\n" for d in sorted(heldout)),
            encoding="utf-8")
    excl = read_exclude_pages(a.exclude_pages) if a.exclude_pages else set()
    alias_tokens = load_aliases(a.aliases)

    ok, blockers, drop_sel = eligible(chunks, catalog, heldout, excl, a.min_quality, a.min_chars, a.max_chars)
    tiers = {chunk_id(c): tier_of(c, catalog, year) for c in ok}
    ok, drop_dup = dedupe(ok, blockers, tiers, a.dedup_threshold)
    drop_sel.update(drop_dup)
    if a.exclude_selection:  # fresh pool: drop every chunk already used by earlier selections or caches
        used = set()
        for fp in a.exclude_selection:
            for ln in guard_path(Path(fp)).open(encoding="utf-8"):
                if ln.strip():
                    used.add(str(json.loads(ln).get("cid", "")))
        before = len(ok)
        ok = [c for c in ok if chunk_id(c) not in used]
        drop_sel["excluded_used_chunks"] += before - len(ok)
        print("CPT_K3_EXCLUDE " + json.dumps({"used_ids": len(used), "dropped": before - len(ok)}), flush=True)
    if a.categories:
        want = {norm_cat(x.strip()) for x in a.categories.split(",") if x.strip()}
        before = len(ok)
        ok = [c for c in ok if want & {norm_cat(x) for x in (c.get("categories") or [])}]
        drop_sel["category_filter"] += before - len(ok)
    per_chunk = a.est_out_tokens or sum(EST_TOKENS[k] for k in kinds)
    n_target = math.ceil(a.target_tokens / max(1.0, per_chunk * a.est_keep))
    sel, sel_info = stratify(ok, n_target, a.cat_cap, a.per_doc_min, a.per_doc_frac, a.seed)
    if a.pilot:
        sel = sel[:a.pilot]
    plan = plan_numbers(sel, kinds, tiers, a)
    plan.update({"eligible_after_dedup": len(ok), "heldout_docs": len(heldout), "heldout_source": heldout_src,
                 "selection_drops": dict(drop_sel), "selection": sel_info,
                 "selected_per_stratum": dict(Counter(c["_stratum"] for c in sel))})
    (out / ("plan_pilot.json" if a.pilot else "plan.json")).write_text(json.dumps(plan, indent=1, ensure_ascii=False),
                                                                       encoding="utf-8")
    print("CPT_K2_PLAN", json.dumps(plan, ensure_ascii=False), flush=True)
    if a.write_selection:
        with open(a.write_selection, "w", encoding="utf-8") as f:
            f.writelines(json.dumps({"cid": chunk_id(c), "doc_id": c.get("doc_id"), "title": c.get("title"),
                                    "text": c["text"]}, ensure_ascii=False) + "\n" for c in sel)
        print(f"CPT_K3_SELECTION {len(sel)} -> {a.write_selection}", flush=True)
    if a.dry_run:
        return 0

    dom_labels = {}
    if a.domain_labels:
        for ln in guard_path(Path(a.domain_labels)).open(encoding="utf-8"):
            if ln.strip():
                x = json.loads(ln)
                dom_labels[str(x["cid"])] = x
        before = len(sel)
        sel = [c for c in sel if dom_labels.get(chunk_id(c), {}).get("domain") is True]
        drop_sel["non_domain_or_unlabelled"] = before - len(sel)
        print("CPT_K3_DOMAIN " + json.dumps({"selected": before, "kept_domain": len(sel)}), flush=True)
    if a.contrast_trad:
        trads = sorted({tradition_of(c["_stratum"]) for c in sel if is_tradition(c["_stratum"])})
        for c in sel:
            own = tradition_of(c["_stratum"])
            pool = [t for t in trads if t != own] or trads
            c["_other"] = random.Random(f"{a.seed}:{chunk_id(c)}").choice(pool)
    cache_p = out / "gen_cache.jsonl"
    cache = load_cache(cache_p)
    _, gen = generate(sel, cache, cache_p, kinds, a, backend)
    nli = NLIFilter(a.nli_model) if a.nli_model else None
    if nli is not None:
        nli.agg = a.nli_agg

    drops, recs, review = Counter(), [], []
    probe = [] if a.probe else None
    for c in sel:
        cid, tier = chunk_id(c), tiers[chunk_id(c)]
        kept, why, decisions = filter_chunk(c, cache.get(cid), tier, alias_tokens, nli=nli, review=bool(a.pilot),
                                            chat=a.chat_qa, probe=probe)
        for r in kept:
            r["_cat"], r["_tier"] = c["_stratum"], tier
        drops.update(why)
        recs += kept
        if a.pilot:
            review.append({"cid": cid, "category": c["_stratum"], "tier": tier,
                           "teacher_status": (cache.get(cid) or {}).get("status"),
                           "source_excerpt": re.sub(r"\s+", " ", c["text"])[:300], "decisions": decisions})

    nd, syn = NearDup(threshold=a.dedup_threshold), []
    for i, r in enumerate(recs):
        if "messages" in r:  # chat Q&A: deduped with their text rendering already
            syn.append(r)
            continue
        sig = nd.signature(r["text"])
        if nd.match(sig) is not None:
            drops["near_dup_rendering"] += 1
            continue
        nd.add(str(i), sig)
        syn.append(r)
    if dom_labels:  # D1 on the chunk-level classifier labels, not the keyword strata (generator v2)
        for r in syn:
            cid_r = str(r.get("src", "")).split(":", 1)[-1]
            if cid_r in dom_labels:
                r["_cat"] = dom_labels[cid_r]["tradition"]
    syn, trad_cap_info = cap_traditions(syn, a.trad_cap, random.Random(a.data_seed))
    if trad_cap_info.get("applied"):
        drops["trad_cap_dropped"] += sum(trad_cap_info["dropped_records"].values())
        print("CPT_K3_TRADCAP", json.dumps(trad_cap_info["D1"]), flush=True)
    if a.pd_source:
        for c in sel:
            if tiers[chunk_id(c)] == "PD":
                syn.append({"text": c["text"], "src": f"cid:{chunk_id(c)}", "kind": "source_pd",
                            "_cat": c["_stratum"], "_tier": "PD"})

    if probe is not None:
        rp = random.Random(a.seed)
        rp.shuffle(probe)
        half = len(probe) // 2
        for name, rows in (("probe_dev.jsonl", probe[:half]), ("probe_test.jsonl", probe[half:])):
            with (out / name).open("w", encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"CPT_K2_PROBE dev={half} test={len(probe) - half}", flush=True)
    measured = {"teacher_prompts": gen["prompts"], "teacher_seconds": round(gen["seconds"], 1),
                "teacher_out_chars": gen["out_chars"], "teacher_out_tokens_est": est_tokens(gen["out_chars"]),
                "teacher_out_tokens_per_s_est": round(est_tokens(gen["out_chars"]) / gen["seconds"], 1)
                if gen["seconds"] else None,
                "kept_tokens_per_chunk_est": round(est_tokens(sum(len(rec_text(r)) for r in recs)) / max(1, len(sel)), 1)}
    if a.pilot:
        write_review(out, review)
        # generator v2 pilot: the KEPT renderings feed the D3 v2 sheet and gate S-c (share of chunks keeping >= 1)
        with (out / "pilot_kept.jsonl").open("w", encoding="utf-8") as f:
            f.writelines(json.dumps({**({"messages": r["messages"]} if "messages" in r else {"text": r["text"]}),
                                     "src": r["src"], "kind": r["kind"]}, ensure_ascii=False) + "\n" for r in syn)
        kept_cids = {str(r.get("src", "")).split(":", 1)[-1] for r in syn if r.get("kind") != "source_pd"}
        s_c = {"pilot_chunks": len(sel), "chunks_keeping_one": len(kept_cids),
               "share": round(len(kept_cids) / max(1, len(sel)), 4)}
        s_c["pass"] = s_c["share"] >= 0.40
        print("CPT_K3_SC " + json.dumps(s_c), flush=True)
        if SENT_LOG is not None:
            with (out / "sentence_log.jsonl").open("w", encoding="utf-8") as f:
                f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in SENT_LOG)
            print(f"CPT_K3_SENTLOG {len(SENT_LOG)}", flush=True)
        man = {"mode": "pilot", "chunks": len(sel), "kept_renderings": dict(Counter(r["kind"] for r in syn)),
               "S_c": s_c, "gen_v2": bool(a.gen_v2), "no_contrast": bool(a.no_contrast),
               "drop_reasons": dict(drops), "measured": measured, "plan": plan, "args": vars(a),
               "prompt_version": PROMPT_VERSION}
        (out / "manifest_pilot.json").write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
        print("CPT_K2_PILOT", json.dumps({k: man[k] for k in ("chunks", "kept_renderings", "drop_reasons", "measured")},
                                         ensure_ascii=False), flush=True)
        return 0

    rnd = random.Random(a.data_seed)
    syn_chars = sum(len(rec_text(r)) for r in syn)
    if a.replay_cpt:
        replay_rows, why_rep = read_replay(a.replay_cpt, heldout, rnd)
        drops.update(why_rep)
    else:  # cpt_k3: no page replay (it carries the corpus imbalance); self-replay is mixed in later by selfreplay
        replay_rows = []
        val_cids = {chunk_id(c) for c in random.Random(a.data_seed).sample(sel, max(1, len(sel) // 50))}
        val_recs = [r for r in syn if r.get("src", "").split(":", 1)[-1] in val_cids]
        syn = [r for r in syn if r.get("src", "").split(":", 1)[-1] not in val_cids]
    target, got, replay = int(syn_chars * a.replay_share / (1 - a.replay_share)) if a.replay_share < 1 else 0, 0, []
    for r in replay_rows:
        if got >= target:
            break
        replay.append(r)
        got += len(r["text"])
    docs = syn + replay
    rnd.shuffle(docs)
    with (out / "train.jsonl").open("w", encoding="utf-8") as f:
        for d in docs:
            body = {"messages": d["messages"]} if "messages" in d else {"text": d["text"]}
            f.write(json.dumps({**body, "src": d["src"], "kind": d["kind"]}, ensure_ascii=False) + "\n")
    if a.replay_cpt:
        shutil.copy(guard_path(Path(a.replay_cpt) / "val.jsonl"), out / "val.jsonl")
    else:
        with (out / "val.jsonl").open("w", encoding="utf-8") as f:
            for d in val_recs:
                body = {"messages": d["messages"]} if "messages" in d else {"text": d["text"]}
                f.write(json.dumps({**body, "src": d["src"], "kind": d["kind"]}, ensure_ascii=False) + "\n")
    chars_kind, chars_cat, recs_cat = defaultdict(int), defaultdict(int), Counter()
    for d in docs:
        chars_kind[d["kind"]] += len(rec_text(d))
        if "_cat" in d:
            chars_cat[d["_cat"]] += len(rec_text(d))
            recs_cat[d["_cat"]] += 1
    total = sum(chars_kind.values())
    man = {"dataset": a.dataset_name, "prompt_version": PROMPT_VERSION + ("+contrast-trad" if a.contrast_trad else ""), "created": _dt.datetime.now(_dt.timezone.utc)
           .strftime("%Y-%m-%dT%H:%M:%SZ"), "seed": a.seed, "data_seed": a.data_seed,
           "records": dict(Counter(d["kind"] for d in docs)), "chars_per_kind": dict(chars_kind),
           "tokens_est_per_kind": {k: est_tokens(v) for k, v in chars_kind.items()},
           "records_per_category": dict(recs_cat), "chars_per_category": dict(chars_cat),
           "tiers": dict(Counter(d["_tier"] for d in docs if "_tier" in d)),
           "total_chars": total, "total_tokens_est": est_tokens(total), "chars_per_token": CHARS_PER_TOKEN,
           "replay_share_actual": round(sum(len(rec_text(r)) for r in replay) / total, 4) if total else 0.0,
           "drop_reasons": dict(drops), "measured": measured, "plan": plan,
           "heldout": {"docs": len(heldout), "source": heldout_src},
           "val": ("copied unchanged from " + str(a.replay_cpt)) if a.replay_cpt
           else "chunk-disjoint 2% slice of the renderings (no page replay)",
           "tradition_cap": trad_cap_info, "args": vars(a), "private": True}
    (out / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
    print("CPT_K2", json.dumps({k: man[k] for k in ("records", "total_tokens_est", "replay_share_actual")},
                               ensure_ascii=False), flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rag", required=True, help="dir with chunks.jsonl")
    ap.add_argument("--catalog", default="", help="comma-separated catalog.jsonl files (licence tier PD/PROT)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--target-tokens", type=int, default=20_000_000, help="budget of kept rendering tokens")
    ap.add_argument("--per-chunk-renderings", type=int, default=6, help=f"first K of {', '.join(KINDS)}")
    ap.add_argument("--heldout-list", default=None, help="file of held-out doc ids (one per line)")
    ap.add_argument("--heldout-share", type=float, default=0.05)
    ap.add_argument("--exclude-pages", default=None, help="precomputed doc_id<TAB>page list (bench gold pages +-1)")
    ap.add_argument("--aliases", default=None, help="alias table json for the grounding check")
    ap.add_argument("--replay-cpt", default=None, help="cpt_v3 dir: train.jsonl replay + val.jsonl copied unchanged")
    ap.add_argument("--replay-share", type=float, default=0.2, help="replay share of the final mix, in characters")
    ap.add_argument("--pd-source", action=argparse.BooleanOptionalAction, default=True,
                    help="add the original chunk text for public-domain sources (never for protected ones)")
    ap.add_argument("--cat-cap", type=float, default=0.25, help="max share of selected chunks per category [policy]")
    ap.add_argument("--trad-cap", type=float, default=0.0,
                    help="max share of KEPT characters per tradition (Enochian + Liber Loagaeth = one); 0 = off")
    ap.add_argument("--contrast-trad", action="store_true",
                    help="contrast rendering denies a randomly drawn other tradition (cpt_k3)")
    ap.add_argument("--dataset-name", default="cpt_k2", help="name written into manifest.json")
    ap.add_argument("--gen-v2", action="store_true",
                    help="generator v2: no category labels in the teacher prompt, attribution only when the source names it, "
                         "anti-gloss rule (decision 2026-12-29T01:54:17Z)")
    ap.add_argument("--no-contrast", action="store_true", help="drop the contrast rendering kind")
    ap.add_argument("--domain-labels", default=None,
                    help="jsonl {cid, domain, tradition, confidence} from arcana.k3classify: drops non-domain chunks and "
                         "supplies the tradition labels for the D1 cap")
    ap.add_argument("--write-selection", default=None, help="write the selected chunk ids (and texts) to this jsonl")
    ap.add_argument("--nli-agg", choices=["max", "best_window"], default="max",
                    help="NLI aggregation over source windows; best_window is v2b (decision 2026-12-29T02:27:17Z)")
    ap.add_argument("--exclude-selection", nargs="*", default=[],
                    help="jsonl files with a cid field (selections, gen caches): those chunks are never selected")
    ap.add_argument("--private-names", default=None,
                    help="file of private person names (one per line) never allowed in a rendering; byline names found "
                         "in each chunk are blocked too")
    ap.add_argument("--sentence-log", action="store_true",
                    help="pilot: write sentence_log.jsonl with the lexical and NLI decision of every evaluated unit")
    ap.add_argument("--per-doc-min", type=int, default=5)
    ap.add_argument("--per-doc-frac", type=float, default=0.05, help="per-doc cap = max(min, frac * doc chunks)")
    ap.add_argument("--min-quality", type=float, default=0.75)
    ap.add_argument("--min-chars", type=int, default=450)
    ap.add_argument("--max-chars", type=int, default=1600)
    ap.add_argument("--dedup-threshold", type=float, default=0.8)
    ap.add_argument("--est-out-tokens", type=int, default=0, help="override per-chunk output tokens (from the pilot)")
    ap.add_argument("--est-keep", type=float, default=0.7, help="expected kept share of generated tokens [policy]")
    ap.add_argument("--teacher", default="mistralai/Mistral-Small-3.2-24B-Instruct-2506",
                    help="strongest measured teacher (0.860 on bench v2); must be stronger than the student")
    ap.add_argument("--backend", default="auto", choices=["auto", "vllm", "hf", "mock"])
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--max-new-tokens", type=int, default=2600)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--nli-model", default=None, help="e.g. an mDeBERTa xnli model; Colab GPU only")
    ap.add_argument("--ano", type=int, default=None, help="reference year for the life+70 rule")
    ap.add_argument("--dry-run", action="store_true", help="selection + plan only; no model is loaded")
    ap.add_argument("--pilot", type=int, default=0, help="run on N chunks and write pilot_review.{jsonl,md}")
    ap.add_argument("--categories", default="", help="only chunks of these categories (comma-separated, e.g. "
                    "ENOCHIANO) — for a single-topic probe run")
    ap.add_argument("--chat-qa", action="store_true", help="also emit kept Q&A pairs as chat records (messages)")
    ap.add_argument("--probe", action="store_true", help="hold out one Q&A pair per chunk -> probe_dev/test.jsonl")
    ap.add_argument("--seed", type=int, default=41)
    ap.add_argument("--data-seed", type=int, default=42)
    return ap


def main(argv=None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
