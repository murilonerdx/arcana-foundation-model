"""Anonymized ritual-structure templates from the owner's own ritual examples (`Astral/Rituais`).

The owner allowed (2026-12-25) this ONE sub-folder of the private `Astral/` folder as reference for ritual
STRUCTURE, on the condition that no person's name is kept. Everything else under `Astral/` stays excluded.
Plan and rules: docs/RITUAL_TEMPLATES.md.

    python -m arcana.ritual_templates build --root "D:/Espiritualidade" --out data/ritual_templates

Pure text parsing (markdown headings/lists, PDF text layer, SVG <text>); no OCR, no model. PNG diagrams are
recorded by hash only. Output (all PRIVATE, refused unless the output folder is git-ignored):
  templates.jsonl      one anonymized template per ritual/practice document (schema = docs/RITUAL_BUILDER.md)
  review_names.jsonl   every name that was replaced or looks like a name, with a short context, for the owner
                       to confirm (decision: pending). Contains names -> never leaves data/.
  summary.json         counts only
Owner-editable lists (one per line, optional): data/ritual_templates/extra_names.txt (always scrub),
data/ritual_templates/allow_names.txt (never scrub: spirit/divine names wrongly flagged).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import unicodedata
from collections import Counter
from pathlib import Path

from .taxonomy import PRIVATE_DIRS, RITUAL_TEMPLATE_DIR, is_ritual_template

PERSON = "[PERSON_{n}]"
MAYBE = "[NAME?_{n}]"
PETITION = "[PETITION: the practitioner's own wording, removed]"

# --- schema fields (docs/RITUAL_BUILDER.md) and heading keywords that map a section to a field -------------
FIELD_RULES: list[tuple[str, list[str]]] = [
    ("license_to_depart", ["despedida", "licenca", "license to depart", "dispensa", "partida"]),
    ("closing", ["fechamento", "encerramento", "closing", "agradecimento", "gratidao", "voltar", "retorno"]),
    ("opening", ["abertura", "banimento", "banishing", "rpm", "rmp", "lbrp", "pentagrama", "hexagrama", "opening",
                 "autoridade", "fundamentum", "oracao de enoque", "invocacao ao criador", "criador"]),
    ("preparation", ["preparacao", "aquietamento", "antes de comecar", "purificacao", "banho", "jejum",
                     "aquietar", "respira", "preparation"]),
    ("implements", ["vela", "anel", "incenso", "lamen", "consagracao", "implementos", "instrumentos", "altar",
                    "mesa santa", "materiais"]),
    ("invocations", ["chamada", "chamadas", "chaves", "calls", "keys", "conjuracao", "evocacao", "invocacao",
                     "vibracao", "hierarquia", "nomes", "anjo guardiao"]),
    ("main_operation", ["pedido", "peticao", "petition", "operacao", "pratica", "recepcao", "visao", "viagem",
                        "trabalho", "obra", "pergunta", "frente"]),
    ("warnings", ["cuidados", "salvaguarda", "prova", "discernimento", "teste de canal", "warnings", "atencao"]),
    ("timing", ["timing", "dia", "hora", "lua", "quando"]),
    ("notes", ["notas", "nota", "anotar", "diario", "depois"]),
]

IMPLEMENTS = ["vela", "velas", "incenso", "anel", "lamen", "calice", "taca", "espada", "adaga", "punhal", "varinha",
              "bastao", "pentaculo", "disco", "mesa santa", "holy table", "sigillum dei", "sigillum", "selo",
              "pedra de visao", "shew stone", "cristal", "espelho", "robe", "tunica", "oleo", "agua", "sal",
              "carvao", "turibulo", "altar", "tabua", "tabuas", "caderno", "diario", "sino", "cordao", "mirra",
              "olibano", "cera", "pergaminho", "tinta", "imagem", "mandala", "circulo", "triangulo", "wand", "cup",
              "sword", "dagger", "pentacle", "candle", "incense", "ring", "lamen"]
TIMING = ["re:(segunda|terca|quarta|quinta|sexta)( feira)?", "sabado", "domingo", "hora planetaria",
          "horas planetarias", "lua crescente", "lua cheia", "lua minguante", "lua nova", "crescente", "minguante",
          "nascer do sol", "por do sol", "meia noite", "amanhecer", "noite", "manha", "re:[0-9]+ (a [0-9]+ )?minutos",
          "planetary hour", "sunrise", "sunset", "new moon", "full moon"]
SIGNS = ["sinal do entrante", "sinal do silencio", "sign of the enterer", "sign of silence", "pentagrama",
         "hexagrama", "heptagrama", "rpm", "rmp", "rgp", "lbrp", "lirp", "cruz cabalistica", "qabalistic cross",
         "pilar do meio", "middle pillar", "vibra", "vibracao", "respiracao quadrupla", "sinal", "gesto",
         "re:sinal d[eo] [a-z]+", "circulo"]
CALL_RE = re.compile(r"(?<![a-z])(chamada|chave|call|key|clave)s?\s+(n[ºo.]?\s*)?([0-9]{1,2}|[ivxl]+)"
                     r"(\s*(a|e|-|to|and)\s*([0-9]{1,2}))?", re.I)
AETHYR_NAMES = ["lil", "arn", "zom", "paz", "lit", "maz", "deo", "zid", "zip", "zax", "ich", "loe", "zim", "uta",
                "oxo", "lea", "taN", "zen", "pop", "chr", "asp", "lin", "tor", "nia", "uti", "des", "zaa", "bag",
                "rii", "tex"]

# lines/sections that are part of a personal reading (astrological chart of a real person) -> dropped
PERSONAL_MARKERS = ["teu mapa", "seu mapa", "meu mapa", "do mapa", "mapa natal", "mapa astral", "mapa vedico",
                    "re:casa [0-9]{1,2}", "rahu", "ketu", "nakshatra", "shravana", "ascendente", "lua natal",
                    "sol natal", "teu canal", "nascid", "nascimento", "data de nasc", "hora de nasc", "re:t-",
                    "cpf", "telefone", "endereco", "@"]
PETITION_HEADINGS = ["pedido", "peticao", "petition", "intencao"]

# capitalized words that are NOT person names (divine/angelic/planetary/days/elements/common PT words)
ALLOW = {w.lower() for w in """
Deus God Senhor Criador Cristo Jesus Adonai Elohim Jeová Jeova Yhwh Iao Iad Mad Ol Om Amen Amém Luz Light Enoque
Enoch Rafael Raphael Gabriel Mikael Miguel Michael Auriel Uriel Metatron Sandalphon Hagonel Carmara Nalvage Madimi
Sol Lua Mercúrio Mercurio Vênus Venus Marte Júpiter Jupiter Saturno Urano Netuno Plutão Plutao Terra Ar Água Agua
Fogo Espírito Espirito Leste Oeste Norte Sul Oriente Ocidente Domingo Segunda Terça Terca Quarta Quinta Sexta
Sábado Sabado Janeiro Fevereiro Março Marco Abril Maio Junho Julho Agosto Setembro Outubro Novembro Dezembro
Torre Torres Tábua Tabua Tábuas Tabuas Grande Tábua Mesa Santa Sigillum Dei Aemeth Emeth Heptarquia Aethyr Aethyrs
Loagaeth Chamada Chamadas Chave Chaves Anjo Anjos Arcanjo Arcanjos Rei Reis Seniores Anciãos Ancioes Príncipe
Principe Governador Governadores Querubim Querubins Ritual Evocação Evocacao Invocação Invocacao Banimento
Consagração Consagracao Fechamento Abertura Preparação Preparacao Gratidão Gratidao Agradecimento Despedida
Oração Oracao Pedido Prática Pratica Notas Cuidados Antes Depois Durante Frente Variação Variacao Ordem Hierarquia
Recepção Recepcao Prova Silêncio Silencio Visão Visao Viagem Templo Círculo Circulo Altar Vela Incenso Anel Lamen
Golden Dawn Thelema Liber Goetia Salomão Salomao Solomon Dee Kelley Agrippa Picatrix Heptameron Arbatel Abramelin
Faça Faca Fique Olhe Veja Sinta Respire Diga Abra Feche Use Comece Volte Escolha Monte Entre Suba Desça Desca
Caminhe Anote Escreve Segura Pede Repete Traz Testamos Se Que Não Nao Um Uma Os As O A E Em De Do Da No Na Para
Com Por Sem Mais Esta Este Esse Essa Isto Isso Aqui Ali Tudo Nada Cada Qual Quando Como Onde Porque Sempre Nunca
Honesto Regra Elemento Dia Timing Cautela Humildade Chão Chao Limites Teurgia Sonho Caderno Ex Ver Fase Tempo
RPM RMP RGP LBRP OM I II III IV V VI VII VIII IX X Frater Soror Mestre Mago Magus
""".split()}

_W = r"[A-ZÁÉÍÓÚÂÊÔÃÕÀÇ][a-záéíóúâêôãõàçü]+"
NAME_SEQ = re.compile(rf"\b{_W}(?:\s+(?:d[aeo]s?|e|van|von|del|di)?\s*{_W})+")
NAME_ONE = re.compile(rf"\b{_W}\b")


def fold(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


def _kw_hit(hay: str, kw: str) -> bool:
    if kw.startswith("re:"):
        return re.search(r"(?<![a-z0-9])" + kw[3:], hay) is not None
    return re.search(r"(?<![a-z0-9])" + re.escape(kw) + r"(?![a-z0-9])", hay) is not None


def _found(text: str, kws: list[str]) -> list[str]:
    hay = fold(text)
    out = []
    for k in kws:
        if k.startswith("re:"):
            out += [m.group(0) for m in re.finditer(r"(?<![a-z0-9])" + k[3:], hay)]
        elif _kw_hit(hay, k):
            out.append(k)
    return sorted(set(out))


# ------------------------------------------------------------------------------------------- name scrubbing
class Scrubber:
    """Replace personal names with placeholders and keep a review list. Known names (always replaced) come from
    the names of the private person folders/readings next to the ritual folder, read at run time and never
    written anywhere except review_names.jsonl (private), plus extra_names.txt. Capitalized words that are not
    in ALLOW/allow_names.txt are replaced as NAME? and listed for review (over-scrubbing is the safe side)."""

    def __init__(self, known: set[str], allow: set[str] | None = None):
        self.known = {fold(k) for k in known if len(k) >= 3}
        self.allow = ALLOW | {fold(a) for a in (allow or set())}
        self.map: dict[str, str] = {}
        self.review: list[dict] = []

    def _ph(self, name: str, definite: bool) -> str:
        key = fold(name)
        if key not in self.map:
            n = sum(1 for v in self.map.values() if v.startswith("[PERSON" if definite else "[NAME?")) + 1
            self.map[key] = (PERSON if definite else MAYBE).format(n=n)
        return self.map[key]

    def _note(self, name: str, ph: str, ctx: str, kind: str, src: str) -> None:
        self.review.append({"name": name, "placeholder": ph, "kind": kind, "context": ctx[:120], "source": src,
                            "decision": "pending"})

    def scrub(self, text: str, src: str = "") -> str:
        out = text
        # 1. known names (each token of a person's name, any case, accent-tolerant)
        for k in sorted(self.known, key=len, reverse=True):
            acc = re.compile(r"(?<![^\W\d_])" + _accent_tolerant(k) + r"(?![^\W\d_])", re.I)
            for m in acc.finditer(out):
                self._note(m.group(0), self._ph(k, True), out[max(0, m.start() - 40): m.end() + 40], "known", src)
            out = acc.sub(lambda m, k=k: self._ph(k, True), out)
        # 2. emails / phones / dates
        out = re.sub(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b", "[EMAIL]", out)
        out = re.sub(r"\b\(?\d{2}\)?\s?9?\d{4}-?\d{4}\b", "[PHONE]", out)
        out = re.sub(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b", "[DATE]", out)

        # 3. capitalized sequences / words not in the allow list
        def seq(m: re.Match) -> str:
            words = re.findall(_W, m.group(0))
            if all(fold(w) in self.allow for w in words):
                return m.group(0)
            ph = self._ph(m.group(0), False)
            self._note(m.group(0), ph, m.string[max(0, m.start() - 40): m.end() + 40], "capitalized_sequence", src)
            return ph

        out = NAME_SEQ.sub(seq, out)

        def one(m: re.Match) -> str:
            w = m.group(0)
            if fold(w) in self.allow or _sentence_start(m.string, m.start()):
                return w
            ph = self._ph(w, False)
            self._note(w, ph, m.string[max(0, m.start() - 40): m.end() + 40], "capitalized_word", src)
            return ph

        return NAME_ONE.sub(one, out)

    def leaks(self, text: str) -> list[str]:
        hay = fold(text)
        return [k for k in self.known if re.search(r"(?<![a-z])" + re.escape(k) + r"(?![a-z])", hay)]


def _accent_tolerant(folded: str) -> str:
    groups = {"a": "aáàâãä", "e": "eéèêë", "i": "iíìîï", "o": "oóòôõö", "u": "uúùûü", "c": "cç", "n": "nñ"}
    return "".join(f"[{groups[c]}]" if c in groups else re.escape(c) for c in folded)


def _sentence_start(s: str, i: int) -> bool:
    j = i - 1
    while j >= 0 and s[j] in " \t*_\"'(«“#>-—·0123456789.)|:":
        if s[j] in ".:!?\n" and j < i - 1:
            return True
        j -= 1
    return j < 0 or s[j] in ".!?\n:|"


def known_names_from(root: Path) -> set[str]:
    """Tokens of the names of the private person folders and personal readings that sit next to the ritual
    folder (e.g. `Astral/<person>/`, `Astral/<person> - reading.pdf`). Read only; returned in memory."""
    names: set[str] = set()
    particles = {"de", "da", "do", "das", "dos", "e"}
    for d in root.rglob("*"):
        parts = [fold(p) for p in d.relative_to(root).parts]
        if not parts or parts[-1] in RITUAL_TEMPLATE_DIR:
            continue
        if len(parts) >= 2 and parts[-2] in PRIVATE_DIRS:  # direct child of a private folder
            label = d.stem.split(" - ")[0] if d.is_file() else d.name
            if fold(label).startswith(("meu ", "sobre", "automatico", "colmeia")):
                continue
            names |= {t for t in re.findall(r"[A-Za-zÀ-ÿ]+", label) if fold(t) not in particles and len(t) >= 3
                      and fold(t) not in {"mapa", "astral", "natal", "vedico", "caminho", "completo", "programa",
                                          "pratica", "recalculado", "informacoes", "pessoais"}}
    return names


def _read_list(p: Path) -> set[str]:
    return {l.strip() for l in p.read_text(encoding="utf-8").splitlines() if l.strip()} if p.exists() else set()


# ---------------------------------------------------------------------------------------- structure parsing
def read_text(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in (".md", ".txt"):
        return path.read_text(encoding="utf-8", errors="replace")
    if ext == ".svg":
        raw = path.read_text(encoding="utf-8", errors="replace")
        return "\n".join(re.sub(r"<[^>]+>", "", t).strip() for t in re.findall(r"<text[^>]*>.*?</text>", raw, re.S))
    if ext == ".pdf":
        import fitz  # text layer only, no OCR

        with fitz.open(path) as doc:
            return "\n".join(p.get_text() for p in doc)
    return ""  # png/jpg: diagram, recorded by hash only


def sections_of(text: str) -> list[dict]:
    """Split into sections by markdown headings (or numbered 'N — Title' lines in PDF text)."""
    secs: list[dict] = [{"heading": "", "level": 0, "lines": []}]
    for line in text.splitlines():
        m = re.match(r"^(#{1,6})\s+(.*)$", line)
        m2 = None if m else re.match(r"^\s*((?:[0-9]{1,2})\s*[—–-]\s+[A-ZÁÉÍÓÚÂÊÔÃÕÇ].{2,80})$", line)
        if m or m2:
            secs.append({"heading": (m.group(2) if m else m2.group(1)).strip(), "level": len(m.group(1)) if m else 2,
                         "lines": []})
        else:
            secs[-1]["lines"].append(line)
    return [s for s in secs if s["heading"] or any(l.strip() for l in s["lines"])]


def field_of(heading: str) -> str:
    h = fold(heading)
    for field, kws in FIELD_RULES:
        if any(_kw_hit(h, k) for k in kws):
            return field
    return "main_operation" if re.match(r"^\s*[0-9]", h) else "notes"


def _personal(text: str) -> bool:
    h = fold(text)
    return any(_kw_hit(h, k) for k in PERSONAL_MARKERS)


def doc_type(title: str, secs: list[dict]) -> str:
    heads = " ".join(fold(s["heading"]) for s in secs) + " " + fold(title)
    numbered = sum(1 for s in secs if re.match(r"^\s*[0-9]{1,2}\s*[—–-]", s["heading"]))
    if numbered >= 3 or any(_kw_hit(heads, k) for k in ("ritual", "evocacao", "consagracao", "banimento", "liturgia")):
        return "ritual"
    if any(_kw_hit(heads, k) for k in ("pratica", "a pratica", "antes de comecar", "viagem", "meditacao")):
        return "practice"
    if any(_kw_hit(heads, k) for k in ("frente", "peticao", "pergunta", "teste de canal")):
        return "petition_plan"
    return "research_note"


TRADITIONS = [("enochian", ["enoch", "enoqu", "aethyr", "loagaeth", "chamada", "torre", "tabua", "heptarq",
                            "sigillum", "hagonel", "carmara", "seniores"]),
              ("golden_dawn", ["pentagrama", "hexagrama", "rpm", "lbrp", "pilar do meio", "golden dawn"]),
              ("solomonic", ["salomao", "goetia", "clavicula", "almadel"]),
              ("theurgy", ["teurgia", "hekate", "theurg"])]


def build_template(path: Path, rel: str, scrubber: Scrubber) -> dict | None:
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    ext = path.suffix.lower().lstrip(".")
    base = {"template_id": "rt_" + sha[:12], "source": {"sha256_16": sha[:16], "ext": ext},
            "license": "private_ritual_template", "public": False, "review_status": "pending"}
    text = read_text(path)
    if not text.strip():
        return {**base, "doc_type": "diagram", "sections": [], "note": "image/diagram: structure not extracted"}
    secs = sections_of(text)
    title = next((s["heading"] for s in secs if s["level"] == 1), secs[0]["heading"] if secs else "")
    dtype = doc_type(title, secs)
    out_secs, dropped_personal, n = [], 0, 0
    for s in secs:
        if s["level"] == 1:
            continue
        if _personal(s["heading"]):
            dropped_personal += 1
            continue
        lines = [l for l in s["lines"] if l.strip() and not _personal(l)]
        dropped_personal += sum(1 for l in s["lines"] if l.strip() and _personal(l))
        petition = any(_kw_hit(fold(s["heading"]), k) for k in PETITION_HEADINGS)
        steps = [PETITION] if petition and lines else [scrubber.scrub(_clean(l), rel) for l in lines]
        n += 1
        out_secs.append({"order": n, "heading": scrubber.scrub(_clean(s["heading"]), rel),
                         "field": field_of(s["heading"]), "steps": [x for x in steps if x]})
    body = "\n".join(l for s in secs for l in [s["heading"], *s["lines"]] if not _personal(l))
    trad = [t for t, kws in TRADITIONS if any(_kw_hit(fold(body), k) for k in kws)]
    calls = sorted({re.sub(r"\s+", " ", m.group(0).strip().lower()) for m in CALL_RE.finditer(fold(body))})
    aethyrs = sorted({a.upper() for a in AETHYR_NAMES if re.search(rf"\b{a.upper()}\b", body)})
    tpl = {**base, "doc_type": dtype, "tradition": trad or ["unspecified"],
           "title_pattern": scrubber.scrub(_clean(title), rel),
           "sections": out_secs, "field_order": [s["field"] for s in out_secs],
           "implements": _found(body, IMPLEMENTS), "timing": _found(body, TIMING),
           "signs_and_gestures": _found(body, SIGNS), "calls_referenced": calls, "aethyrs_referenced": aethyrs,
           "dropped_personal_items": dropped_personal}
    leaks = scrubber.leaks(json.dumps(tpl, ensure_ascii=False))
    if leaks:  # never write a template that still holds a known name
        raise RuntimeError(f"name scrub failed for template {tpl['template_id']} ({len(leaks)} known names left)")
    return tpl


def _clean(s: str) -> str:
    s = re.sub(r"[*_`]+", "", s)
    s = re.sub(r"^\s*([-*]|\d+[.)])\s+", "", s)
    return s.strip()


def _assert_private_out(out: Path) -> None:
    """Refuse to write unless `out` is git-ignored (or outside any git repo)."""
    out.mkdir(parents=True, exist_ok=True)
    probe = out / "templates.jsonl"
    try:
        r = subprocess.run(["git", "check-ignore", "-q", str(probe)], cwd=out, capture_output=True)
        inside = subprocess.run(["git", "rev-parse", "--is-inside-work-tree"], cwd=out, capture_output=True)
    except FileNotFoundError:
        return
    if inside.returncode == 0 and r.returncode != 0:
        raise SystemExit(f"refusing to write private templates to a non-ignored path: {out}")


def build(root: Path, out: Path) -> dict:
    _assert_private_out(out)
    files = sorted(p for p in root.rglob("*") if p.is_file() and is_ritual_template(p.relative_to(root).as_posix()))
    known = known_names_from(root) | _read_list(out / "extra_names.txt")
    sc = Scrubber(known, _read_list(out / "allow_names.txt"))
    tpls, types = [], Counter()
    for p in files:
        t = build_template(p, p.relative_to(root).as_posix(), sc)
        if t:
            types[t["doc_type"]] += 1
            tpls.append(t)
    with (out / "templates.jsonl").open("w", encoding="utf-8") as f:
        for t in tpls:
            if t["doc_type"] in ("ritual", "practice", "petition_plan", "diagram"):
                f.write(json.dumps(t, ensure_ascii=False) + "\n")
    with (out / "review_names.jsonl").open("w", encoding="utf-8") as f:
        seen = set()
        for r in sc.review:
            k = (fold(r["name"]), r["placeholder"])
            if k not in seen:
                seen.add(k)
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {"files": len(files), "by_doc_type": dict(types),
               "templates_written": sum(v for k, v in types.items() if k != "research_note"),
               "names_replaced_known": sum(1 for v in sc.map.values() if v.startswith("[PERSON")),
               "names_to_review": sum(1 for v in sc.map.values() if v.startswith("[NAME?"))}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--root", required=True, help="collection root (the folder that contains Astral/Rituais)")
    b.add_argument("--out", default="data/ritual_templates")
    a = ap.parse_args(argv)
    print(json.dumps(build(Path(a.root), Path(a.out)), indent=1))


if __name__ == "__main__":
    main()
