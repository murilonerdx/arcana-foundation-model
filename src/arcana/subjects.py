"""Subject catalog of the collection: classify every document by SUBJECT (not only by folder).

Usage (local, light: reads the existing inventory catalog only, no OCR, no model):
    python -m arcana.subjects --catalog data/inventory/catalog.jsonl \
        --out data/catalog/subjects.jsonl --map docs/SUBJECT_MAP.md

Signals, strongest first:
  1. file name (keyword rules below),
  2. folder names (FOLDER_HINTS),
  3. the inventory's text-derived categories (`taxonomy.classify` already ran on the first pages' text sample
     when the inventory was built), used only when 1 and 2 give nothing.
Output:
  - subjects.jsonl  PRIVATE (contains file names; lives under data/, which is gitignored)
  - SUBJECT_MAP.md  public, COUNTS ONLY: no file names, no person names, folders shown by generic alias.
Private folders (`taxonomy.is_private`) are never classified; they are counted in one line. The single opt-in
exception, the ritual-structure folder (`taxonomy.is_ritual_template`), is counted on its own line.
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from .taxonomy import is_private, is_ritual_template

# (subject id, human label, keywords). ORDER = priority for the primary subject (most specific first).
# A keyword matches at a word start in the normalized text (accents stripped, lower case, punctuation -> space).
# Keywords starting with "re:" are raw regular expressions.
SUBJECTS: list[tuple[str, str, list[str]]] = [
    ("enochian/loagaeth", "Enochian: Liber Loagaeth / Gebofal",
     ["loagaeth", "logaeth", "liber loa", "gebofal", "colmeia"]),
    ("enochian/aethyrs", "Enochian: Aethyrs (30 Aires)",
     ["aethyr", "aetir", "aethir", "30 aires", "trinta aires", "visao e a voz", "vision and the voice", "liber 418"]),
    ("enochian/heptarchia", "Enochian: Heptarchia Mystica (Holy Table, Sigillum Dei, planetary kings)",
     ["heptarch", "heptarqu", "mesa santa", "holy table", "sigillum dei", "sigilum dei", "sigillum aemeth",
      "aemeth", "emeth", "enochiana planetaria", "enoquiana planetaria", "enochian planetary", "ensigns of creation"]),
    ("enochian/great_table", "Enochian: Great Table / Watchtowers",
     ["watchtower", "torre de vigia", "torres de vigia", "grande tabua", "grandes tabuas", "grande tabela",
      "grandes tabelas", "great table", "elemental tablet", "tabela enoch", "tabelas enoch", "tabela enoq",
      "book of seniors", "seniores", "anciaos", "grande torre", "re:torre d[aoe] (ar|agua|fogo|terra)",
      "subangul", "subquadr", "kerubi", "querubi", "clavicula tabularum"]),
    ("enochian/calls", "Enochian: the 48 Calls / Keys",
     ["chamadas", "chamada", "calls", "claves", "chaves", "keys", "48 claves", "19 chamadas", "18 chamadas"]),
    ("enochian/general", "Enochian: general (Dee/Kelley, language, system)",
     ["enoch", "enoqu", "enochi", "chanokh", "john dee", "dee e kelley", "kelley", "monas hierogl", "angelmas"]),
    ("goetia", "Goetia / demonology",
     ["goetia", "goecia", "goetic", "goetica", "lemegeton", "daemon", "demon", "pseudomonarchia", "72 espiritos",
      "spirits of solomon"]),
    ("solomonic", "Solomonic magic (Clavicula, Lemegeton books, Notoria, Semiphoras)",
     ["clavicul", "key of solomon", "chave de salomao", "salomon", "salomao", "solomon", "pantaculos", "almadel", "notoria", "paulina",
      "theurgia goetia", "semiphoras", "semiforas", "shem ha", "shemham", "schemham", "sepher raziel", "raziel"]),
    ("grimoires/other", "Other grimoires (Picatrix, Heptameron, Arbatel, Olympic spirits, Abramelin...)",
     ["grimor", "grimoire", "picatrix", "heptameron", "arbatel", "armadel", "olimp", "olymp", "abramelin",
      "abra melin", "grimorium verum", "verum", "honorius", "dragao vermelho", "dragon rouge", "galinha negra",
      "black pullet", "petit albert", "grand grimoire", "pangrimorium", "sete reinos", "cipriano", "sworn book",
      "liber juratus", "oberon", "agrippa", "cyprian", "clavis inferni", "filosofia oculta", "occult philosophy"]),
    ("theurgy/pgm", "Greek Magical Papyri (PGM)",
     ["pgm", "papiros", "papyri", "greek magical", "defixio"]),
    ("theurgy/hekate", "Hekate",
     ["hekat", "hecat", "liminal rites"]),
    ("theurgy/neoplatonic", "Theurgy / Neoplatonism / Chaldean Oracles",
     ["teurg", "theurg", "jamblic", "iamblich", "proclo", "proclus", "neoplat", "plotin", "oraculos caldeus",
      "chaldean", "porfirio", "porphyr"]),
    ("golden_dawn", "Golden Dawn",
     ["golden dawn", "aurora dourada", "regardie", "mathers", "pilar do meio", "pilar meio", "middle pillar",
      "lbrp", "ritual menor do pentagrama", "ritual maior do pentagrama", "rmp", "rgp", "rph", "stella matutina",
      "flying roll"]),
    ("thelema", "Thelema / Crowley",
     ["crowley", "thelem", "liber al", "liber legis", "777", "astrum arg", "aiwass", "abrahadabra",
      "re:liber [0-9ivxlcdm]+", "liber resh", "liber samekh", "liber chanokh", "o t o"]),
    ("left_hand_path", "Left-hand path (Luciferianism, Satanism, Qliphoth)",
     ["lucifer", "satan", "qliph", "qlipot", "kliph", "left hand path", "caminho da mao esquerda", "draconia",
      "tifon", "typhon", "lilith"]),
    ("qabalah", "Qabalah",
     ["cabala", "kabbal", "qabal", "cabal", "sephir", "sefir", "arvore da vida", "tree of life", "zohar",
      "yetzir", "gematria", "pathworking", "genios cabalisticos", "anjos cabalisticos", "72 nomes", "kabbalah",
      "temur", "notarikon", "hebrai", "hebrew", "espada de moises", "sword of moses"]),
    ("alchemy", "Alchemy",
     ["alquim", "alchem", "alchim", "pedra filosofal", "philosopher s stone", "spagyr", "espagir"]),
    ("hermeticism", "Hermeticism / Rosicrucianism",
     ["hermet", "hermes", "trismeg", "kybalion", "caibalion", "corpus herm", "tabua de esmeralda",
      "emerald tablet", "asclepius", "poimandres", "pimander", "rosacruz", "rosa cruz", "rosicruc", "rosacruc",
      "saint germain", "st germain"]),
    ("astrology/vedic", "Astrology: Vedic / Jyotish",
     ["vedic", "vedico", "vedica", "jyotish", "nakshatra", "dasha", "astrologia hindu", "astrologia indiana"]),
    ("astrology/horary", "Astrology: horary",
     ["horari", "horary", "christian astrology", "astrologia crista"]),
    ("astrology/electional", "Astrology: electional",
     ["eletiv", "electional", "eleccional", "eleicao astrolog", "eleicoes astrolog", "astrologia de eleic"]),
    ("astrology/natal", "Astrology: natal",
     ["mapa natal", "carta natal", "natal chart", "astrologia natal", "revolucao solar", "solar return",
      "progressoes", "transitos", "casas astrolog", "aspectos astrolog"]),
    ("astrology/planetary_magic", "Astrology: planetary magic / planetary hours / talismans",
     ["hora planetaria", "horas planetarias", "planetary hour", "feiticaria planetaria", "magia planetaria",
      "planetary magic", "inteligencias planetarias", "talisma", "talisman", "kamea", "quadrados magicos",
      "magic squares", "selos planetarios", "fases da lua", "fases lua", "mansoes lunares", "lunar mansion",
      "planetaria"]),
    ("astrology/general", "Astrology: general",
     ["astrolog", "zodiac", "zodiaco", "signos", "horoscop", "efemerid", "ephemer", "decanos", "decan",
      "planetas", "astrologer", "astro", "sacrobo", "tratado da esfera", "dignidades", "dignities", "regencias", "regencia",
      "lua e suas fases", "influencia da lua", "lua na sua vida", "ciclos lunares"]),
    ("tarot", "Tarot",
     ["tarot", "taro", "arcanos maiores", "arcanos menores", "major arcana", "rider waite", "lenormand",
      "baralho cigano"]),
    ("divination/scrying", "Divination and scrying",
     ["scry", "scying", "videncia", "vidente", "bola de cristal", "espelho negro", "black mirror", "geomanc",
      "runas", "rune", "i ching", "iching", "oraculo", "oracle", "pendul", "adivinh", "divinat", "shew stone"]),
    ("astral_projection", "Astral projection / lucid dreaming",
     ["viagem astral", "projecao astral", "projecao", "astral projection", "desdobr", "sonho lucido",
      "sonhos lucidos", "lucid dream", "fora do corpo", "out of body", "oobe", "corpo astral"]),
    ("psychic_defense", "Psychic defense / protection / exorcism",
     ["defesa psiquica", "psychic defen", "psychic self", "autodefesa", "protecao", "protection", "exorcis",
      "vampir", "ataque psiquico", "limpeza energetica", "descarrego"]),
    ("magnetism", "Magnetism / mesmerism / hypnosis",
     ["magnetis", "mesmer", "hipno", "hypno", "passes magneticos"]),
    ("egregores_servitors", "Egregores / servitors / chaos magic",
     ["egregor", "servidor", "servitor", "servos astrais", "tulpa", "magia do caos", "chaos magic", "caoism"]),
    ("angelic_magic", "Angelic magic (72 angels, archangels, guardian angel)",
     ["anjo", "anjos", "angel", "angelical", "arcanjo", "archangel", "72 anjos"]),
    ("spells_folk_magic", "Spells and folk magic (candles, herbs, baths, prayers, witchcraft)",
     ["feitic", "simpatia", "amarra", "magia popular", "folk magic", "hoodoo", "conjure", "rootwork", "quimband",
      "umband", "pomba gira", "exu", "banho", "banhos", "ervas", "herb", "velas", "vela", "incenso", "bruxar",
      "witch", "wicca", "magia verde", "magia natural", "oracoes", "oracao", "salmos", "psalm", "patua",
      "pontos riscados", "ponto riscado", "aromaterap",
      "feiticaria"]),
    ("ritual_practice", "Ritual practice guides (rites, banishing, consecration, evocation)",
     ["ritual", "rituais", "rito", "ritos", "rite", "rites", "pentagrama", "hexagrama", "consagr", "purific",
      "banimento", "banish", "evoca", "invoca", "evocation", "invocation", "liturg", "cerimon", "ceremon",
      "templo magico", "circulo magico", "magic circle", "sacramento", "altar", "meditac", "meditation",
      "pratica", "practice", "operacao magica", "iniciacao"]),
    ("sigils_scripts", "Sigils, magical alphabets and scripts",
     ["sigil", "sigilo", "cipher", "alfabeto", "alphabet", "scripts", "selos"]),
    ("eastern_traditions", "Eastern traditions (yoga, tattvas, Taoism, Vedanta)",
     ["yoga", "tattwa", "tattva", "tao te", "taoism", "taoismo", "vedanta", "vivekananda", "upanishad", "zen",
      "budis", "buddh", "pranayama"]),
    ("new_thought_mind", "New Thought, mind power and mindfulness",
     ["subconsciente", "subconscious", "lei da atracao", "law of attraction", "neville", "ficar rico",
      "pensamento positivo", "palavras positivas", "despertar da consciencia", "universo autoconsciente",
      "atencao plena", "mindfulness", "peca e sera"]),
    ("scripture_religion", "Scripture and religious texts (Bible, apocrypha, liturgy)",
     ["biblia", "bible", "apocrif", "apocryph", "escrituras", "sidur", "siddur", "tehil", "genesis"]),
    ("philosophy_psychology", "Philosophy, psychology, traditionalism",
     ["guenon", "evola", "schuon", "jung", "psicolog", "psycholog", "filosof", "philosoph", "esoterismo de dante",
      "trivium"]),
    ("general_occultism", "General occultism / magic",
     ["ocult", "occult", "esoter", "magia", "magick", "magic", "mago", "alta magia", "misticism", "mystic",
      "chakra", "chacra", "parapsiq", "espiritismo", "kardec", "espiritos", "spirits", "niveis espirituais"]),
]
LABELS = {sid: label for sid, label, _ in SUBJECTS}
PRIORITY = {sid: i for i, (sid, _, _) in enumerate(SUBJECTS)}
UNCLASSIFIED = "unclassified"

# keywords that only count with Enochian context (else "keys"/"calls"/"chaves" are ordinary words)
NEEDS_ENOCHIAN_CONTEXT = {"enochian/calls"}

# normalized folder-segment fragment -> subjects (folders are named by the owner, so they are a strong signal)
FOLDER_HINTS: list[tuple[str, list[str]]] = [
    ("heptarquia", ["enochian/heptarchia"]),
    ("material de impressao do altar", ["enochian/heptarchia", "ritual_practice"]),
    ("taumarturgia enochiana", ["enochian/general", "ritual_practice"]),
    ("enochian", ["enochian/general"]),
    ("enochiano", ["enochian/general"]),
    ("benjamin rowe", ["enochian/general"]),
    ("astrologia", ["astrology/general"]),
    ("defesa psiquica", ["psychic_defense"]),
    ("egregora", ["egregores_servitors"]),
    ("feiticos", ["spells_folk_magic"]),
    ("grimorios", ["grimoires/other"]),
    ("libri", ["thelema"]),
    ("livros basicos de magia", ["general_occultism"]),
    ("magia salomonica", ["solomonic"]),
    ("ars goetia", ["goetia"]),
    ("magnetismo", ["magnetism"]),
    ("cabala", ["qabalah"]),
    ("goetia", ["goetia"]),
    ("hermetismo", ["hermeticism"]),
    ("luciferianismo", ["left_hand_path"]),
    ("satanismo", ["left_hand_path"]),
    ("estudos da esquerda", ["left_hand_path"]),
    ("scying", ["divination/scrying"]),
    ("viagem astral", ["astral_projection"]),
    ("espiritos olimpos", ["grimoires/other"]),
    ("purifica me", ["ritual_practice"]),
    ("ritual", ["ritual_practice"]),
    ("semiforas", ["solomonic"]),
    ("magia angelical e planetaria", ["angelic_magic", "astrology/planetary_magic"]),
    ("magia angelical", ["angelic_magic"]),
    ("feiticaria planetaria", ["astrology/planetary_magic"]),
    ("magia elemental", ["ritual_practice"]),
    ("desenvolvimento parapsiquico", ["general_occultism"]),
    ("ocultismo", ["general_occultism"]),
]

# inventory categories (text-derived) -> subjects; fallback only
CATEGORY_MAP = {
    "ENOCHIANO": "enochian/general", "ENOCHIANO/JOHN_DEE": "enochian/general",
    "ENOCHIANO/EDWARD_KELLEY": "enochian/general", "ENOCHIANO/LIBER_LOAGAETH": "enochian/loagaeth",
    "ENOCHIANO/AETHYRS": "enochian/aethyrs", "ENOCHIANO/GREAT_TABLE": "enochian/great_table",
    "ENOCHIANO/HEPTARCHIA": "enochian/heptarchia", "ENOCHIANO/ENOCHIAN_CALLS": "enochian/calls",
    "OCULTISMO/HERMETISMO": "hermeticism", "OCULTISMO/ALQUIMIA": "alchemy", "OCULTISMO/TEURGIA": "theurgy/neoplatonic",
    "OCULTISMO/GOETIA": "goetia", "OCULTISMO/CABALA": "qabalah", "OCULTISMO/GOLDEN_DAWN": "golden_dawn",
    "OCULTISMO/GRIMORIOS": "grimoires/other", "OCULTISMO/HEKATE": "theurgy/hekate", "OCULTISMO/THELEMA": "thelema",
    "OCULTISMO/MAGIA_CERIMONIAL": "ritual_practice", "OCULTISMO/TRADICIONALISMO": "philosophy_psychology",
    "OCULTISMO/ASTROLOGIA": "astrology/general", "OCULTISMO/PROJECAO_ASTRAL": "astral_projection",
    "OCULTISMO/SIGILOS_ALFABETOS": "sigils_scripts", "HISTORIA/FILOSOFIA": "philosophy_psychology",
}

# roles (independent of subject)
COURSE_KW = ["curso", "course", "aula", "modulo", "apostila", "material de apoio", "mentoria", "lesson", "licao",
             "licoes", "workshop", "webinar", "material do curso", "module"]
COURSE_FOLDERS = ["cursos dalton", "curso enochian", "mentoria", "enochiano com br", "curso iniciacao"]
PRACTICE_KW = ["ritual", "rituais", "rito", "rite", "consagr", "purific", "banimento", "banish", "evoca", "invoca",
               "liturg", "cerimon", "ceremon", "pentagrama", "hexagrama", "pilar", "pratica", "practice", "operacao",
               "sacramento", "templo", "circulo", "protocolo", "guia", "guide", "manual", "passo a passo"]

# generic, non-identifying aliases for top folders shown in the public map
FOLDER_ALIASES: list[tuple[str, str]] = [
    ("cursos/nao organizados", "unsorted folder"),
    ("cursos/livros", "books folder"),
    ("cursos/cursos dalton/magia angelical", "angelic & planetary magic course folder"),
    ("cursos/cursos dalton", "ceremonial magic course folder (other)"),
    ("cursos/enochiano", "Enochian folder"),
    ("cursos/benjamin rowe", "Enochian folder"),
    ("cursos/astrologia", "astrology folder"),
    ("cursos/util", "practice utilities folder"),
    ("cursos/ocultismo", "occultism folder"),
    ("cursos/magia salomonica", "Solomonic folder"),
    ("cursos/feiticos", "spells folder"),
    ("cursos/viagem astral", "astral projection folder"),
    ("cursos/libri", "Thelema folder"),
    ("cursos/", "other topical folders"),
    ("", "collection root"),
]


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    return " " + re.sub(r"[^a-z0-9]+", " ", s).strip() + " "


_COMPILED: dict[str, re.Pattern] = {}


def _pat(kw: str) -> re.Pattern:
    p = _COMPILED.get(kw)
    if p is None:
        body = kw[3:] if kw.startswith("re:") else re.escape(norm(kw).strip())
        p = _COMPILED[kw] = re.compile(r"(?<![a-z0-9])" + body)
    return p


def _hits(hay: str, kws: list[str]) -> bool:
    return any(_pat(k).search(hay) for k in kws)


def match_text(text: str) -> list[str]:
    """Subjects whose keywords occur in `text` (a name or path), in priority order."""
    hay = norm(text)
    out = [sid for sid, _, kws in SUBJECTS if _hits(hay, kws)]
    return out


def folder_subjects(folders: str) -> list[str]:
    f = norm(folders)
    out: list[str] = []
    for frag, subs in FOLDER_HINTS:
        if f" {frag} " in f:
            out += [s for s in subs if s not in out]
    return out


def classify_doc(rel_path: str, categories: list[str] | None = None) -> dict:
    """-> {subjects, primary, source, roles}. Multi-label; `primary` is the most specific subject from the
    strongest signal available (name > folder > text-derived categories)."""
    rel = rel_path.replace("\\", "/")
    folders, _, name = rel.rpartition("/")
    by_name = match_text(Path(name).stem)
    by_folder = folder_subjects(folders)
    by_text = []
    for c in categories or []:
        s = CATEGORY_MAP.get(c)
        if s and s not in by_text:
            by_text.append(s)
    enoch_ctx = any(s.startswith("enochian/") and s not in NEEDS_ENOCHIAN_CONTEXT for s in by_name + by_folder)
    if not enoch_ctx:
        by_name = [s for s in by_name if s not in NEEDS_ENOCHIAN_CONTEXT]
    # the generic "enochian/general" is implied by any specific Enochian subject
    if any(s.startswith("enochian/") for s in by_name) and "enochian/general" not in by_name:
        by_name.append("enochian/general")
    if by_name:
        source, primary_pool = "name", by_name
    elif by_folder:
        source, primary_pool = "folder", by_folder
    elif by_text:
        source, primary_pool = "text", by_text
    else:
        source, primary_pool = "none", []
    # weak generic labels from the name do not beat a specific folder subject
    weak = {"general_occultism", "ritual_practice", "sigils_scripts", "enochian/general"}
    if source == "name" and all(s in weak for s in by_name):
        specific_folder = [s for s in by_folder if s not in weak]
        if specific_folder:
            primary_pool = specific_folder + by_name
            source = "name+folder"
    subjects = sorted(set(by_name + by_folder + (by_text if source in ("text", "none") else [])),
                      key=lambda s: PRIORITY.get(s, 999))
    primary = min(primary_pool, key=lambda s: PRIORITY.get(s, 999)) if primary_pool else UNCLASSIFIED
    hay_name, hay_folders = norm(name), norm(folders)
    roles = []
    if _hits(hay_name, COURSE_KW) or any(f" {c} " in hay_folders for c in COURSE_FOLDERS):
        roles.append("course")
    if _hits(hay_name, PRACTICE_KW) or " util " in hay_folders or " ritual " in hay_folders:
        roles.append("practice_guide")
    return {"subjects": subjects or [UNCLASSIFIED], "primary": primary, "source": source, "roles": roles}


RITUAL_SOURCE_SUBJECTS = {"enochian/heptarchia", "enochian/great_table", "enochian/calls", "enochian/aethyrs",
                          "enochian/loagaeth", "enochian/general", "goetia", "solomonic", "grimoires/other",
                          "theurgy/pgm", "theurgy/hekate", "theurgy/neoplatonic", "golden_dawn", "thelema",
                          "angelic_magic", "astrology/planetary_magic", "ritual_practice", "psychic_defense",
                          "egregores_servitors", "left_hand_path", "spells_folk_magic", "qabalah"}


def is_ritual_source(rec: dict) -> bool:
    """Candidate source for ritual_v1: a practice guide/course or an evocation text in a ritual tradition."""
    subj = set(rec["subjects"])
    if not subj & RITUAL_SOURCE_SUBJECTS:
        return False
    return bool({"practice_guide", "course"} & set(rec["roles"])) or rec["primary"] in {
        "goetia", "solomonic", "grimoires/other", "enochian/heptarchia", "enochian/great_table", "enochian/calls",
        "golden_dawn", "theurgy/pgm"}


def folder_alias(rel_path: str) -> str:
    f = norm(rel_path.rpartition("/")[0]).strip().replace(" ", "/")
    # rebuild with real separators for prefix matching
    segs = [norm(s).strip() for s in rel_path.replace("\\", "/").split("/")[:-1]]
    f = "/".join(segs)
    for prefix, alias in FOLDER_ALIASES:
        if prefix == "" and f == "":
            return alias
        if prefix and (f == prefix.rstrip("/") or f.startswith(prefix.rstrip("/") + "/") or
                       (prefix.endswith("/") and f.startswith(prefix))):
            return alias
    return "other topical folders" if f else "collection root"


def build(catalog: Path) -> tuple[list[dict], dict]:
    entries = [json.loads(l) for l in catalog.open(encoding="utf-8") if l.strip()]
    docs = [e for e in entries if e.get("kind") == "document"]
    images = [e for e in entries if e.get("kind") == "image"]
    seen: dict[str, dict] = {}
    recs: list[dict] = []
    stats = Counter()
    for e in sorted(docs, key=lambda e: (is_private(e["rel_path"]), e["rel_path"].count("/"), e["rel_path"])):
        key = e.get("sha256") or e["rel_path"]
        if key in seen:
            seen[key]["duplicate_paths"].append(e["rel_path"])
            stats["duplicate_copies"] += 1
            continue
        rel = e["rel_path"]
        rec = {"rel_path": rel, "sha256": e.get("sha256"), "ext": e.get("ext"), "pages": e.get("pages") or 0,
               "language": e.get("language"), "duplicate_paths": []}
        if is_ritual_template(rel):
            rec.update({"private": True, "ritual_template_optin": True, "subjects": ["ritual_template_private"],
                        "primary": "ritual_template_private", "source": "folder", "roles": ["practice_guide"]})
        elif is_private(rel) or e.get("private"):
            rec.update({"private": True, "ritual_template_optin": False, "subjects": [], "primary": "private_excluded",
                        "source": "folder", "roles": []})
        else:
            rec.update({"private": False, "ritual_template_optin": False, **classify_doc(rel, e.get("categories"))})
        rec["folder_alias"] = folder_alias(rel)
        rec["ritual_source"] = (not rec["private"]) and is_ritual_source(rec)
        rec["review_status"] = "pending"
        seen[key] = rec
        recs.append(rec)
    stats["images"] = len(images)
    stats["images_private"] = sum(1 for e in images if is_private(e["rel_path"]) and not is_ritual_template(e["rel_path"]))
    stats["images_ritual_template"] = sum(1 for e in images if is_ritual_template(e["rel_path"]))
    return recs, dict(stats)


def _table(rows: list[tuple], header: tuple) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" if i == 0 else "---:" for i in range(len(header))) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def render_map(recs: list[dict], stats: dict) -> str:
    pub = [r for r in recs if not r["private"]]
    priv = [r for r in recs if r["private"] and not r["ritual_template_optin"]]
    tmpl = [r for r in recs if r["ritual_template_optin"]]
    prim_docs, prim_pages, any_docs, any_pages = Counter(), Counter(), Counter(), Counter()
    for r in pub:
        prim_docs[r["primary"]] += 1
        prim_pages[r["primary"]] += r["pages"]
        for s in r["subjects"]:
            any_docs[s] += 1
            any_pages[s] += r["pages"]
    order = [sid for sid, _, _ in SUBJECTS] + [UNCLASSIFIED]
    L = ["# Subject map of the owner's collection (counts only)", "",
         "Generated by `python -m arcana.subjects` from the inventory catalog (file and folder names + the",
         "inventory's text-derived categories; no OCR or model was run). **No file names or person names here**: the",
         "per-document catalog (`data/catalog/subjects.jsonl`) is private and gitignored. Labels are automatic",
         "proposals (`review_status=pending`).", "",
         "## Totals", "",
         f"- Unique documents (deduplicated by content hash): **{len(recs)}** "
         f"({stats.get('duplicate_copies', 0)} duplicate copies linked, not counted)",
         f"- Classified (non-private): **{len(pub)}** documents, **{sum(r['pages'] for r in pub):,}** PDF pages",
         f"- Private personal readings (excluded everywhere, not classified): **{len(priv)}** documents",
         f"- Private ritual-structure references (opt-in only, see `docs/RITUAL_TEMPLATES.md`): **{len(tmpl)}** "
         f"documents + {stats.get('images_ritual_template', 0)} images",
         f"- Images (not classified here): {stats.get('images', 0)} "
         f"(of which {stats.get('images_private', 0)} private)",
         "- Pages = PDF page count; non-PDF documents (md, txt, docx...) count 0 pages.", "",
         "## Documents by subject", "",
         "`primary` = one subject per document (the most specific one from the strongest signal); `any label` =",
         "documents carrying the subject among their labels (multi-label, so columns do not sum to the total).", ""]
    rows = []
    for sid in order:
        if not any_docs[sid] and not prim_docs[sid]:
            continue
        rows.append((LABELS.get(sid, "Unclassified"), f"`{sid}`", prim_docs[sid], f"{prim_pages[sid]:,}",
                     any_docs[sid], f"{any_pages[sid]:,}"))
    L += _table(rows, ("Subject", "id", "Docs (primary)", "Pages (primary)", "Docs (any label)", "Pages (any label)"))
    # family roll-up
    fam_docs, fam_pages = Counter(), Counter()
    for r in pub:
        fam = r["primary"].split("/")[0]
        fam_docs[fam] += 1
        fam_pages[fam] += r["pages"]
    L += ["", "### By family (primary)", ""]
    L += _table([(f, fam_docs[f], f"{fam_pages[f]:,}") for f, _ in fam_docs.most_common()],
                ("Family", "Docs", "Pages"))
    # signal used
    src = Counter(r["source"] for r in pub)
    L += ["", "### Signal used for the primary subject", ""]
    L += _table([(k, v) for k, v in src.most_common()], ("Signal", "Docs"))
    # astrology location
    astro = [r for r in pub if any(s.startswith("astrology/") for s in r["subjects"])]
    loc_docs, loc_pages = Counter(), Counter()
    for r in astro:
        loc_docs[r["folder_alias"]] += 1
        loc_pages[r["folder_alias"]] += r["pages"]
    astro_primary = [r for r in pub if r["primary"].startswith("astrology/")]
    astro_folder = [r for r in pub if r["folder_alias"] == "astrology folder"]
    L += ["", "## Where the astrology material is", "",
          f"- Documents with any astrology label: **{len(astro)}** ({sum(r['pages'] for r in astro):,} pages); "
          f"with astrology as primary subject: **{len(astro_primary)}** "
          f"({sum(r['pages'] for r in astro_primary):,} pages).",
          f"- The folder named for astrology holds only **{len(astro_folder)}** documents "
          f"({sum(r['pages'] for r in astro_folder):,} pages). The rest is spread across the folders below:", ""]
    L += _table([(k, loc_docs[k], f"{loc_pages[k]:,}") for k, _ in loc_docs.most_common()],
                ("Folder (generic alias)", "Astrology docs", "Pages"))
    sub = Counter(s for r in astro for s in r["subjects"] if s.startswith("astrology/"))
    L += ["", "Astrology sub-topics (any label):", ""]
    L += _table([(LABELS[s], v) for s, v in sub.most_common()], ("Sub-topic", "Docs"))
    L += ["", "Note: much of the planetary-magic material sits inside the angelic/planetary magic course folder and",
          "the unsorted folder; natal/horary/electional/Vedic *textbooks* are few. Real people's chart readings exist",
          "but are private and excluded (not counted above)."]
    # ritual sources
    rs = [r for r in pub if r["ritual_source"]]
    rs_docs, rs_pages = Counter(), Counter()
    for r in rs:
        rs_docs[r["primary"]] += 1
        rs_pages[r["primary"]] += r["pages"]
    roles = Counter(role for r in pub for role in r["roles"])
    L += ["", "## Ritual sources for `ritual_v1`", "",
          f"Candidate ritual sources (practice guides, course material and evocation texts in a ritual tradition): "
          f"**{len(rs)}** documents, **{sum(r['pages'] for r in rs):,}** pages. "
          f"Roles over all classified docs: {roles.get('practice_guide', 0)} practice guides, "
          f"{roles.get('course', 0)} course documents.", ""]
    L += _table([(LABELS.get(s, s), f"`{s}`", rs_docs[s], f"{rs_pages[s]:,}") for s in order if rs_docs[s]],
                ("Subject (primary)", "id", "Docs", "Pages"))
    ev = [r for r in rs if r["primary"] in ("goetia", "solomonic") or r["primary"].startswith("enochian/")]
    L += ["", f"Evocation-focused subset (Goetia, Solomonic, Enochian): **{len(ev)}** documents "
              f"({sum(r['pages'] for r in ev):,} pages); of these "
              f"{sum(1 for r in ev if 'practice_guide' in r['roles'])} are practice guides/rites and "
              f"{sum(1 for r in ev if 'course' in r['roles'])} are course material.",
          f"Plus {len(tmpl)} private ritual-structure references used only as anonymized templates "
          "(`docs/RITUAL_TEMPLATES.md`)."]
    # unclassified
    unc = [r for r in pub if r["primary"] == UNCLASSIFIED]
    ext = Counter(r["ext"] for r in unc)
    L += ["", "## Not classified", "",
          f"**{len(unc)}** documents ({sum(r['pages'] for r in unc):,} pages) matched no rule by name, folder or "
          "text sample. By type: " + ", ".join(f"{k} {v}" for k, v in ext.most_common()) + ".",
          "Typical causes: generic or numbered file names (scans, `aula 3`, hashes), non-esoteric utility files,",
          "and documents whose text sample was empty (needs OCR). They need the extracted text on Drive (Colab) or a",
          "manual label; the private catalog lists them with `primary=unclassified`."]
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--catalog", default="data/inventory/catalog.jsonl")
    ap.add_argument("--out", default="data/catalog/subjects.jsonl")
    ap.add_argument("--map", default="docs/SUBJECT_MAP.md")
    a = ap.parse_args(argv)
    recs, stats = build(Path(a.catalog))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    Path(a.map).write_text(render_map(recs, stats), encoding="utf-8")
    print(f"{len(recs)} unique docs -> {out}; map -> {a.map}")


if __name__ == "__main__":
    main()
