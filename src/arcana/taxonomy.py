"""Rule-based thematic classification (multi-label). Auto labels are proposals: review_status=pending."""
from __future__ import annotations

import unicodedata

# category path -> keywords searched in normalized path + title (+ optional text sample)
RULES: dict[str, list[str]] = {
    "ENOCHIANO": ["enoch", "enoqu", "enochi", "enoqui"],
    "ENOCHIANO/JOHN_DEE": ["john dee", " dee ", "dee_", "monas", "monade"],
    "ENOCHIANO/EDWARD_KELLEY": ["kelley", "kelly"],
    "ENOCHIANO/LIBER_LOAGAETH": ["loagaeth", "logaeth", "liber loa"],
    "ENOCHIANO/AETHYRS": ["aethyr", "aetir", "aethir", "etir"],
    "ENOCHIANO/GREAT_TABLE": ["watchtower", "torre de vigia", "torres de vigia", "grande tab", "grandes tab", "great table", "elemental tablet", "tabela"],
    "ENOCHIANO/HEPTARCHIA": ["heptarch", "heptarqu", "heptarchia"],
    "ENOCHIANO/ENOCHIAN_CALLS": ["chamadas", "calls", "claves", "keys", "chaves"],
    "OCULTISMO/HERMETISMO": ["hermet", "hermes", "trismeg", "kybalion", "caibalion", "corpus herm"],
    "OCULTISMO/ALQUIMIA": ["alquim", "alchem", "alchim"],
    "OCULTISMO/TEURGIA": ["teurg", "theurg", "jamblic", "iamblich", "proclo", "proclus", "neoplat", "plotin"],
    "OCULTISMO/GOETIA": ["goetia", "goecia", "lemegeton", "daemon", "demon"],
    "OCULTISMO/CABALA": ["cabala", "kabbal", "qabal", "cabal", "sephir", "sefir", "arvore da vida", "tree of life"],
    "OCULTISMO/GOLDEN_DAWN": ["golden dawn", "aurora dourada", "regardie", "mathers"],
    "OCULTISMO/GRIMORIOS": ["grimor", "grimoire", "clavicul", "salomon", "solomon", "armadel", "picatrix", "heptameron", "arbatel", "olimp", "olymp"],
    "OCULTISMO/HEKATE": ["hekat", "hecat"],
    "OCULTISMO/THELEMA": ["crowley", "thelema", "liber "],
    "OCULTISMO/MAGIA_CERIMONIAL": ["magia ritual", "ritual magic", "alta magia", "high magic", "cerimon", "ceremon", "ritual"],
    "OCULTISMO/TRADICIONALISMO": ["guenon", "guénon", "evola", "schuon"],
    "OCULTISMO/ASTROLOGIA": ["astrolog", "mapa astral", "mapa natal", "vedic", "vedico"],
    "OCULTISMO/PROJECAO_ASTRAL": ["viagem astral", "projecao", "astral projection"],
    "OCULTISMO/SIGILOS_ALFABETOS": ["sigil", "sigilo", "cipher", "alfabeto", "alphabet", "script"],
    "HISTORIA/FILOSOFIA": ["filosof", "philosoph", "jung", "psicolog"],
    "HISTORIA/MANUSCRITOS": ["manuscr", "sloane", "cotton", "codex"],
    "CIENCIA/LINGUISTICA": ["linguist", "language", "lingua", "dictionary", "dicionario", "lexicon"],
}

# paths/keywords that indicate personal documents of real people: never train / never publish
PRIVATE_HINTS = ["mapa astral", "mapa natal", "meu mapa", "mapa vedico", "caminho (completo)", "programa de pratica"]
# folders holding personal readings of real people: private at ANY depth (the corpus has them under
# "Cursos/Astral/<person>/"; a top-level-only check missed 29 files). "Viagem Astral" is books, not private.
PRIVATE_DIRS = {"astral"}


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return " " + s.lower().replace("\\", "/") + " "


# The ONE sub-folder of a private folder the owner allowed (2026-12-25) as ritual-STRUCTURE reference
# ("Astral/Rituais"), on the condition that no person's name is kept. It stays private by default: it is only
# usable when a caller opts in explicitly (`allow_ritual_templates=True` / CLI `--allow-ritual-templates`), and
# then only as anonymized templates (arcana.ritual_templates), never in git or in any public dataset.
RITUAL_TEMPLATE_DIR = ("astral", "rituais")


def _dirs(rel_path: str) -> list[str]:
    return [part.strip() for part in _norm(rel_path).strip().split("/")[:-1]]


def is_ritual_template(rel_path: str) -> bool:
    """True for files under an `Astral/Rituais/` folder (any depth, sub-folders included)."""
    d = _dirs(rel_path)
    a, b = RITUAL_TEMPLATE_DIR
    return any(d[i] == a and d[i + 1] == b for i in range(len(d) - 1))


def is_private(rel_path: str, allow_ritual_templates: bool = False) -> bool:
    """Personal documents of real people. Default: everything under any `Astral/` folder is private.
    With allow_ritual_templates=True the `Astral/Rituais/` folder is NOT private (a file there whose name looks
    like a personal reading, e.g. 'mapa natal', still is)."""
    p = _norm(rel_path)
    if not (allow_ritual_templates and is_ritual_template(rel_path)):
        if any(part in PRIVATE_DIRS for part in _dirs(rel_path)):
            return True
    return any(_norm(h).strip() in p for h in PRIVATE_HINTS)


def excluded(rel_path: str, catalog_private: bool = False, allow_ritual_templates: bool = False) -> bool:
    """Single gate for every consumer (extract, datasets, rag, sftgen). The catalog keeps `private=True` for the
    ritual-template folder; only an explicit opt-in lifts it, and only for that folder."""
    if allow_ritual_templates and is_ritual_template(rel_path):
        return is_private(rel_path, allow_ritual_templates=True)
    return bool(catalog_private) or is_private(rel_path)


def classify(rel_path: str, text_sample: str = "") -> list[str]:
    hay = _norm(rel_path) + _norm(text_sample[:3000])
    cats = [cat for cat, kws in RULES.items() if any(_norm(k).strip() in hay for k in kws)]
    # Enochian subcategories imply parent
    ambiguous = {"ENOCHIANO/ENOCHIAN_CALLS", "ENOCHIANO/GREAT_TABLE"}
    if "ENOCHIANO" not in cats:
        # 'chamadas'/'calls'/'tabela' are ambiguous without enochian context -> drop them
        cats = [c for c in cats if c not in ambiguous]
        if any(c.startswith("ENOCHIANO/") for c in cats):
            cats.insert(0, "ENOCHIANO")
    return cats or ["NAO_CLASSIFICADO"]

