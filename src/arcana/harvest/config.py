"""Static configuration: seed topics, lexicon, identity, limits. No secrets, no personal data."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# Generic identity: project name + public repo URL (Wikimedia etiquette asks for a contact URL).
USER_AGENT = "ArcanaResearchHarvester/0.1 (+https://github.com/murilonerdx/arcana-foundation-model)"

def find_rclone() -> str:
    """$RCLONE, else rclone on PATH, else a WinGet install under %LOCALAPPDATA% (no hardcoded user paths)."""
    import glob
    import shutil
    if os.environ.get("RCLONE"):
        return os.environ["RCLONE"]
    if shutil.which("rclone"):
        return shutil.which("rclone")
    pat = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "WinGet", "Packages", "Rclone.Rclone*",
                       "rclone-*", "rclone.exe")
    hits = sorted(glob.glob(pat))
    return hits[-1] if hits else "rclone"
REMOTE_DIR = "astaron:ASTARON_RAW/02_WEB_HARVEST"

# (topic, search query, priority) — lower priority value = picked first.
SEED_TOPICS: list[tuple[str, str, int]] = [
    ("Hermeticism", "Hermeticism Hermes Trismegistus", 10),
    ("Corpus Hermeticum", "Corpus Hermeticum Poimandres", 10),
    ("Alchemy", "alchemy history philosophers stone", 10),
    ("Theurgy", "theurgy Iamblichus", 10),
    ("Neoplatonism", "Neoplatonism Plotinus Proclus", 10),
    ("Ceremonial magic", "ceremonial magic", 10),
    ("Grimoire", "grimoire", 10),
    ("Ars Goetia", "Ars Goetia Lemegeton", 10),
    ("Key of Solomon", "Key of Solomon Clavicula Salomonis", 10),
    ("Hermetic Qabalah", "Hermetic Qabalah tree of life sephiroth", 10),
    ("Kabbalah", "Kabbalah sefirot", 15),
    ("Hermetic Order of the Golden Dawn", "Hermetic Order of the Golden Dawn", 10),
    ("Thelema", "Thelema Aleister Crowley", 10),
    ("Enochian magic", "Enochian magic", 5),
    ("John Dee", "John Dee", 5),
    ("Edward Kelley", "Edward Kelley", 5),
    ("Liber Loagaeth", "Liber Loagaeth", 5),
    ("Enochian Aethyrs", "Enochian Aethyrs thirty aethyrs", 5),
    ("Enochian Calls", "Enochian calls keys", 5),
    ("Heptarchia Mystica", "Heptarchia Mystica", 5),
    ("Enochian language", "Enochian language angelic", 5),
    ("Hecate", "Hecate goddess", 10),
    ("Sigil", "sigil magic", 10),
    ("Folk magic", "folk magic cunning folk", 15),
    ("Western esotericism", "Western esotericism history", 10),
    ("Picatrix", "Picatrix", 10),
    ("Heptameron", "Heptameron Peter of Abano", 10),
    ("Arbatel", "Arbatel de magia veterum", 10),
    ("Three Books of Occult Philosophy", "Agrippa occult philosophy", 10),
    ("Rosicrucianism", "Rosicrucianism", 15),
]

# Esoteric lexicon (folded, lowercase stems). Used for relevance and topic expansion.
LEXICON = [
    "hermet", "trismeg", "alchem", "philosopher's stone", "theurg", "neoplaton", "plotin", "proclus", "iamblich",
    "magic", "magick", "magus", "occult", "esoter", "grimoire", "goetia", "lemegeton", "solomon", "demon", "daemon",
    "spirit", "angel", "invocation", "evocation", "conjur", "qabal", "kabbal", "cabal", "sephir", "sefir",
    "golden dawn", "thelema", "crowley", "enoch", "john dee", "kelley", "aethyr", "loagaeth", "heptarch",
    "watchtower", "hecat", "hekat", "sigil", "talisman", "amulet", "spell", "charm", "ritual", "mystic",
    "gnostic", "rosicruc", "astrolog", "divination", "tarot", "picatrix", "agrippa", "paracelsus", "ficino",
    "pentacle", "pentagram", "seal", "incantation", "necromancy", "witch", "cunning", "folk magic", "mercury",
]

# Spam / commercial / scam signals (folded). Love-spell scams are common on this topic.
SPAM_PATTERNS = [
    "add to cart", "buy now", "free shipping", "checkout", "coupon", "discount code", "casino", "viagra",
    "lost love", "love spell caster", "spell caster", "bring back your ex", "whatsapp", "call or whatsapp",
    "money spell that works", "lottery spell", "powerful spells", "instant results", "guaranteed results",
    "order now", "% off", "subscribe now", "limited offer", "crypto", "bitcoin",
]
BLOCK_SIGNALS = ["captcha", "cf-challenge", "verify you are human", "are you a robot", "access denied",
                 "please enable javascript and cookies", "sign in to continue", "log in to continue",
                 "subscribe to read", "members only"]


@dataclass
class Limits:
    max_pages: int = 20            # accepted pages per run
    max_fetches: int = 400         # HTTP requests per run (all hosts)
    max_seconds: int = 3600        # wall clock per run
    per_topic_candidates: int = 8  # candidate URLs per topic per source
    min_delay_s: float = 3.0       # per-host politeness delay (robots crawl-delay wins if larger)
    max_bytes: int = 12_000_000    # per response
    max_text_chars: int = 1_500_000  # skip larger texts (whole multi-volume books)
    min_text_chars: int = 1500
    min_quality: float = 0.5
    min_relevance: float = 0.35
    min_lexicon_per_1k: float = 2.0  # esoteric lexicon hits per 1000 words
    min_lexicon_distinct: int = 4  # distinct esoteric stems (beyond the topic's own words) in the text
    near_dup_threshold: float = 0.8
    max_expansions_per_page: int = 4
    max_topic_depth: int = 2
    dataset_min_docs: int = 50        # new train-eligible docs needed to cut web_vN ...
    dataset_min_chars: int = 2_000_000  # ... or this many new chars (~500k tokens)


@dataclass
class Paths:
    root: Path = field(default_factory=lambda: Path(os.environ.get("ARCANA_HARVEST_DIR", "data/harvest")))
    corpus_catalog: Path = field(default_factory=lambda: Path(os.environ.get(
        "ARCANA_CORPUS_CATALOG", "data/inventory/catalog.jsonl")))
    datasets: Path = field(default_factory=lambda: Path(os.environ.get("ARCANA_DATASETS_DIR", "data/datasets")))

    @property
    def state(self) -> Path:
        return self.root / "state.sqlite"

    @property
    def pdf(self) -> Path:
        return self.root / "pdf"

    @property
    def text(self) -> Path:
        return self.root / "text"

    @property
    def catalog(self) -> Path:
        return self.root / "catalog.jsonl"

    @property
    def rag_queue(self) -> Path:
        return self.root / "rag_queue.jsonl"

    @property
    def ready_flag(self) -> Path:
        return self.root / "READY_FOR_TRAINING.json"

    @property
    def log(self) -> Path:
        return self.root / "harvest_log.jsonl"

    def ensure(self) -> "Paths":
        for p in (self.root, self.pdf, self.text):
            p.mkdir(parents=True, exist_ok=True)
        return self
