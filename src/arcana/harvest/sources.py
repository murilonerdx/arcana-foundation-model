"""Search agent: pluggable, free, no-key source adapters.

Each adapter implements
    search(topic, query, fetcher, n) -> list[Candidate]   (find candidate URLs for a topic)
    fetch(candidate, fetcher)        -> Document          (retrieve clean text + metadata for validation)

Sources (all free, no API key, robots.txt checked by PoliteFetcher on every request):
    wikipedia / wikisource  — search: api.wikimedia.org core REST (robots: no rules); content: /wiki/<title>
                              HTML pages (allowed by robots). NOTE: <lang>.wikipedia.org/w/api.php is
                              Disallowed for generic agents in robots.txt, so it is NOT used.
    archive                 — archive.org advancedsearch (texts, public-domain license or pre-cutoff year),
                              full text from the item's *_djvu.txt; lending-library collections excluded.
    gutenberg               — official pg_catalog.csv (cached 7 days) searched locally, text from
                              gutenberg.org/cache/epub (robots allowed; /ebooks/search is Disallowed -> unused).
    site indexes            — sacred-texts.com, esotericarchives.com, hermetic.com: curated index pages,
                              links filtered by topic words. hermetic.com currently answers robots.txt
                              with 403, which we treat as "disallow all" -> it yields nothing.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from urllib.parse import quote, urljoin, urlsplit, urlunsplit, parse_qsl, urlencode

import os
from pathlib import Path

from bs4 import BeautifulSoup

from ..rag import fold
from .http import PoliteFetcher

DROP_TAGS = ["script", "style", "noscript", "nav", "header", "footer", "aside", "form", "iframe", "svg", "button"]
WIKI_DROP = [".reference", ".mw-editsection", ".navbox", ".vertical-navbox", ".metadata", ".ambox", ".hatnote",
             "#toc", ".toc", ".reflist", ".mw-references-wrap", ".references", ".sistersitebox", ".noprint",
             ".catlinks", ".printfooter", ".shortdescription", ".mw-jump-link", ".infobox"]
BLOCK_TAGS = ["p", "div", "h1", "h2", "h3", "h4", "h5", "h6", "li", "blockquote", "pre", "dd", "dt", "tr",
              "table", "section", "figure", "figcaption", "center", "hr"]
STOP = set("the and of in on for with from into about history what that this other magic von van der des "
           "les los las del".split())


@dataclass
class Candidate:
    url: str
    title: str | None
    source: str
    meta: dict = field(default_factory=dict)


@dataclass
class Document:
    url: str                    # canonical page URL (provenance)
    title: str
    source: str
    text: str
    kind: str = "html"          # html | text  (decides PDF method)
    render_url: str | None = None  # URL to print to PDF (html kind)
    license_hint: str | None = None
    license_basis: str | None = None
    author: str | None = None
    year: str | None = None
    links: list[str] = field(default_factory=list)        # concept titles (topic expansion)
    child_links: list[str] = field(default_factory=list)  # same-site links (TOC pages)
    link_density: float = 0.0
    raw_html_signals: str = ""  # small lowercase snippet for block/login-wall detection
    raw_pdf: bytes | None = None  # original PDF bytes when the source itself is a PDF (archived as-is)
    is_toc: bool = False          # landing/index page: children are queued instead of saving it
    meta: dict = field(default_factory=dict)


def canonical_url(url: str) -> str:
    p = urlsplit(url.strip())
    host = p.netloc.lower().replace(".m.wikipedia.org", ".wikipedia.org")
    if host.endswith(":80") or host.endswith(":443"):
        host = host.rsplit(":", 1)[0]
    q = [(k, v) for k, v in parse_qsl(p.query, keep_blank_values=True)
         if not k.lower().startswith(("utm_", "fbclid", "gclid", "ref", "mc_"))]
    path = re.sub(r"/{2,}", "/", p.path or "/")
    if path != "/" and path.endswith("/"):
        path = path[:-1]
    scheme = "https" if p.scheme in ("http", "https") else p.scheme
    return urlunsplit((scheme, host, path, urlencode(sorted(q)), ""))


def topic_words(*parts: str, min_len: int = 3) -> list[str]:
    ws = []
    for part in parts:
        for w in re.findall(r"[^\W\d_]+", fold(part or "")):
            if len(w) >= min_len and w not in STOP and w not in ws:
                ws.append(w)
    return ws


def html_to_text(html: str, selectors: list[str] | None = None, drop: list[str] | None = None,
                 base_url: str = "") -> tuple[str, list[tuple[str, str]], float, str]:
    """Return (text, [(href, anchor)], link_density, signal_snippet)."""
    soup = BeautifulSoup(html, "lxml")
    signals = fold(" ".join(filter(None, [soup.title.get_text(" ") if soup.title else "",
                                          " ".join(i.get("type", "") for i in soup.find_all("input"))])))[:500]
    for t in soup(DROP_TAGS):
        t.decompose()
    for sel in drop or []:
        for t in soup.select(sel):
            t.decompose()
    root = None
    for sel in (selectors or []) + ["main", "article", "[role=main]", "#content", "#main"]:
        root = soup.select_one(sel)
        if root:
            break
    root = root or soup.body or soup
    links = []
    for a in root.find_all("a", href=True):
        links.append((urljoin(base_url, a["href"]), a.get_text(" ", strip=True)))
    # inline tags join with no separator; block tags end a paragraph (keeps "of John Dee and" on one line)
    from bs4 import NavigableString
    for node in root.find_all(string=True):
        if isinstance(node, NavigableString) and not node.find_parent("pre") and ("\n" in node or "\t" in node):
            node.replace_with(re.sub(r"\s+", " ", str(node)))
    for br in root.find_all("br"):
        br.replace_with("\n")
    for b in root.find_all(BLOCK_TAGS):
        b.insert_before("\n\n")
        b.append("\n\n")
    text = root.get_text("")
    link_chars = sum(len(a) for _, a in links)
    lines = [re.sub(r"[ \t\u00a0\r]+", " ", ln).strip() for ln in text.split("\n")]
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    return text, links, (link_chars / max(len(text), 1)), signals


PROMO = re.compile(r"(?i)(advertisement|\$\s?\d|buy |get the drive|sign up|subscribe|join free|ad-free|"
                   r"become a supporter|back to book|cookie|newsletter|\d+ of \d+ \W)")


def strip_boilerplate(text: str) -> str:
    """Drop short promo lines and repeated short lines (site chrome repeated around the content)."""
    out, seen = [], set()
    for ln in text.split("\n"):
        k = ln.strip().lower()
        if k and len(k) < 200:
            if PROMO.search(k) or k in seen:
                continue
            seen.add(k)
        out.append(ln)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def pdf_bytes_text(data: bytes) -> tuple[str, str | None]:
    import fitz
    with fitz.open(stream=data, filetype="pdf") as d:
        title = (d.metadata or {}).get("title") or None
        return "\n\n".join(p.get_text("text") for p in d), title


# --------------------------------------------------------------------------- Wikimedia
class WikimediaAdapter:
    def __init__(self, project: str = "wikipedia", lang: str = "en"):
        self.project, self.lang = project, lang
        self.name = project if lang == "en" else f"{project}_{lang}"

    def search(self, topic: str, query: str, f: PoliteFetcher, n: int) -> list[Candidate]:
        api = f"https://api.wikimedia.org/core/v1/{self.project}/{self.lang}/search/page"
        data = f.get_json(api, params={"q": query, "limit": n})
        out = []
        for p in data.get("pages", [])[:n]:
            key = p["key"]
            if key.startswith("List_of") or "(disambiguation)" in key or re.match(
                    r"(Author|Index|Category|Portal|Page|Help|Wikipedia|Wikisource|Talk|Template|File|Special):", key):
                continue
            out.append(Candidate(f"https://{self.lang}.{self.project}.org/wiki/{quote(key, safe='/:()_,-')}",
                                 p.get("title"), self.name, {"description": p.get("description")}))
        return out

    def fetch(self, c: Candidate, f: PoliteFetcher) -> Document:
        r = f.get(c.url)
        if r.status != 200:
            raise ConnectionError(f"http_{r.status}")
        text, links, dens, sig = html_to_text(r.text, ["#mw-content-text .mw-parser-output", "#mw-content-text"],
                                              WIKI_DROP, base_url=r.url)
        text = re.sub(r"\n(References|Notes|Sources|Bibliography|Further reading|External links|See also)\n[\s\S]*$",
                      "\n", text)  # trailing apparatus: keep the article body only
        concepts = []
        host = f"{self.lang}.{self.project}.org"
        for href, _ in links:
            p = urlsplit(href)
            if p.netloc == host and p.path.startswith("/wiki/") and ":" not in p.path[6:]:
                t = re.sub(r"_", " ", requests_unquote(p.path[6:]))
                if t not in concepts:
                    concepts.append(t)
        lic, basis = ("cc_by_sa", "wikimedia_text_license_cc_by_sa_4.0")
        if self.project == "wikisource":
            low = fold(r.text)  # license box ("...is in the public domain worldwide") sits anywhere in the page
            if "in the public domain" in low or "dominio publico" in low:
                lic, basis = "public_domain", "wikisource_license_template"
        return Document(url=canonical_url(r.url), title=c.title or requests_unquote(c.url.rsplit("/", 1)[-1]),
                        source=self.name, text=text, kind="html", render_url=r.url, license_hint=lic,
                        license_basis=basis, links=concepts[:400], link_density=dens, raw_html_signals=sig)


def requests_unquote(s: str) -> str:
    from urllib.parse import unquote
    return unquote(s)


# --------------------------------------------------------------------------- Internet Archive
class ArchiveAdapter:
    name = "archive"

    def __init__(self, pd_cutoff_year: int | None = None):
        # US: works published more than 95 years ago are public domain (Jan 1 rule).
        self.cutoff = pd_cutoff_year or (time.gmtime().tm_year - 96)

    def search(self, topic: str, query: str, f: PoliteFetcher, n: int) -> list[Candidate]:
        words = " ".join(topic_words(query)[:4]) or query
        q = (f"(title:({words}) OR subject:({words})) AND mediatype:texts "
             f"AND (licenseurl:*publicdomain* OR year:[1400 TO {self.cutoff}]) "
             f"AND NOT collection:inlibrary AND NOT collection:printdisabled AND NOT access-restricted-item:true")
        params = {"q": q, "fl[]": ["identifier", "title", "year", "licenseurl", "creator", "language"],
                  "rows": n, "page": 1, "output": "json", "sort[]": "downloads desc"}
        data = f.get_json("https://archive.org/advancedsearch.php", params=params)
        out = []
        for d in data.get("response", {}).get("docs", []):
            out.append(Candidate(f"https://archive.org/details/{d['identifier']}", d.get("title"), self.name,
                                 {k: d.get(k) for k in ("identifier", "year", "licenseurl", "creator", "language")}))
        return out

    def fetch(self, c: Candidate, f: PoliteFetcher) -> Document:
        ident = c.meta.get("identifier") or c.url.rstrip("/").rsplit("/", 1)[-1]
        md = f.get_json(f"https://archive.org/metadata/{ident}")
        meta = md.get("metadata", {})
        if str(meta.get("access-restricted-item", "")).lower() == "true":
            raise PermissionError("access_restricted_item")
        txt = [x["name"] for x in md.get("files", []) if x.get("name", "").endswith("_djvu.txt")]
        if not txt:
            raise ValueError("no_fulltext")
        size = sum(int(x.get("size", 0) or 0) for x in md.get("files", []) if x.get("name") == txt[0])
        if size > f.limits.max_bytes:
            raise ValueError(f"too_large: {size} bytes")
        r = f.get(f"https://archive.org/download/{ident}/{quote(txt[0])}")
        if r.status != 200:
            raise ConnectionError(f"http_{r.status}")
        lic_url = str(meta.get("licenseurl") or c.meta.get("licenseurl") or "")
        year = str(meta.get("year") or meta.get("date") or c.meta.get("year") or "")[:4]
        # Uploader license marks are claims, not evidence: public_domain only with an old publication year.
        if year.isdigit() and int(year) <= self.cutoff:
            lic, basis = "public_domain", f"us_published_{year}<={self.cutoff}" + (f";licenseurl:{lic_url}" if lic_url else "")
        elif "publicdomain" in lic_url:
            lic, basis = "copyrighted_unknown", f"uploader_pd_claim_unverified:{lic_url};year:{year or 'none'}"
        elif "by-sa" in lic_url:
            lic, basis = "cc_by_sa", f"archive_licenseurl:{lic_url}"
        else:
            lic, basis = "copyrighted_unknown", "no_license_evidence"
        raw_pdf, pdf_note = None, None
        if lic == "public_domain":  # keep the original scan of old books when it is not huge
            pdfs = sorted((int(x.get("size", 0) or 0), x["name"]) for x in md.get("files", [])
                          if x.get("name", "").lower().endswith(".pdf") and x.get("format") in ("Text PDF", "Image Container PDF", None))
            if pdfs and 0 < pdfs[0][0] <= f.limits.max_scan_bytes:
                try:
                    pr = f.get(f"https://archive.org/download/{ident}/{quote(pdfs[0][1])}", timeout=300,
                               max_bytes=f.limits.max_scan_bytes)
                    if pr.status == 200 and pr.content[:5] == b"%PDF-":
                        raw_pdf, pdf_note = pr.content, pr.url
                except (ValueError, ConnectionError, PermissionError) as ex:
                    pdf_note = f"scan_not_saved:{ex}"[:200]
        creator = meta.get("creator")
        if isinstance(creator, list):
            creator = "; ".join(creator)
        return Document(url=canonical_url(c.url), title=str(meta.get("title") or c.title or ident), source=self.name,
                        text=r.text, kind="text", license_hint=lic, license_basis=basis, author=creator,
                        year=year or None, raw_pdf=raw_pdf,
                        meta={"identifier": ident, "fulltext_url": r.url, "language": meta.get("language"),
                              "scan_pdf": pdf_note})


# --------------------------------------------------------------------------- Wellcome Collection
class WellcomeAdapter:
    """Wellcome Collection catalogue API (no key): works whose digitised copy carries the Public Domain Mark.
    Per volume: original scan PDF (iiif /pdf/, robots Crawl-delay 30 s honored) + raw OCR text (text/v1)."""
    name = "wellcome"
    API = "https://api.wellcomecollection.org/catalogue/v2/works"

    def __init__(self, pd_cutoff_year: int | None = None):
        self.cutoff = pd_cutoff_year or (time.gmtime().tm_year - 96)

    def search(self, topic, query, f, n):
        data = f.get_json(self.API, params={"query": query, "items.locations.license": "pdm",
                                            "include": "items,production,contributors", "pageSize": n})
        out = []
        for w in data.get("results", [])[:n]:
            man = [l for it in w.get("items", []) for l in it.get("locations", [])
                   if l.get("locationType", {}).get("id") == "iiif-presentation"
                   and l.get("license", {}).get("id") == "pdm"]
            if not man:
                continue
            prod = "; ".join(p.get("label", "") for p in w.get("production", []))
            who = "; ".join(c.get("agent", {}).get("label", "") for c in w.get("contributors", []))
            out.append(Candidate(man[0]["url"], w.get("title"), self.name,
                                 {"work_id": w["id"], "production": prod, "author": who or None,
                                  "work_url": f"https://wellcomecollection.org/works/{w['id']}"}))
        return out

    def fetch(self, c, f):
        m = f.get_json(c.url, timeout=60)
        if m.get("manifests"):  # multi-volume: each volume becomes its own candidate
            kids = [v["@id"] for v in m["manifests"]]
            return Document(url=canonical_url(c.url), title=c.title or str(m.get("label")), source=self.name,
                            text="", kind="pdf", child_links=kids, is_toc=True, meta=dict(c.meta))
        lic_url = str(m.get("license") or "")
        prod = c.meta.get("production") or ""
        years = [int(y) for y in re.findall(r"\b(1[0-9]{3})\b", prod)]
        if "publicdomain" not in lic_url:
            lic, basis = "copyrighted_unknown", f"wellcome_license:{lic_url or 'none'}"
        elif years and min(years) > self.cutoff:
            lic, basis = "copyrighted_unknown", f"wellcome_pdm_but_published_{min(years)}"
        else:
            lic, basis = "public_domain", f"wellcome_public_domain_mark;production:{prod or 'unknown'}"
        rend = {r.get("format"): r["@id"] for r in (m.get("sequences") or [{}])[0].get("rendering", []) or []}
        if "text/plain" not in rend:
            raise ValueError("no_fulltext")
        t = f.get(rend["text/plain"], timeout=120)
        if t.status != 200:
            raise ConnectionError(f"http_{t.status}")
        raw_pdf, note = None, None
        if "application/pdf" in rend:
            try:
                pr = f.get(rend["application/pdf"], timeout=600, max_bytes=f.limits.max_scan_bytes)
                if pr.status == 200 and pr.content[:5] == b"%PDF-":
                    raw_pdf, note = pr.content, pr.url
            except (ValueError, ConnectionError, PermissionError) as ex:
                note = f"scan_not_saved:{ex}"[:200]
        vol = str(m.get("label") or "")
        label = (c.title or vol) + (f" — {vol}" if c.title and vol.lower().startswith("volume") else "")
        return Document(url=canonical_url(c.url), title=label, source=self.name, text=t.text, kind="pdf",
                        license_hint=lic, license_basis=basis, author=c.meta.get("author"),
                        year=str(min(years)) if years else None, raw_pdf=raw_pdf,
                        meta={**c.meta, "manifest": c.url, "scan_pdf": note, "fulltext_url": t.url})


# --------------------------------------------------------------------------- Project Gutenberg
GUT_START = re.compile(r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG[^\n]*\n", re.I)
GUT_END = re.compile(r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG", re.I)


class GutenbergAdapter:
    """Search = the official offline catalog (pg_catalog.csv, cached 7 days) — gutenberg.org/ebooks/search is
    Disallowed by robots.txt and gutendex.com is a third-party mirror that often times out."""
    name = "gutenberg"
    CATALOG = "https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv"

    def __init__(self, cache_dir: Path | None = None, max_age_s: int = 7 * 86400):
        self.cache_dir, self.max_age_s = cache_dir, max_age_s
        self._rows: list[dict] | None = None

    def _catalog(self, f: PoliteFetcher) -> list[dict]:
        if self._rows is not None:
            return self._rows
        import csv
        import io
        cache = (self.cache_dir or Path(os.environ.get("ARCANA_HARVEST_DIR", "data/harvest"))) / "pg_catalog.csv"
        if not cache.exists() or time.time() - cache.stat().st_mtime > self.max_age_s:
            old = f.limits.max_bytes
            f.limits.max_bytes = max(old, 60_000_000)
            try:
                r = f.get(self.CATALOG, timeout=120)
            finally:
                f.limits.max_bytes = old
            if r.status != 200:
                raise ConnectionError(f"http_{r.status}")
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(r.content)
        self._rows = [row for row in csv.DictReader(io.StringIO(cache.read_text(encoding="utf-8", errors="replace")))
                      if row.get("Type") == "Text"]
        return self._rows

    def search(self, topic: str, query: str, f: PoliteFetcher, n: int) -> list[Candidate]:
        words = [w[:7] for w in topic_words(topic, query)[:4]]
        scored = []
        for row in self._catalog(f):
            hay = fold(" ".join([row.get("Title", ""), row.get("Subjects", ""), row.get("Bookshelves", "")]))
            sc = sum(1 for w in words if w in hay)
            if sc and sc >= min(2, len(words)):
                scored.append((-sc, int(row["Text#"]), row))
        scored.sort(key=lambda x: (x[0], x[1]))
        return [Candidate(f"https://www.gutenberg.org/ebooks/{row['Text#']}", row.get("Title"), self.name,
                          {"id": row["Text#"], "authors": row.get("Authors"), "languages": row.get("Language"),
                           "subjects": row.get("Subjects", "")[:300], "issued": row.get("Issued")})
                for _, _, row in scored[:n]]

    def fetch(self, c: Candidate, f: PoliteFetcher) -> Document:
        gid = c.meta.get("id") or c.url.rstrip("/").rsplit("/", 1)[-1]
        r = f.get(f"https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt")
        if r.status != 200:
            raise ConnectionError(f"http_{r.status}")
        t = r.content.decode("utf-8", "replace")
        header = fold(t[:4000])
        lic, basis = "public_domain", "gutenberg_us_public_domain_header"
        if "copyrighted project gutenberg" in header or "copyright (c)" in header:
            lic, basis = "copyrighted_unknown", "gutenberg_copyrighted_ebook"
        m = GUT_START.search(t)
        if m:
            t = t[m.end():]
        m = GUT_END.search(t)
        if m:
            t = t[:m.start()]
        return Document(url=canonical_url(c.url), title=c.title or f"Gutenberg {gid}", source=self.name,
                        text=t.strip(), kind="text", license_hint=lic, license_basis=basis, author=c.meta.get("authors"),
                        meta={"gutenberg_id": gid, "fulltext_url": r.url, "subjects": c.meta.get("subjects")})


# --------------------------------------------------------------------------- curated site indexes
class SiteIndexAdapter:
    """Topic-filtered links from curated index pages of a site (no site search API needed)."""

    def __init__(self, name: str, indexes: list[str], default_license: str = "copyrighted_unknown",
                 pd_phrases: tuple[str, ...] = ("public domain",), follow_toc: bool = True,
                 child_pattern: str | None = None):
        self.name, self.indexes, self.default_license = name, indexes, default_license
        self.child_re = re.compile(child_pattern) if child_pattern else None
        self.pd_phrases, self.follow_toc = pd_phrases, follow_toc
        self._cache: dict[str, list[tuple[str, str]]] = {}

    def _links(self, idx: str, f: PoliteFetcher) -> list[tuple[str, str]]:
        if idx not in self._cache:
            r = f.get(idx)
            _, links, _, _ = html_to_text(r.text, base_url=r.url) if r.status == 200 else ("", [], 0, "")
            host = urlsplit(idx).netloc
            self._cache[idx] = [(h, a) for h, a in links if urlsplit(h).netloc == host and a]
        return self._cache[idx]

    def search(self, topic: str, query: str, f: PoliteFetcher, n: int) -> list[Candidate]:
        words = topic_words(topic, query)
        scored = []
        for idx in self.indexes:
            try:
                links = self._links(idx, f)
            except PermissionError:
                continue
            for href, anchor in links:
                hay = fold(anchor + " " + href)
                s = sum(1 for w in words if w[:6] in hay)
                if s:
                    scored.append((s, href, anchor))
        scored.sort(key=lambda x: -x[0])
        out, seen = [], set()
        for _, href, anchor in scored:
            cu = canonical_url(href)
            if cu not in seen:
                seen.add(cu)
                out.append(Candidate(href, anchor, self.name))
            if len(out) >= n:
                break
        return out

    def fetch(self, c: Candidate, f: PoliteFetcher) -> Document:
        r = f.get(c.url)
        if r.status != 200:
            raise ConnectionError(f"http_{r.status}")
        if "pdf" in r.content_type or r.content[:5] == b"%PDF-":
            text, ptitle = pdf_bytes_text(r.content)
            lic, basis = self._license(text)
            return Document(url=canonical_url(r.url), title=ptitle or c.title or c.url, source=self.name,
                            text=text, kind="pdf", license_hint=lic, license_basis=basis, raw_pdf=r.content)
        text, links, dens, sig = html_to_text(r.text, base_url=r.url)
        text = strip_boilerplate(text)
        lic, basis = self._license(text)
        host = urlsplit(r.url).netloc
        here = r.url.split("#")[0].rstrip("/")
        children = [h.split("#")[0] for h, a in links if urlsplit(h).netloc == host
                    and h.split("#")[0].rstrip("/") != here
                    and (h.split("#")[0].startswith(here + "/") or (self.child_re and self.child_re.search(h)))] \
            if self.follow_toc else []
        children = [h for h in dict.fromkeys(children) if not re.search(r"(title-page|list-of-plates|contents)$", h)]
        soup_title = BeautifulSoup(r.text, "lxml").title
        title = (soup_title.get_text(" ", strip=True) if soup_title else "") or c.title or c.url
        return Document(url=canonical_url(r.url), title=title, source=self.name, text=text, kind="html",
                        render_url=r.url, license_hint=lic, license_basis=basis, child_links=children[:60],
                        link_density=dens, raw_html_signals=sig,
                        is_toc=(len(children) >= 5 and dens > 0.25) or (len(children) >= 3 and dens > 0.4))

    def _license(self, text: str) -> tuple[str, str]:
        low = fold(text[:4000] + " " + text[-4000:])
        has_pd = any(p in low for p in self.pd_phrases)
        has_c = "©" in text[:4000] + text[-4000:] or "copyright" in low or "all rights reserved" in low
        if has_pd and (not has_c or self.default_license == "public_domain"):
            return "public_domain", f"{self.name}_page_statement"
        if has_c:
            return "copyrighted_unknown", f"{self.name}_copyright_notice"
        return self.default_license, f"{self.name}_default"


class CrawlAdapter(SiteIndexAdapter):
    """Deep BFS crawl of a user-designated site inside scope regexes. Candidates come from seeds and from
    links of every fetched page (depth tracked in candidate meta); no topic relevance filter (curated)."""

    def __init__(self, spec: dict):
        super().__init__(spec["name"], spec["seeds"], default_license=spec["license"], follow_toc=False)
        self.spec = spec
        self.scope = [re.compile(x) for x in spec["scope"]]
        self.exclude = [re.compile(x) for x in spec.get("exclude", [])]
        self.max_depth = spec.get("max_depth", 2)

    def in_scope(self, url: str) -> bool:
        u = url.split("#")[0]
        return any(r.search(u) for r in self.scope) and not any(r.search(u) for r in self.exclude)

    def search(self, topic, query, f, n):  # seeds only; the crawl frontier grows from fetched pages
        return [Candidate(s, None, self.name, {"depth": 0}) for s in self.spec["seeds"]]

    def fetch(self, c: Candidate, f: PoliteFetcher) -> Document:
        r = f.get(c.url)
        if r.status != 200:
            raise ConnectionError(f"http_{r.status}")
        depth = int(c.meta.get("depth", 0))
        if "pdf" in r.content_type or r.content[:5] == b"%PDF-":
            text, ptitle = pdf_bytes_text(r.content)
            doc = Document(url=canonical_url(r.url), title=ptitle or c.title or c.url.rsplit("/", 1)[-1],
                           source=self.name, text=text, kind="pdf", raw_pdf=r.content)
            links = []
        else:
            text, links, dens, sig = html_to_text(r.text, base_url=r.url)
            soup_title = BeautifulSoup(r.text, "lxml").title
            doc = Document(url=canonical_url(r.url), title=(soup_title.get_text(" ", strip=True) if soup_title
                                                           else "") or c.title or c.url,
                           source=self.name, text=strip_boilerplate(text), kind="html", render_url=r.url,
                           link_density=dens, raw_html_signals=sig)
            # author line of the page, when stated (meta author)
            m = BeautifulSoup(r.text, "lxml").find("meta", attrs={"name": "author"})
            doc.author = (m.get("content") or None) if m else None
        lic, basis = self._license(doc.text)
        doc.license_hint = lic if lic == "public_domain" and self.spec["license"] == "public_domain" \
            else self.spec["license"]
        doc.license_basis = self.spec["basis"]
        if depth < self.max_depth:
            doc.child_links = [h.split("#")[0] for h, _ in links if self.in_scope(h)]
            doc.child_links = list(dict.fromkeys(x for x in doc.child_links if x.split("#")[0] != r.url))
        doc.meta = {"trusted_source": True, "depth": depth, "crawl": self.name}
        # pure index/listing pages: their links are crawled, the page itself is not archived
        doc.is_toc = doc.kind == "html" and doc.link_density > 0.5 and len(doc.child_links) >= 3
        return doc


def default_adapters() -> dict:
    ads = [
        WikimediaAdapter("wikipedia", "en"),
        WikimediaAdapter("wikisource", "en"),
        ArchiveAdapter(),
        WellcomeAdapter(),
        GutenbergAdapter(),
        SiteIndexAdapter("sacred_texts", ["https://sacred-texts.com/eso/index.htm",
                                          "https://sacred-texts.com/grim/index.htm",
                                          "https://sacred-texts.com/alc/index.htm",
                                          "https://sacred-texts.com/gno/index.htm"],
                         # NOT public_domain by default: the site also hosts modern copyrighted authors
                         # (e.g. its "Enochian Magic" section); PD needs an explicit statement on the page.
                         default_license="copyrighted_unknown", pd_phrases=("public domain",),
                         child_pattern=r"/book/[^/]+(/[^/]+)?$"),
        SiteIndexAdapter("esoteric_archives", ["https://www.esotericarchives.com/"],
                         default_license="copyrighted_unknown"),
        SiteIndexAdapter("hermetic_library", ["https://hermetic.com/"], default_license="copyrighted_unknown"),
    ]
    from .config import PRIORITY_CRAWLS
    ads += [CrawlAdapter(spec) for spec in PRIORITY_CRAWLS]
    return {a.name: a for a in ads}
