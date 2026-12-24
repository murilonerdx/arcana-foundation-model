"""Manuscript / old-print training pairs: (page image, transcription) for a future vision model.

Nothing here trains anything. Each pair is written as
    pairs/<source>/<pair_id>.jpg   page image (long side <= MAX_SIDE px; original kept as .jp2/.png when it can't convert)
    pairs/<source>/<pair_id>.txt   page transcription
    pairs/<source>/<pair_id>.json  provenance: urls, licenses (image and text separately), granularity, lines+bbox
and one line per pair in pairs_catalog.jsonl.

Sources (all robots.txt-checked through PoliteFetcher):
- wikisource  Page: namespace: scan page + human-proofread transcription (best alignment; quality >= 3 only)
- wellcome    IIIF v2 manifests with a Public Domain Mark: canvas image + ALTO OCR (line level, machine OCR)
- archive     pre-cutoff scans: <stem>_jp2.zip member + <stem>_djvu.xml page (line level, machine OCR), matched
              by the page file name, never by position, so a skipped leaf can't shift the alignment.
"""
from __future__ import annotations

import io
import json
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote, unquote, urljoin

from .http import BudgetExceeded, PoliteFetcher

MAX_SIDE = 2000
try:  # archive jp2 page scans reach ~95 MP; these are trusted library scans, not untrusted uploads
    from PIL import Image as _PILImage
    _PILImage.MAX_IMAGE_PIXELS = 250_000_000
except ImportError:
    pass
WS_MIN_QUALITY = 3  # ProofreadPage: 3 = proofread, 4 = validated
# Page/Index namespaces are localized (de: Seite, la: Pagina/Liber); links in the HTML use the local name
_PAGE_LINK = re.compile(r'href="(/wiki/(?:Page|Seite|Pagina|P%C3%A1gina):[^"#?]+/\d+)"')
_INDEX_LINK = re.compile(r'href="(/wiki/(?:Index|Liber|Indice):[^"#?]+)"')


def _slug(s: str, n: int = 60) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", unquote(s)).strip("_")[:n] or "x"


@dataclass
class Pair:
    pair_id: str
    source: str
    image_bytes: bytes
    image_ext: str
    text: str
    granularity: str            # "page" | "line"
    text_kind: str              # "human_proofread" | "machine_ocr"
    image_license: str
    image_license_basis: str
    text_license: str
    text_license_basis: str
    image_url: str
    page_url: str
    work_title: str = ""
    page_no: int | None = None
    lines: list = field(default_factory=list)   # [{"text":..., "bbox":[x0,y0,x1,y1]}] in original px
    quality: int | None = None
    meta: dict = field(default_factory=dict)
    year: int | None = None
    script: str = "print"       # "handwritten" | "print" | "print_fraktur"
    language: str | None = None


def era_of(year: int | None) -> str:
    if not year:
        return "unknown"
    return "medieval" if year < 1500 else "1500-1700" if year <= 1700 else "later"


def year_from(*texts) -> int | None:
    for t in texts:
        m = re.search(r"\b(1[0-9]{3})\b", str(t or ""))
        if m and 1000 <= int(m.group(1)) <= 2030:
            return int(m.group(1))
    return None


class PairSink:
    def __init__(self, root: Path):
        self.root = root / "pairs"
        self.catalog = root / "pairs_catalog.jsonl"
        self.root.mkdir(parents=True, exist_ok=True)

    def exists(self, source: str, pair_id: str) -> bool:
        return (self.root / source / f"{pair_id}.json").exists()

    def save(self, p: Pair) -> dict:
        d = self.root / p.source
        d.mkdir(parents=True, exist_ok=True)
        img, ext, size, scale = _normalize_image(p.image_bytes, p.image_ext)
        (d / f"{p.pair_id}.{ext}").write_bytes(img)
        (d / f"{p.pair_id}.txt").write_text(p.text, encoding="utf-8")
        lines = [{"text": l["text"], "bbox": [round(v * scale) for v in l["bbox"]]} if l.get("bbox") else l
                 for l in p.lines]
        meta = {
            "pair_id": p.pair_id, "source": p.source, "image_path": f"pairs/{p.source}/{p.pair_id}.{ext}",
            "text_path": f"pairs/{p.source}/{p.pair_id}.txt", "image_size": size,
            "granularity": p.granularity, "text_kind": p.text_kind, "quality": p.quality,
            "image_license": p.image_license, "image_license_basis": p.image_license_basis,
            "text_license": p.text_license, "text_license_basis": p.text_license_basis,
            "image_url": p.image_url, "source_url": p.page_url, "work_title": p.work_title,
            "page_no": p.page_no, "chars": len(p.text), "lines": lines,
            "year": p.year, "era": era_of(p.year), "script": p.script, "language": p.language,
            "retrieved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "synthetic": False,
            "meta": p.meta,
        }
        tmp = d / f"{p.pair_id}.json.tmp"
        tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(d / f"{p.pair_id}.json")   # .json last: its presence means the pair is complete
        row = {k: v for k, v in meta.items() if k != "lines"} | {"n_lines": len(lines)}
        with self.catalog.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return meta


def _normalize_image(data: bytes, ext: str) -> tuple[bytes, str, list, float]:
    """JPEG, long side <= MAX_SIDE. Returns (bytes, ext, [w, h], scale applied to original coordinates)."""
    try:
        from PIL import Image
        im = Image.open(io.BytesIO(data))
        im.load()
        w, h = im.size
        scale = min(1.0, MAX_SIDE / max(w, h))
        if scale < 1.0:
            im = im.resize((round(w * scale), round(h * scale)), Image.LANCZOS)
        if im.mode not in ("RGB", "L"):
            im = im.convert("RGB")
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=90)
        return buf.getvalue(), "jpg", list(im.size), scale
    except Exception:  # unreadable here (e.g. jp2 without openjpeg): keep original bytes, no rescale
        return data, ext, [], 1.0


def cap_work_pairs(root: Path, source: str, token: str, keep: int) -> int:
    """Keep at most `keep` pairs of one work (pair_id contains token); move the rest to withdrawn/pairs/."""
    d = root / "pairs" / source
    js = sorted(d.glob(f"*{token}*.json"))
    extra = js[keep:]
    if not extra:
        return 0
    wd = root / "withdrawn" / "pairs" / source
    wd.mkdir(parents=True, exist_ok=True)
    gone = set()
    for j in extra:
        pid = j.stem
        for f in d.glob(f"{pid}.*"):
            f.replace(wd / f.name)
        gone.add(pid)
    cat = root / "pairs_catalog.jsonl"
    if cat.exists():
        from .sink import read_jsonl
        rows = [r for r in read_jsonl(cat) if r.get("pair_id") not in gone]
        tmp = cat.with_suffix(".jsonl.tmp")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        tmp.replace(cat)
    return len(gone)


def backfill_meta(root: Path) -> int:
    """Add year/era/script to page pairs saved before those fields existed (from the harvest catalog or title)."""
    from .sink import read_jsonl
    cat = list(read_jsonl(root / "catalog.jsonl"))
    n = 0
    for j in (root / "pairs").glob("*/*.json"):
        try:
            m = json.loads(j.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if "pair_id" not in m or m.get("era") not in (None, "unknown"):  # skips htr_*/SAMPLE_LOG.json
            continue
        year, src = m.get("year"), m.get("source")
        if not year and src in ("wellcome", "archive"):
            key = m["pair_id"].split("_", 1)[1].rsplit("_", 1)[0]
            for e in cat:
                if key in e.get("url", ""):
                    year = year_from(e.get("year"), (e.get("meta") or {}).get("production"), e.get("license_basis"))
                    break
        year = year or title_year(m.get("image_url", "") or m["pair_id"])
        m.update(year=year, era=era_of(year), script=m.get("script") or "print")
        tmp = j.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(j)
        n += 1
    return n


def clean_ws_text(text: str) -> str:
    """Drop MediaWiki parser-report residue ("NewPP limit report ...") that can trail a Page: body."""
    return re.split(r"\n?\s*NewPP limit report", text, maxsplit=1)[0].strip()


def clean_existing_wikisource(root: Path) -> int:
    """Rewrite pairs/wikisource/*.txt (and chars in their .json) written before clean_ws_text existed."""
    n = 0
    for t in (root / "pairs" / "wikisource").glob("*.txt"):
        old = t.read_text(encoding="utf-8")
        new = clean_ws_text(old)
        if new != old:
            t.write_text(new, encoding="utf-8")
            j = t.with_suffix(".json")
            if j.exists():
                m = json.loads(j.read_text(encoding="utf-8"))
                m["chars"] = len(new)
                j.write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
            n += 1
    return n


def _image_width(data: bytes) -> int | None:
    try:
        from PIL import Image
        return Image.open(io.BytesIO(data)).size[0]
    except Exception:
        return None


def _get(f: PoliteFetcher, url: str, timeout: int = 90, max_bytes: int | None = None):
    r = f.get(url, timeout=timeout, max_bytes=max_bytes)
    if r.status != 200:
        raise ConnectionError(f"http_{r.status}: {url}")
    return r


# --------------------------------------------------------------------------- Wikisource Page: namespace
_YEAR_FIELD = re.compile(r'id="ws-year"[^>]*>(.*?)</(?:td|div|span)', re.S)
_YEAR_ROW = re.compile(r'>\s*(?:Year|Jahr|Annus|Anno|Année)\s*(?:</[^>]+>\s*|<[^>]+>\s*)*?(1[0-9]{3})\b', re.S)


def index_year(html: str) -> int | None:
    m = _YEAR_FIELD.search(html)
    if m:
        y = year_from(re.sub(r"<[^>]+>", " ", m.group(1)))
        if y:
            return y
    m = _YEAR_ROW.search(html)
    return int(m.group(1)) if m else None


def title_year(url_or_title: str) -> int | None:
    """Year in a scan/work title, e.g. 'De_Occulta_Philosophia_Libri_III_1533.djvu' -> 1533."""
    return year_from(re.sub(r"[_./()]+", " ", unquote(url_or_title)))


def _fold(s: str) -> str:
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFKD", unquote(s).replace("_", " ").lower())
                   if not unicodedata.combining(c))


class WikisourcePairs:
    """Proofread Page: pairs. Works are found per language from WIKISOURCE_TARGETS (on-topic, early-modern first)."""
    name = "wikisource"
    API = "https://api.wikimedia.org/core/v1/wikisource/{lang}/search/{kind}"

    def discover(self, f: PoliteFetcher, lang: str, term: str, n: int = 8) -> list[str]:
        """Index:/work page URLs on <lang>.wikisource whose title contains every word of `term`."""
        words = [w for w in _fold(term).split() if len(w) > 2]
        urls = []
        for kind, q in (("title", f"Index:{term}"), ("page", term)):
            try:
                data = f.get_json(self.API.format(lang=lang, kind=kind), params={"q": q, "limit": n})
            except (ConnectionError, PermissionError, ValueError):
                continue
            for pg in data.get("pages", []):
                key = pg.get("key") or pg.get("title", "").replace(" ", "_")
                if key and all(w in _fold(key) for w in words[:2]):
                    urls.append(f"https://{lang}.wikisource.org/wiki/{quote(key, safe=':/()_,')}")
        return list(dict.fromkeys(urls))

    def index_pages(self, f: PoliteFetcher, work_url: str) -> tuple[list[str], int | None]:
        """Work page -> (its Page: URLs in order, publication year).
        A work/article page that transcludes pages yields only those pages (an encyclopedia article gives its
        own pages, not the whole volume); an Index: page, or a work that only links its Index, yields every page."""
        base = work_url.split("/wiki/", 1)[0]
        pages, idx = [], []
        if "/wiki/Index:" in work_url or re.search(r"/wiki/(?:Liber|Indice):", work_url):
            idx = [work_url.split(base, 1)[1]]
        else:
            html = _get(f, work_url).text
            pages = [urljoin(base, p) for p in dict.fromkeys(_PAGE_LINK.findall(html))]
            # a subpage (article/chapter of a larger book) with no pages of its own must not pull the whole volume
            if not pages and "/" not in unquote(work_url.split("/wiki/", 1)[1]):
                idx = list(dict.fromkeys(_INDEX_LINK.findall(html)))
        year = None
        if pages:  # one Index fetch for the year
            i = "/wiki/Index:" + pages[0].split("/wiki/", 1)[1].split(":", 1)[1].rsplit("/", 1)[0]
            try:
                year = index_year(_get(f, urljoin(base, i)).text)
            except (ConnectionError, PermissionError):
                pass
        for i in idx[:3]:
            ih = _get(f, urljoin(base, i)).text
            year = year or index_year(ih)
            pages += [urljoin(base, p) for p in dict.fromkeys(_PAGE_LINK.findall(ih)) if urljoin(base, p) not in pages]
        year = year or title_year(pages[0] if pages else work_url)
        return pages, year

    @staticmethod
    def pair_id(page_url: str) -> str:
        lang = page_url.split("//", 1)[1].split(".", 1)[0]
        path = page_url.split("/wiki/", 1)[1]
        n = path.rsplit("/", 1)[-1]
        stem = _slug(path.split(":", 1)[-1].rsplit("/", 1)[0], 50)
        return f"ws{'' if lang == 'en' else lang}_{stem}_{n.zfill(4)}"

    def pair(self, f: PoliteFetcher, url: str, work_title: str, year: int | None = None) -> Pair | None:
        lang = url.split("//", 1)[1].split(".", 1)[0]
        html = _get(f, url).text
        q = re.search(r"prp-pagequality-(\d)|\bquality(\d)\b", html)
        quality = int(q.group(1) or q.group(2)) if q else None
        if quality is not None and quality < WS_MIN_QUALITY:
            return None
        m = re.search(r'<div[^>]*class="[^"]*prp-page-image[^"]*"[^>]*>.*?<img[^>]+src="([^"]+)"', html, re.S)
        if not m:
            return None
        img_url = urljoin("https:", m.group(1))
        body = re.search(r'<div[^>]*class="[^"]*pagetext[^"]*"[^>]*>(.*?)<div[^>]*class="[^"]*printfooter',
                         html, re.S) or re.search(r'<div class="mw-parser-output">(.*?)</div>\s*<div[^>]*'
                                                  r'class="[^"]*printfooter', html, re.S)
        if not body:
            return None
        from .sources import html_to_text
        text = clean_ws_text(html_to_text(re.sub(r"<!--.*?-->", "", body.group(1), flags=re.S))[0])
        if len(text) < 40:
            return None
        img = _get(f, img_url, timeout=120)
        n = url.rsplit("/", 1)[-1]
        # de.wikisource prints before ~1850 are overwhelmingly Fraktur; flagged as a likelihood, not verified
        script = "print_fraktur" if lang == "de" and (year or 9999) < 1850 else "print"
        return Pair(pair_id=self.pair_id(url), source=self.name, image_bytes=img.content,
                    image_ext=img_url.rsplit(".", 1)[-1].lower()[:4], text=text, granularity="page",
                    text_kind="human_proofread" if quality and quality >= 3 else "unknown_quality",
                    image_license="public_domain",
                    image_license_basis="scan of a work hosted on Wikisource (PD/free); confirm on the Commons file page",
                    text_license="cc_by_sa", text_license_basis=f"{lang}.wikisource transcription, CC BY-SA 4.0",
                    image_url=img_url, page_url=url, work_title=work_title,
                    page_no=int(n) if n.isdigit() else None, quality=quality, year=year, script=script,
                    language=lang, meta={"script_basis": "lang+year heuristic" if script == "print_fraktur" else None})


# --------------------------------------------------------------------------- Wellcome IIIF + ALTO
def parse_alto(xml: bytes) -> list[dict]:
    root = ET.fromstring(xml)
    out = []
    for tl in root.iter():
        if not tl.tag.endswith("TextLine"):
            continue
        words = [s.get("CONTENT", "") for s in tl if s.tag.endswith("String")]
        if not any(words):
            continue
        try:
            x, y = float(tl.get("HPOS")), float(tl.get("VPOS"))
            bbox = [x, y, x + float(tl.get("WIDTH")), y + float(tl.get("HEIGHT"))]
        except (TypeError, ValueError):
            bbox = None
        out.append({"text": " ".join(w for w in words if w), "bbox": bbox})
    return out


class WellcomePairs:
    name = "wellcome"

    def pairs(self, f: PoliteFetcher, manifest_url: str, title: str, license_: str, basis: str,
              max_pages: int, sink: PairSink):
        m = f.get_json(manifest_url, timeout=90)
        if "publicdomain" not in str(m.get("license") or "") or license_ != "public_domain":
            return
        wid = manifest_url.rstrip("/").rsplit("/", 1)[-1]
        canvases = (m.get("sequences") or [{}])[0].get("canvases", [])
        done = 0
        for i, cv in enumerate(canvases, 1):
            if done >= max_pages:
                return
            pid = f"wc_{wid}_{i:04d}"
            if sink.exists(self.name, pid):
                continue
            see = cv.get("seeAlso") or []
            see = see if isinstance(see, list) else [see]
            alto = next((s.get("@id") for s in see if isinstance(s, dict)
                         and ("alto" in str(s.get("profile", "")).lower() or "xml" in str(s.get("format", "")))),
                        None)
            if not alto:
                continue
            lines = parse_alto(_get(f, alto).content)
            if sum(len(l["text"]) for l in lines) < 40:
                continue  # blank / plate page
            res = (cv.get("images") or [{}])[0].get("resource", {})
            svc = res.get("service", {})
            svc = svc[0] if isinstance(svc, list) else svc
            img_url = f"{svc['@id']}/full/!{MAX_SIDE},{MAX_SIDE}/0/default.jpg" if svc.get("@id") else res.get("@id")
            img = _get(f, img_url, timeout=120)
            # ALTO coordinates are full-resolution canvas px; the IIIF image is already downscaled
            full_w = cv.get("width") or 0
            got_w = _image_width(img.content)
            if full_w and got_w and got_w != full_w:
                k = got_w / full_w
                lines = [{"text": l["text"], "bbox": [v * k for v in l["bbox"]] if l["bbox"] else None}
                         for l in lines]
            yield Pair(pair_id=pid, source=self.name, image_bytes=img.content, image_ext="jpg",
                       text="\n".join(l["text"] for l in lines), granularity="line", text_kind="machine_ocr",
                       image_license="public_domain", image_license_basis=basis,
                       text_license="public_domain", text_license_basis="Wellcome machine OCR (ALTO) of a PD work",
                       image_url=img_url, page_url=manifest_url, work_title=title, page_no=i, lines=lines,
                       meta={"alto_url": alto, "canvas_width": full_w, "canvas_height": cv.get("height"),
                             "bbox_coordinates": "saved image px"})
            done += 1


# --------------------------------------------------------------------------- Internet Archive jp2 + djvu.xml
def parse_djvu_xml(xml: bytes) -> dict[str, list[dict]]:
    """{page file stem (e.g. 'foo_0007'): [lines]} — keyed by the page's own file name."""
    out = {}
    root = ET.fromstring(xml)
    for obj in root.iter("OBJECT"):
        name = next((p.get("value") for p in obj.iter("PARAM") if p.get("name") == "PAGE"), None)
        if not name:
            continue
        lines = []
        for ln in obj.iter("LINE"):
            words = [(w.text or "").strip() for w in ln.iter("WORD")]
            boxes = [[int(v) for v in w.get("coords", "").split(",")[:4]] for w in ln.iter("WORD")
                     if re.fullmatch(r"\d+,\d+,\d+,\d+(,\d+)?", w.get("coords", ""))]
            # djvu word coords: left,bottom,right,top
            bbox = ([min(b[0] for b in boxes), min(b[3] for b in boxes), max(b[2] for b in boxes),
                     max(b[1] for b in boxes)] if boxes else None)
            if any(words):
                lines.append({"text": " ".join(w for w in words if w), "bbox": bbox})
        out[name.rsplit(".", 1)[0]] = lines
    return out


class ArchivePairs:
    name = "archive"

    def pairs(self, f: PoliteFetcher, identifier: str, title: str, license_: str, basis: str,
              max_pages: int, sink: PairSink):
        if license_ != "public_domain":
            return
        md = f.get_json(f"https://archive.org/metadata/{identifier}", timeout=60)
        files = [x["name"] for x in md.get("files", [])]
        djvu = next((n for n in files if n.endswith("_djvu.xml")), None)
        jp2 = next((n for n in files if n.endswith("_jp2.zip")), None)
        if not djvu or not jp2:
            return
        dl = f"https://archive.org/download/{quote(identifier)}"
        pages = parse_djvu_xml(_get(f, f"{dl}/{quote(djvu)}", timeout=300, max_bytes=200_000_000).content)
        jstem = jp2[:-len(".zip")]
        done = 0
        for stem, lines in pages.items():
            if done >= max_pages:
                return
            num = re.search(r"_(\d{4})$", stem)
            if not num or sum(len(l["text"]) for l in lines) < 80:
                continue
            pid = f"ia_{_slug(identifier, 50)}_{num.group(1)}"
            if sink.exists(self.name, pid):
                continue
            img_url = f"{dl}/{quote(jp2)}/{quote(jstem)}/{quote(stem)}.jp2"
            try:
                img = _get(f, img_url, timeout=180, max_bytes=40_000_000)
            except (ConnectionError, ValueError):
                continue
            yield Pair(pair_id=pid, source=self.name, image_bytes=img.content, image_ext="jp2",
                       text="\n".join(l["text"] for l in lines), granularity="line", text_kind="machine_ocr",
                       image_license="public_domain", image_license_basis=basis,
                       text_license="public_domain", text_license_basis="Internet Archive OCR of a PD work",
                       image_url=img_url, page_url=f"https://archive.org/details/{identifier}", work_title=title,
                       page_no=int(num.group(1)), lines=lines,
                       meta={"djvu_xml": djvu, "page_file": stem, "bbox_coordinates": "saved image px"})
            done += 1


# --------------------------------------------------------------------------- driver
def harvest_pairs(root: Path, f: PoliteFetcher, sources: list[str], max_pairs: int, max_pages_per_item: int,
                  extra_wikisource: list[str] | None = None, log=print) -> dict:
    """Walk the harvest catalog (already rights-classified docs) and turn their scans into pairs."""
    from .sink import read_jsonl
    sink = PairSink(root)
    backfill_meta(root)
    cat = list(read_jsonl(root / "catalog.jsonl"))

    def item_year(e):
        return year_from(e.get("year"), (e.get("meta") or {}).get("production"), e.get("license_basis"))

    def enrich(p, e):  # catalog-level dating; scans of manuscripts are flagged by title
        p.year = item_year(e)
        p.language = e.get("language")
        p.script = "handwritten" if re.search(r"\b(MS|MSS|manuscript|manuscrit)\b", e.get("title", ""), re.I) else "print"
        return p

    def by_age(entries):  # pre-1700 first, undated last
        return sorted(entries, key=lambda e: item_year(e) or 9999)
    stats = {"pairs": 0, "errors": 0}

    def bump(src):
        stats["pairs"] += 1
        stats[f"source:{src}"] = stats.get(f"source:{src}", 0) + 1

    share = {"until": max_pairs}

    def full():  # each source gets an equal share of max_pairs, in the order given
        return stats["pairs"] >= min(max_pairs, share["until"])

    try:
        def run_wellcome():
            wp = WellcomePairs()
            for e in by_age(e for e in cat if e.get("source") == "wellcome"):
                if full():
                    break
                try:
                    for p in wp.pairs(f, e["url"], e.get("title", ""), e["license"], e.get("license_basis", ""),
                                      max(0, min(max_pages_per_item, share["until"] - stats["pairs"])), sink):
                        sink.save(enrich(p, e)); bump(p.source)
                except BudgetExceeded:
                    raise
                except Exception as ex:  # noqa: BLE001 — one bad item must not stop the run
                    stats["errors"] += 1; log(f"wellcome {e['url']}: {ex}")
        def run_archive():
            ap = ArchivePairs()
            for e in by_age(e for e in cat if e.get("source") == "archive"):
                if full():
                    break
                ident = e["url"].rstrip("/").rsplit("/", 1)[-1]
                try:
                    for p in ap.pairs(f, ident, e.get("title", ""), e["license"], e.get("license_basis", ""),
                                      max(0, min(max_pages_per_item, share["until"] - stats["pairs"])), sink):
                        sink.save(enrich(p, e)); bump(p.source)
                except BudgetExceeded:
                    raise
                except Exception as ex:  # noqa: BLE001
                    stats["errors"] += 1; log(f"archive {ident}: {ex}")
        def run_wikisource():
            from .config import WIKISOURCE_CAPS, WIKISOURCE_TARGETS
            ws = WikisourcePairs()
            from .config import WIKISOURCE_PRUNE_ONCE
            for token in WIKISOURCE_PRUNE_ONCE:  # whole volumes pulled in by an article link, before D-022
                mark = root / "withdrawn" / "pairs" / f".pruned_{token}"
                if not mark.exists():
                    moved = cap_work_pairs(root, "wikisource", token, 0)
                    mark.parent.mkdir(parents=True, exist_ok=True)
                    mark.write_text(str(moved), encoding="utf-8")
                    log(f"wikisource prune {token}: moved {moved} to withdrawn/pairs/")
            for token, keep in WIKISOURCE_CAPS.items():
                moved = cap_work_pairs(root, "wikisource", token, keep)
                if moved:
                    log(f"wikisource cap {token}: kept {keep}, moved {moved} to withdrawn/pairs/")
            works = []  # (url, title hint): targeted on-topic works first, then the catalog's own pages
            for lang, terms in WIKISOURCE_TARGETS.items():
                for term in terms:
                    works += [(u, term) for u in ws.discover(f, lang, term)]
            works += [(u, "") for u in extra_wikisource or []]
            works += [(e["url"], e.get("title", "")) for e in cat if e.get("source") == "wikisource"]
            seen_idx = set()
            for w, hint in dict.fromkeys(works):
                if full():
                    break
                if any(t in w for t in WIKISOURCE_CAPS):
                    continue
                try:
                    pages, year = ws.index_pages(f, w)
                except BudgetExceeded:
                    raise
                except Exception as ex:  # noqa: BLE001
                    stats["errors"] += 1; log(f"wikisource {w}: {ex}"); continue
                key = pages[0].rsplit("/", 1)[0] if pages else w
                if key in seen_idx:
                    continue
                seen_idx.add(key)
                title = hint or unquote(w.rsplit("/", 1)[-1]).replace("_", " ")
                done = 0
                for pg in pages:
                    if full() or done >= max_pages_per_item:
                        break
                    if any(t in pg for t in WIKISOURCE_CAPS) or sink.exists("wikisource", ws.pair_id(pg)):
                        continue
                    try:
                        p = ws.pair(f, pg, title, year)
                    except BudgetExceeded:
                        raise
                    except (ConnectionError, PermissionError, ValueError) as ex:
                        stats["errors"] += 1; log(f"wikisource {pg}: {ex}"); continue
                    if p:
                        sink.save(p); bump(p.source); done += 1
        runners = {"wikisource": run_wikisource, "archive": run_archive, "wellcome": run_wellcome}
        order = [x for x in sources if x in runners]
        for i, src in enumerate(order):
            share["until"] = stats["pairs"] + max(1, (max_pairs - stats["pairs"]) // (len(order) - i))
            runners[src]()
    except BudgetExceeded as ex:
        stats["stopped"] = str(ex)
    return stats


# --------------------------------------------------------------------------- report
def pairs_report(root: Path) -> dict:
    """Counts by source / era / script / license over page pairs (.json) and HTR line shards (index.jsonl).
    Page pairs saved before era/script existed are dated from the harvest catalog entry they came from."""
    from collections import Counter
    from .sink import read_jsonl
    cat = list(read_jsonl(root / "catalog.jsonl"))

    def cat_year(pid: str):
        key = pid.split("_", 1)[1].rsplit("_", 1)[0]
        for e in cat:
            if key and key in e.get("url", ""):
                return year_from(e.get("year"), (e.get("meta") or {}).get("production"), e.get("license_basis"))
        return None

    out = {k: Counter() for k in ("source", "era", "script", "license", "source_era", "source_script")}
    units = Counter()
    for j in sorted((root / "pairs").glob("*/*.json")):
        try:
            m = json.loads(j.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if "pair_id" not in m:  # htr_*/SAMPLE_LOG.json
            continue
        src = m.get("source", j.parent.name)
        year = m.get("year") or (cat_year(m["pair_id"]) if src in ("wellcome", "archive") else None) \
            or title_year(m.get("image_url", ""))
        era = m.get("era") if m.get("era") not in (None, "unknown") else era_of(year)
        script = m.get("script") or "print"
        lic = f"img:{m.get('image_license')}/txt:{m.get('text_license')}"
        n = max(1, len(m.get("lines") or [])) if m.get("granularity") == "line" else 1
        for k, v in (("source", src), ("era", era), ("script", script), ("license", lic),
                     ("source_era", f"{src}|{era}"), ("source_script", f"{src}|{script}")):
            out[k][v] += 1
        units[f"{src}:lines"] += len(m.get("lines") or [])
    for idx in sorted((root / "pairs").glob("htr_*/index.jsonl")):
        src = idx.parent.name
        for r in read_jsonl(idx):
            lic = f"img:{r.get('image_license')}/txt:{r.get('text_license')}"
            for k, v in (("source", src), ("era", r.get("era")), ("script", r.get("script")), ("license", lic),
                         ("source_era", f"{src}|{r.get('era')}"), ("source_script", f"{src}|{r.get('script')}")):
                out[k][v] += 1
    res = {k: dict(sorted(v.items(), key=lambda kv: -kv[1])) for k, v in out.items()}
    res["page_pair_lines"] = dict(units)
    return res
