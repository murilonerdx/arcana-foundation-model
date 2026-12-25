"""Phase B — document discovery & catalog.

Usage:
    python -m arcana.inventory --root "D:/Espiritualidade" --out data/inventory

Incremental: entries are cached by (rel_path, size, mtime); unchanged files are not re-hashed.
Never modifies or deletes source files. Duplicates are linked, never removed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from .taxonomy import classify, is_private, is_ritual_template
from .textutil import guess_language, jaccard, normalize_title, quality_score, shingles

DOC_EXT = {"pdf", "epub", "docx", "doc", "txt", "md", "html", "htm", "xml", "csv", "xlsx", "rtf", "odt"}
IMG_EXT = {"png", "jpg", "jpeg", "tif", "tiff", "bmp", "webp", "gif"}
ARCHIVE_EXT = {"zip", "rar", "7z"}
MEDIA_EXT = {"mp3", "mp4", "wav", "m4a"}
TEXT_SAMPLE_PAGES = 5


def sha256(path: Path, buf: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(buf):
            h.update(chunk)
    return h.hexdigest()


def kind_of(ext: str) -> str:
    if ext in DOC_EXT:
        return "document"
    if ext in IMG_EXT:
        return "image"
    if ext in ARCHIVE_EXT:
        return "archive"
    if ext in MEDIA_EXT:
        return "media"
    return "other"


def probe_pdf(path: Path) -> dict:
    import fitz  # PyMuPDF

    out = {"pages": None, "meta_title": None, "meta_author": None, "meta_year": None,
           "sample_chars": 0, "chars_per_page": 0.0, "has_text_layer": False, "sample": ""}
    with fitz.open(path) as doc:
        out["pages"] = doc.page_count
        md = doc.metadata or {}
        out["meta_title"] = (md.get("title") or "").strip() or None
        out["meta_author"] = (md.get("author") or "").strip() or None
        cd = md.get("creationDate") or ""
        out["meta_year"] = cd[2:6] if cd.startswith("D:") and cd[2:6].isdigit() else None
        n = doc.page_count
        if n == 0:
            return out
        # sample spread pages (skip covers): 1, 25%, 50%, 75%, last-1
        idx = sorted({min(n - 1, i) for i in [1, n // 4, n // 2, (3 * n) // 4, n - 2] if i >= 0})[:TEXT_SAMPLE_PAGES]
        texts = [doc[i].get_text("text") for i in idx]
        sample = "\n".join(texts)
        out["sample_chars"] = len(sample)
        out["chars_per_page"] = round(len(sample) / max(len(idx), 1), 1)
        out["has_text_layer"] = out["chars_per_page"] >= 200
        out["sample"] = sample
    return out


def probe_docx(path: Path) -> dict:
    import docx

    d = docx.Document(str(path))
    text = "\n".join(p.text for p in d.paragraphs)
    cp = d.core_properties
    return {"pages": None, "meta_title": cp.title or None, "meta_author": cp.author or None,
            "meta_year": str(cp.created.year) if cp.created else None,
            "sample_chars": len(text), "chars_per_page": None, "has_text_layer": len(text) > 200,
            "sample": text[:20000], "total_chars": len(text)}


def probe_epub(path: Path) -> dict:
    import ebooklib
    from ebooklib import epub
    import re

    book = epub.read_epub(str(path))
    parts = [re.sub(r"<[^>]+>", " ", it.get_content().decode("utf-8", "ignore"))
             for it in book.get_items_of_type(ebooklib.ITEM_DOCUMENT)]
    text = " ".join(parts)
    t = book.get_metadata("DC", "title")
    a = book.get_metadata("DC", "creator")
    return {"pages": None, "meta_title": t[0][0] if t else None, "meta_author": a[0][0] if a else None,
            "meta_year": None, "sample_chars": len(text), "chars_per_page": None,
            "has_text_layer": len(text) > 200, "sample": text[:20000], "total_chars": len(text)}


def probe_text(path: Path) -> dict:
    raw = path.read_bytes()[:2_000_000]
    text = raw.decode("utf-8", "ignore")
    return {"pages": None, "meta_title": None, "meta_author": None, "meta_year": None,
            "sample_chars": len(text), "chars_per_page": None, "has_text_layer": len(text) > 50,
            "sample": text[:20000]}


PROBES = {"pdf": probe_pdf, "docx": probe_docx, "epub": probe_epub,
          "txt": probe_text, "md": probe_text, "html": probe_text, "htm": probe_text,
          "xml": probe_text, "csv": probe_text}


def build_entry(root: Path, path: Path) -> dict:
    rel = path.relative_to(root).as_posix()
    st = path.stat()
    ext = path.suffix.lower().lstrip(".")
    e = {
        "rel_path": rel, "name": path.name, "ext": ext, "kind": kind_of(ext),
        "size_bytes": st.st_size, "mtime": int(st.st_mtime),
        "sha256": None, "pages": None, "language": "unk",
        "title": None, "author": None, "year": None, "publisher": None,
        "categories": [], "private": is_private(rel),  # stays True for Astral/Rituais: opt-in happens at use time
        "ritual_template": is_ritual_template(rel),
        "has_text_layer": None, "needs_ocr": None, "chars_per_page": None,
        "sample_chars": 0, "text_quality": None,
        "status": "cataloged", "errors": [],
        "review_status": "pending",
    }
    try:
        e["sha256"] = sha256(path)
    except Exception as ex:  # noqa: BLE001
        e["errors"].append(f"hash: {type(ex).__name__}: {ex}")
    sample = ""
    probe = PROBES.get(ext)
    if probe:
        try:
            p = probe(path)
            sample = p.pop("sample", "")
            e["pages"] = p.get("pages")
            e["title"] = p.get("meta_title")
            e["author"] = p.get("meta_author")
            e["year"] = p.get("meta_year")
            e["has_text_layer"] = p.get("has_text_layer")
            e["chars_per_page"] = p.get("chars_per_page")
            e["sample_chars"] = p.get("sample_chars", 0)
            e["needs_ocr"] = (ext == "pdf" and not p.get("has_text_layer"))
            e["language"] = guess_language(sample)
            e["text_quality"] = quality_score(sample) if sample else 0.0
        except Exception as ex:  # noqa: BLE001
            e["errors"].append(f"probe: {type(ex).__name__}: {str(ex)[:200]}")
            e["status"] = "error"
    elif e["kind"] == "image":
        e["needs_ocr"] = True
    e["categories"] = classify(rel, sample)
    if not e["title"] or len(e["title"]) < 4 or e["title"].lower().startswith(("microsoft", "untitled", "documento")):
        e["title"] = Path(rel).stem
    return e


def find_duplicates(entries: list[dict]) -> dict:
    by_hash = defaultdict(list)
    for e in entries:
        if e.get("sha256"):
            by_hash[e["sha256"]].append(e["rel_path"])
    exact = [v for v in by_hash.values() if len(v) > 1]

    # near-duplicates / other editions: normalized title shingle jaccard (documents only)
    docs = [e for e in entries if e["kind"] == "document"]
    keys = {e["rel_path"]: shingles(normalize_title(e["name"]), 2) for e in docs}
    seen_exact = {p for grp in exact for p in grp[1:]}
    near = []
    paths = [e["rel_path"] for e in docs if e["rel_path"] not in seen_exact]
    sizes = {e["rel_path"]: e["size_bytes"] for e in docs}
    for i, a in enumerate(paths):
        for b in paths[i + 1:]:
            s = jaccard(keys[a], keys[b])
            if s >= 0.6:
                near.append({"a": a, "b": b, "title_sim": round(s, 2),
                             "size_ratio": round(min(sizes[a], sizes[b]) / max(sizes[a], sizes[b], 1), 2),
                             "relation": "possible_same_work_or_edition", "review_status": "pending"})
    return {"exact_groups": exact, "near_pairs": near}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="data/inventory")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)

    root = Path(args.root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cat_path = out / "catalog.jsonl"

    cache = {}
    if cat_path.exists():
        for line in cat_path.open(encoding="utf-8"):
            e = json.loads(line)
            cache[e["rel_path"]] = e

    files = sorted(p for p in root.rglob("*") if p.is_file())
    if args.limit:
        files = files[: args.limit]
    entries, reused, t0 = [], 0, time.time()
    tmp = cat_path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for i, p in enumerate(files, 1):
            rel = p.relative_to(root).as_posix()
            st = p.stat()
            c = cache.get(rel)
            if c and c["size_bytes"] == st.st_size and c["mtime"] == int(st.st_mtime) and c.get("sha256"):
                e, reused = c, reused + 1
            else:
                e = build_entry(root, p)
            entries.append(e)
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
            if i % 50 == 0:
                f.flush()
                print(f"[{i}/{len(files)}] {time.time() - t0:.0f}s reused={reused}", flush=True)
    os.replace(tmp, cat_path)  # atomic: previous catalog kept until new one is complete

    dups = find_duplicates(entries)
    (out / "duplicates.json").write_text(json.dumps(dups, ensure_ascii=False, indent=1), encoding="utf-8")

    cols = ["rel_path", "ext", "kind", "size_bytes", "pages", "language", "title", "author", "year",
            "categories", "private", "ritual_template", "has_text_layer", "needs_ocr", "chars_per_page", "text_quality",
            "status", "errors", "sha256"]
    with (out / "catalog.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for e in entries:
            row = dict(e)
            row["categories"] = "|".join(e["categories"])
            row["errors"] = " ; ".join(e["errors"])
            w.writerow(row)

    docs = [e for e in entries if e["kind"] == "document"]
    pdfs = [e for e in entries if e["ext"] == "pdf"]
    cats = Counter(c for e in docs for c in e["categories"])
    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "root": str(root), "files": len(entries), "reused_from_cache": reused,
        "total_bytes": sum(e["size_bytes"] for e in entries),
        "by_ext": dict(Counter(e["ext"] for e in entries).most_common()),
        "by_kind": dict(Counter(e["kind"] for e in entries)),
        "pdf_pages_total": sum(e["pages"] or 0 for e in pdfs),
        "pdf_with_text_layer": sum(1 for e in pdfs if e["has_text_layer"]),
        "pdf_needs_ocr": sum(1 for e in pdfs if e["needs_ocr"]),
        "languages": dict(Counter(e["language"] for e in docs)),
        "categories": dict(cats.most_common()),
        "private_files": sum(1 for e in entries if e["private"]),
        "errors": sum(1 for e in entries if e["errors"]),
        "exact_duplicate_groups": len(dups["exact_groups"]),
        "exact_duplicate_extra_files": sum(len(g) - 1 for g in dups["exact_groups"]),
        "near_duplicate_pairs": len(dups["near_pairs"]),
        "avg_text_quality_pdf_text": round(sum(e["text_quality"] or 0 for e in pdfs if e["has_text_layer"]) /
                                           max(1, sum(1 for e in pdfs if e["has_text_layer"])), 3),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
