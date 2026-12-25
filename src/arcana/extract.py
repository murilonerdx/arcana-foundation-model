"""Phase C — page-level text extraction with OCR fallback and provenance.

For each document writes  <out>/<sha256[:16]>.jsonl  with one record per page:
  {doc_id, rel_path, page (1-based), method, text, chars, quality, ocr_conf, flags}

- PDF page with text layer  -> PyMuPDF text (method=pdf_text)
- PDF page without text     -> render 200dpi -> RapidOCR (method=rapidocr)
- DOCX/EPUB/TXT/MD           -> whole text split into pseudo-pages of ~3000 chars
Original files are never modified. Page images are NOT written by default (disk is limited);
pass --save-images to keep rendered OCR pages for audit.

Usage:
    python -m arcana.extract --root D:/Espiritualidade --catalog data/inventory/catalog.jsonl \
        --out data/extracted --select sample.txt
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

from .textutil import quality_score

MIN_TEXT_CHARS = 80
_ocr_engine = None

SUSPECT = re.compile(r"[^\w\s.,;:!?()\[\]{}'\"«»“”‘’\-–—/\\%&@#*+=<>°ºª§$€£|~^`]", re.UNICODE)


def ocr_engine():
    global _ocr_engine
    if _ocr_engine is None:
        from rapidocr import RapidOCR
        _ocr_engine = RapidOCR()
    return _ocr_engine


def ocr_image_bytes(png: bytes) -> tuple[str, float]:
    """Return (text, mean_confidence). Lines are ordered top-to-bottom, left-to-right."""
    res = ocr_engine()(png)
    txts = list(getattr(res, "txts", None) or [])
    scores = list(getattr(res, "scores", None) or [])
    boxes = getattr(res, "boxes", None)
    if not txts:
        return "", 0.0
    if boxes is not None and len(boxes) == len(txts):
        order = sorted(range(len(txts)), key=lambda i: (round(float(boxes[i][0][1]) / 12), float(boxes[i][0][0])))
        txts = [txts[i] for i in order]
        scores = [scores[i] for i in order] if scores else scores
    conf = float(sum(scores) / len(scores)) if scores else 0.0
    return "\n".join(txts), round(conf, 3)


def flags_for(text: str) -> list[str]:
    f = []
    if not text.strip():
        f.append("empty")
    sus = len(SUSPECT.findall(text))
    if text and sus / max(len(text), 1) > 0.02:
        f.append("suspect_chars")  # symbols, non-latin scripts, possible enochian glyph misreads
    if re.search(r"[\u0590-\u05FF]", text):
        f.append("hebrew")
    if re.search(r"[\u0370-\u03FF]", text):
        f.append("greek")
    return f


def extract_pdf(path: Path, dpi: int = 200, force_ocr: bool = False, save_images: Path | None = None,
                max_pages: int = 0, no_ocr: bool = False):
    import fitz

    with fitz.open(path) as doc:
        n = doc.page_count if not max_pages else min(max_pages, doc.page_count)
        for i in range(n):
            page = doc[i]
            text = "" if force_ocr else page.get_text("text")
            method, conf = "pdf_text", None
            if len(text.strip()) < MIN_TEXT_CHARS and no_ocr:
                method = "pending_ocr"  # left for the VLM OCR pass (arcana.ocr2 reocr)
            elif len(text.strip()) < MIN_TEXT_CHARS:
                pix = page.get_pixmap(dpi=dpi)
                png = pix.tobytes("png")
                if save_images:
                    save_images.mkdir(parents=True, exist_ok=True)
                    (save_images / f"p{i + 1:04d}.png").write_bytes(png)
                o_text, conf = ocr_image_bytes(png)
                if len(o_text.strip()) > len(text.strip()):
                    text, method = o_text, "rapidocr"
                elif not text.strip():
                    method = "rapidocr_empty"
            yield i + 1, method, text, conf


def extract_flat(path: Path, ext: str, chunk: int = 3000):
    if ext == "docx":
        import docx
        text = "\n".join(p.text for p in docx.Document(str(path)).paragraphs)
    elif ext == "epub":
        import ebooklib
        from ebooklib import epub
        book = epub.read_epub(str(path))
        text = "\n".join(re.sub(r"<[^>]+>", " ", it.get_content().decode("utf-8", "ignore"))
                         for it in book.get_items_of_type(ebooklib.ITEM_DOCUMENT))
    else:
        text = path.read_text(encoding="utf-8", errors="ignore")
    paras, buf, page = text.split("\n"), [], 1
    for p in paras:
        buf.append(p)
        if sum(len(x) for x in buf) >= chunk:
            yield page, f"{ext}_text", "\n".join(buf), None
            buf, page = [], page + 1
    if buf:
        yield page, f"{ext}_text", "\n".join(buf), None


def extract_image(path: Path):
    text, conf = ocr_image_bytes(path.read_bytes())
    yield 1, "rapidocr", text, conf


def extract_doc(root: Path, entry: dict, out_dir: Path, **kw) -> dict:
    path = root / entry["rel_path"]
    doc_id = entry["sha256"][:16]
    out = out_dir / f"{doc_id}.jsonl"
    done = out_dir / f"{doc_id}.done"
    if done.exists():
        return json.loads(done.read_text(encoding="utf-8"))
    ext = entry["ext"]
    if ext == "pdf":
        gen = extract_pdf(path, save_images=(out_dir / "pages" / doc_id) if kw.get("save_images") else None,
                          max_pages=kw.get("max_pages", 0), no_ocr=kw.get("no_ocr", False))
    elif ext in ("docx", "epub", "txt", "md"):
        gen = extract_flat(path, ext)
    elif entry["kind"] == "image":
        gen = extract_image(path)
    else:
        return {"doc_id": doc_id, "status": "skipped_unsupported", "rel_path": entry["rel_path"]}
    t0, stats = time.time(), {"pages": 0, "ocr_pages": 0, "chars": 0, "q_sum": 0.0, "low_q_pages": 0}
    tmp = out.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for page, method, text, conf in gen:
            q = quality_score(text)
            rec = {"doc_id": doc_id, "sha256": entry["sha256"], "rel_path": entry["rel_path"], "page": page,
                   "method": method, "text": text, "chars": len(text), "quality": q, "ocr_conf": conf,
                   "flags": flags_for(text), "review_status": "unvalidated"}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            stats["pages"] += 1
            stats["ocr_pages"] += method.startswith("rapidocr")
            stats["pending_ocr"] = stats.get("pending_ocr", 0) + (method == "pending_ocr")
            stats["chars"] += len(text)
            stats["q_sum"] += q
            stats["low_q_pages"] += q < 0.5
    tmp.replace(out)
    summary = {"doc_id": doc_id, "rel_path": entry["rel_path"], "status": "extracted",
               "pages": stats["pages"], "ocr_pages": stats["ocr_pages"], "chars": stats["chars"],
               "mean_quality": round(stats["q_sum"] / max(stats["pages"], 1), 3),
               "low_quality_pages": stats["low_q_pages"], "elapsed_s": round(time.time() - t0, 1)}
    done.write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
    return summary


def _safe_extract(root: str, e: dict, out: str, kw: dict) -> dict:
    try:
        return extract_doc(Path(root), e, Path(out), **kw)
    except Exception as ex:  # noqa: BLE001
        return {"doc_id": e["sha256"][:16], "rel_path": e["rel_path"], "status": "error",
                "error": f"{type(ex).__name__}: {str(ex)[:300]}"}


def _report(log, i: int, n: int, s: dict, e: dict) -> None:
    log.write(json.dumps(s, ensure_ascii=False) + "\n")
    log.flush()
    print(f"[{i}/{n}] {s.get('status')} {s.get('pages', '')}p ocr={s.get('ocr_pages', '')} "
          f"q={s.get('mean_quality', '')} {e['rel_path'][:80]}", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--catalog", default="data/inventory/catalog.jsonl")
    ap.add_argument("--out", default="data/extracted")
    ap.add_argument("--select", help="file with rel_paths (one per line); default = all non-private docs")
    ap.add_argument("--include-private", action="store_true")
    ap.add_argument("--allow-ritual-templates", action="store_true",
                    help="also extract the private Astral/Rituais folder (ritual-structure reference only; output must go through arcana.ritual_templates scrub before any other use). Default: excluded")
    ap.add_argument("--max-pages", type=int, default=0)
    ap.add_argument("--save-images", action="store_true")
    ap.add_argument("--workers", type=int, default=1, help="parallel processes (OCR is CPU-bound)")
    ap.add_argument("--no-ocr", action="store_true", help="text layer only; mark scanned pages pending_ocr for ocr2")
    args = ap.parse_args(argv)

    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cat = [json.loads(l) for l in open(args.catalog, encoding="utf-8")]
    if args.select:
        want = {l.strip() for l in open(args.select, encoding="utf-8") if l.strip()}
        cat = [e for e in cat if e["rel_path"] in want]
    else:
        cat = [e for e in cat if e["kind"] in ("document", "image")]
    if not args.include_private:
        from .taxonomy import excluded
        cat = [e for e in cat if not excluded(e["rel_path"], e["private"], args.allow_ritual_templates)]
    # files not present yet (upload still running) are skipped; a later run picks them up.
    # Filter BEFORE dedup so a present copy wins over an absent duplicate path.
    present = [e for e in cat if (root / e["rel_path"]).exists()]
    # one copy per exact-duplicate group
    seen, todo = set(), []
    for e in present:
        if e.get("sha256") and e["sha256"] not in seen:
            seen.add(e["sha256"])
            todo.append(e)
    missing = {e["sha256"] for e in cat if e.get("sha256")} - seen
    pending = [e for e in todo if not (out / f"{e['sha256'][:16]}.done").exists()]
    print(f"docs: {len(todo)} present ({len(todo) - len(pending)} already done), {len(missing)} not present yet",
          flush=True)
    log = (out / "extract_log.jsonl").open("a", encoding="utf-8")
    kw = {"max_pages": args.max_pages, "save_images": args.save_images, "no_ocr": args.no_ocr}
    if args.workers > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(args.workers) as ex:
            futs = {ex.submit(_safe_extract, str(root), e, str(out), kw): e for e in pending}
            for i, fut in enumerate(as_completed(futs), 1):
                _report(log, i, len(pending), fut.result(), futs[fut])
    else:
        for i, e in enumerate(pending, 1):
            _report(log, i, len(pending), _safe_extract(str(root), e, str(out), kw), e)
    return 0


if __name__ == "__main__":
    sys.exit(main())
