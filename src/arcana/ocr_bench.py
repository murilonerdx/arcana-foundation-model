"""Phase C — OCR engine comparison on real pages of the corpus.

Method: take PDF pages that HAVE a good text layer (reference), render them to image, OCR them,
and compare OCR output to the reference (character-level similarity, word recall, speed).
Also runs OCR on scanned pages (no reference) and reports mean confidence only.

Engines tried: rapidocr (onnx, local), tesseract (if binary installed). Others (Docling, MinerU,
vision LLMs) are listed in docs/DECISIONS.md as candidates for Colab GPU tests.

Usage:
    python -m arcana.ocr_bench --root D:/Espiritualidade --catalog data/inventory/catalog.jsonl \
        --out data/ocr_bench --docs 12 --pages-per-doc 2
"""
from __future__ import annotations

import argparse
import difflib
import json
import random
import re
import shutil
import statistics
import time
from pathlib import Path

from .extract import ocr_image_bytes
from .textutil import quality_score

_W = re.compile(r"[^\W\d_]{3,}", re.UNICODE)


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", t).strip().lower()


def char_sim(a: str, b: str) -> float:
    return round(difflib.SequenceMatcher(None, norm(a)[:4000], norm(b)[:4000], autojunk=False).ratio(), 3)


def word_recall(ref: str, hyp: str) -> float:
    r = [w.lower() for w in _W.findall(ref)]
    h = set(w.lower() for w in _W.findall(hyp))
    return round(sum(1 for w in r if w in h) / max(len(r), 1), 3)


def tesseract_ocr(png: bytes, lang: str = "por+eng") -> tuple[str, float]:
    import io
    import pytesseract
    from PIL import Image

    img = Image.open(io.BytesIO(png))
    return pytesseract.image_to_string(img, lang=lang), -1.0


def main(argv=None) -> int:
    import fitz

    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--catalog", default="data/inventory/catalog.jsonl")
    ap.add_argument("--out", default="data/ocr_bench")
    ap.add_argument("--docs", type=int, default=12)
    ap.add_argument("--pages-per-doc", type=int, default=2)
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    rnd = random.Random(args.seed)
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cat = [json.loads(l) for l in open(args.catalog, encoding="utf-8")]
    pdfs = [e for e in cat if e["ext"] == "pdf" and not e["private"] and (e["pages"] or 0) >= 4 and not e["errors"]
            and (root / e["rel_path"]).exists()]  # skip files not uploaded yet
    with_text = [e for e in pdfs if e["has_text_layer"] and (e["text_quality"] or 0) >= 0.8]
    scanned = [e for e in pdfs if e["needs_ocr"]]
    rnd.shuffle(with_text)
    rnd.shuffle(scanned)

    engines = {"rapidocr": ocr_image_bytes}
    if shutil.which("tesseract"):
        engines["tesseract"] = tesseract_ocr

    rows = []
    for e in with_text[: args.docs]:
        with fitz.open(root / e["rel_path"]) as doc:
            for pi in rnd.sample(range(1, doc.page_count - 1), min(args.pages_per_doc, doc.page_count - 2)):
                page = doc[pi]
                ref = page.get_text("text")
                if len(ref.strip()) < 300:
                    continue
                png = page.get_pixmap(dpi=args.dpi).tobytes("png")
                for name, fn in engines.items():
                    t0 = time.time()
                    try:
                        hyp, conf = fn(png)
                        err = None
                    except Exception as ex:  # noqa: BLE001
                        hyp, conf, err = "", 0.0, f"{type(ex).__name__}: {ex}"
                    rows.append({"set": "with_reference", "engine": name, "doc": e["rel_path"], "page": pi + 1,
                                 "lang": e["language"], "char_sim": char_sim(ref, hyp),
                                 "word_recall": word_recall(ref, hyp), "conf": conf,
                                 "sec": round(time.time() - t0, 2), "error": err})
                    print(rows[-1], flush=True)
    for e in scanned[: max(4, args.docs // 2)]:
        with fitz.open(root / e["rel_path"]) as doc:
            for pi in rnd.sample(range(doc.page_count), min(args.pages_per_doc, doc.page_count)):
                png = doc[pi].get_pixmap(dpi=args.dpi).tobytes("png")
                for name, fn in engines.items():
                    t0 = time.time()
                    try:
                        hyp, conf = fn(png)
                        err = None
                    except Exception as ex:  # noqa: BLE001
                        hyp, conf, err = "", 0.0, f"{type(ex).__name__}: {ex}"
                    rows.append({"set": "scanned_no_reference", "engine": name, "doc": e["rel_path"],
                                 "page": pi + 1, "chars": len(hyp), "conf": conf,
                                 "quality_heuristic": quality_score(hyp), "sec": round(time.time() - t0, 2),
                                 "error": err})
                    print(rows[-1], flush=True)

    (out / "ocr_bench_rows.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows),
                                             encoding="utf-8")
    summ = {"engines_available": list(engines), "tesseract_installed": bool(shutil.which("tesseract")),
            "dpi": args.dpi, "seed": args.seed, "results": {}}
    for name in engines:
        ref_rows = [r for r in rows if r["engine"] == name and r["set"] == "with_reference" and not r["error"]]
        sc_rows = [r for r in rows if r["engine"] == name and r["set"] == "scanned_no_reference" and not r["error"]]
        summ["results"][name] = {
            "pages_with_reference": len(ref_rows),
            "char_sim_mean": round(statistics.mean(r["char_sim"] for r in ref_rows), 3) if ref_rows else None,
            "word_recall_mean": round(statistics.mean(r["word_recall"] for r in ref_rows), 3) if ref_rows else None,
            "sec_per_page_mean": round(statistics.mean(r["sec"] for r in ref_rows + sc_rows), 2) if ref_rows + sc_rows else None,
            "scanned_pages": len(sc_rows),
            "scanned_conf_mean": round(statistics.mean(r["conf"] for r in sc_rows), 3) if sc_rows else None,
            "scanned_quality_heuristic_mean": round(statistics.mean(r["quality_heuristic"] for r in sc_rows), 3) if sc_rows else None,
        }
    (out / "ocr_bench_summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
