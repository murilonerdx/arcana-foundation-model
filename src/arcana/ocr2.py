"""OCR v2 — page audit + modern vision-language OCR (Colab GPU) + cross-check against hallucination.

  audit  [CPU]  scores every extracted page with signals that catch "OCR garbage":
                corpus-vocabulary hit rate (vocab learned from clean text-layer pages of the same corpus),
                symbol/odd-char ratio, broken-word ratio, repeated-char runs, very short lines, engine conf.
                Verdict per page: good | suspect | garbage | empty. Writes ocr_audit.jsonl + per-doc summary.
  reocr  [GPU]  re-transcribes flagged pages (or every OCR'd page) with a VLM through vLLM
                (default Qwen/Qwen2.5-VL-7B-Instruct; any vLLM-supported VLM, e.g. an olmOCR checkpoint).
                Prompt demands a literal transcription: no translation, no correction, no invention,
                [ilegível] for unreadable parts, archaic spellings and Latin/Hebrew/Enochian kept as printed.
  Cross-check:  the VLM text is compared with the previous text (text layer or RapidOCR). If the previous
                text was decent but the two disagree strongly, the page is flagged `vlm_disagreement`
                (possible VLM hallucination) and BOTH versions are kept for review.

Originals are never discarded: before a doc file is rewritten, the previous version is copied to
04_EXTRACTED_TEXT/_versions/<doc_id>.v<N>.jsonl. `.done` summaries are updated.

    python -m arcana.ocr2 audit --extracted $ROOT/04_EXTRACTED_TEXT
    python -m arcana.ocr2 reocr --extracted $ROOT/04_EXTRACTED_TEXT --raw $RAW \
        --only-flagged --model Qwen/Qwen2.5-VL-7B-Instruct
"""
from __future__ import annotations

import argparse
import base64
import difflib
import json
import os
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from .rag import fold
from .textutil import quality_score

WORD = re.compile(r"[A-Za-zÀ-ÿ]+")
ODD = re.compile(r"[^\w\s.,;:!?()\[\]'\"«»“”‘’\-–—/%&*+=°ºª§]", re.U)
VLM_PROMPT = ("Transcreva fielmente TODO o texto desta página de livro/manuscrito, na ordem de leitura. "
              "Regras: não traduza, não corrija, não modernize a grafia e não invente nada; mantenha latim, "
              "hebraico, grego e palavras enoquianas exatamente como impressos; preserve quebras de parágrafo; "
              "tabelas como linhas de texto separadas por ' | '; use [ilegível] onde não for possível ler; "
              "ignore números de página e cabeçalhos repetidos. Responda só com a transcrição.")


def doc_files(extracted: Path):
    return [f for f in sorted(extracted.glob("*.jsonl")) if f.name not in ("extract_log.jsonl", "ocr_audit.jsonl")]


def build_vocab(extracted: Path, max_docs: int = 400) -> set[str]:
    """Vocabulary from clean text-layer pages: the corpus itself defines what a 'real word' is
    (works for PT/EN/ES/LA and archaic spellings without external dictionaries)."""
    cnt = Counter()
    for f in doc_files(extracted)[:max_docs]:
        for l in f.open(encoding="utf-8"):
            p = json.loads(l)
            if p["method"] == "pdf_text" and p["quality"] >= 0.9:
                cnt.update(w for w in (fold(x) for x in WORD.findall(p["text"])) if len(w) > 2)
    return {w for w, c in cnt.items() if c >= 3}


def page_signals(text: str, vocab: set[str], conf: float | None) -> dict:
    words = [fold(w) for w in WORD.findall(text)]
    long_words = [w for w in words if len(w) > 2]
    lines = [l for l in text.splitlines() if l.strip()]
    s = {
        "chars": len(text),
        "vocab_hit": round(sum(w in vocab for w in long_words) / len(long_words), 3) if long_words else 0.0,
        "odd_ratio": round(len(ODD.findall(text)) / max(len(text), 1), 4),
        "short_word_ratio": round(sum(len(w) <= 2 for w in words) / max(len(words), 1), 3),
        "repeat_runs": len(re.findall(r"(.)\1{4,}", text)),
        "short_lines": round(sum(len(l.strip()) < 15 for l in lines) / max(len(lines), 1), 3),
        "conf": conf,
        "quality": quality_score(text),
    }
    if s["chars"] < 40:
        v = "empty"
    elif s["vocab_hit"] < 0.45 or s["odd_ratio"] > 0.05 or s["repeat_runs"] > 3 or (conf is not None and conf < 0.6):
        v = "garbage"
    elif s["vocab_hit"] < 0.7 or s["odd_ratio"] > 0.02 or s["short_word_ratio"] > 0.45 or s["short_lines"] > 0.6:
        v = "suspect"
    else:
        v = "good"
    s["verdict"] = v
    return s


def cmd_audit(a) -> int:
    ext = Path(a.extracted)
    vocab = build_vocab(ext)
    print(f"vocab: {len(vocab)} words from clean text-layer pages", flush=True)
    per_doc = defaultdict(Counter)
    by_method = defaultdict(Counter)
    out = ext / "ocr_audit.jsonl.tmp"  # written whole, then renamed: a reader never sees a half-written audit
    with out.open("w", encoding="utf-8") as f:
        for df in doc_files(ext):
            for l in df.open(encoding="utf-8"):
                p = json.loads(l)
                s = page_signals(p["text"], vocab, p.get("ocr_conf"))
                per_doc[p["doc_id"]][s["verdict"]] += 1
                by_method[p["method"].split(":")[0]][s["verdict"]] += 1
                f.write(json.dumps({"doc_id": p["doc_id"], "page": p["page"], "method": p["method"],
                                    "rel_path": p["rel_path"], **s}, ensure_ascii=False) + "\n")
    bad_docs = {d: dict(c) for d, c in per_doc.items()
                if (c["garbage"] + c["empty"] + c["suspect"]) / max(sum(c.values()), 1) > 0.2}
    summary = {"pages": sum(sum(c.values()) for c in per_doc.values()), "docs": len(per_doc),
               "by_method": {m: dict(c) for m, c in by_method.items()},
               "docs_needing_reocr": len(bad_docs), "vocab_size": len(vocab),
               "created": time.strftime("%F %T")}
    out.replace(ext / "ocr_audit.jsonl")
    (ext / "ocr_audit_summary.json").write_text(json.dumps({**summary, "bad_docs": bad_docs}, indent=1),
                                                encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


# Candidate open-source OCR VLMs (all served by vLLM). Picked by an on-corpus bake-off, not by leaderboard.
# Public olmOCR-Bench (self/vendor-reported, modern English PDFs): Chandra OCR 2 ~85.9, olmOCR 2 ~82.4,
# PaddleOCR-VL ~80.0 (109 languages, fastest), dots.ocr ~79.1. olmOCR 2 is English-only -> excluded
# (corpus is mostly Portuguese + Latin). Chandra 2 license: modified OpenRAIL-M (free for small orgs/personal).
MODELS = {
    "rapidocr": {"id": "rapidocr (PP-OCR onnx, baseline)", "prompt": None, "max_len": 0},
    "chandra2": {"id": "datalab-to/chandra-ocr-2", "prompt": "OCR this image to markdown. Keep the original language and spelling exactly.", "max_len": 12288},
    "paddleocr_vl": {"id": "PaddlePaddle/PaddleOCR-VL", "prompt": "OCR:", "max_len": 8192},  # native vLLM impl; remote code clashes (no text_config)
    "qwen3vl8b": {"id": "Qwen/Qwen3-VL-8B-Instruct", "prompt": None, "max_len": 6144},
    "qwen25vl7b": {"id": "Qwen/Qwen2.5-VL-7B-Instruct", "prompt": None, "max_len": 6144},
}


def resolve_model(key: str) -> dict:
    if key in MODELS:
        return {"key": key, **MODELS[key]}
    return {"key": key.split("/")[-1], "id": key, "prompt": None, "max_len": 8192}  # any vLLM VLM by HF id


def clean_markup(t: str) -> str:
    """Strip markdown/HTML wrappers some OCR VLMs emit; keep line structure."""
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.S)
    # layout-OCR models (Chandra) caption pictures inside labelled blocks: that is generated prose, not
    # text on the page, so it must never reach the corpus
    t = re.sub(r"<(div|figure|section)[^>]*data-label=[\"'](?:Image|Figure|Picture|Diagram|Chart|Graphic|Photo)[\"'][^>]*>.*?</\1>",
               "", t, flags=re.S | re.I)
    t = re.sub(r"<img[^>]*>", "", t)
    t = re.sub(r"<figcaption[^>]*>.*?</figcaption>", "", t, flags=re.S | re.I)
    t = re.sub(r"</?(?:div|span|p|br|table|tr|td|th|thead|tbody|section|header|footer|figure)[^>]*>", "\n", t)
    t = re.sub(r"<img[^>]*>", "", t)
    t = re.sub(r"^```\w*|```$", "", t, flags=re.M)
    t = re.sub(r"</?(?:h[1-6]|b|i|u|em|strong|sup|sub|small|li|ul|ol|blockquote|math|a)\b[^>]*>", "", t, flags=re.I)
    t = re.sub(r"^#{1,6}\s*", "", t, flags=re.M)
    t = re.sub(r"\*\*|__", "", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


class VLM:
    def __init__(self, model_key: str):
        self.m = resolve_model(model_key)
        if model_key == "rapidocr":  # classic-OCR baseline in the bake-off (CPU, no vLLM)
            self.llm = None
            return
        from vllm import LLM, SamplingParams

        self.llm = LLM(model=self.m["id"], max_model_len=self.m["max_len"], gpu_memory_utilization=0.9,
                       limit_mm_per_prompt={"image": 1}, trust_remote_code=self.m.get("trust_remote_code", False))
        self.sp = SamplingParams(temperature=0.0, max_tokens=4096, repetition_penalty=1.05)

    def transcribe(self, pngs: list[bytes]) -> list[str]:
        if self.llm is None:
            from .extract import ocr_image_bytes
            return [ocr_image_bytes(b)[0] for b in pngs]
        prompt = self.m["prompt"] or VLM_PROMPT
        convs = [[{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b).decode()}},
            {"type": "text", "text": prompt}]}] for b in pngs]
        try:
            outs = [o.outputs[0].text for o in self.llm.chat(convs, self.sp, use_tqdm=False)]
        except Exception as ex:  # noqa: BLE001 — one unreadable image must not stop a 20k-page run
            print(f"batch failed ({type(ex).__name__}: {str(ex)[:120]}); retrying one by one", flush=True)
            outs = []
            for c in convs:
                try:
                    outs.append(self.llm.chat([c], self.sp, use_tqdm=False)[0].outputs[0].text)
                except Exception:  # noqa: BLE001
                    outs.append(None)
        self.last_raw = outs  # kept for audit: what the model really emitted (None = image failed)
        return [None if r is None else clean_markup(r) for r in outs]


def agreement(a: str, b: str) -> float:
    """Word-level similarity of two transcriptions (diacritics/case folded)."""
    wa, wb = fold(a).split(), fold(b).split()
    if not wa or not wb:
        return 0.0
    return round(difflib.SequenceMatcher(None, wa[:1500], wb[:1500], autojunk=False).ratio(), 3)


def char_sim(a: str, b: str) -> float:
    fa, fb = re.sub(r"\s+", " ", fold(a)).strip(), re.sub(r"\s+", " ", fold(b)).strip()
    if not fa or not fb:
        return 0.0
    return round(difflib.SequenceMatcher(None, fa[:6000], fb[:6000], autojunk=False).ratio(), 4)


def cmd_transcribe(a) -> int:
    """Worker for the bake-off: one model, one process (vLLM frees the GPU only on process exit)."""
    pages = json.loads(Path(a.pages).read_text(encoding="utf-8"))
    t0 = time.time()
    vlm = VLM(a.model)
    load_s = time.time() - t0
    t1 = time.time()
    texts = [t or "" for t in vlm.transcribe([Path(p["png"]).read_bytes() for p in pages])]
    dt = time.time() - t1
    Path(a.out).write_text(json.dumps({"model": a.model, "id": vlm.m["id"], "load_s": round(load_s, 1),
                                       "s_per_page": round(dt / max(len(pages), 1), 3),
                                       "texts": {p["key"]: t for p, t in zip(pages, texts)},
                                       "raw": {p["key"]: r for p, r in zip(pages, getattr(vlm, "last_raw", texts))}},
                                      ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


def cmd_bakeoff(a) -> int:
    """Rank OCR models on THIS corpus.
    ref pages  : pages with a clean native text layer, rendered to images -> OCR scored by char similarity
                 against the text layer (ground truth).
    scan pages : scanned pages (no ground truth) -> corpus-vocabulary hit rate + agreement with the other
                 models' consensus; an output much longer than the consensus is a hallucination signal."""
    import random
    import subprocess

    import fitz

    ext, raw, out = Path(a.extracted), Path(a.raw), Path(a.out)
    (out / "pages").mkdir(parents=True, exist_ok=True)
    rnd = random.Random(a.seed)
    ref, scan = [], []
    files = doc_files(ext)
    rnd.shuffle(files)
    for df in files:
        pages = [json.loads(l) for l in df.open(encoding="utf-8")]
        if not pages or not pages[0]["rel_path"].lower().endswith(".pdf") or not (raw / pages[0]["rel_path"]).exists():
            continue
        good = [p for p in pages if p["method"] == "pdf_text" and p["quality"] >= 0.95 and 800 <= p["chars"] <= 3500]
        ocrd = [p for p in pages if p["method"].startswith(("rapidocr", "pending_ocr"))]
        if good and len(ref) < a.ref_pages:
            ref.append(rnd.choice(good))
        elif ocrd and len(scan) < a.scan_pages:
            scan.append(rnd.choice(ocrd))
        if len(ref) >= a.ref_pages and len(scan) >= a.scan_pages:
            break
    sel = []
    for kind, lst in (("ref", ref), ("scan", scan)):
        for p in lst:
            key = f"{kind}-{p['doc_id']}-{p['page']}"
            png = out / "pages" / f"{key}.png"
            if not png.exists():
                with fitz.open(raw / p["rel_path"]) as doc:
                    png.write_bytes(pixmap_png(doc[p["page"] - 1], a.dpi))
            sel.append({"key": key, "kind": kind, "png": str(png), "rel_path": p["rel_path"], "page": p["page"],
                        "reference": p["text"] if kind == "ref" else None, "rapidocr": p["text"] if kind == "scan" else None})
    (out / "pages.json").write_text(json.dumps(sel, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"bake-off pages: {len(ref)} with ground truth, {len(scan)} scanned", flush=True)

    results = {}
    for key in a.models:
        rp = out / f"result_{key}.json"
        if not rp.exists():
            print(f"--- {key}", flush=True)
            with open(out / f"log_{key}.txt", "w", encoding="utf-8") as lf:  # worker log kept for diagnosis
                proc = subprocess.run([sys.executable, "-m", "arcana.ocr2", "transcribe", "--model", key,
                                       "--pages", str(out / "pages.json"), "--out", str(rp)],
                                      stdout=lf, stderr=subprocess.STDOUT)
            if proc.returncode or not rp.exists():
                tail = (out / f"log_{key}.txt").read_text(encoding="utf-8", errors="replace")[-1500:]
                results[key] = {"error": f"failed (exit {proc.returncode})", "log_tail": tail}
                continue
        results[key] = json.loads(rp.read_text(encoding="utf-8"))
        if "raw" in results[key] and key != "rapidocr":  # re-clean with the current cleaner (no GPU rerun)
            results[key]["texts"] = {k: clean_markup(r) for k, r in results[key]["raw"].items()}
    ok = {k: v for k, v in results.items() if "texts" in v}
    vocab = build_vocab(ext)
    # RapidOCR baseline on the ref pages is not available (they have a text layer); report it on scans only.
    table = {}
    for k, v in ok.items():
        rs = [char_sim(v["texts"][p["key"]], p["reference"]) for p in sel if p["kind"] == "ref"]
        sv = [page_signals(v["texts"][p["key"]], vocab, None)["vocab_hit"] for p in sel if p["kind"] == "scan"]
        cons, ratio = [], []
        for p in sel:
            if p["kind"] != "scan":
                continue
            others = [o["texts"][p["key"]] for kk, o in ok.items() if kk != k]
            if others:
                cons.append(sum(agreement(v["texts"][p["key"]], o) for o in others) / len(others))
                med = sorted(len(o) for o in others)[len(others) // 2] or 1
                ratio.append(len(v["texts"][p["key"]]) / med)
        mean = lambda x: round(sum(x) / len(x), 3) if x else None  # noqa: E731
        table[k] = {"ref_char_sim": mean(rs), "scan_vocab_hit": mean(sv), "scan_consensus": mean(cons),
                    "scan_len_ratio_vs_consensus": mean(ratio), "s_per_page": v["s_per_page"], "id": v["id"]}
        table[k]["score"] = round(0.7 * (table[k]["ref_char_sim"] or 0) + 0.3 * (table[k]["scan_vocab_hit"] or 0), 4)
    rap = [page_signals(p["rapidocr"], vocab, None)["vocab_hit"] for p in sel if p["kind"] == "scan"]
    winner = max(table, key=lambda k: (table[k]["score"], -table[k]["s_per_page"])) if table else None
    res = {"winner": winner, "table": table, "errors": {k: v["error"] for k, v in results.items() if "error" in v},
           "rapidocr_scan_vocab_hit": round(sum(rap) / len(rap), 3) if rap else None,
           "pages": {"ref": len(ref), "scan": len(scan)}, "dpi": a.dpi,
           "score_rule": "0.7*char similarity vs native text layer + 0.3*corpus-vocab hit on scans",
           "created": time.strftime("%F %T")}
    (ext / "ocr_bakeoff.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    # side-by-side sample for human / Claude review
    with (out / "review.md").open("w", encoding="utf-8") as f:
        for p in sel[: a.review]:
            f.write(f"## {p['key']}  ({p['rel_path']} p.{p['page']})\n\nimage: {p['png']}\n\n")
            if p["reference"]:
                f.write(f"**text layer**:\n```\n{p['reference'][:800]}\n```\n")
            if p["rapidocr"]:
                f.write(f"**rapidocr**:\n```\n{p['rapidocr'][:800]}\n```\n")
            for k, v in ok.items():
                f.write(f"**{k}**:\n```\n{v['texts'][p['key']][:800]}\n```\n")
    print(json.dumps(res, indent=1))
    return 0


GAP = re.compile(r"\(\s*\)|\[\s*\]|[\u201c\"]\s*[\u201d\"]")  # empty brackets/quotes: glyphs the OCR dropped
SCRIPT_TOPIC = re.compile(r"cabal|kabbal|qabal|zohar|sefer|sepher|hebr|tetragram|enoch|enoqu|goetia|salom|solomon|"
                          r"grim|clav|agrippa|abramelin|sigil|talism|pentacul|alquim|alchem|picatrix|gematr|tarot|tar[oô]",
                          re.I)
MAX_SIDE_PX = 2600  # VLM input does not need more; giant plates/maps at 150 dpi exceeded PIL's 179 MP limit


def pixmap_png(page, dpi: int) -> bytes:
    """Rasterize one PyMuPDF page at `dpi`, scaled down so the longer side is at most MAX_SIDE_PX."""
    import fitz
    zoom = min(dpi / 72, MAX_SIDE_PX / max(page.rect.width, page.rect.height, 1))
    return page.get_pixmap(matrix=fitz.Matrix(zoom, zoom)).tobytes("png")


def _render_chunk(job):
    """Rasterize some pages of one PDF (top-level so a process pool can pickle it)."""
    import fitz
    path, pgs, dpi = job
    out = {}
    with fitz.open(path) as doc:
        for pg in pgs:
            if pg - 1 < len(doc):
                out[pg] = pixmap_png(doc[pg - 1], dpi)
    return out


def cmd_reocr(a) -> int:
    import fitz

    ext, raw = Path(a.extracted), Path(a.raw)
    audit = defaultdict(dict)
    ap = ext / "ocr_audit.jsonl"
    if ap.exists():
        bad = 0
        for l in ap.open(encoding="utf-8", errors="replace"):
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                bad += 1  # truncated/corrupt line (e.g. a run killed mid-write): skip, do not stop 17k pages
                continue
            audit[r["doc_id"]][r["page"]] = r["verdict"]
        if bad:
            print(f"warning: skipped {bad} unreadable audit lines", flush=True)
    targets = []
    for df in doc_files(ext):
        pages = [json.loads(l) for l in df.open(encoding="utf-8")]
        if not pages or not pages[0]["rel_path"].lower().endswith(".pdf"):
            continue
        from .taxonomy import is_private
        if is_private(pages[0]["rel_path"]):
            continue  # personal readings of real people: never processed
        if a.retry_vlm:  # hybrid pass 2: redo the pages the fast VLM got wrong
            fast = [p for p in pages if p["method"] == f"vlm:{a.retry_vlm}"]
            # PaddleOCR-VL drops non-Latin script (0 Hebrew chars in 21.8k pages; leaves "( )" where letters were):
            # redo every fast page of a document that shows such gaps or whose subject needs Hebrew/Greek/sigils
            script_doc = bool(SCRIPT_TOPIC.search(pages[0]["rel_path"])) or any(GAP.search(p["text"]) for p in fast)
            sel = [p for p in fast if script_doc
                   or audit[p["doc_id"]].get(p["page"]) in ("garbage", "suspect", "empty")]
            if sel:
                targets.append((df, pages, {p["page"] for p in sel}))
            continue
        sel = [p for p in pages if not p["method"].startswith("vlm") and (
            (a.only_flagged and audit[p["doc_id"]].get(p["page"]) in ("garbage", "suspect", "empty"))
            or (not a.only_flagged and (p["method"].startswith(("rapidocr", "pending_ocr"))
                                        or audit[p["doc_id"]].get(p["page"]) in ("garbage", "suspect", "empty"))))]
        if sel:
            targets.append((df, pages, {p["page"] for p in sel}))
    n_pages = sum(len(t[2]) for t in targets)
    print(f"re-OCR: {n_pages} pages in {len(targets)} docs with {a.model}", flush=True)
    if a.dry_run or (not targets and not a.catalog):
        return 0  # nothing to do: do not load a model onto the GPU
    if a.model == "auto":
        bo = ext / "ocr_bakeoff.json"
        if not bo.exists():
            print("no bake-off result: run `ocr2 bakeoff` first or pass --model", file=sys.stderr)
            return 1
        a.model = json.loads(bo.read_text(encoding="utf-8"))["winner"]
    vlm = VLM(a.model)
    stats = Counter()
    vdir = ext / "_versions"
    vdir.mkdir(exist_ok=True)
    from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
    nproc = max(1, (os.cpu_count() or 2) - 2)
    import multiprocessing as mp
    procs = ProcessPoolExecutor(max_workers=nproc, mp_context=mp.get_context("spawn"))  # spawn: never fork a CUDA process  # PDF rasterizing is CPU-bound: one GIL-free process per chunk

    def render(t):  # runs in a thread while the GPU transcribes the previous document
        _df, _pages, _want = t
        pdf = raw / _pages[0]["rel_path"]
        if not pdf.exists():
            return None
        pgs = sorted(_want)
        size = max(4, -(-len(pgs) // nproc))
        out = {}
        for part in procs.map(_render_chunk, [(str(pdf), pgs[i:i + size], a.dpi) for i in range(0, len(pgs), size)]):
            out.update(part)
        return dict(sorted(out.items()))

    pool = ThreadPoolExecutor(max_workers=2)
    futs = [pool.submit(render, t) for t in targets[:2]]
    for di, (df, pages, want) in enumerate(targets, 1):
        imgs = futs[di - 1].result()
        futs[di - 1] = None  # free the rendered pages
        if di + 1 < len(targets):  # keep two documents rendered ahead
            futs.append(pool.submit(render, targets[di + 1]))
        if imgs is None:
            stats["missing_pdf"] += 1
            continue
        order = list(imgs)
        texts = []
        for i in range(0, len(order), a.batch):
            texts += vlm.transcribe([imgs[p] for p in order[i:i + a.batch]])
        new = dict(zip(order, texts))
        n_ver = len(list(vdir.glob(f"{df.stem}.v*.jsonl"))) + 1
        shutil.copy(df, vdir / f"{df.stem}.v{n_ver}.jsonl")  # never discard the previous version
        out = []
        for p in pages:
            if p["page"] in new and new[p["page"]] is None:
                out.append(p)  # VLM could not read this image: keep the previous text
                stats["vlm_failed"] += 1
                continue
            if p["page"] in new:
                t = new[p["page"]]
                agr = agreement(p["text"], t)
                flags = list(p.get("flags", []))
                if p["quality"] >= 0.7 and len(p["text"]) > 300 and agr < 0.3:
                    flags.append("vlm_disagreement")  # possible VLM hallucination: keep previous text too
                    stats["disagreement"] += 1
                rec = {**p, "text": t, "chars": len(t), "quality": quality_score(t), "method": f"vlm:{vlm.m['key']}",
                       "ocr_conf": None, "flags": flags, "prev_method": p["method"], "prev_agreement": agr,
                       "review_status": "unvalidated"}
                if "vlm_disagreement" in flags:
                    rec["prev_text"] = p["text"]
                if a.retry_vlm and quality_score(t) < p["quality"]:  # strong model did worse: keep fast result
                    out.append(p)
                    stats["kept_fast"] += 1
                    continue
                out.append(rec)
                stats["pages_reocr"] += 1
            else:
                out.append(p)
        tmp = df.with_suffix(".jsonl.tmp")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
        tmp.replace(df)
        done = df.with_suffix(".done")
        if done.exists():
            d = json.loads(done.read_text(encoding="utf-8"))
            d.update(vlm_pages=sum(r["method"].startswith("vlm") for r in out),
                     mean_quality=round(sum(r["quality"] for r in out) / len(out), 3))
            done.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        print(f"[{di}/{len(targets)}] {len(new)}p {pages[0]['rel_path'][:70]}", flush=True)
    # standalone images (png/jpg scans) never had text: transcribe them whole with the same VLM
    if a.catalog:
        imgs = [e for e in map(json.loads, open(a.catalog, encoding="utf-8"))
                if e.get("kind") == "image" and e.get("sha256") and not e["private"]
                and not (ext / f"{e['sha256'][:16]}.done").exists() and (raw / e["rel_path"]).exists()]
        seen = set()
        imgs = [e for e in imgs if not (e["sha256"] in seen or seen.add(e["sha256"]))]
        print(f"images to transcribe: {len(imgs)}", flush=True)
        for i in range(0, len(imgs), a.batch):
            part = imgs[i:i + a.batch]
            pngs = []
            for e in part:
                with fitz.open(raw / e["rel_path"]) as d:  # normalizes jpg/png/tif to PNG, downscaled via dpi
                    pngs.append(pixmap_png(d[0], min(a.dpi, 150)))
            for e, t in zip(part, vlm.transcribe(pngs)):
                if t is None:
                    stats["vlm_failed"] += 1
                    continue
                did = e["sha256"][:16]
                rec = {"doc_id": did, "sha256": e["sha256"], "rel_path": e["rel_path"], "page": 1,
                       "method": f"vlm:{vlm.m['key']}", "text": t, "chars": len(t), "quality": quality_score(t),
                       "ocr_conf": None, "flags": [], "review_status": "unvalidated"}
                (ext / f"{did}.jsonl").write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
                (ext / f"{did}.done").write_text(json.dumps({"doc_id": did, "rel_path": e["rel_path"],
                                                             "status": "extracted", "pages": 1, "vlm_pages": 1,
                                                             "chars": len(t)}, ensure_ascii=False), encoding="utf-8")
                stats["images_vlm"] += 1
    (ext / f"reocr_log_{a.model}.json").write_text(json.dumps({"model": a.model, **stats}, ensure_ascii=False), encoding="utf-8")
    (ext / "reocr_log.json").write_text(json.dumps({"model": a.model, "dpi": a.dpi, **stats,
                                                    "finished": time.strftime("%F %T")}, indent=1), encoding="utf-8")
    print(json.dumps(dict(stats), indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("audit")
    s.add_argument("--extracted", required=True)
    r = sub.add_parser("reocr")
    r.add_argument("--extracted", required=True)
    r.add_argument("--raw", required=True)
    r.add_argument("--model", default="auto", help="'auto' = bake-off winner, a MODELS key, or any HF VLM id")
    r.add_argument("--catalog", help="also transcribe standalone image files listed in the catalog")
    r.add_argument("--retry-vlm", help="hybrid pass 2: re-OCR only pages done by this VLM key that the audit flags")
    r.add_argument("--only-flagged", action="store_true", help="only pages the audit marked garbage/suspect/empty")
    r.add_argument("--dpi", type=int, default=150)
    r.add_argument("--batch", type=int, default=256)  # large: vLLM schedules continuously; small batches wait on the slowest page
    r.add_argument("--dry-run", action="store_true")
    b = sub.add_parser("bakeoff")
    b.add_argument("--extracted", required=True)
    b.add_argument("--raw", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--models", nargs="+", default=["chandra2", "paddleocr_vl", "qwen3vl8b"])
    b.add_argument("--ref-pages", type=int, default=40)
    b.add_argument("--scan-pages", type=int, default=30)
    b.add_argument("--dpi", type=int, default=150)
    b.add_argument("--review", type=int, default=20)
    b.add_argument("--seed", type=int, default=5)
    t = sub.add_parser("transcribe")
    t.add_argument("--model", required=True)
    t.add_argument("--pages", required=True)
    t.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"audit": cmd_audit, "reocr": cmd_reocr, "bakeoff": cmd_bakeoff, "transcribe": cmd_transcribe}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
