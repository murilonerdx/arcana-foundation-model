"""Implementation / sending agent: persist accepted pages, catalog them, upload, queue RAG, cut datasets.

Per accepted document (doc_id = sha256(normalized text)[:16], same convention as the corpus):
    data/harvest/pdf/<doc_id>.pdf        full-page PDF  (HTML: Playwright Chromium page.pdf();
                                          plain-text sources or Playwright failure: PyMuPDF text render)
    data/harvest/text/<doc_id>.jsonl     clean text, one record per ~3000-char "page", schema compatible
                                          with arcana.extract (so arcana.rag build can index it directly)
    data/harvest/catalog.jsonl           one line per doc: provenance + rights + scores
    data/harvest/rag_queue.jsonl         incremental RAG update queue
Uploads (rclone, drive.file scope) to astaron:ASTARON_RAW/02_WEB_HARVEST/{pdf,text}/ + catalog.
Datasets: data/datasets/web_vN/ (immutable, train-eligible docs only) + READY_FOR_TRAINING.json flag.
"""
from __future__ import annotations

import hashlib
import html
import json
import shutil
import subprocess
import time
from pathlib import Path
from urllib.parse import urlsplit

from ..datasets import ngrams, split_of
from ..taxonomy import classify
from .config import REMOTE_DIR, USER_AGENT, Limits, Paths
from .sources import Document
from .validate import Verdict

PAGE_CHARS = 3000


def read_jsonl(path: Path):
    """Yield records, skipping blank lines, NUL padding (left by a killed writer) and broken lines."""
    if not path.exists():
        return
    for line in path.open(encoding="utf-8", errors="replace"):
        line = line.replace("\x00", "").strip()
        if not line:
            continue
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            continue


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def chunk_text(text: str, size: int = PAGE_CHARS) -> list[str]:
    paras, out, buf = [p.strip() for p in text.split("\n\n") if p.strip()], [], ""
    for p in paras:
        while len(p) > size * 2:  # very long paragraph (OCR text without blank lines)
            cut = p.rfind("\n", 0, size) if p.rfind("\n", 0, size) > size // 2 else size
            out.append((buf + "\n\n" + p[:cut]).strip() if buf else p[:cut])
            buf, p = "", p[cut:].strip()
        if buf and len(buf) + len(p) > size:
            out.append(buf)
            buf = p
        else:
            buf = (buf + "\n\n" + p) if buf else p
    if buf:
        out.append(buf)
    return out


def file_sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


class PdfRenderer:
    """Playwright (Chromium) when installed; PyMuPDF text rendering otherwise or as fallback."""

    def __init__(self, fetcher=None, use_playwright: bool = True):
        self.fetcher = fetcher
        self.use_playwright = use_playwright
        self._pw = self._browser = None

    def _ensure(self):
        if self._browser is None:
            from playwright.sync_api import sync_playwright
            self._pw = sync_playwright().start()
            self._browser = self._pw.chromium.launch()
            self._ctx = self._browser.new_context(user_agent=USER_AGENT, java_script_enabled=True)

    def html_pdf(self, url: str, out: Path) -> None:
        self._ensure()
        if self.fetcher is not None:  # same politeness budget as the fetch itself
            host = self.fetcher.host(url)
            self.fetcher._wait(host)
            self.fetcher.fetches += 1
        page = self._ctx.new_page()
        try:
            page.goto(url, wait_until="load", timeout=120000)
            page.emulate_media(media="print")
            page.pdf(path=str(out), format="A4", print_background=True,
                     margin={"top": "12mm", "bottom": "12mm", "left": "10mm", "right": "10mm"})
        finally:
            page.close()

    @staticmethod
    def text_pdf(doc: Document, out: Path, retrieved_at: str, license_: str) -> None:
        import fitz

        head = (f"<h2>{html.escape(doc.title)}</h2><p><b>Source:</b> {html.escape(doc.url)}<br/>"
                f"<b>Retrieved:</b> {retrieved_at} · <b>License:</b> {license_}"
                f"{' · <b>Author:</b> ' + html.escape(doc.author) if doc.author else ''}</p><hr/>")
        body = "".join(f"<p>{html.escape(p)}</p>" for p in doc.text.split("\n\n") if p.strip())
        story = fitz.Story(html=head + body, user_css="body{font-family:serif;font-size:10pt} p{margin:0 0 5pt 0}")
        writer = fitz.DocumentWriter(str(out))
        rect, where, more = fitz.paper_rect("a4"), fitz.paper_rect("a4") + (36, 36, -36, -36), True
        while more:
            dev = writer.begin_page(rect)
            more, _ = story.place(where)
            story.draw(dev)
            writer.end_page()
        writer.close()

    def render(self, doc: Document, out: Path, retrieved_at: str, license_: str) -> str:
        if doc.raw_pdf:  # the source is already a PDF: archive the original bytes
            out.write_bytes(doc.raw_pdf)
            return "original_pdf"
        if doc.kind == "html" and doc.render_url and self.use_playwright:
            try:
                self.html_pdf(doc.render_url, out)
                return "playwright_chromium"
            except Exception as ex:  # noqa: BLE001 — fall back, but record why
                self.last_error = f"{type(ex).__name__}: {str(ex)[:200]}"
        self.text_pdf(doc, out, retrieved_at, license_)
        return "pymupdf_text" if doc.kind == "text" else "pymupdf_text_fallback"

    def close(self):
        if self._browser:
            self._browser.close()
            self._pw.stop()
            self._browser = None


class ImplementationAgent:
    def __init__(self, paths: Paths, state, limits: Limits, renderer: PdfRenderer | None = None,
                 upload: str = "rclone", rclone: str | None = None, remote: str = REMOTE_DIR,
                 drive_dir: str | None = None):
        self.paths, self.state, self.limits = paths.ensure(), state, limits
        self.renderer = renderer or PdfRenderer()
        self.upload_mode, self.rclone, self.remote, self.drive_dir = upload, rclone, remote, drive_dir

    # ------------------------------------------------------------------ save one doc
    def save(self, doc: Document, v: Verdict, topic: str) -> dict:
        doc_id = v.sha256[:16]
        retrieved = now_iso()
        pages = chunk_text(doc.text)
        tpath = self.paths.text / f"{doc_id}.jsonl"
        tmp = tpath.with_suffix(".jsonl.tmp")
        from ..textutil import quality_score
        with tmp.open("w", encoding="utf-8") as f:
            for i, t in enumerate(pages, 1):
                f.write(json.dumps({
                    "doc_id": doc_id, "sha256": v.sha256, "rel_path": doc.url, "url": doc.url, "page": i,
                    "method": f"web_{doc.source}", "text": t, "chars": len(t), "quality": quality_score(t),
                    "ocr_conf": None, "flags": [], "review_status": "unvalidated", "title": doc.title,
                    "retrieved_at": retrieved, "license": v.license, "license_basis": v.license_basis,
                    "topic": topic, "source": doc.source, "train_eligible": v.train_eligible,
                    "synthetic": False}, ensure_ascii=False) + "\n")
        tmp.replace(tpath)
        ppath = self.paths.pdf / f"{doc_id}.pdf"
        self.renderer.last_error = None
        pdf_method = self.renderer.render(doc, ppath, retrieved, v.license)
        entry = {
            "rel_path": doc.url, "name": doc.title, "ext": {"html": "html", "pdf": "pdf"}.get(doc.kind, "txt"),
            "kind": "document", "size_bytes": len(doc.text.encode("utf-8")), "sha256": v.sha256,
            "pages": len(pages), "language": v.language, "title": doc.title, "author": doc.author,
            "year": doc.year, "publisher": urlsplit(doc.url).netloc,
            "categories": classify(doc.title + " " + doc.url, doc.text[:20000]),
            "private": False, "has_text_layer": True, "needs_ocr": False, "text_quality": v.quality,
            "status": "harvested", "errors": [e for e in [getattr(self.renderer, "last_error", None)] if e],
            "review_status": "pending",
            # provenance / rights
            "doc_id": doc_id, "url": doc.url, "canonical": doc.url, "source": doc.source, "topic": topic,
            "retrieved_at": retrieved, "license": v.license, "license_basis": v.license_basis,
            "train_eligible": v.train_eligible, "rag_only": v.rag_only, "synthetic": False,
            "relevance": v.relevance, "flags": v.flags, "pdf_method": pdf_method,
            "pdf_path": f"pdf/{doc_id}.pdf", "pdf_sha256": file_sha(ppath), "text_path": f"text/{doc_id}.jsonl",
            "drive_dir": self.remote, "meta": doc.meta,
        }
        with self.paths.catalog.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        self.export_doc(entry, doc.text)
        with self.paths.rag_queue.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"doc_id": doc_id, "text_path": entry["text_path"], "license": v.license,
                                "rag_only": v.rag_only, "queued_at": retrieved}) + "\n")
        self.state.add_doc({"doc_id": doc_id, "canonical": doc.url, "sha256": v.sha256, "minhash": v.minhash,
                            "license": v.license, "topic": topic, "source": doc.source, "title": doc.title,
                            "chars": len(doc.text), "train_eligible": v.train_eligible})
        return entry

    # ------------------------------------------------------------------ export for the main pipeline
    def export_doc(self, e: dict, text: str) -> Path:
        """export/<source>/<doc_id>.md (clean text with a provenance header) + <doc_id>.meta.json."""
        d = self.paths.root / "export" / e["source"]
        d.mkdir(parents=True, exist_ok=True)
        meta = {k: e.get(k) for k in ("doc_id", "title", "author", "year", "url", "retrieved_at", "license",
                                      "license_basis", "language", "sha256", "pdf_sha256", "source", "topic",
                                      "train_eligible", "rag_only", "synthetic", "pdf_path", "text_path")}
        meta["pdf_drive_path"] = f"{self.remote}/{e['pdf_path']}"
        meta["private"] = "never publish"
        head = (f"# {e['title']}\n\n- url: {e['url']}\n- retrieved_at: {e['retrieved_at']}\n"
                f"- license: {e['license']} ({e['license_basis']})\n- sha256: {e['sha256']}\n\n---\n\n")
        (d / f"{e['doc_id']}.md").write_text(head + text, encoding="utf-8")
        (d / f"{e['doc_id']}.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1),
                                                    encoding="utf-8")
        return d

    def export_all(self) -> int:
        n = 0
        for e in read_jsonl(self.paths.catalog):
            tp = self.paths.root / e["text_path"]
            if tp.exists():
                self.export_doc(e, "\n\n".join(json.loads(x)["text"] for x in tp.open(encoding="utf-8")))
                n += 1
        return n

    # ------------------------------------------------------------------ withdraw (human review)
    def withdraw(self, doc_ids: list[str], reason: str) -> list[str]:
        """Remove docs that should not have been accepted: files move to withdrawn/, catalog line dropped,
        URL marked rejected (never re-harvested). Refuses docs already in a dataset or on Drive."""
        rows = [r for r in self.state.docs_where() if r["doc_id"] in doc_ids]
        bad = [r["doc_id"] for r in rows if r["dataset_version"] or r["uploaded"]]
        if bad:
            raise ValueError(f"already in a dataset or uploaded (remove on Drive by hand first): {bad}")
        wd = self.paths.root / "withdrawn"
        wd.mkdir(exist_ok=True)
        ids = {r["doc_id"] for r in rows}
        keep = []
        for e in read_jsonl(self.paths.catalog):
            if e["doc_id"] in ids:
                for rel in (e["pdf_path"], e["text_path"], f"export/{e['source']}/{e['doc_id']}.md",
                            f"export/{e['source']}/{e['doc_id']}.meta.json"):
                    src = self.paths.root / rel
                    if src.exists():
                        src.replace(wd / src.name)
                e["withdrawn"] = reason
                (wd / f"{e['doc_id']}.catalog.json").write_text(json.dumps(e, ensure_ascii=False), encoding="utf-8")
            else:
                keep.append(json.dumps(e, ensure_ascii=False))
        tmp = self.paths.catalog.with_suffix(".jsonl.tmp")
        tmp.write_text("".join(x + "\n" for x in keep), encoding="utf-8")
        tmp.replace(self.paths.catalog)
        with self.state.batch():
            for r in rows:
                self.state.db.execute("UPDATE urls SET status='rejected', reason=? WHERE canonical=?",
                                      (f"withdrawn:{reason}"[:300], r["canonical"]))
                self.state.db.execute("DELETE FROM docs WHERE doc_id=?", (r["doc_id"],))
        return sorted(ids)

    # ------------------------------------------------------------------ rights review
    def relicense(self, license_: str, basis: str, doc_ids: list[str] | None = None,
                  source: str | None = None) -> list[str]:
        """Re-classify rights (human review or a corrected rule). Rewrites catalog + text records atomically.
        Refuses docs already inside a dataset version (datasets are immutable: cut a new version instead)."""
        assert license_ in ("public_domain", "cc_by_sa", "copyrighted_unknown")
        rows = [r for r in self.state.docs_where() if (doc_ids and r["doc_id"] in doc_ids)
                or (source and r["source"] == source)]
        locked = [r["doc_id"] for r in rows if r["dataset_version"]]
        if locked:
            raise ValueError(f"docs already in a dataset version: {locked}")
        ids = {r["doc_id"] for r in rows}
        trainable = license_ in ("public_domain", "cc_by_sa")
        stamp = now_iso()
        upd = {"license": license_, "license_basis": f"{basis} (relicensed {stamp})", "train_eligible": trainable}
        lines = []
        for e in read_jsonl(self.paths.catalog):
            if e["doc_id"] in ids:
                e.update(upd, rag_only=not trainable)
            lines.append(json.dumps(e, ensure_ascii=False))
        tmp = self.paths.catalog.with_suffix(".jsonl.tmp")
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        tmp.replace(self.paths.catalog)
        for d in ids:
            tp = self.paths.text / f"{d}.jsonl"
            recs = [dict(json.loads(x), **upd) for x in tp.open(encoding="utf-8")]
            tt = tp.with_suffix(".jsonl.tmp")
            tt.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
            tt.replace(tp)
        with self.state.batch():
            self.state.set_docs(sorted(ids), license=license_, train_eligible=int(trainable), uploaded=0)
        return sorted(ids)

    # ------------------------------------------------------------------ upload
    def upload_pending(self) -> dict:
        rows = self.state.docs_where("uploaded=0")
        if not rows or self.upload_mode == "none":
            return {"mode": self.upload_mode, "files": 0}
        rels = [p for r in rows for p in (f"pdf/{r['doc_id']}.pdf", f"text/{r['doc_id']}.jsonl")
                if (self.paths.root / p).exists()]
        rels += [p for r in rows for p in (f"export/{r['source']}/{r['doc_id']}.md",
                                           f"export/{r['source']}/{r['doc_id']}.meta.json")
                 if (self.paths.root / p).exists()]
        rels += ["catalog.jsonl", "rag_queue.jsonl"]
        if self.upload_mode == "drive_dir":  # Colab with Drive mounted
            dest = Path(self.drive_dir)
            for rel in rels:
                (dest / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(self.paths.root / rel, dest / rel)
            ok, err = True, ""
        else:
            lst = self.paths.root / "_upload_list.txt"
            lst.write_text("\n".join(rels) + "\n", encoding="utf-8")
            cmd = [self.rclone or "rclone", "copy", str(self.paths.root), self.remote, "--files-from", str(lst),
                   "--log-level", "ERROR", "--retries", "3"]
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
            ok, err = p.returncode == 0, (p.stderr or "")[-500:]
            lst.unlink(missing_ok=True)
        if ok:
            self.state.set_docs([r["doc_id"] for r in rows], uploaded=1)
        return {"mode": self.upload_mode, "files": len(rels), "docs": len(rows), "ok": ok, "error": err}

    # ------------------------------------------------------------------ datasets
    def maybe_cut_dataset(self, bench: Path | None = Path("benchmarks/arcana_bench_v0.jsonl"),
                          force: bool = False) -> dict | None:
        new = self.state.docs_where("train_eligible=1 AND dataset_version IS NULL")
        new_chars = sum(r["chars"] for r in new)
        if not new or (not force and len(new) < self.limits.dataset_min_docs
                       and new_chars < self.limits.dataset_min_chars):
            return None
        existing = sorted(int(p.name[4:]) for p in self.paths.datasets.glob("web_v*") if p.name[4:].isdigit())
        version = f"web_v{(existing[-1] + 1) if existing else 1}"
        out = self.paths.datasets / version
        out.mkdir(parents=True, exist_ok=False)  # immutable: never overwrite
        all_docs = {r["doc_id"]: r for r in self.state.docs_where("train_eligible=1")}
        cat = {}
        for e in read_jsonl(self.paths.catalog):
            cat[e["doc_id"]] = e
        writers = {s: (out / f"{s}.jsonl").open("w", encoding="utf-8") for s in ("train", "val", "test")}
        stats, doc_split, grams = {}, {}, set()
        for doc_id in sorted(all_docs):
            e = cat.get(doc_id)
            tp = self.paths.text / f"{doc_id}.jsonl"
            if not e or not tp.exists() or e.get("synthetic") or e["license"] not in ("public_domain", "cc_by_sa"):
                continue
            s = split_of(doc_id)
            doc_split[doc_id] = s
            pages = [json.loads(x)["text"] for x in tp.open(encoding="utf-8")]
            buf = []
            for t in pages + [None]:
                if t is not None:
                    buf.append(t)
                if buf and (t is None or sum(map(len, buf)) >= 6000):
                    txt = "\n\n".join(buf)
                    writers[s].write(json.dumps({
                        "text": txt, "doc_id": doc_id, "title": e["title"], "url": e["url"],
                        "license": e["license"], "license_basis": e["license_basis"], "topic": e["topic"],
                        "source": "web", "web_source": e["source"], "retrieved_at": e["retrieved_at"],
                        "categories": e.get("categories", []), "synthetic": False}, ensure_ascii=False) + "\n")
                    stats[f"{s}_records"] = stats.get(f"{s}_records", 0) + 1
                    stats[f"{s}_chars"] = stats.get(f"{s}_chars", 0) + len(txt)
                    if s == "train":
                        grams |= ngrams(txt)
                    buf = []
        for w in writers.values():
            w.close()
        contamination = []
        if bench and Path(bench).exists():
            for line in open(bench, encoding="utf-8"):
                it = json.loads(line)
                g = ngrams(it.get("question", "") + " " + " ".join(it.get("reference_points", [])))
                if g & grams:  # same rule as `arcana.datasets check`: any shared 13-gram
                    contamination.append(it.get("id"))
        manifest = {
            "version": version, "type": "continued_pretraining_web", "created": now_iso(),
            "cumulative": True, "new_docs": sorted(r["doc_id"] for r in new),
            "docs": len(doc_split), "licenses_included": ["public_domain", "cc_by_sa"],
            "excluded": "copyrighted_unknown (RAG only), synthetic content (never)",
            "split_salt": "arcana-split-v1 (document-level)", "stats": stats,
            "approx_tokens": {s: stats.get(f"{s}_chars", 0) // 4 for s in ("train", "val", "test")},
            "doc_split": doc_split, "files": {s: file_sha(out / f"{s}.jsonl") for s in ("train", "val", "test")},
            "benchmark_contamination_ids": contamination,
            "attribution_note": "cc_by_sa records keep url+license per record; models trained on them must keep "
                                "the attribution list (catalog.jsonl) with the model card.",
            "license_note": "PRIVATE until license review; do not publish.",
        }
        (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
        self.state.set_docs([r["doc_id"] for r in new], dataset_version=version)
        flag = {"dataset": version, "path": str(out), "created": now_iso(),
                "ready_for_training": not contamination, "auto_train": False,
                "blocked_by": ["benchmark_contamination"] if contamination else [],
                "requires": ["batched training run (never per document)",
                             "benchmark gate: arcana.evaluate.compare(baseline, candidate) on "
                             "benchmarks/arcana_bench_v0.jsonl must return promote",
                             "human spot-check of license classification on a sample"]}
        self.paths.ready_flag.write_text(json.dumps(flag, ensure_ascii=False, indent=1), encoding="utf-8")
        return {"version": version, "docs": len(doc_split), "new_docs": len(new), "stats": stats,
                "contamination": contamination}
