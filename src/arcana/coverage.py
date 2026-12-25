"""Coverage report: did every document under a folder reach extraction, RAG and the training data?

    python -m arcana.coverage --prefix "Cursos/Enochiano/" --root $ROOT --rag /content/rag_local \
        --cpt $ROOT/07_DATASETS/cpt_v3 --out coverage_enochiano.json

Per unique document (sha256): pages in the file, pages extracted, pages usable for CPT (quality >= 0.6,
>= 200 chars), pages the OCR audit judged garbage/empty, RAG chunks, CPT records. Writes counts only
(no document text), so the report can be committed.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True, help="rel_path prefix inside the collection, e.g. Cursos/Enochiano/")
    ap.add_argument("--root", required=True)
    ap.add_argument("--catalog", default="")
    ap.add_argument("--extracted", default="")
    ap.add_argument("--rag", default="")
    ap.add_argument("--cpt", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    root = Path(a.root)
    cat_p = Path(a.catalog or root / "02_INVENTORY/catalog.jsonl")
    ext = Path(a.extracted or root / "04_EXTRACTED_TEXT")
    pre = a.prefix.replace("\\", "/").lower()
    docs = {}
    for l in cat_p.open(encoding="utf-8"):
        e = json.loads(l)
        rp = e["rel_path"].replace("\\", "/")
        if rp.lower().startswith(pre) and e.get("sha256"):
            d = docs.setdefault(e["sha256"][:16], {"paths": [], "ext": e["ext"], "pages": e.get("pages") or 0,
                                                  "status": e.get("status"), "private": bool(e.get("private"))})
            d["paths"].append(rp[len(a.prefix):])
    audit = defaultdict(Counter)
    ap_ = ext / "ocr_audit.jsonl"
    if ap_.exists():
        for l in ap_.open(encoding="utf-8", errors="replace"):
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                continue
            if r["doc_id"] in docs:
                audit[r["doc_id"]][r["verdict"]] += 1
    for did, d in docs.items():
        f = ext / f"{did}.jsonl"
        pages = [json.loads(l) for l in f.open(encoding="utf-8")] if f.exists() else []
        pages = [p for p in pages if "text" in p]
        d["extracted_pages"] = len(pages)
        d["usable_pages"] = sum(p["quality"] >= 0.6 and p["chars"] >= 200 for p in pages)
        d["methods"] = dict(Counter(str(p.get("method", "")).split(":")[0] for p in pages))
        d["audit"] = dict(audit[did])
    if a.rag and Path(a.rag, "chunks.jsonl").exists():
        ch = Counter()
        for l in Path(a.rag, "chunks.jsonl").open(encoding="utf-8"):
            did = json.loads(l)["doc_id"]
            if did in docs:
                ch[did] += 1
        for did, d in docs.items():
            d["rag_chunks"] = ch[did]
    if a.cpt:
        cr = Counter()
        for s in ("train", "val", "test"):
            p = Path(a.cpt, f"{s}.jsonl")
            if p.exists():
                for l in p.open(encoding="utf-8"):
                    did = json.loads(l)["doc_id"]
                    if did in docs:
                        cr[did] += 1
        for did, d in docs.items():
            d["cpt_records"] = cr[did]
    text_docs = {k: v for k, v in docs.items() if v["ext"].lower().lstrip(".") in ("pdf", "docx", "epub", "txt", "md", "xlsx")}
    summ = {"prefix": a.prefix, "unique_docs": len(docs), "text_docs": len(text_docs),
            "pages_in_files": sum(v["pages"] for v in text_docs.values()),
            "extracted_pages": sum(v["extracted_pages"] for v in text_docs.values()),
            "usable_pages": sum(v["usable_pages"] for v in text_docs.values()),
            "docs_not_extracted": sorted(v["paths"][0] for v in text_docs.values() if not v["extracted_pages"]),
            "audit": dict(sum((Counter(v["audit"]) for v in text_docs.values()), Counter()))}
    if a.rag:
        summ["docs_in_rag"] = sum(bool(v.get("rag_chunks")) for v in text_docs.values())
        summ["rag_chunks"] = sum(v.get("rag_chunks", 0) for v in text_docs.values())
    if a.cpt:
        summ["docs_in_cpt"] = sum(bool(v.get("cpt_records")) for v in text_docs.values())
        summ["cpt_records"] = sum(v.get("cpt_records", 0) for v in text_docs.values())
    by_folder = defaultdict(Counter)
    for v in text_docs.values():
        top = v["paths"][0].split("/")[0] if "/" in v["paths"][0] else "(root)"
        c = by_folder[top]
        c["docs"] += 1
        c["pages"] += v["pages"]
        c["extracted_pages"] += v["extracted_pages"]
        c["usable_pages"] += v["usable_pages"]
        c["in_rag"] += bool(v.get("rag_chunks"))
        c["in_cpt"] += bool(v.get("cpt_records"))
    summ["by_folder"] = {k: dict(v) for k, v in sorted(by_folder.items())}
    Path(a.out).write_text(json.dumps({"summary": summ, "docs": docs}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
