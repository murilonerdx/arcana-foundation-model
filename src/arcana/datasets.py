"""Phase D — versioned datasets.

cpt   : continued-pretraining corpus from extracted pages (quality-filtered, non-private, deduped).
        Split is by DOCUMENT (never by page) so val/test documents are unseen in training.
sft   : grounded instruction examples generated from retrieved passages by a LOCAL model (Ollama).
        Every example is marked synthetic, keeps its source passage+page, and starts review_status=pending.
check : n-gram contamination check between benchmark items and training data.

    python -m arcana.datasets cpt --extracted data/extracted --out data/datasets --version cpt_v1
    python -m arcana.datasets sft --rag data/rag --out data/datasets --version sft_v1 --model qwen3:8b --n 500
    python -m arcana.datasets check --train data/datasets/cpt_v1/train.jsonl --bench benchmarks/arcana_bench_v0.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

from .rag import fold
from .taxonomy import excluded, is_ritual_template

SPLIT = {"train": 0.94, "val": 0.03, "test": 0.03}


def split_of(doc_id: str) -> str:
    x = int(hashlib.sha256(("arcana-split-v1" + doc_id).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    if x < SPLIT["train"]:
        return "train"
    return "val" if x < SPLIT["train"] + SPLIT["val"] else "test"


def file_sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def clean_page(t: str) -> str:
    t = re.sub(r"-\n(?=[a-zà-ú])", "", t)  # de-hyphenate line breaks
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def cmd_cpt(args) -> int:
    out = Path(args.out) / args.version
    if out.exists() and not args.force:
        print(f"{out} exists — datasets are immutable; choose a new --version", file=sys.stderr)
        return 1
    out.mkdir(parents=True, exist_ok=True)
    cat = {e["sha256"][:16]: e for c in args.catalog.split(",") if Path(c).exists()
           for e in (json.loads(l) for l in open(c, encoding="utf-8") if l.strip()) if e.get("sha256")}
    docs = defaultdict(list)
    for f in sorted(f for d in args.extracted.split(",") for f in Path(d).glob("*.jsonl")):  # corpus + web harvest
        if f.name in ("extract_log.jsonl", "ocr_audit.jsonl"):  # logs, not pages
            continue
        for l in f.open(encoding="utf-8"):
            p = json.loads(l)
            if "text" in p:  # page records only
                docs[p["doc_id"]].append(p)
    bad_audit = {}  # (doc_id, page) -> verdict, for pages the OCR audit judged unusable
    excl = {v for v in (args.exclude_verdicts or "").split(",") if v}
    for d in args.extracted.split(","):
        ap = Path(d) / "ocr_audit.jsonl"
        if excl and ap.exists():
            for l in ap.open(encoding="utf-8", errors="replace"):
                try:
                    r = json.loads(l)
                except json.JSONDecodeError:
                    continue
                if r.get("verdict") in excl:
                    bad_audit[(r["doc_id"], r["page"])] = (r["verdict"], r.get("method"))
    # --holdout-from: every document trains (none is held out whole); only the pages behind the grounded
    # test questions (gold page +-1) are held out, and they form val.jsonl -> an honest unseen-text eval loss
    holdout = set()
    for hp in (args.holdout_from or "").split(","):
        if hp and Path(hp).exists():
            for l in open(hp, encoding="utf-8"):
                it = json.loads(l)
                if it.get("gold_doc") is not None:
                    holdout.update((it["gold_doc"], it["gold_page"] + o) for o in (-1, 0, 1))
    seen_pages, stats = set(), defaultdict(int)
    writers = {s: (out / f"{s}.jsonl").open("w", encoding="utf-8") for s in SPLIT}
    doc_split = {}
    for doc_id, pages in docs.items():
        e = cat.get(doc_id, {})
        rel = pages[0].get("rel_path", "")
        if excluded(rel, e.get("private"), args.allow_ritual_templates):
            stats["skipped_private_docs"] += 1
            continue
        if is_ritual_template(rel):
            # opt-in folder: only name-scrubbed pages (arcana.ritual_templates scrub) may enter; tagged so they can
            # be dropped by `license` before any release
            if not all(p.get("names_scrubbed") for p in pages):
                stats["skipped_unscrubbed_ritual_template"] += 1
                continue
            e = {**e, "license": "private_ritual_template", "source": "ritual_template"}
        s = "train" if holdout else split_of(doc_id)
        doc_split[doc_id] = s
        held, held_pages = [], []
        buf, buf_pages = [], []
        for p in sorted(pages, key=lambda x: x["page"]):
            if p["quality"] < args.min_quality or p["chars"] < 200:
                stats["dropped_low_quality_pages"] += 1
                continue
            # audit verdicts predate the re-OCR: drop only pages still holding the text that was audited
            ba = bad_audit.get((doc_id, p["page"]))
            if ba and ba[1] == p.get("method"):
                stats[f"dropped_audit_{ba[0]}"] += 1
                continue
            h = hashlib.md5(fold(p["text"])[:2000].encode()).hexdigest()
            if h in seen_pages:
                stats["dropped_duplicate_pages"] += 1
                continue
            seen_pages.add(h)
            if (doc_id, p["page"]) in holdout:
                held.append(clean_page(p["text"]))
                held_pages.append(p["page"])
                stats["holdout_pages"] += 1
                continue
            buf.append(clean_page(p["text"]))
            buf_pages.append(p["page"])
            if sum(len(x) for x in buf) >= args.chars_per_record:
                writers[s].write(json.dumps({"text": "\n\n".join(buf), "doc_id": doc_id, "title": e.get("title"),
                                             "pages": [buf_pages[0], buf_pages[-1]], "source": e.get("source") or "corpus", "license": e.get("license"),
                                             "categories": e.get("categories", [])}, ensure_ascii=False) + "\n")
                stats[f"{s}_records"] += 1
                stats[f"{s}_chars"] += sum(len(x) for x in buf)
                buf, buf_pages = [], []
        if buf:
            writers[s].write(json.dumps({"text": "\n\n".join(buf), "doc_id": doc_id, "title": e.get("title"),
                                         "pages": [buf_pages[0], buf_pages[-1]], "source": e.get("source") or "corpus", "license": e.get("license"),
                                         "categories": e.get("categories", [])}, ensure_ascii=False) + "\n")
            stats[f"{s}_records"] += 1
            stats[f"{s}_chars"] += sum(len(x) for x in buf)
        if held:
            writers["val"].write(json.dumps({"text": "\n\n".join(held), "doc_id": doc_id, "title": e.get("title"),
                                             "pages": held_pages, "source": e.get("source") or "corpus",
                                             "license": e.get("license"), "categories": e.get("categories", []),
                                             "holdout": "grounded_test"}, ensure_ascii=False) + "\n")
            stats["val_records"] += 1
    for w in writers.values():
        w.close()
    manifest = {
        "version": args.version, "type": "continued_pretraining", "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "params": {"min_quality": args.min_quality, "exclude_verdicts": args.exclude_verdicts, "holdout_from": args.holdout_from, "chars_per_record": args.chars_per_record, "split": SPLIT,
                   "split_salt": "arcana-split-v1"},
        "transformations": ["exclude private docs", "drop pages quality<min or <200 chars",
                            "exact page dedupe (md5 of folded first 2000 chars)", "de-hyphenation",
                            "whitespace normalization", "document-level split"],
        "stats": dict(stats), "approx_tokens": {s: stats.get(f"{s}_chars", 0) // 4 for s in SPLIT},
        "doc_split": doc_split,
        "files": {s: file_sha(out / f"{s}.jsonl") for s in SPLIT},
        "license_note": "PRIVATE — contains copyrighted text (corpus books and web pages marked copyrighted_unknown). "
                        "Model trained on it stays private; drop records by `license` before any public release.",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "doc_split"}, ensure_ascii=False, indent=1))
    return 0


SFT_PROMPT = """Você recebe um TRECHO de um documento (obra: "{title}", página {page}).
Crie {n} pares pergunta/resposta em português que possam ser respondidos APENAS com o trecho.
Regras: não invente nada fora do trecho; se o trecho for prática/opinião de um autor, atribua ao autor
("segundo o texto..."); não cite páginas ou obras diferentes; respostas de 2 a 6 frases.
Responda só JSON: [{{"question": "...", "answer": "..."}}]

TRECHO:
\"\"\"{text}\"\"\""""


def ollama(model: str, prompt: str, host: str) -> str:
    req = urllib.request.Request(f"{host}/api/generate", data=json.dumps(
        {"model": model, "prompt": prompt, "stream": False, "format": "json",
         "options": {"temperature": 0.3}}).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())["response"]


def cmd_sft(args) -> int:
    out = Path(args.out) / args.version
    out.mkdir(parents=True, exist_ok=True)
    chunks = [json.loads(l) for l in (Path(args.rag) / "chunks.jsonl").open(encoding="utf-8")]
    cpt_manifest = json.loads(Path(args.cpt_manifest).read_text(encoding="utf-8")) if args.cpt_manifest else None
    if cpt_manifest:  # keep SFT train sources inside CPT train docs -> no leakage into held-out docs
        chunks = [c for c in chunks if cpt_manifest["doc_split"].get(c["doc_id"]) == "train"]
    chunks = [c for c in chunks if c["quality"] >= 0.7 and len(c["text"]) > 500]
    random.Random(args.seed).shuffle(chunks)
    path = out / "train.jsonl"
    done = sum(1 for _ in path.open(encoding="utf-8")) if path.exists() else 0  # resumable
    with path.open("a", encoding="utf-8") as f:
        for c in chunks[done // 2:]:
            if done >= args.n:
                break
            try:
                raw = ollama(args.model, SFT_PROMPT.format(title=c["title"], page=c["page"], text=c["text"], n=2), args.host)
                data = json.loads(raw)
                items = data if isinstance(data, list) else next((v for v in data.values() if isinstance(v, list)), [data])
            except Exception as ex:  # noqa: BLE001
                print("gen error:", ex, file=sys.stderr)
                continue
            for it in items[:2]:
                q, a = (it.get("question") or "").strip(), (it.get("answer") or "").strip()
                if len(q) < 10 or len(a) < 20:
                    continue
                rec = {"messages": [
                    {"role": "system", "content": "Você é ARCANA, pesquisador de tradições esotéricas. Responda com base nas fontes fornecidas e cite-as."},
                    {"role": "user", "content": f"Fonte [1]: {c['title']}, p. {c['page']}\n{c['text']}\n\nPergunta: {q}"},
                    {"role": "assistant", "content": a + f" [1: {c['title']}, p. {c['page']}]"}],
                    "source_doc": c["doc_id"], "source_page": c["page"], "origin": f"synthetic:{args.model}",
                    "review_status": "pending"}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done += 1
            print(f"{done}/{args.n}", flush=True)
    (out / "manifest.json").write_text(json.dumps({
        "version": args.version, "type": "sft_grounded_synthetic", "generator": args.model, "n": done,
        "seed": args.seed, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "warning": "Synthetic. Not a historical source. Sample & review before training.",
        "file_sha256": file_sha(path)}, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


def ngrams(t: str, n: int = 13) -> set:
    w = fold(t).split()
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def cmd_check(args) -> int:
    bench = [json.loads(l) for l in open(args.bench, encoding="utf-8")]
    bgrams = {b["id"]: ngrams(b["question"] + " " + " ".join(b.get("reference_points", [])), args.n) for b in bench}
    hits = defaultdict(int)
    for l in open(args.train, encoding="utf-8"):
        r = json.loads(l)
        text = r.get("text") or " ".join(m["content"] for m in r.get("messages", []))
        g = ngrams(text, args.n)
        for bid, bg in bgrams.items():
            if bg & g:
                hits[bid] += 1
    print(json.dumps({"bench_items": len(bench), "contaminated_items": len(hits), "detail": hits}, indent=1))
    return 1 if hits else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cpt")
    c.add_argument("--extracted", default="data/extracted")
    c.add_argument("--catalog", default="data/inventory/catalog.jsonl")
    c.add_argument("--out", default="data/datasets")
    c.add_argument("--version", required=True)
    c.add_argument("--min-quality", type=float, default=0.6)
    c.add_argument("--chars-per-record", type=int, default=6000)
    c.add_argument("--force", action="store_true")
    c.add_argument("--holdout-from", default="", help="eval jsonl(s) with gold_doc/gold_page: hold out only those pages")
    c.add_argument("--exclude-verdicts", default="", help="OCR-audit verdicts to drop, e.g. garbage,empty")
    c.add_argument("--allow-ritual-templates", action="store_true",
                   help="admit name-scrubbed pages of the private Astral/Rituais folder (default: excluded)")
    s = sub.add_parser("sft")
    s.add_argument("--rag", default="data/rag")
    s.add_argument("--out", default="data/datasets")
    s.add_argument("--version", required=True)
    s.add_argument("--cpt-manifest")
    s.add_argument("--model", default="qwen3:8b")
    s.add_argument("--host", default="http://localhost:11434")
    s.add_argument("--n", type=int, default=500)
    s.add_argument("--seed", type=int, default=7)
    k = sub.add_parser("check")
    k.add_argument("--train", required=True)
    k.add_argument("--bench", required=True)
    k.add_argument("--n", type=int, default=13)
    args = ap.parse_args(argv)
    return {"cpt": cmd_cpt, "sft": cmd_sft, "check": cmd_check}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
