"""CLI for the ARCANA web harvester.

    python -m arcana.harvest run    --topics 3 --max-pages 20 [--sources wikipedia,archive] [--upload rclone|drive_dir|none]
    python -m arcana.harvest loop   --interval 3600 --topics 3 --max-pages 20 [--iterations 0]
    python -m arcana.harvest status
    python -m arcana.harvest add-topic "Liber Juratus" --query "Sworn Book of Honorius"
    python -m arcana.harvest dataset [--force]      # cut web_vN now if there is new train-eligible material
    python -m arcana.harvest rag                    # rebuild the web RAG index from the queue (BM25)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .config import REMOTE_DIR, Limits, Paths, find_rclone


def build(args):
    from .orchestrator import Orchestrator
    from .sink import ImplementationAgent, PdfRenderer
    from .state import State

    paths = Paths()
    if args.dir:
        paths.root = Path(args.dir)
        os.environ["ARCANA_HARVEST_DIR"] = args.dir
    limits = Limits()
    for k in ("max_fetches", "max_seconds", "min_delay_s"):
        if getattr(args, k, None) is not None:
            setattr(limits, k, getattr(args, k))
    paths.ensure()
    state = State(paths.state)
    rclone = args.rclone or find_rclone()
    sink = ImplementationAgent(paths, state, limits, PdfRenderer(use_playwright=not args.no_playwright),
                               upload=args.upload, rclone=rclone, remote=args.remote, drive_dir=args.drive_dir)
    sources = args.sources.split(",") if args.sources else None
    return Orchestrator(paths, limits, sources=sources, sink=sink, state=state)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m arcana.harvest")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--dir", help="harvest dir (default data/harvest or $ARCANA_HARVEST_DIR)")
        p.add_argument("--sources", help="comma list: wikipedia,wikisource,archive,gutenberg,sacred_texts,"
                                         "esoteric_archives,hermetic_library")
        p.add_argument("--upload", default="rclone", choices=["rclone", "drive_dir", "none"])
        p.add_argument("--rclone")
        p.add_argument("--remote", default=REMOTE_DIR)
        p.add_argument("--drive-dir", dest="drive_dir", help="mounted Drive folder (Colab) for --upload drive_dir")
        p.add_argument("--no-playwright", action="store_true", help="PDF via PyMuPDF text render only")
        p.add_argument("--max-fetches", dest="max_fetches", type=int)
        p.add_argument("--max-seconds", dest="max_seconds", type=int)
        p.add_argument("--min-delay", dest="min_delay_s", type=float)

    r = sub.add_parser("run")
    common(r)
    r.add_argument("--topics", type=int, default=3)
    r.add_argument("--max-pages", type=int, default=20)
    r.add_argument("--no-dataset", action="store_true")
    lp = sub.add_parser("loop")
    common(lp)
    lp.add_argument("--interval", type=int, default=3600, help="seconds between runs")
    lp.add_argument("--topics", type=int, default=3)
    lp.add_argument("--max-pages", type=int, default=20)
    lp.add_argument("--iterations", type=int, default=0, help="0 = until frontier exhausted / Ctrl+C")
    st = sub.add_parser("status")
    st.add_argument("--dir")
    at = sub.add_parser("add-topic")
    at.add_argument("name")
    at.add_argument("--query")
    at.add_argument("--priority", type=int, default=20)
    at.add_argument("--dir")
    ds = sub.add_parser("dataset")
    common(ds)
    ds.add_argument("--force", action="store_true")
    up = sub.add_parser("upload", help="upload files not yet on Drive (rclone or --drive-dir)")
    common(up)
    rl = sub.add_parser("relicense", help="re-classify rights of harvested docs (human review)")
    common(rl)
    rl.add_argument("license", choices=["public_domain", "cc_by_sa", "copyrighted_unknown"])
    rl.add_argument("--basis", required=True, help="why (kept in license_basis)")
    rl.add_argument("--doc-ids", dest="doc_ids", help="comma list")
    rl.add_argument("--source", help="all docs from this source")
    cr = sub.add_parser("crawl", help="deep crawl of the user-designated priority sites (config.PRIORITY_CRAWLS)")
    common(cr)
    cr.add_argument("--only", help="comma list of crawl names, e.g. crawl_esotericarchives")
    cr.add_argument("--max-pages", type=int, default=50)
    ex = sub.add_parser("export", help="(re)write export/<source>/<doc_id>.md + .meta.json for all docs")
    common(ex)
    wd = sub.add_parser("withdraw", help="remove wrongly accepted docs (not yet uploaded / versioned)")
    common(wd)
    wd.add_argument("doc_ids", help="comma list")
    wd.add_argument("--reason", required=True)
    pr = sub.add_parser("pairs", help="(page image, transcription) pairs for a future vision model; no training")
    common(pr)
    pr.add_argument("--pair-sources", dest="pair_sources", default="wikisource,archive,wellcome")
    pr.add_argument("--max-pairs", dest="max_pairs", type=int, default=200)
    pr.add_argument("--max-pages-per-item", dest="max_pages_per_item", type=int, default=60)
    pr.add_argument("--work", action="append", default=[], help="extra Wikisource work URL (repeatable)")
    pr.add_argument("--clean-only", dest="clean_only", action="store_true",
                    help="only strip parser residue from existing Wikisource pair texts")
    ht = sub.add_parser("htr", help="stratified sample of open HTR line datasets into pairs/htr_<name>/ (no training)")
    ht.add_argument("--dir")
    ht.add_argument("--datasets", default="catmus_medieval,catmus_modern")
    ht.add_argument("--max-lines", dest="max_lines", default="30000,20000",
                    help="per dataset, comma list aligned with --datasets")
    pr = sub.add_parser("pairs-report", help="counts of pairs by source/era/script/license")
    pr.add_argument("--dir")
    rg = sub.add_parser("rag")
    rg.add_argument("--dir")
    rg.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles default to cp1252

    if a.cmd == "pairs-report":
        from .pairs import pairs_report
        rep = pairs_report(Path(a.dir) if a.dir else Paths().root)
        print(json.dumps(rep, ensure_ascii=False, indent=1))
        return 0

    if a.cmd == "htr":
        from .htr import ingest_htr
        root = Path(a.dir) if a.dir else Paths().root
        caps = [int(x) for x in a.max_lines.split(",")]
        res = []
        for i, name in enumerate(a.datasets.split(",")):
            res.append(ingest_htr(root, name, caps[min(i, len(caps) - 1)], log=lambda m: print(m, file=sys.stderr)))
            print(json.dumps(res[-1], ensure_ascii=False))
        return 0

    if a.cmd in ("status", "add-topic", "rag"):
        from .state import State
        paths = Paths()
        if a.dir:
            paths.root = Path(a.dir)
        st = State(paths.ensure().state)
        if a.cmd == "status":
            s = st.summary()
            if paths.ready_flag.exists():
                s["ready_for_training"] = json.loads(paths.ready_flag.read_text(encoding="utf-8"))
            print(json.dumps(s, ensure_ascii=False, indent=1, default=str))
        elif a.cmd == "add-topic":
            print("added" if st.add_topic(a.name, a.query or a.name, 0, a.priority) else "exists")
        else:
            from .. import rag
            out = a.out or str(paths.root / "rag")
            ns = argparse.Namespace(extracted=str(paths.text), catalog=str(paths.catalog), out=out, dense=False,
                                    dense_model="intfloat/multilingual-e5-small")
            rc = rag.build(ns)
            st.db.execute("UPDATE docs SET rag_queued=1")
            st.db.commit()
            return rc
        return 0

    orch = build(a)
    if a.cmd == "run":
        res = orch.run(a.topics, a.max_pages, upload=a.upload != "none", cut_dataset=not a.no_dataset)
        print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    elif a.cmd == "loop":
        try:
            orch.loop(a.interval, a.topics, a.max_pages, a.iterations)
        except KeyboardInterrupt:
            print("loop stopped by user; state is checkpointed", file=sys.stderr)
    elif a.cmd == "crawl":
        labels = orch.add_priority_crawls(a.only.split(",") if a.only else None)
        res = orch.run(len(labels), a.max_pages, upload=a.upload != "none", cut_dataset=True, only_topics=labels)
        print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    elif a.cmd == "export":
        print(json.dumps({"exported": orch.sink.export_all()}))
    elif a.cmd == "withdraw":
        print(json.dumps({"withdrawn": orch.sink.withdraw(a.doc_ids.split(","), a.reason)}))
    elif a.cmd == "relicense":
        ids = orch.sink.relicense(a.license, a.basis, a.doc_ids.split(",") if a.doc_ids else None, a.source)
        print(json.dumps({"relicensed": ids, "license": a.license}, indent=1))
    elif a.cmd == "upload":
        print(json.dumps(orch.sink.upload_pending(), ensure_ascii=False, indent=1))
    elif a.cmd == "pairs":
        from .pairs import clean_existing_wikisource, harvest_pairs
        cleaned = clean_existing_wikisource(orch.paths.root)
        if a.clean_only:
            print(json.dumps({"cleaned": cleaned}))
            return 0
        from .config import DEE_WIKISOURCE_WORKS
        res = harvest_pairs(orch.paths.root, orch.fetcher, a.pair_sources.split(","), a.max_pairs,
                            a.max_pages_per_item, extra_wikisource=DEE_WIKISOURCE_WORKS + a.work,
                            log=lambda m: print(m, file=sys.stderr))
        print(json.dumps(res, ensure_ascii=False, indent=1))
    elif a.cmd == "dataset":
        print(json.dumps(orch.sink.maybe_cut_dataset(force=a.force), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
