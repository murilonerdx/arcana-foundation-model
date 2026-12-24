"""Orchestrator: topic frontier, coverage, scheduling of the other agents, budget, checkpoints.

One run:
    1. seed frontier (first run only)
    2. for each of the next N uncovered topics:
         pending -> SearchAgent (every adapter) adds candidate URLs -> topic becomes 'active'
         for each candidate: adapter.fetch -> ValidationAgent -> ImplementationAgent.save
         accepted pages expand the frontier (concept links, capped by depth/priority)
         topic -> 'done' (>=1 accepted) / 'exhausted' (0 accepted) when no candidates remain;
         stays 'active' if the run budget ran out (resumed next run)
    3. upload pending files, maybe cut web_vN dataset, record run stats
"""
from __future__ import annotations

import json
import os
import re
import time
from collections import Counter
from pathlib import Path

from ..rag import fold
from .config import LEXICON, SEED_TOPICS, Limits, Paths
from .http import BudgetExceeded, PoliteFetcher
from .sink import ImplementationAgent, now_iso
from .sources import Candidate, canonical_url, default_adapters
from .state import State
from .validate import CorpusIndex, ValidationAgent

_CAP = re.compile(r"\b([A-Z][a-z]{2,}(?: (?:of |the |de )?[A-Z][a-z]{2,}){0,3})\b")
GENERIC = {"magic", "religion", "god", "spirit", "angel", "ritual", "history", "philosophy", "england", "europe"}


class Lock:
    def __init__(self, path: Path, stale_s: int = 6 * 3600):
        self.path, self.stale_s = path, stale_s

    def __enter__(self):
        if self.path.exists() and time.time() - self.path.stat().st_mtime < self.stale_s and self._alive():
            raise RuntimeError(f"another harvest run holds {self.path} (delete it if stale)")
        self.path.write_text(str(os.getpid()), encoding="utf-8")
        return self

    def _alive(self) -> bool:
        try:
            pid = int(self.path.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            return False
        try:
            import psutil
            return psutil.pid_exists(pid) and pid != os.getpid()
        except ImportError:
            return True  # cannot tell: be safe

    def __exit__(self, *a):
        self.path.unlink(missing_ok=True)


class Orchestrator:
    def __init__(self, paths: Paths | None = None, limits: Limits | None = None, adapters: dict | None = None,
                 fetcher: PoliteFetcher | None = None, sink: ImplementationAgent | None = None,
                 sources: list[str] | None = None, state: State | None = None, log=print):
        self.paths = (paths or Paths()).ensure()
        self.limits = limits or Limits()
        self.state = state or State(self.paths.state)
        self.fetcher = fetcher or PoliteFetcher(self.limits)
        all_ad = adapters if adapters is not None else default_adapters()
        self.adapters = {k: v for k, v in all_ad.items() if not sources or k in sources}
        self.validator = ValidationAgent(self.limits, self.state, CorpusIndex(self.paths.corpus_catalog))
        self.sink = sink or ImplementationAgent(self.paths, self.state, self.limits)
        self.sink.state = self.state
        if getattr(self.sink.renderer, "fetcher", None) is None:
            self.sink.renderer.fetcher = self.fetcher
        self.log = log

    # ------------------------------------------------------------------ frontier
    def seed(self) -> None:
        if not self.state.get("seeded"):
            with self.state.db:  # one transaction
                self.state.db.executemany(
                    "INSERT OR IGNORE INTO topics(name, query, depth, priority, added_at) VALUES(?,?,0,?,?)",
                    [(n, q, p, time.time()) for n, q, p in SEED_TOPICS])
            self.state.put("seeded", True)

    def add_priority_crawls(self, names: list[str] | None = None) -> list[str]:
        """Register user-designated deep crawls as active topics (picked before any pending topic)."""
        from .config import PRIORITY_CRAWLS
        out = []
        for spec in PRIORITY_CRAWLS:
            if names and spec["name"] not in names:
                continue
            ad = self.adapters.get(spec["name"])
            if ad is None:
                continue
            self.state.add_topic(spec["label"], spec["label"], 0, -100 + spec.get("priority", 0))
            row = self.state.db.execute("SELECT * FROM topics WHERE name=?", (spec["label"],)).fetchone()
            if row["status"] == "pending":
                self.search(row, only=[spec["name"]])  # seeds -> candidates, status active
                # a seed already known as an unprocessed candidate of another topic is moved to the crawl
                with self.state.batch():
                    for s in spec["seeds"]:
                        self.state.db.execute(
                            "UPDATE urls SET topic=?, source=?, meta=? WHERE canonical=? AND status='candidate'",
                            (spec["label"], spec["name"], json.dumps({"depth": 0}), canonical_url(s)))
            out.append(spec["label"])
        return out

    def add_topic(self, name: str, query: str | None = None, priority: int = 20) -> bool:
        return self.state.add_topic(name, query or name, 0, priority)

    def expand(self, doc, topic_row) -> list[str]:
        if topic_row["depth"] + 1 > self.limits.max_topic_depth:
            return []
        cands = list(doc.links)
        if not cands:  # non-wiki: frequent capitalized phrases
            cnt = Counter(m.group(1) for m in _CAP.finditer(doc.text[:300_000]))
            cands = [p for p, n in cnt.most_common(200) if n >= 3]
        added = []
        for c in cands:
            fc = fold(c)
            if fc in GENERIC or len(fc) < 4 or re.search(r"\d{3,}", fc) or fc.startswith(("list of", "index")):
                continue
            if not any(s in fc for s in LEXICON) or self.state.has_topic(c):
                continue
            # floor at 20: topics mined from priority crawls must not jump ahead of hand-picked ones
            child_priority = max(topic_row["priority"] + 10, 20)
            if self.state.add_topic(c, c, topic_row["depth"] + 1, child_priority, topic_row["name"]):
                added.append(c)
            if len(added) >= self.limits.max_expansions_per_page:
                break
        return added

    # ------------------------------------------------------------------ one topic
    def search(self, t, only: list[str] | None = None) -> int:
        n = 0
        crawl_names = {k for k, a in self.adapters.items() if k.startswith("crawl_")}
        for name, ad in self.adapters.items():
            if (only and name not in only) or (not only and name in crawl_names):
                continue  # crawl adapters only serve their own priority topic
            try:
                cands = ad.search(t["name"], t["query"], self.fetcher, self.limits.per_topic_candidates)
            except BudgetExceeded:
                raise
            except Exception as ex:  # noqa: BLE001 — one failing source must not stop the run
                self._event("search_error", topic=t["name"], source=name, error=f"{type(ex).__name__}: {ex}"[:300])
                continue
            with self.state.batch():
                for c in cands:
                    n += self.state.add_candidate(canonical_url(c.url), c.url, t["name"], c.source, c.title, c.meta)
        self.state.bump_topic(t["name"], "candidates", n)
        self.state.set_topic(t["name"], status="active")
        self._event("searched", topic=t["name"], candidates=n)
        return n

    def process_topic(self, t, stats: Counter, max_pages: int) -> None:
        if t["status"] == "pending":
            from .config import PRIORITY_CRAWLS
            crawl = [s["name"] for s in PRIORITY_CRAWLS if s["label"] == t["name"]]
            self.search(t, only=crawl or None)
        while True:  # re-query: TOC pages add chapter candidates while we work
            rows = self.state.candidates(t["name"], list(self.adapters))
            if not rows:
                break
            rows = self._prefer(t["name"], rows)[:10]  # small batches: newly found preferred URLs go first
            if not self._process_rows(t, rows, stats, max_pages):
                return  # budget hit: topic stays 'active' -> resumed next run
        if self.state.candidates(t["name"]):  # left for adapters not enabled in this run
            return
        fresh = self.state.db.execute("SELECT accepted FROM topics WHERE name=?", (t["name"],)).fetchone()
        self.state.set_topic(t["name"], status="done" if fresh["accepted"] else "exhausted", covered_at=time.time())

    @staticmethod
    def _prefer(topic: str, rows: list) -> list:
        """Priority crawls: URLs matching the spec's `prefer` patterns first (e.g. /dee/), then BFS order."""
        from .config import PRIORITY_CRAWLS
        spec = next((s for s in PRIORITY_CRAWLS if s["label"] == topic), None)
        if not spec or not spec.get("prefer"):
            return rows
        pats = [re.compile(p) for p in spec["prefer"]]

        def rank(r):
            hit = next((i for i, p in enumerate(pats) if p.search(r["url"])), len(pats))
            return (hit, json.loads(r["meta"] or "{}").get("depth", 9))
        return sorted(rows, key=rank)

    def _process_rows(self, t, rows, stats: Counter, max_pages: int) -> bool:
        for row in rows:
            if stats["accepted"] >= max_pages or not self.fetcher.budget_left():
                return False
            ad = self.adapters.get(row["source"])
            if ad is None:  # cannot happen: candidates() is filtered to the active adapters
                continue
            c = Candidate(row["url"], row["title"], row["source"], json.loads(row["meta"] or "{}"))
            try:
                doc = ad.fetch(c, self.fetcher)
            except BudgetExceeded:
                return False
            except PermissionError as ex:
                self.state.mark_url(row["canonical"], "rejected", f"not_allowed:{ex}"[:300])
                stats["rejected"] += 1
                stats["reject:not_allowed"] += 1
                continue
            except Exception as ex:  # noqa: BLE001
                self.state.mark_url(row["canonical"], "error", f"{type(ex).__name__}:{ex}"[:300])
                stats["errors"] += 1
                continue
            if doc.meta.get("crawl") and doc.child_links:  # deep crawl: in-scope links become candidates
                d = int(doc.meta.get("depth", 0)) + 1
                with self.state.batch():
                    for h in doc.child_links:
                        cu = canonical_url(h)
                        if self.state.add_candidate(cu, h, t["name"], doc.source, None, {"depth": d}):
                            stats["crawl_queued"] += 1
                        else:  # known but unprocessed under a regular adapter: the deep crawl takes it over
                            self.state.db.execute(
                                "UPDATE urls SET topic=?, source=?, meta=? WHERE canonical=? AND status='candidate'"
                                " AND source NOT LIKE 'crawl_%'", (t["name"], doc.source, json.dumps({"depth": d}), cu))
            if doc.is_toc:  # landing / table-of-contents page: queue its chapters, do not archive the TOC
                kid_meta = {k: v for k, v in doc.meta.items() if k not in ("depth",)}
                n = sum(self.state.add_candidate(canonical_url(h), h, t["name"], doc.source,
                                                 doc.title if doc.source == "wellcome" else None, kid_meta)
                        for h in doc.child_links[:12])
                self.state.mark_url(row["canonical"], "rejected", f"toc_page:queued_{n}")
                stats["reject:toc_page"] += 1
                continue
            v = self.validator.validate(doc, t["name"], t["query"])
            if not v.accepted:
                self.state.mark_url(row["canonical"], "rejected", v.reason)
                stats["rejected"] += 1
                stats["reject:" + v.reason.split(":")[0]] += 1
                if v.reason.startswith("too_short") and doc.child_links:  # TOC page: queue its chapters
                    for href in doc.child_links[:6]:
                        self.state.add_candidate(canonical_url(href), href, t["name"], doc.source, None)
                continue
            try:
                entry = self.sink.save(doc, v, t["name"])
            except Exception as ex:  # noqa: BLE001
                self.state.mark_url(row["canonical"], "error", f"save:{type(ex).__name__}:{ex}"[:300])
                stats["errors"] += 1
                continue
            self.state.mark_url(row["canonical"], "accepted", None, entry["doc_id"])
            self.state.bump_topic(t["name"], "accepted")
            stats["accepted"] += 1
            stats["license:" + v.license] += 1
            stats["source:" + doc.source] += 1
            stats["topic:" + t["name"]] += 1
            with self.state.batch():
                new_topics = self.expand(doc, t)
            stats["topics_added"] += len(new_topics)
            self._event("accepted", topic=t["name"], doc_id=entry["doc_id"], url=doc.url, license=v.license,
                        relevance=v.relevance.get("score"), quality=v.quality, pdf=entry["pdf_method"],
                        new_topics=new_topics)
        return True

    # ------------------------------------------------------------------ run / loop
    def run(self, topics: int = 3, max_pages: int = 20, upload: bool = True, cut_dataset: bool = True,
            only_topics: list[str] | None = None) -> dict:
        with Lock(self.paths.root / ".lock"):
            self.seed()
            self.limits.max_pages = max_pages
            self.fetcher.started, self.fetcher.fetches = time.time(), 0
            run_id = self.state.start_run({"topics": topics, "max_pages": max_pages,
                                           "sources": list(self.adapters), "limits": vars(self.limits)})
            stats: Counter = Counter()
            picked = []
            try:
                while len(picked) < topics and stats["accepted"] < max_pages and self.fetcher.budget_left():
                    nxt = [t for t in self.state.next_topics(topics + len(picked) + 200) if t["name"] not in picked
                           and (not only_topics or t["name"] in only_topics)]
                    if not nxt:
                        break
                    t = nxt[0]
                    picked.append(t["name"])
                    self.process_topic(t, stats, max_pages)
            except BudgetExceeded:
                pass
            finally:
                self.sink.renderer.close()
            out = {"run_id": run_id, "topics": picked, "fetches": self.fetcher.fetches,
                   "elapsed_s": round(time.time() - self.fetcher.started, 1), **dict(stats)}
            if upload:
                out["upload"] = self.sink.upload_pending()
            if cut_dataset:
                out["dataset"] = self.sink.maybe_cut_dataset()
            self.state.finish_run(run_id, out)
            self._event("run_finished", **out)
            return out

    def loop(self, interval: int, topics: int, max_pages: int, iterations: int = 0) -> None:
        i = 0
        while True:
            i += 1
            try:
                res = self.run(topics, max_pages)
                self.log(json.dumps({k: v for k, v in res.items() if not k.startswith("topic:")}, ensure_ascii=False))
            except RuntimeError as ex:  # lock held
                self.log(f"skip iteration: {ex}")
            if iterations and i >= iterations:
                return
            if not self.state.next_topics(1):
                self.log("frontier exhausted; stopping loop")
                return
            time.sleep(interval)

    def _event(self, kind: str, **kw) -> None:
        rec = {"t": now_iso(), "event": kind, **kw}
        with self.paths.log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        if kind in ("accepted", "search_error", "searched"):
            self.log(json.dumps(rec, ensure_ascii=False, default=str)[:300])
