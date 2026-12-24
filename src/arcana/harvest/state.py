"""Checkpointed harvest state in SQLite: topic frontier, URL statuses, accepted docs, runs.

Every status change is committed immediately, so an interrupted run resumes where it stopped:
pending topics stay pending, URLs left in status 'candidate' are processed by the next run.
"""
from __future__ import annotations

import contextlib
import json
import sqlite3
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS topics(
  name TEXT PRIMARY KEY, query TEXT NOT NULL, depth INTEGER NOT NULL DEFAULT 0,
  priority INTEGER NOT NULL DEFAULT 50, status TEXT NOT NULL DEFAULT 'pending',
  parent TEXT, added_at REAL, covered_at REAL, accepted INTEGER NOT NULL DEFAULT 0,
  candidates INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS urls(
  canonical TEXT PRIMARY KEY, url TEXT NOT NULL, topic TEXT, source TEXT, title TEXT,
  meta TEXT, status TEXT NOT NULL DEFAULT 'candidate', reason TEXT, doc_id TEXT,
  added_at REAL, processed_at REAL);
CREATE TABLE IF NOT EXISTS docs(
  doc_id TEXT PRIMARY KEY, canonical TEXT, sha256 TEXT UNIQUE, minhash TEXT, license TEXT,
  topic TEXT, source TEXT, title TEXT, chars INTEGER, train_eligible INTEGER,
  uploaded INTEGER NOT NULL DEFAULT 0, dataset_version TEXT, rag_queued INTEGER NOT NULL DEFAULT 0,
  added_at REAL);
CREATE TABLE IF NOT EXISTS runs(
  id INTEGER PRIMARY KEY AUTOINCREMENT, started REAL, finished REAL, params TEXT, stats TEXT);
CREATE TABLE IF NOT EXISTS kv(key TEXT PRIMARY KEY, value TEXT);
"""


class State:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), timeout=30)
        self.db.row_factory = sqlite3.Row
        # WAL + NORMAL: one fsync per checkpoint instead of per commit (the corpus disk is often busy);
        # still crash-safe for the application (a lost last commit only re-processes one URL).
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript(SCHEMA)
        self._commit()

    _batch = 0

    def _commit(self) -> None:
        if not self._batch:
            self.db.commit()

    @contextlib.contextmanager
    def batch(self):
        """Group many small writes into one commit (each commit costs an fsync on a busy disk)."""
        self._batch += 1
        try:
            yield self
        finally:
            self._batch -= 1
            if not self._batch:
                self.db.commit()

    # ---- topics ----
    def add_topic(self, name: str, query: str, depth: int = 0, priority: int = 50, parent: str | None = None) -> bool:
        cur = self.db.execute(
            "INSERT OR IGNORE INTO topics(name, query, depth, priority, parent, added_at) VALUES(?,?,?,?,?,?)",
            (name, query, depth, priority, parent, time.time()))
        self._commit()
        return cur.rowcount > 0

    def has_topic(self, name: str) -> bool:
        return self.db.execute("SELECT 1 FROM topics WHERE lower(name)=lower(?)", (name,)).fetchone() is not None

    def next_topics(self, n: int) -> list[sqlite3.Row]:
        """Uncovered topics first: those with leftover candidates ('active'), then pending by priority/depth."""
        return self.db.execute(
            "SELECT * FROM topics WHERE status IN ('active','pending') "
            "ORDER BY status='active' DESC, priority, depth, added_at LIMIT ?", (n,)).fetchall()

    def set_topic(self, name: str, **kw) -> None:
        sets = ", ".join(f"{k}=?" for k in kw)
        self.db.execute(f"UPDATE topics SET {sets} WHERE name=?", (*kw.values(), name))
        self._commit()

    def bump_topic(self, name: str, field: str, by: int = 1) -> None:
        assert field in ("accepted", "candidates")
        self.db.execute(f"UPDATE topics SET {field}={field}+? WHERE name=?", (by, name))
        self._commit()

    # ---- urls ----
    def add_candidate(self, canonical: str, url: str, topic: str, source: str, title: str | None,
                      meta: dict | None = None) -> bool:
        cur = self.db.execute(
            "INSERT OR IGNORE INTO urls(canonical, url, topic, source, title, meta, added_at) VALUES(?,?,?,?,?,?,?)",
            (canonical, url, topic, source, title, json.dumps(meta or {}, ensure_ascii=False), time.time()))
        self._commit()
        return cur.rowcount > 0

    def candidates(self, topic: str, sources: list[str] | None = None) -> list[sqlite3.Row]:
        sql, args = "SELECT * FROM urls WHERE topic=? AND status='candidate'", [topic]
        if sources is not None:
            sql += f" AND source IN ({','.join('?' * len(sources))})"
            args += list(sources)
        return self.db.execute(sql + " ORDER BY added_at", args).fetchall()

    def mark_url(self, canonical: str, status: str, reason: str | None = None, doc_id: str | None = None) -> None:
        self.db.execute("UPDATE urls SET status=?, reason=?, doc_id=?, processed_at=? WHERE canonical=?",
                        (status, reason, doc_id, time.time(), canonical))
        self._commit()

    def url_known(self, canonical: str) -> bool:
        return self.db.execute("SELECT 1 FROM urls WHERE canonical=?", (canonical,)).fetchone() is not None

    # ---- docs ----
    def sha_known(self, sha: str) -> str | None:
        r = self.db.execute("SELECT doc_id FROM docs WHERE sha256=?", (sha,)).fetchone()
        return r["doc_id"] if r else None

    def minhashes(self):
        for r in self.db.execute("SELECT doc_id, minhash FROM docs WHERE minhash IS NOT NULL"):
            yield r["doc_id"], json.loads(r["minhash"])

    def add_doc(self, rec: dict) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO docs(doc_id, canonical, sha256, minhash, license, topic, source, title, chars,"
            " train_eligible, added_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (rec["doc_id"], rec["canonical"], rec["sha256"], json.dumps(rec["minhash"]), rec["license"],
             rec["topic"], rec["source"], rec["title"], rec["chars"], int(rec["train_eligible"]), time.time()))
        self._commit()

    def docs_where(self, where: str = "1=1", args: tuple = ()) -> list[sqlite3.Row]:
        return self.db.execute(f"SELECT * FROM docs WHERE {where}", args).fetchall()

    def set_docs(self, doc_ids: list[str], **kw) -> None:
        sets = ", ".join(f"{k}=?" for k in kw)
        self.db.executemany(f"UPDATE docs SET {sets} WHERE doc_id=?", [(*kw.values(), d) for d in doc_ids])
        self._commit()

    # ---- runs / kv ----
    def start_run(self, params: dict) -> int:
        cur = self.db.execute("INSERT INTO runs(started, params) VALUES(?,?)", (time.time(), json.dumps(params)))
        self._commit()
        return cur.lastrowid

    def finish_run(self, run_id: int, stats: dict) -> None:
        self.db.execute("UPDATE runs SET finished=?, stats=? WHERE id=?", (time.time(), json.dumps(stats), run_id))
        self._commit()

    def get(self, key: str, default=None):
        r = self.db.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
        return json.loads(r["value"]) if r else default

    def put(self, key: str, value) -> None:
        self.db.execute("INSERT OR REPLACE INTO kv(key, value) VALUES(?,?)", (key, json.dumps(value)))
        self._commit()

    def summary(self) -> dict:
        q = lambda sql: [dict(r) for r in self.db.execute(sql)]  # noqa: E731
        return {
            "topics": q("SELECT status, count(*) n FROM topics GROUP BY status"),
            "urls": q("SELECT status, count(*) n FROM urls GROUP BY status"),
            "reject_reasons": q("SELECT substr(reason,1,instr(reason||':',':')-1) reason, count(*) n FROM urls "
                                "WHERE status='rejected' GROUP BY 1 ORDER BY n DESC"),
            "docs_by_license": q("SELECT license, count(*) n, sum(chars) chars FROM docs GROUP BY license"),
            "docs_by_topic": q("SELECT topic, count(*) n FROM docs GROUP BY topic ORDER BY n DESC"),
            "docs_by_source": q("SELECT source, count(*) n FROM docs GROUP BY source"),
            "not_uploaded": q("SELECT count(*) n FROM docs WHERE uploaded=0")[0]["n"],
            "train_eligible_unversioned": q("SELECT count(*) n FROM docs WHERE train_eligible=1 "
                                            "AND dataset_version IS NULL")[0]["n"],
            "last_runs": q("SELECT id, started, finished, stats FROM runs ORDER BY id DESC LIMIT 3"),
        }

    def close(self) -> None:
        self.db.close()
