from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Iterator, Optional

from dateutil.relativedelta import relativedelta

_INITIALIZED: set[str] = set()
_INIT_LOCK = Lock()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def encode(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def identity(value: Any) -> str:
    return hashlib.sha256(encode(value).encode()).hexdigest()[:24]


class EvidenceStore:
    """Immutable research records and snapshots; only job state is mutable."""

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path or os.getenv(
            "EVIDENCE_DB_PATH", str(Path(__file__).resolve().parents[2] / "data" / "evidence.sqlite3")
        ))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        key = str(self.path.resolve())
        with _INIT_LOCK:
            if key not in _INITIALIZED or not self.path.exists():
                self._initialize()
                _INITIALIZED.add(key)

    def _initialize(self) -> None:
        with self.connect() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS records (
                    kind TEXT NOT NULL, id TEXT NOT NULL, created_at TEXT NOT NULL,
                    payload TEXT NOT NULL, PRIMARY KEY(kind, id)
                );
                CREATE INDEX IF NOT EXISTS records_recent ON records(kind, created_at DESC);
                CREATE TRIGGER IF NOT EXISTS records_immutable BEFORE UPDATE ON records
                    BEGIN SELECT RAISE(ABORT, 'Research records are immutable'); END;
                CREATE TRIGGER IF NOT EXISTS records_no_delete BEFORE DELETE ON records
                    BEGIN SELECT RAISE(ABORT, 'Research records are immutable'); END;
                CREATE TABLE IF NOT EXISTS bars (
                    version TEXT NOT NULL, ticker TEXT NOT NULL, session TEXT NOT NULL,
                    open REAL NOT NULL, high REAL NOT NULL, low REAL NOT NULL,
                    close REAL NOT NULL, adj_close REAL NOT NULL, volume REAL NOT NULL,
                    PRIMARY KEY(version, ticker, session)
                );
                CREATE TRIGGER IF NOT EXISTS bars_immutable BEFORE UPDATE ON bars
                    BEGIN SELECT RAISE(ABORT, 'Price snapshots are immutable'); END;
                CREATE TRIGGER IF NOT EXISTS bars_no_delete BEFORE DELETE ON bars
                    BEGIN SELECT RAISE(ABORT, 'Price snapshots are immutable'); END;
                CREATE TABLE IF NOT EXISTS bar_revisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, ticker TEXT NOT NULL, session TEXT NOT NULL,
                    fingerprint TEXT NOT NULL, deleted INTEGER NOT NULL DEFAULT 0,
                    open REAL, high REAL, low REAL, close REAL, adj_close REAL, volume REAL
                );
                CREATE INDEX IF NOT EXISTS bar_revision_lookup ON bar_revisions(ticker, session, id);
                CREATE TRIGGER IF NOT EXISTS revisions_immutable BEFORE UPDATE ON bar_revisions
                    BEGIN SELECT RAISE(ABORT, 'Price revisions are immutable'); END;
                CREATE TRIGGER IF NOT EXISTS revisions_no_delete BEFORE DELETE ON bar_revisions
                    BEGIN SELECT RAISE(ABORT, 'Price revisions are immutable'); END;
                CREATE TABLE IF NOT EXISTS edges (
                    id TEXT PRIMARY KEY, from_type TEXT NOT NULL, from_id TEXT NOT NULL,
                    relation TEXT NOT NULL, to_type TEXT NOT NULL, to_id TEXT NOT NULL,
                    as_of TEXT NOT NULL, metadata TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS edges_from ON edges(from_id);
                CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY, command TEXT NOT NULL, status TEXT NOT NULL,
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                    detail TEXT NOT NULL, result TEXT
                );
                CREATE UNIQUE INDEX IF NOT EXISTS one_active_job ON jobs((1))
                    WHERE status IN ('queued', 'running');
            """)
            now = datetime.now(timezone.utc)
            cutoff = (now.date() - relativedelta(years=2)).isoformat()
            db.execute("INSERT OR IGNORE INTO settings VALUES ('holdout_start', ?)", (cutoff,))

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def setting(self, key: str) -> str:
        with self.connect() as db:
            return db.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()[0]

    @staticmethod
    def insert(db: sqlite3.Connection, kind: str, item: dict[str, Any]) -> bool:
        return db.execute(
            "INSERT OR IGNORE INTO records VALUES (?, ?, ?, ?)",
            (kind, item["id"], item.get("createdAt", utc_now()), encode(item)),
        ).rowcount == 1

    def put(self, kind: str, item: dict[str, Any]) -> bool:
        with self.connect() as db:
            return self.insert(db, kind, item)

    def get(self, kind: str, key: str) -> Optional[dict[str, Any]]:
        with self.connect() as db:
            row = db.execute("SELECT payload FROM records WHERE kind=? AND id=?", (kind, key)).fetchone()
        return json.loads(row[0]) if row else None

    def list(self, kind: str, limit: int = 1000) -> list[dict[str, Any]]:
        with self.connect() as db:
            rows = db.execute(
                "SELECT payload FROM records WHERE kind=? ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (kind, limit),
            ).fetchall()
        return [json.loads(r[0]) for r in rows]

    def count(self, kind: str) -> int:
        with self.connect() as db:
            return db.execute("SELECT count(*) FROM records WHERE kind=?", (kind,)).fetchone()[0]

    @staticmethod
    def edge(db: sqlite3.Connection, from_type: str, from_id: str, relation: str,
             to_type: str, to_id: str, metadata: Optional[dict] = None) -> None:
        edge = [from_type, from_id, relation, to_type, to_id, metadata or {}]
        db.execute("INSERT OR IGNORE INTO edges VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (
            identity(edge), from_type, from_id, relation, to_type, to_id, utc_now(), encode(metadata or {}),
        ))

    def lineage(self, root: str) -> list[dict[str, Any]]:
        frontier, seen, result = [root], set(), []
        with self.connect() as db:
            for _ in range(4):
                next_frontier = []
                for node in frontier:
                    if node in seen:
                        continue
                    seen.add(node)
                    for row in db.execute("SELECT * FROM edges WHERE from_id=? LIMIT 50", (node,)):
                        item = dict(row)
                        item["metadata"] = json.loads(item["metadata"])
                        result.append(item)
                        next_frontier.append(item["to_id"])
                        if len(result) >= 100:
                            return result
                frontier = next_frontier
        return result

    def job_update(self, job_id: str, status: str, detail: str, result: Any = None) -> None:
        with self.connect() as db:
            db.execute("UPDATE jobs SET status=?, updated_at=?, detail=?, result=? WHERE id=?", (
                status, utc_now(), detail, encode(result) if result is not None else None, job_id,
            ))

    def jobs(self) -> list[dict[str, Any]]:
        with self.connect() as db:
            rows = db.execute("SELECT * FROM jobs ORDER BY created_at DESC LIMIT 10").fetchall()
        return [{**dict(r), "result": json.loads(r["result"]) if r["result"] else None} for r in rows]
