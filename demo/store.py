"""SQLite storage for crawl and prediction state."""

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS sources (
    domain TEXT PRIMARY KEY, cohort TEXT NOT NULL, enabled INTEGER NOT NULL DEFAULT 1,
    last_run TEXT, last_error TEXT
);
CREATE TABLE IF NOT EXISTS frontier (
    source TEXT NOT NULL REFERENCES sources(domain), url TEXT NOT NULL,
    kind TEXT NOT NULL, discovered TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    next_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    attempts INTEGER NOT NULL DEFAULT 0, status TEXT NOT NULL DEFAULT 'pending',
    error TEXT, PRIMARY KEY(source, url)
);
CREATE INDEX IF NOT EXISTS frontier_due ON frontier(source, kind, status, next_at);
CREATE TABLE IF NOT EXISTS articles (
    id INTEGER PRIMARY KEY, url TEXT NOT NULL UNIQUE, source TEXT NOT NULL REFERENCES sources(domain),
    title TEXT NOT NULL, body TEXT NOT NULL, published TEXT, image_url TEXT, image_caption TEXT,
    collected_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, content_hash TEXT NOT NULL UNIQUE,
    reviewed INTEGER NOT NULL DEFAULT 0, review_note TEXT NOT NULL DEFAULT '',
    inference_status TEXT NOT NULL DEFAULT 'pending', inference_error TEXT
);
CREATE INDEX IF NOT EXISTS articles_source_date ON articles(source,published);
CREATE TABLE IF NOT EXISTS predictions (
    article INTEGER NOT NULL REFERENCES articles(id), task TEXT NOT NULL,
    model TEXT NOT NULL, output TEXT NOT NULL, scored_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY(article,task,model)
);
CREATE TABLE IF NOT EXISTS crawl_runs (
    id INTEGER PRIMARY KEY, source TEXT NOT NULL REFERENCES sources(domain), mode TEXT NOT NULL,
    started_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, finished_at TEXT,
    fetched INTEGER NOT NULL DEFAULT 0, saved INTEGER NOT NULL DEFAULT 0, error TEXT
);
"""


@contextmanager
def connect(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA journal_mode=WAL")
    try:
        with db:
            yield db
    finally:
        db.close()


def initialize(path, registry):
    with connect(path) as db:
        db.executescript(SCHEMA)
        db.executemany(
            "INSERT OR IGNORE INTO sources(domain,cohort) VALUES (?,?)",
            [(domain, cohort) for cohort in ("dataset", "exploration") for domain in registry[cohort]],
        )
        active = set(registry["dataset"] + registry["exploration"])
        existing = [row["domain"] for row in db.execute("SELECT domain FROM sources")]
        db.executemany("UPDATE sources SET enabled=0,cohort='retired' WHERE domain=?",
                       [(domain,) for domain in existing if domain not in active])


@contextmanager
def worker_lock(database):
    lock_path = Path(database).with_suffix(".worker.lock")
    with lock_path.open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("A worker already owns this database") from exc
        yield
