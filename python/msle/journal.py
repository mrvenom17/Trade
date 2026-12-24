"""SQLite journal: an append-only event log (decisions, fills, state changes) and the
gatekeeper's persisted state, so a restart mid-day keeps its baseline and locks."""
import json
import sqlite3
from datetime import datetime


class Journal:
    def __init__(self, path: str = ":memory:"):
        self.db = sqlite3.connect(path, isolation_level=None)   # autocommit: every write is durable
        self.db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS events (ts TEXT, kind TEXT, data TEXT);
            CREATE TABLE IF NOT EXISTS state (k TEXT PRIMARY KEY, v TEXT);
        """)

    def log(self, ts: datetime, kind: str, **data):
        self.db.execute("INSERT INTO events VALUES (?, ?, ?)", (ts.isoformat(), kind, json.dumps(data, default=str)))

    def events(self, kind: str | None = None) -> list[dict]:
        q = "SELECT ts, kind, data FROM events" + (" WHERE kind = ?" if kind else "") + " ORDER BY rowid"
        return [{"ts": t, "kind": k, **json.loads(d)} for t, k, d in self.db.execute(q, (kind,) if kind else ())]

    def tail(self, after: int) -> tuple[int, list[dict]]:
        """Events with rowid > after, and the last rowid seen (for incremental forwarding)."""
        rows = self.db.execute("SELECT rowid, ts, kind, data FROM events WHERE rowid > ? ORDER BY rowid", (after,)).fetchall()
        return (rows[-1][0] if rows else after), [{"ts": t, "kind": k, **json.loads(d)} for _, t, k, d in rows]

    def load_state(self) -> dict:
        return {k: json.loads(v) for k, v in self.db.execute("SELECT k, v FROM state")}

    def save_state(self, state: dict):
        self.db.executemany("INSERT OR REPLACE INTO state VALUES (?, ?)",
                            [(k, json.dumps(v)) for k, v in state.items()])
