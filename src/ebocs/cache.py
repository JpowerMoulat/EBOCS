"""The call cache: every agent call is stored under its query, agent, model and exact input.

Because the key holds the exact input, reuse works in both directions. Upgrading an agent reuses
every agent before it (their models and inputs are unchanged), and an upgraded agent whose output
comes out the same as before lets every agent after it be reused too (early cutoff)."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class CallRecord:
    output: str
    cost: float        # price of the call
    latency: float     # seconds


def call_key(version: str, query_id: str, query_input: Any, agent: str, model: str,
             inputs: Mapping[str, str]) -> str:
    """Cache key of one agent call. The query input is part of the key, so editing a query
    never reuses outputs for its old text."""
    payload = json.dumps([version, query_id, query_input, agent, model, sorted(inputs.items())],
                         sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


class CallCache:
    """In memory, or also in an SQLite file when `path` is given, so that a later run (after you
    change the search, not the pipeline) reuses every call it already paid for."""

    def __init__(self, path: str | None = None):
        self._mem: dict[str, CallRecord] = {}
        self._estimates: dict[str, str] = {}
        self._costs: dict[str, str] = {}
        self._lock = threading.Lock()
        self._db = None
        if path:
            self._db = sqlite3.connect(path, check_same_thread=False)
            self._db.execute("CREATE TABLE IF NOT EXISTS calls (key TEXT PRIMARY KEY, output TEXT, cost REAL, latency REAL)")
            self._db.execute("CREATE TABLE IF NOT EXISTS estimates (key TEXT PRIMARY KEY, data TEXT)")
            self._db.execute("CREATE TABLE IF NOT EXISTS costs (key TEXT PRIMARY KEY, data TEXT)")
            self._db.commit()

    def get(self, key: str) -> CallRecord | None:
        with self._lock:
            rec = self._mem.get(key)
            if rec is None and self._db is not None:
                row = self._db.execute("SELECT output, cost, latency FROM calls WHERE key = ?", (key,)).fetchone()
                if row:
                    rec = self._mem[key] = CallRecord(*row)
            return rec

    def put(self, key: str, record: CallRecord) -> None:
        with self._lock:
            self._mem[key] = record
            if self._db is not None:
                self._db.execute("INSERT OR REPLACE INTO calls VALUES (?, ?, ?, ?)",
                                 (key, record.output, record.cost, record.latency))
                self._db.commit()

    def get_estimate(self, key: str) -> str | None:  # A stored load estimate, as JSON text
        with self._lock:
            data = self._estimates.get(key)
            if data is None and self._db is not None:
                row = self._db.execute("SELECT data FROM estimates WHERE key = ?", (key,)).fetchone()
                if row:
                    data = self._estimates[key] = row[0]
            return data

    def put_estimate(self, key: str, data: str) -> None:
        with self._lock:
            self._estimates[key] = data
            if self._db is not None:
                self._db.execute("INSERT OR REPLACE INTO estimates VALUES (?, ?)", (key, data))
                self._db.commit()

    def get_costs(self, key: str) -> str | None:  # The measured costs stored for a pipeline, as JSON text
        with self._lock:
            data = self._costs.get(key)
            if data is None and self._db is not None:
                row = self._db.execute("SELECT data FROM costs WHERE key = ?", (key,)).fetchone()
                if row:
                    data = self._costs[key] = row[0]
            return data

    def put_costs(self, key: str, data: str) -> None:
        with self._lock:
            self._costs[key] = data
            if self._db is not None:
                self._db.execute("INSERT OR REPLACE INTO costs VALUES (?, ?)", (key, data))
                self._db.commit()

    def __len__(self) -> int:
        with self._lock:
            if self._db is not None:
                return self._db.execute("SELECT COUNT(*) FROM calls").fetchone()[0]
            return len(self._mem)

    def close(self) -> None:
        if self._db is not None:
            self._db.close()
            self._db = None
