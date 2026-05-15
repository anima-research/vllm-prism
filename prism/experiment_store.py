"""Persistent experiment tracking for the probe server.

SQLite for metadata + flat .npz files for activations/projections.
Thread-safe via WAL mode + threading.local() connections.
All write methods are synchronous — wrap with asyncio.to_thread() in the server.

Usage:
    store = ExperimentStore(base_dir=Path("models/trinity/experiments"))
    store.create_experiment("my_run", "Test run", {"n_items": 100})
    store.create_request("req-abc123", "chat", experiment_id="my_run", ...)
    store.complete_request("req-abc123", response_text="Hello", ...)
"""

import asyncio
import collections
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np


class ExperimentStore:
    """SQLite metadata + flat file storage for experiment tracking."""

    def __init__(self, base_dir: Path):
        self.base_dir = Path(base_dir)
        self.db_path = self.base_dir / "store.db"
        self.activations_dir = self.base_dir / "activations"
        self.projections_dir = self.base_dir / "projections"
        self._local = threading.local()

        # Create directories
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.activations_dir.mkdir(exist_ok=True)
        self.projections_dir.mkdir(exist_ok=True)

    def _get_conn(self) -> sqlite3.Connection:
        if not hasattr(self._local, "conn") or self._local.conn is None:
            conn = sqlite3.connect(str(self.db_path), timeout=30)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.row_factory = sqlite3.Row
            self._local.conn = conn
            self._create_tables(conn)
        return self._local.conn

    def _create_tables(self, conn: sqlite3.Connection):
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS experiments (
                id TEXT PRIMARY KEY,
                description TEXT,
                created_at REAL,
                config TEXT,
                status TEXT DEFAULT 'running'
            );

            CREATE TABLE IF NOT EXISTS requests (
                id TEXT PRIMARY KEY,
                experiment_id TEXT,
                endpoint TEXT,
                status TEXT DEFAULT 'pending',
                created_at REAL,
                completed_at REAL,
                -- Input
                messages TEXT,
                intervention TEXT,
                temperature REAL,
                top_p REAL,
                max_tokens INTEGER,
                -- Output
                response_text TEXT,
                prompt_token_ids TEXT,
                response_token_ids TEXT,
                n_prompt_tokens INTEGER,
                n_response_tokens INTEGER,
                -- File refs
                projections_path TEXT,
                activations_path TEXT,
                -- Timing
                generation_time_ms REAL,
                tokens_per_sec REAL,
                -- Model
                model_type TEXT,
                hidden_dim INTEGER,
                probe_layer INTEGER,
                -- Custom
                tags TEXT,
                error TEXT,
                FOREIGN KEY (experiment_id) REFERENCES experiments(id)
            );

            CREATE INDEX IF NOT EXISTS idx_requests_experiment
                ON requests(experiment_id);
            CREATE INDEX IF NOT EXISTS idx_requests_status
                ON requests(status);
            CREATE INDEX IF NOT EXISTS idx_requests_created
                ON requests(created_at);
        """)

    # ─── Experiment CRUD ──────────────────────────────────────────────────

    def create_experiment(self, id: str, description: str = "",
                          config: dict = None, status: str = "running"):
        conn = self._get_conn()
        conn.execute(
            "INSERT OR REPLACE INTO experiments (id, description, created_at, config, status) "
            "VALUES (?, ?, ?, ?, ?)",
            (id, description, time.time(),
             json.dumps(config) if config else None, status),
        )
        conn.commit()

    def update_experiment_status(self, id: str, status: str):
        conn = self._get_conn()
        conn.execute("UPDATE experiments SET status = ? WHERE id = ?",
                      (status, id))
        conn.commit()

    def get_experiment(self, id: str) -> Optional[dict]:
        conn = self._get_conn()
        row = conn.execute("SELECT * FROM experiments WHERE id = ?",
                           (id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        if d.get("config"):
            d["config"] = json.loads(d["config"])
        return d

    def list_experiments(self, status: str = None) -> list[dict]:
        conn = self._get_conn()
        if status:
            rows = conn.execute(
                "SELECT * FROM experiments WHERE status = ? ORDER BY created_at DESC",
                (status,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM experiments ORDER BY created_at DESC"
            ).fetchall()
        result = []
        for row in rows:
            d = dict(row)
            if d.get("config"):
                d["config"] = json.loads(d["config"])
            result.append(d)
        return result

    def get_experiment_summary(self, id: str) -> Optional[dict]:
        exp = self.get_experiment(id)
        if not exp:
            return None

        conn = self._get_conn()
        # Count by status
        rows = conn.execute(
            "SELECT status, COUNT(*) as cnt FROM requests "
            "WHERE experiment_id = ? GROUP BY status", (id,)
        ).fetchall()
        counts = {r["status"]: r["cnt"] for r in rows}

        # Aggregate timing
        agg = conn.execute(
            "SELECT COUNT(*) as total, SUM(n_response_tokens) as total_tokens, "
            "AVG(tokens_per_sec) as avg_tps, MIN(created_at) as first_at, "
            "MAX(completed_at) as last_at "
            "FROM requests WHERE experiment_id = ?", (id,)
        ).fetchone()

        total = agg["total"] or 0
        total_tokens = agg["total_tokens"] or 0
        avg_tps = agg["avg_tps"]
        first_at = agg["first_at"]
        last_at = agg["last_at"]

        elapsed_s = (last_at - first_at) if (first_at and last_at) else 0
        completed = counts.get("completed", 0)

        # Estimate remaining
        estimated_remaining_s = None
        if completed > 0 and elapsed_s > 0:
            pending = counts.get("pending", 0) + counts.get("generating", 0)
            if pending > 0:
                rate = completed / elapsed_s
                estimated_remaining_s = pending / rate if rate > 0 else None

        exp["counts"] = counts
        exp["total_requests"] = total
        exp["total_tokens"] = total_tokens
        exp["avg_tokens_per_sec"] = round(avg_tps, 1) if avg_tps else None
        exp["elapsed_s"] = round(elapsed_s, 1)
        exp["estimated_remaining_s"] = (
            round(estimated_remaining_s, 1) if estimated_remaining_s else None
        )
        return exp

    # ─── Request lifecycle ────────────────────────────────────────────────

    def create_request(self, request_id: str, endpoint: str,
                       experiment_id: str = None, messages: str = None,
                       intervention: str = None, temperature: float = None,
                       top_p: float = None, max_tokens: int = None,
                       model_type: str = None, hidden_dim: int = None,
                       probe_layer: int = None, tags: str = None):
        conn = self._get_conn()
        conn.execute(
            "INSERT OR REPLACE INTO requests "
            "(id, experiment_id, endpoint, status, created_at, messages, "
            "intervention, temperature, top_p, max_tokens, model_type, "
            "hidden_dim, probe_layer, tags) "
            "VALUES (?, ?, ?, 'pending', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (request_id, experiment_id, endpoint, time.time(),
             messages, intervention, temperature, top_p, max_tokens,
             model_type, hidden_dim, probe_layer, tags),
        )
        conn.commit()

    def update_request_status(self, request_id: str, status: str):
        conn = self._get_conn()
        updates = {"status": status}
        if status == "completed":
            updates["completed_at"] = time.time()
        sets = ", ".join(f"{k} = ?" for k in updates)
        conn.execute(
            f"UPDATE requests SET {sets} WHERE id = ?",
            (*updates.values(), request_id),
        )
        conn.commit()

    def complete_request(self, request_id: str, response_text: str = None,
                         prompt_token_ids: list = None,
                         response_token_ids: list = None,
                         generation_time_ms: float = None,
                         tokens_per_sec: float = None):
        conn = self._get_conn()
        n_prompt = len(prompt_token_ids) if prompt_token_ids else None
        n_response = len(response_token_ids) if response_token_ids else None
        conn.execute(
            "UPDATE requests SET status = 'completed', completed_at = ?, "
            "response_text = ?, prompt_token_ids = ?, response_token_ids = ?, "
            "n_prompt_tokens = ?, n_response_tokens = ?, "
            "generation_time_ms = ?, tokens_per_sec = ? "
            "WHERE id = ?",
            (time.time(), response_text,
             json.dumps(prompt_token_ids) if prompt_token_ids else None,
             json.dumps(response_token_ids) if response_token_ids else None,
             n_prompt, n_response, generation_time_ms, tokens_per_sec,
             request_id),
        )
        conn.commit()

    def fail_request(self, request_id: str, error: str = None):
        conn = self._get_conn()
        conn.execute(
            "UPDATE requests SET status = 'failed', completed_at = ?, error = ? "
            "WHERE id = ?",
            (time.time(), error, request_id),
        )
        conn.commit()

    # ─── File persistence ─────────────────────────────────────────────────

    def save_projections(self, request_id: str,
                         projections: dict[str, np.ndarray]):
        """Save probe projections. projections: {probe_name: (n_tokens, n_probes)}."""
        rel_path = f"projections/{request_id}.npz"
        path = self.base_dir / rel_path
        np.savez_compressed(path, **projections)
        conn = self._get_conn()
        conn.execute("UPDATE requests SET projections_path = ? WHERE id = ?",
                      (rel_path, request_id))
        conn.commit()

    def save_activations(self, request_id: str,
                         activations: dict[int, np.ndarray]):
        """Save raw activations. activations: {layer: (n_tokens, hidden_dim)}."""
        rel_path = f"activations/{request_id}.npz"
        path = self.base_dir / rel_path
        arrays = {f"layer_{k}": v for k, v in activations.items()}
        np.savez_compressed(path, **arrays)
        conn = self._get_conn()
        conn.execute("UPDATE requests SET activations_path = ? WHERE id = ?",
                      (rel_path, request_id))
        conn.commit()

    def load_projections(self, request_id: str) -> Optional[dict]:
        conn = self._get_conn()
        row = conn.execute(
            "SELECT projections_path FROM requests WHERE id = ?",
            (request_id,)
        ).fetchone()
        if not row or not row["projections_path"]:
            return None
        path = self.base_dir / row["projections_path"]
        if not path.exists():
            return None
        data = np.load(path)
        return {k: data[k] for k in data.files}

    def load_activations(self, request_id: str) -> Optional[dict]:
        conn = self._get_conn()
        row = conn.execute(
            "SELECT activations_path FROM requests WHERE id = ?",
            (request_id,)
        ).fetchone()
        if not row or not row["activations_path"]:
            return None
        path = self.base_dir / row["activations_path"]
        if not path.exists():
            return None
        data = np.load(path)
        return {k: data[k] for k in data.files}

    # ─── Queries ──────────────────────────────────────────────────────────

    def get_request(self, request_id: str) -> Optional[dict]:
        conn = self._get_conn()
        row = conn.execute("SELECT * FROM requests WHERE id = ?",
                           (request_id,)).fetchone()
        if not row:
            return None
        return _deserialize_request(dict(row))

    def list_requests(self, experiment_id: str = None, status: str = None,
                      tags_filter: dict = None, limit: int = 100,
                      offset: int = 0) -> list[dict]:
        conn = self._get_conn()
        clauses = []
        params = []
        if experiment_id is not None:
            clauses.append("experiment_id = ?")
            params.append(experiment_id)
        if status:
            clauses.append("status = ?")
            params.append(status)
        if tags_filter:
            for k, v in tags_filter.items():
                clauses.append(f"json_extract(tags, '$.{k}') = ?")
                params.append(v)

        where = " AND ".join(clauses) if clauses else "1=1"
        rows = conn.execute(
            f"SELECT * FROM requests WHERE {where} "
            f"ORDER BY created_at DESC LIMIT ? OFFSET ?",
            (*params, limit, offset),
        ).fetchall()
        return [_deserialize_request(dict(r)) for r in rows]

    def count_requests(self, experiment_id: str = None) -> dict:
        conn = self._get_conn()
        if experiment_id:
            rows = conn.execute(
                "SELECT status, COUNT(*) as cnt FROM requests "
                "WHERE experiment_id = ? GROUP BY status",
                (experiment_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT status, COUNT(*) as cnt FROM requests GROUP BY status"
            ).fetchall()
        return {r["status"]: r["cnt"] for r in rows}


def _deserialize_request(d: dict) -> dict:
    """Parse JSON fields in a request row."""
    for field in ("messages", "intervention", "prompt_token_ids",
                  "response_token_ids", "tags"):
        if d.get(field) and isinstance(d[field], str):
            try:
                d[field] = json.loads(d[field])
            except (json.JSONDecodeError, TypeError):
                pass
    return d


class RequestTracker:
    """In-memory counters for live queue visibility.

    Purely in-memory, no persistence. Tracks what's actively generating
    so /v1/status can show the live queue.
    """

    def __init__(self, recent_limit: int = 50):
        self._active: dict[str, dict] = {}
        self._recent: collections.deque = collections.deque(maxlen=recent_limit)
        self._lock = asyncio.Lock()
        self._total_completed = 0
        self._total_tokens = 0
        self._started_at = time.time()

    async def request_started(self, request_id: str, endpoint: str,
                              experiment: str = None, tags: dict = None):
        async with self._lock:
            self._active[request_id] = {
                "id": request_id,
                "endpoint": endpoint,
                "experiment": experiment,
                "tags": tags,
                "started_at": time.time(),
            }

    async def request_completed(self, request_id: str, n_tokens: int = 0):
        async with self._lock:
            info = self._active.pop(request_id, None)
            self._total_completed += 1
            self._total_tokens += n_tokens
            if info:
                now = time.time()
                self._recent.appendleft({
                    "id": request_id,
                    "endpoint": info.get("endpoint"),
                    "experiment": info.get("experiment"),
                    "tags": info.get("tags"),
                    "status": "completed",
                    "n_tokens": n_tokens,
                    "elapsed_s": round(now - info["started_at"], 1),
                    "completed_at": now,
                })

    async def request_failed(self, request_id: str):
        async with self._lock:
            info = self._active.pop(request_id, None)
            if info:
                self._recent.appendleft({
                    "id": request_id,
                    "endpoint": info.get("endpoint"),
                    "experiment": info.get("experiment"),
                    "tags": info.get("tags"),
                    "status": "failed",
                    "n_tokens": 0,
                    "elapsed_s": round(time.time() - info["started_at"], 1),
                    "completed_at": time.time(),
                })

    async def snapshot(self) -> dict:
        async with self._lock:
            now = time.time()
            active = []
            for info in self._active.values():
                entry = dict(info)
                entry["elapsed_s"] = round(now - entry["started_at"], 1)
                active.append(entry)
            return {
                "active": active,
                "n_active": len(active),
                "total_completed": self._total_completed,
                "total_tokens": self._total_tokens,
                "uptime_s": round(now - self._started_at, 1),
                "recent": list(self._recent),
            }
