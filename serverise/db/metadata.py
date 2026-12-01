"""Internal SQLite metadata & experiment tracking store (serverise.db)."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from ..config import DB_PATH, ensure_directories


class MetadataStore:
    """Thread-safe SQLite metadata store for connections, datasets, runs, metrics, and benchmarks."""

    def __init__(self, db_path: Path | str = DB_PATH) -> None:
        ensure_directories()
        self.db_path = Path(db_path)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS db_connections (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    db_type TEXT NOT NULL,
                    uri_or_path TEXT NOT NULL,
                    description TEXT DEFAULT '',
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS datasets (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    connection_id TEXT NOT NULL,
                    sql_query TEXT NOT NULL,
                    template_format TEXT NOT NULL,
                    system_template TEXT DEFAULT '',
                    user_template TEXT NOT NULL,
                    assistant_template TEXT NOT NULL,
                    tokenizer_id TEXT NOT NULL,
                    max_seq_len INTEGER NOT NULL,
                    num_examples INTEGER DEFAULT 0,
                    num_packed_bins INTEGER DEFAULT 0,
                    packing_efficiency_pct REAL DEFAULT 0.0,
                    total_real_tokens INTEGER DEFAULT 0,
                    shard_dir TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    FOREIGN KEY (connection_id) REFERENCES db_connections(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS training_runs (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    dataset_id TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    model_path TEXT NOT NULL,
                    model_source TEXT NOT NULL,
                    quant_mode TEXT NOT NULL,
                    lora_rank INTEGER NOT NULL,
                    lora_alpha REAL NOT NULL,
                    learning_rate REAL NOT NULL,
                    epochs INTEGER NOT NULL,
                    max_steps INTEGER NOT NULL,
                    total_steps INTEGER DEFAULT 0,
                    micro_batch_size INTEGER NOT NULL,
                    grad_accum_steps INTEGER NOT NULL,
                    acoustic_profile TEXT NOT NULL,
                    status TEXT NOT NULL,
                    final_loss REAL,
                    best_val_loss REAL,
                    peak_vram_mb REAL,
                    elapsed_s REAL,
                    checkpoint_dir TEXT,
                    error_message TEXT,
                    config_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS run_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    step INTEGER NOT NULL,
                    loss REAL NOT NULL,
                    val_loss REAL,
                    lr REAL NOT NULL,
                    grad_norm REAL NOT NULL,
                    tokens_per_sec REAL NOT NULL,
                    vram_mb REAL NOT NULL,
                    temp_c REAL,
                    power_w REAL,
                    fan_pct REAL,
                    cooldown_ms REAL,
                    step_ms REAL,
                    created_at REAL NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES training_runs(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS benchmarks (
                    id TEXT PRIMARY KEY,
                    device_name TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS eval_results (
                    id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    expected_output TEXT DEFAULT '',
                    base_output TEXT NOT NULL,
                    tuned_output TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    created_at REAL NOT NULL
                );
                """
            )

    # --- Connections ---
    def list_connections(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM db_connections ORDER BY created_at DESC").fetchall()
            return [dict(r) for r in rows]

    def get_connection(self, conn_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM db_connections WHERE id = ?", (conn_id,)).fetchone()
            return dict(row) if row else None

    def upsert_connection(
        self,
        name: str,
        db_type: str,
        uri_or_path: str,
        description: str = "",
        conn_id: str | None = None,
    ) -> dict[str, Any]:
        cid = conn_id or f"conn_{uuid.uuid4().hex[:10]}"
        now = time.time()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO db_connections (id, name, db_type, uri_or_path, description, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name=excluded.name,
                    db_type=excluded.db_type,
                    uri_or_path=excluded.uri_or_path,
                    description=excluded.description
                """,
                (cid, name, db_type, uri_or_path, description, now),
            )
        return self.get_connection(cid)  # type: ignore

    def delete_connection(self, conn_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM db_connections WHERE id = ?", (conn_id,))
            return cur.rowcount > 0

    # --- Datasets ---
    def list_datasets(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT d.*, c.name AS connection_name, c.db_type AS connection_type
                FROM datasets d
                LEFT JOIN db_connections c ON d.connection_id = c.id
                ORDER BY d.created_at DESC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def get_dataset(self, dataset_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
            return dict(row) if row else None

    def create_dataset(self, data: dict[str, Any]) -> dict[str, Any]:
        did = data.get("id") or f"ds_{uuid.uuid4().hex[:10]}"
        now = time.time()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO datasets (
                    id, name, connection_id, sql_query, template_format,
                    system_template, user_template, assistant_template,
                    tokenizer_id, max_seq_len, num_examples, num_packed_bins,
                    packing_efficiency_pct, total_real_tokens, shard_dir, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    did,
                    data["name"],
                    data["connection_id"],
                    data["sql_query"],
                    data["template_format"],
                    data.get("system_template", ""),
                    data["user_template"],
                    data["assistant_template"],
                    data["tokenizer_id"],
                    int(data["max_seq_len"]),
                    int(data["num_examples"]),
                    int(data["num_packed_bins"]),
                    float(data["packing_efficiency_pct"]),
                    int(data["total_real_tokens"]),
                    data["shard_dir"],
                    now,
                ),
            )
        return self.get_dataset(did)  # type: ignore

    def delete_dataset(self, dataset_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))
            return cur.rowcount > 0

    # --- Training Runs ---
    def create_run(self, data: dict[str, Any]) -> dict[str, Any]:
        rid = data.get("id") or f"run_{uuid.uuid4().hex[:10]}"
        now = time.time()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO training_runs (
                    id, name, dataset_id, model_id, model_path, model_source,
                    quant_mode, lora_rank, lora_alpha, learning_rate, epochs,
                    max_steps, total_steps, micro_batch_size, grad_accum_steps,
                    acoustic_profile, status, config_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rid,
                    data["name"],
                    data["dataset_id"],
                    data["model_id"],
                    data["model_path"],
                    data["model_source"],
                    data["quant_mode"],
                    int(data["lora_rank"]),
                    float(data["lora_alpha"]),
                    float(data["learning_rate"]),
                    int(data["epochs"]),
                    int(data["max_steps"]),
                    int(data.get("total_steps", 0)),
                    int(data["micro_batch_size"]),
                    int(data["grad_accum_steps"]),
                    data["acoustic_profile"],
                    data.get("status", "queued"),
                    json.dumps(data),
                    now,
                    now,
                ),
            )
        return self.get_run(rid)  # type: ignore

    def list_runs(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT r.*, d.name AS dataset_name
                FROM training_runs r
                LEFT JOIN datasets d ON r.dataset_id = d.id
                ORDER BY r.created_at DESC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM training_runs WHERE id = ?", (run_id,)).fetchone()
            return dict(row) if row else None

    def update_run_status(self, run_id: str, fields: dict[str, Any]) -> None:
        allowed = {
            "status",
            "total_steps",
            "final_loss",
            "best_val_loss",
            "peak_vram_mb",
            "checkpoint_dir",
            "elapsed_s",
            "error_message",
        }
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return
        updates["updated_at"] = time.time()
        cols = ", ".join(f"{k} = ?" for k in updates.keys())
        vals = list(updates.values()) + [run_id]
        with self._lock, self._connect() as conn:
            conn.execute(f"UPDATE training_runs SET {cols} WHERE id = ?", vals)

    def insert_metric(self, m: dict[str, Any]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO run_metrics (
                    run_id, step, loss, val_loss, lr, grad_norm, tokens_per_sec,
                    vram_mb, temp_c, power_w, fan_pct, cooldown_ms, step_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    m["run_id"],
                    int(m["step"]),
                    float(m["loss"]),
                    m.get("val_loss"),
                    float(m["lr"]),
                    float(m["grad_norm"]),
                    float(m["tokens_per_sec"]),
                    float(m["vram_mb"]),
                    m.get("temp_c"),
                    m.get("power_w"),
                    m.get("fan_pct"),
                    m.get("cooldown_ms"),
                    m.get("step_ms"),
                    time.time(),
                ),
            )

    def get_run_metrics(self, run_id: str) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM run_metrics WHERE run_id = ? ORDER BY step ASC", (run_id,)
            ).fetchall()
            return [dict(r) for r in rows]

    # --- Benchmarks ---
    def save_benchmark(self, payload: dict[str, Any]) -> dict[str, Any]:
        bid = f"bench_{uuid.uuid4().hex[:10]}"
        now = time.time()
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO benchmarks (id, device_name, payload_json, created_at) VALUES (?, ?, ?, ?)",
                (bid, payload.get("device_name", "GPU"), json.dumps(payload), now),
            )
        return {"id": bid, "created_at": now, **payload}

    def list_benchmarks(self, limit: int = 10) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM benchmarks ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            out = []
            for r in rows:
                d = json.loads(r["payload_json"])
                d["id"] = r["id"]
                d["created_at"] = r["created_at"]
                out.append(d)
            return out

    # --- Evaluations ---
    def save_eval_result(self, data: dict[str, Any]) -> dict[str, Any]:
        eid = f"eval_{uuid.uuid4().hex[:10]}"
        now = time.time()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO eval_results (id, run_id, prompt, expected_output, base_output, tuned_output, latency_ms, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    eid,
                    data["run_id"],
                    data["prompt"],
                    data.get("expected_output", ""),
                    data["base_output"],
                    data["tuned_output"],
                    float(data["latency_ms"]),
                    now,
                ),
            )
        return {"id": eid, "created_at": now, **data}

    def list_eval_results(self, run_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if run_id:
                rows = conn.execute(
                    "SELECT * FROM eval_results WHERE run_id = ? ORDER BY created_at DESC LIMIT 50",
                    (run_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM eval_results ORDER BY created_at DESC LIMIT 50"
                ).fetchall()
            return [dict(r) for r in rows]


_store_singleton: MetadataStore | None = None


def get_metadata_store() -> MetadataStore:
    global _store_singleton
    if _store_singleton is None:
        _store_singleton = MetadataStore()
    return _store_singleton
