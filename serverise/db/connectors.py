"""Database connectors (SQLite, DuckDB/Parquet/JSONL, PostgreSQL) and SQL-to-packed-shard pipeline."""

from __future__ import annotations

import re
import sqlite3
import uuid
from pathlib import Path
from typing import Any

import duckdb

from ..config import SHARDS_DIR
from ..engine.packing import pack_sequences_ffd, save_packed_shard
from ..engine.trainer import SimpleHashTokenizer

_SAFE_SQL_RE = re.compile(r"^\s*(SELECT|WITH|EXPLAIN|PRAGMA)\b", re.IGNORECASE)
_FORBIDDEN_SQL_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|ATTACH|DETACH|REPLACE)\b", re.IGNORECASE
)


def validate_readonly_sql(sql: str) -> str:
    cleaned = sql.strip().rstrip(";")
    if not cleaned:
        raise ValueError("SQL query cannot be empty.")
    if not _SAFE_SQL_RE.match(cleaned) or _FORBIDDEN_SQL_RE.search(cleaned):
        raise ValueError("Only read-only SELECT / WITH / PRAGMA queries are permitted for dataset extraction.")
    return cleaned


def _query_sqlite(path: str, sql: str, limit: int | None = None) -> tuple[list[str], list[dict[str, Any]]]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"SQLite database not found: {path}")
    conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        q = sql if limit is None else f"SELECT * FROM ({sql}) AS _sub LIMIT {int(limit)}"
        cur = conn.execute(q)
        cols = [d[0] for d in cur.description] if cur.description else []
        rows = [dict(r) for r in cur.fetchall()]
        return cols, rows
    finally:
        conn.close()


def _query_duckdb(uri_or_path: str, sql: str, limit: int | None = None) -> tuple[list[str], list[dict[str, Any]]]:
    target = uri_or_path.strip()
    is_file_db = target.endswith(".duckdb") or target.endswith(".ddb")
    conn = duckdb.connect(database=target if is_file_db else ":memory:", read_only=is_file_db)
    try:
        q = sql if limit is None else f"SELECT * FROM ({sql}) AS _sub LIMIT {int(limit)}"
        rel = conn.execute(q)
        cols = [d[0] for d in rel.description] if rel.description else []
        raw_rows = rel.fetchall()
        rows = [dict(zip(cols, r)) for r in raw_rows]
        return cols, rows
    finally:
        conn.close()


def _query_postgres(uri: str, sql: str, limit: int | None = None) -> tuple[list[str], list[dict[str, Any]]]:
    try:
        import psycopg  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "PostgreSQL connector requires `psycopg` (`pip install psycopg[binary]`)."
        ) from exc

    q = sql if limit is None else f"SELECT * FROM ({sql}) AS _sub LIMIT {int(limit)}"
    with psycopg.connect(uri, options="-c default_transaction_read_only=on") as conn:
        with conn.cursor() as cur:
            cur.execute(q)
            cols = [d.name for d in cur.description] if cur.description else []
            rows = [dict(zip(cols, r)) for r in cur.fetchall()]
            return cols, rows


def execute_readonly_query(
    db_type: str, uri_or_path: str, sql: str, limit: int | None = None
) -> tuple[list[str], list[dict[str, Any]]]:
    clean_sql = validate_readonly_sql(sql)
    kind = db_type.lower()
    if kind == "sqlite":
        return _query_sqlite(uri_or_path, clean_sql, limit=limit)
    if kind in ("duckdb", "parquet", "jsonl"):
        return _query_duckdb(uri_or_path, clean_sql, limit=limit)
    if kind in ("postgres", "postgresql"):
        return _query_postgres(uri_or_path, clean_sql, limit=limit)
    raise ValueError(f"Unsupported db_type: {db_type}")


def introspect_connection(db_type: str, uri_or_path: str) -> dict[str, Any]:
    """Inspect available tables, columns, types, and row counts for a database connection."""
    kind = db_type.lower()
    tables: list[dict[str, Any]] = []

    if kind == "sqlite":
        p = Path(uri_or_path)
        if not p.exists():
            raise FileNotFoundError(f"SQLite file not found: {uri_or_path}")
        conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
        try:
            tbl_rows = conn.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
            for (tname,) in tbl_rows:
                cols_info = conn.execute(f'PRAGMA table_info("{tname}")').fetchall()
                cnt = conn.execute(f'SELECT COUNT(*) FROM "{tname}"').fetchone()[0]
                tables.append(
                    {
                        "name": tname,
                        "row_count": int(cnt),
                        "columns": [{"name": c[1], "type": c[2] or "TEXT"} for c in cols_info],
                    }
                )
        finally:
            conn.close()
    elif kind in ("duckdb", "parquet", "jsonl"):
        target = uri_or_path.strip()
        if target.endswith(".duckdb") or target.endswith(".ddb"):
            conn = duckdb.connect(database=target, read_only=True)
            try:
                tbl_rows = conn.execute(
                    "SELECT table_name FROM information_schema.tables WHERE table_schema='main'"
                ).fetchall()
                for (tname,) in tbl_rows:
                    col_rows = conn.execute(
                        "SELECT column_name, data_type FROM information_schema.columns WHERE table_name = ?",
                        [tname],
                    ).fetchall()
                    cnt = conn.execute(f'SELECT COUNT(*) FROM "{tname}"').fetchone()[0]
                    tables.append(
                        {
                            "name": tname,
                            "row_count": int(cnt),
                            "columns": [{"name": c[0], "type": c[1]} for c in col_rows],
                        }
                    )
            finally:
                conn.close()
        else:
            # Parquet/JSONL/CSV file path queried directly by DuckDB
            p = Path(target)
            if not p.exists():
                raise FileNotFoundError(f"Data file not found: {target}")
            conn = duckdb.connect(":memory:")
            try:
                safe_p = str(p).replace("'", "''")
                desc = conn.execute(f"DESCRIBE SELECT * FROM '{safe_p}'").fetchall()
                cnt = conn.execute(f"SELECT COUNT(*) FROM '{safe_p}'").fetchone()[0]
                tables.append(
                    {
                        "name": f"'{p.as_posix()}'",
                        "row_count": int(cnt),
                        "columns": [{"name": d[0], "type": d[1]} for d in desc],
                    }
                )
            finally:
                conn.close()
    elif kind in ("postgres", "postgresql"):
        cols, rows = _query_postgres(
            uri_or_path,
            "SELECT table_name FROM information_schema.tables WHERE table_schema='public' ORDER BY table_name",
        )
        for r in rows:
            tname = r["table_name"]
            _, c_rows = _query_postgres(
                uri_or_path,
                f"SELECT column_name, data_type FROM information_schema.columns WHERE table_name='{tname}'",
            )
            tables.append(
                {
                    "name": tname,
                    "row_count": -1,
                    "columns": [{"name": c["column_name"], "type": c["data_type"]} for c in c_rows],
                }
            )
    else:
        raise ValueError(f"Unsupported db_type: {db_type}")

    return {"db_type": db_type, "uri_or_path": uri_or_path, "tables": tables}


def preview_sql_query(
    db_type: str, uri_or_path: str, sql: str, limit: int = 25
) -> dict[str, Any]:
    columns, rows = execute_readonly_query(db_type, uri_or_path, sql, limit=limit)
    return {"columns": columns, "rows": rows, "preview_count": len(rows)}


class _SafeFormatDict(dict):
    def __missing__(self, key: str) -> str:
        return f"{{{key}}}"


def format_row_template(
    row: dict[str, Any],
    template_format: str,
    system_template: str,
    user_template: str,
    assistant_template: str,
) -> str:
    safe_row = _SafeFormatDict({k: "" if v is None else str(v) for k, v in row.items()})
    sys_txt = system_template.format_map(safe_row).strip() if system_template else ""
    usr_txt = user_template.format_map(safe_row).strip()
    ast_txt = assistant_template.format_map(safe_row).strip()

    fmt = template_format.lower()
    if fmt == "chatml":
        parts = []
        if sys_txt:
            parts.append(f"<|im_start|>system\n{sys_txt}<|im_end|>")
        parts.append(f"<|im_start|>user\n{usr_txt}<|im_end|>")
        parts.append(f"<|im_start|>assistant\n{ast_txt}<|im_end|>")
        return "\n".join(parts)
    if fmt == "llama3":
        parts = ["<|begin_of_text|>"]
        if sys_txt:
            parts.append(f"<|start_header_id|>system<|end_header_id|>\n\n{sys_txt}<|eot_id|>")
        parts.append(f"<|start_header_id|>user<|end_header_id|>\n\n{usr_txt}<|eot_id|>")
        parts.append(f"<|start_header_id|>assistant<|end_header_id|>\n\n{ast_txt}<|eot_id|>")
        return "".join(parts)
    if fmt == "alpaca":
        sys_block = f"{sys_txt}\n\n" if sys_txt else ""
        return f"{sys_block}### Instruction:\n{usr_txt}\n\n### Response:\n{ast_txt}"
    # plain
    return f"{sys_txt}\n{usr_txt}\n{ast_txt}".strip()


def _resolve_tokenizer(tokenizer_id: str):
    if tokenizer_id in ("builtin-hash-32k", "builtin", ""):
        tok = SimpleHashTokenizer(vocab_size=32768)
        return tok, tok.pad_token_id, tok.eos_token_id

    from transformers import AutoTokenizer

    hf_tok = AutoTokenizer.from_pretrained(tokenizer_id, use_fast=True, trust_remote_code=False)
    pad_id = hf_tok.pad_token_id if hf_tok.pad_token_id is not None else (hf_tok.eos_token_id or 0)
    eos_id = hf_tok.eos_token_id
    return hf_tok, int(pad_id), int(eos_id) if eos_id is not None else None


def build_dataset_shard(
    dataset_id: str | None,
    db_type: str,
    uri_or_path: str,
    sql_query: str,
    template_format: str,
    system_template: str,
    user_template: str,
    assistant_template: str,
    tokenizer_id: str = "builtin-hash-32k",
    max_seq_len: int = 512,
    max_rows: int = 10000,
) -> dict[str, Any]:
    """Query database, render prompt templates, tokenize, FFD-pack, and persist binary shard."""
    cols, rows = execute_readonly_query(db_type, uri_or_path, sql_query, limit=max_rows)
    if not rows:
        raise ValueError("SQL query returned 0 rows.")

    tok, pad_id, eos_id = _resolve_tokenizer(tokenizer_id)
    tokenized_examples: list[list[int]] = []
    lengths: list[int] = []
    sample_previews: list[str] = []

    for idx, row in enumerate(rows):
        rendered = format_row_template(
            row, template_format, system_template, user_template, assistant_template
        )
        if idx < 3:
            sample_previews.append(rendered)
        ids = tok.encode(rendered)
        if len(ids) >= 2:
            tokenized_examples.append(ids)
            lengths.append(min(len(ids), max_seq_len))

    bins_tokens, bins_labels, bins_doc_ids, stats = pack_sequences_ffd(
        tokenized_examples=tokenized_examples,
        max_seq_len=max_seq_len,
        pad_token_id=pad_id,
        eos_token_id=eos_id,
    )

    did = dataset_id or f"ds_{uuid.uuid4().hex[:10]}"
    shard_dir = SHARDS_DIR / did
    save_packed_shard(shard_dir, bins_tokens, bins_labels, bins_doc_ids, stats)

    return {
        "dataset_id": did,
        "columns": cols,
        "stats": stats.to_dict(),
        "length_summary": {
            "min": int(min(lengths)) if lengths else 0,
            "avg": round(sum(lengths) / len(lengths), 1) if lengths else 0.0,
            "max": int(max(lengths)) if lengths else 0,
        },
        "sample_previews": sample_previews,
    }
