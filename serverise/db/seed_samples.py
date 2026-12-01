"""Seed realistic enterprise SQLite training databases on first startup."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from ..config import SAMPLES_DIR
from .metadata import MetadataStore


def _seed_enterprise_support_db(path: Path) -> None:
    if path.exists():
        return
    conn = sqlite3.connect(str(path))
    try:
        conn.executescript(
            """
            CREATE TABLE incidents (
                ticket_id TEXT PRIMARY KEY,
                severity TEXT NOT NULL,
                service_name TEXT NOT NULL,
                customer_tier TEXT NOT NULL,
                issue_summary TEXT NOT NULL,
                diagnostic_logs TEXT NOT NULL,
                resolution_response TEXT NOT NULL,
                resolved_minutes INTEGER NOT NULL
            );
            """
        )
        services = [
            ("auth-gateway", "Token signature validation spike", "Verify JWKS cache TTL and rotate stale signing key kid=2026-11."),
            ("inference-router", "KV-cache fragmentation on batch > 32", "Enable PagedAttention block compaction and cap max_num_seqs=24."),
            ("ledger-postgres", "Connection pool exhaustion under burst", "Increase PgBouncer pool_size to 80 and add composite index on (tenant_id, created_at)."),
            ("telemetry-ingest", "Kafka consumer lag on partition 7", "Rebalance consumer group and raise max.poll.interval.ms to 300000."),
            ("vector-index", "HNSW efSearch latency regression", "Pin numa memory policy and lower efSearch from 256 to 96 for P99 < 14ms."),
        ]
        tiers = ["Enterprise-Platinum", "Enterprise-Gold", "Mid-Market"]
        sevs = ["SEV-1", "SEV-2", "SEV-3"]
        rows = []
        for i in range(1, 361):
            svc, issue, fix = services[i % len(services)]
            sev = sevs[i % len(sevs)]
            tier = tiers[i % len(tiers)]
            tid = f"INC-{2026000 + i}"
            summary = f"[{sev}] {svc}: {issue} affecting {tier} cluster node-{(i % 12) + 1}."
            logs = (
                f"ts=2026-11-{(i % 27) + 1:02d}T14:{i % 60:02d}:09Z level=ERROR svc={svc} "
                f"p99_ms={180 + (i * 17) % 900} err_rate={0.8 + (i % 9) * 0.4:.1f}% pod={svc}-{i % 6}"
            )
            resp = (
                f"Root Cause: {issue} triggered saturation on {svc} replica pool.\n"
                f"Action Plan:\n1. {fix}\n"
                f"2. Confirm P99 latency returns below 45ms and error budget burn drops to 0.0%.\n"
                f"3. Attach post-incident audit trace for {tid}."
            )
            rows.append((tid, sev, svc, tier, summary, logs, resp, 12 + (i % 55)))
        conn.executemany(
            "INSERT INTO incidents VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows
        )
        conn.commit()
    finally:
        conn.close()


def _seed_sql_copilot_db(path: Path) -> None:
    if path.exists():
        return
    conn = sqlite3.connect(str(path))
    try:
        conn.executescript(
            """
            CREATE TABLE sql_training_pairs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                domain TEXT NOT NULL,
                dialect TEXT NOT NULL,
                schema_ddl TEXT NOT NULL,
                user_question TEXT NOT NULL,
                sql_query TEXT NOT NULL,
                verified INTEGER NOT NULL DEFAULT 1
            );
            """
        )
        templates = [
            (
                "FinOps",
                "PostgreSQL",
                "CREATE TABLE gpu_jobs (job_id TEXT, team TEXT, gpu_type TEXT, vram_gb FLOAT, duration_min INT, cost_usd FLOAT, created_at TIMESTAMP);",
                "Find the top 5 teams by total GPU compute spend over the last 30 days.",
                "SELECT team, ROUND(SUM(cost_usd), 2) AS total_spend_usd FROM gpu_jobs WHERE created_at >= NOW() - INTERVAL '30 days' GROUP BY team ORDER BY total_spend_usd DESC LIMIT 5;",
            ),
            (
                "MLOps",
                "DuckDB",
                "CREATE TABLE eval_runs (run_id TEXT, model_name TEXT, accuracy DOUBLE, latency_ms DOUBLE, vram_mb DOUBLE);",
                "List models achieving over 92% accuracy while keeping VRAM under 10240 MB.",
                "SELECT model_name, accuracy, vram_mb, latency_ms FROM eval_runs WHERE accuracy > 0.92 AND vram_mb < 10240 ORDER BY latency_ms ASC;",
            ),
            (
                "Security",
                "SQLite",
                "CREATE TABLE audit_events (event_id TEXT, actor TEXT, action TEXT, status TEXT, ts TEXT);",
                "Count failed authentication actions per actor.",
                "SELECT actor, COUNT(*) AS failed_attempts FROM audit_events WHERE status = 'DENIED' GROUP BY actor ORDER BY failed_attempts DESC;",
            ),
            (
                "SupplyChain",
                "PostgreSQL",
                "CREATE TABLE shipments (shipment_id TEXT, warehouse TEXT, carrier TEXT, delay_hours INT, status TEXT);",
                "Compute average delay hours by carrier for delayed shipments.",
                "SELECT carrier, ROUND(AVG(delay_hours), 1) AS avg_delay_hours, COUNT(*) AS delayed_count FROM shipments WHERE delay_hours > 0 GROUP BY carrier ORDER BY avg_delay_hours DESC;",
            ),
        ]
        rows = []
        for i in range(280):
            dom, dial, ddl, q, sql = templates[i % len(templates)]
            rows.append((dom, dial, ddl, f"{q} (Case #{i + 1})", sql, 1))
        conn.executemany(
            "INSERT INTO sql_training_pairs (domain, dialect, schema_ddl, user_question, sql_query, verified) VALUES (?, ?, ?, ?, ?, ?)",
            rows,
        )
        conn.commit()
    finally:
        conn.close()


def ensure_sample_databases(store: MetadataStore) -> None:
    support_db = SAMPLES_DIR / "enterprise_support.db"
    copilot_db = SAMPLES_DIR / "sql_copilot_corpus.db"
    _seed_enterprise_support_db(support_db)
    _seed_sql_copilot_db(copilot_db)

    existing = {c["id"]: c for c in store.list_connections()}
    if "conn_sample_support" not in existing:
        store.upsert_connection(
            name="Enterprise Incident Triage DB",
            db_type="sqlite",
            uri_or_path=str(support_db),
            description="360 structured production SRE incident tickets & diagnostic logs (SQLite).",
            conn_id="conn_sample_support",
        )
    if "conn_sample_sql_copilot" not in existing:
        store.upsert_connection(
            name="SQL Copilot Corpus DB",
            db_type="sqlite",
            uri_or_path=str(copilot_db),
            description="280 verified schema-to-SQL instruction pairs across FinOps, MLOps & Security.",
            conn_id="conn_sample_sql_copilot",
        )
