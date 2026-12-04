"""Bi-temporal DuckDB + Parquet storage, time-travel queries, and diff attribution."""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb

from metric_store.specs import MetricFilter, MetricSpec

_OP_SQL = {
    "=": "=",
    "!=": "!=",
    "<": "<",
    "<=": "<=",
    ">": ">",
    ">=": ">=",
}


@dataclass(frozen=True)
class TimeDiffRow:
    """Per-date change between two as_of knowledge timestamps."""

    metric_date: str
    entity_key: str
    value_a: float | None
    value_b: float | None
    delta: float | None
    late_arrivals: int
    revisions: int


@dataclass(frozen=True)
class VersionDiffRow:
    """Per-date comparison between two metric versions on the same frozen as_of state."""

    metric_date: str
    entity_key: str
    value_v1: float | None
    value_v2: float | None
    delta: float | None


def _compile_filters(filters: tuple[MetricFilter, ...]) -> tuple[str, list[Any]]:
    if not filters:
        return "", []
    clauses: list[str] = []
    params: list[Any] = []
    for f in filters:
        col_q = f'"{f.column}"'
        if f.op in _OP_SQL:
            clauses.append(f"{col_q} {_OP_SQL[f.op]} ?")
            params.append(f.value)
        elif f.op == "in":
            vals = list(f.value)
            placeholders = ", ".join("?" for _ in vals)
            clauses.append(f"{col_q} IN ({placeholders})")
            params.extend(vals)
        elif f.op == "not_in":
            vals = list(f.value)
            placeholders = ", ".join("?" for _ in vals)
            clauses.append(f"{col_q} NOT IN ({placeholders})")
            params.extend(vals)
    return " AND " + " AND ".join(clauses), params


def _agg_sql(spec: MetricSpec) -> str:
    if spec.aggregation == "sum":
        return f'COALESCE(SUM("{spec.value_column}"), 0.0)'
    if spec.aggregation == "avg":
        return f'AVG("{spec.value_column}")'
    if spec.aggregation == "count":
        return "CAST(COUNT(*) AS DOUBLE)"
    if spec.aggregation == "count_distinct":
        return f'CAST(COUNT(DISTINCT "{spec.value_column}") AS DOUBLE)'
    if spec.aggregation == "ratio":
        num = f'SUM(CASE WHEN "{spec.numerator_column}" THEN 1.0 ELSE 0.0 END)'
        den = "NULLIF(CAST(COUNT(*) AS DOUBLE), 0.0)"
        return f"({num}) / ({den})"
    raise ValueError(f"Unsupported aggregation: {spec.aggregation!r}")


def init_bitemporal_schema(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute("CREATE SEQUENCE IF NOT EXISTS seq_raw_id START 1")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS metric_registry (
            name VARCHAR NOT NULL,
            version INTEGER NOT NULL,
            definition_hash VARCHAR NOT NULL,
            spec_json VARCHAR NOT NULL,
            created_at TIMESTAMP NOT NULL,
            PRIMARY KEY (name, version)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS raw_orders (
            seq_id BIGINT DEFAULT nextval('seq_raw_id'),
            record_id VARCHAR NOT NULL,
            account_id VARCHAR NOT NULL,
            region VARCHAR NOT NULL,
            plan VARCHAR NOT NULL,
            status VARCHAR NOT NULL,
            gross_amount DOUBLE NOT NULL,
            refund_amount DOUBLE NOT NULL,
            net_amount DOUBLE NOT NULL,
            event_time TIMESTAMP NOT NULL,
            ingested_at TIMESTAMP NOT NULL,
            is_deleted BOOLEAN NOT NULL DEFAULT FALSE
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS raw_events (
            seq_id BIGINT DEFAULT nextval('seq_raw_id'),
            record_id VARCHAR NOT NULL,
            account_id VARCHAR NOT NULL,
            region VARCHAR NOT NULL,
            plan VARCHAR NOT NULL,
            event_type VARCHAR NOT NULL,
            is_qualified BOOLEAN NOT NULL,
            session_id VARCHAR NOT NULL,
            event_time TIMESTAMP NOT NULL,
            ingested_at TIMESTAMP NOT NULL,
            is_deleted BOOLEAN NOT NULL DEFAULT FALSE
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS metric_snapshots (
            snapshot_id VARCHAR PRIMARY KEY,
            metric_name VARCHAR NOT NULL,
            version INTEGER NOT NULL,
            definition_hash VARCHAR NOT NULL,
            start_date DATE NOT NULL,
            end_date DATE NOT NULL,
            as_of_time TIMESTAMP NOT NULL,
            row_count INTEGER NOT NULL,
            source_max_ingested_at TIMESTAMP,
            parquet_path VARCHAR NOT NULL,
            created_at TIMESTAMP NOT NULL
        )
        """
    )


def compute_bitemporal_series(
    conn: duckdb.DuckDBPyConnection,
    spec: MetricSpec,
    start_date: date,
    end_date: date,
    as_of: datetime,
) -> list[dict[str, Any]]:
    """Evaluate a metric spec over [start_date, end_date] using only knowledge at <= as_of."""
    raw_table = "raw_orders" if spec.source == "orders" else "raw_events"
    filter_sql, filter_params = _compile_filters(spec.filters)
    agg_expr = _agg_sql(spec)
    window_offset = spec.window_days - 1

    # Generate calendar dates in Python to avoid DuckDB generate_series type quirks
    dates: list[str] = []
    cur = start_date
    while cur <= end_date:
        dates.append(cur.isoformat())
        cur += timedelta(days=1)

    if not dates:
        return []

    entity_col = spec.entity
    entity_select = (
        "'global' AS entity_key"
        if entity_col == "global"
        else f'f."{entity_col}" AS entity_key'
    )
    entity_group = (
        "1, 2" if entity_col == "global" else f'd.metric_date, f."{entity_col}"'
    )

    # Causal guarantee:
    # 1. ingested_at <= as_of (no future knowledge leak)
    # 2. latest revision per record_id as of `as_of`, excluding tombstones
    # 3. event_time in [metric_date - (window_days - 1), metric_date + 1 day) (no future event leak)
    date_values = ", ".join(f"(DATE '{d}')" for d in dates)
    sql = f"""
        WITH _dates(metric_date) AS (VALUES {date_values}),
        _known AS (
            SELECT *
            FROM {raw_table}
            WHERE ingested_at <= ?
            QUALIFY row_number() OVER (
                PARTITION BY record_id ORDER BY ingested_at DESC, seq_id DESC
            ) = 1
        ),
        _active AS (
            SELECT * FROM _known WHERE NOT is_deleted{filter_sql}
        )
        SELECT
            CAST(d.metric_date AS VARCHAR) AS metric_date,
            {entity_select},
            {agg_expr} AS metric_value,
            COUNT(f.record_id) AS record_count
        FROM _dates d
        LEFT JOIN _active f
            ON f.event_time >= CAST(d.metric_date - INTERVAL '{window_offset} days' AS TIMESTAMP)
           AND f.event_time < CAST(d.metric_date + INTERVAL '1 day' AS TIMESTAMP)
        GROUP BY {entity_group}
        HAVING COUNT(f.record_id) > 0 OR '{entity_col}' = 'global'
        ORDER BY 1 ASC, 2 ASC
    """
    params: list[Any] = [as_of, *filter_params]
    res = conn.execute(sql, params).fetchall()
    return [
        {
            "metric_date": str(r[0]),
            "entity_key": str(r[1]) if r[1] is not None else "global",
            "metric_value": round(float(r[2]), 6) if r[2] is not None else None,
            "record_count": int(r[3]),
        }
        for r in res
    ]


def compute_time_diff_attribution(
    conn: duckdb.DuckDBPyConnection,
    spec: MetricSpec,
    start_date: date,
    end_date: date,
    as_of_a: datetime,
    as_of_b: datetime,
) -> dict[str, Any]:
    """Compare metric values at as_of_a vs as_of_b and attribute changes to late arrivals vs revisions."""
    rows_a = compute_bitemporal_series(conn, spec, start_date, end_date, as_of_a)
    rows_b = compute_bitemporal_series(conn, spec, start_date, end_date, as_of_b)

    map_a = {(r["metric_date"], r["entity_key"]): r["metric_value"] for r in rows_a}
    map_b = {(r["metric_date"], r["entity_key"]): r["metric_value"] for r in rows_b}
    all_keys = sorted(set(map_a.keys()) | set(map_b.keys()))

    raw_table = "raw_orders" if spec.source == "orders" else "raw_events"
    window_start = datetime.combine(
        start_date - timedelta(days=spec.window_days - 1), datetime.min.time()
    )
    window_end = datetime.combine(end_date + timedelta(days=1), datetime.min.time())

    # Count late arrivals (first appeared in (as_of_a, as_of_b]) vs revisions (existed <= as_of_a and updated in (as_of_a, as_of_b])
    attr_row = conn.execute(
        f"""
        WITH _before AS (
            SELECT record_id, MAX(seq_id) AS seq_a
            FROM {raw_table}
            WHERE ingested_at <= ? AND event_time >= ? AND event_time < ?
            GROUP BY record_id
        ),
        _between AS (
            SELECT record_id, COUNT(*) AS n_updates
            FROM {raw_table}
            WHERE ingested_at > ? AND ingested_at <= ? AND event_time >= ? AND event_time < ?
            GROUP BY record_id
        )
        SELECT
            COUNT(*) FILTER (WHERE b.record_id IS NULL) AS late_arrivals,
            COUNT(*) FILTER (WHERE b.record_id IS NOT NULL) AS revisions
        FROM _between bt
        LEFT JOIN _before b ON bt.record_id = b.record_id
        """,
        [as_of_a, window_start, window_end, as_of_a, as_of_b, window_start, window_end],
    ).fetchone()
    late_arrivals = int(attr_row[0]) if attr_row else 0
    revisions = int(attr_row[1]) if attr_row else 0

    diffs: list[dict[str, Any]] = []
    abs_deltas: list[float] = []
    for k in all_keys:
        va = map_a.get(k)
        vb = map_b.get(k)
        delta = round(vb - va, 6) if (va is not None and vb is not None) else None
        if delta is not None:
            abs_deltas.append(abs(delta))
        diffs.append(
            {
                "metric_date": k[0],
                "entity_key": k[1],
                "value_a": va,
                "value_b": vb,
                "delta": delta,
            }
        )

    return {
        "metric": spec.name,
        "version": spec.version,
        "as_of_a": as_of_a.isoformat(),
        "as_of_b": as_of_b.isoformat(),
        "late_arrivals": late_arrivals,
        "revisions": revisions,
        "changed_points": sum(1 for d in abs_deltas if d > 1e-9),
        "max_abs_drift": round(max(abs_deltas), 6) if abs_deltas else 0.0,
        "rows": diffs,
    }


def make_snapshot_id(
    metric_name: str,
    version: int,
    definition_hash: str,
    start_date: date,
    end_date: date,
    as_of: datetime,
) -> str:
    payload = f"{metric_name}:v{version}:{definition_hash}:{start_date}:{end_date}:{as_of.isoformat()}"
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
    return f"{metric_name}_v{version}_{digest}_{uuid.uuid4().hex[:6]}"


def safe_snapshot_path(snapshot_dir: Path, filename: str) -> Path:
    base = snapshot_dir.resolve()
    target = (base / filename).resolve()
    if base not in target.parents:
        raise ValueError(f"Unsafe snapshot path outside {base}: {target}")
    return target


def now_utc() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)
