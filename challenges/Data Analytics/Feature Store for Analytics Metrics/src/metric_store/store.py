"""High-level MetricStore API for specs, ingestion, snapshots, time travel, and diffs."""

from __future__ import annotations

import json
import threading
from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal

import duckdb

from metric_store.bitemporal import (
    compute_bitemporal_series,
    compute_time_diff_attribution,
    init_bitemporal_schema,
    make_snapshot_id,
    now_utc,
    safe_snapshot_path,
)
from metric_store.specs import ImmutableVersionError, MetricSpec


class MetricStore:
    """Bi-temporal feature store backed by DuckDB and immutable Parquet snapshots."""

    def __init__(
        self, db_path: str | Path, snapshot_dir: str | Path | None = None
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.snapshot_dir = (
            Path(snapshot_dir) if snapshot_dir else self.db_path.parent / "snapshots"
        )
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._lock:
            conn = duckdb.connect(str(self.db_path))
            try:
                init_bitemporal_schema(conn)
            finally:
                conn.close()

    def _open_readonly(self) -> duckdb.DuckDBPyConnection:
        conn = duckdb.connect(str(self.db_path), read_only=True)
        conn.execute("SET enable_external_access = false")
        return conn

    def register_spec(self, spec: MetricSpec) -> MetricSpec:
        """Register a versioned metric spec; reject mutations to an existing (name, version)."""
        spec_json = json.dumps(spec.canonical_dict(), sort_keys=True)
        def_hash = spec.definition_hash
        with self._lock:
            conn = duckdb.connect(str(self.db_path))
            try:
                existing = conn.execute(
                    "SELECT definition_hash FROM metric_registry WHERE name = ? AND version = ?",
                    [spec.name, spec.version],
                ).fetchone()
                if existing is not None:
                    if str(existing[0]) != def_hash:
                        raise ImmutableVersionError(
                            f"Metric {spec.name} v{spec.version} already published with hash "
                            f"{existing[0][:12]}; bump version instead of mutating."
                        )
                    return spec
                conn.execute(
                    """
                    INSERT INTO metric_registry
                        (name, version, definition_hash, spec_json, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    [spec.name, spec.version, def_hash, spec_json, now_utc()],
                )
            finally:
                conn.close()
        return spec

    def get_spec(self, name: str, version: int) -> MetricSpec:
        with self._lock:
            conn = self._open_readonly()
            try:
                row = conn.execute(
                    "SELECT spec_json FROM metric_registry WHERE name = ? AND version = ?",
                    [name, version],
                ).fetchone()
            finally:
                conn.close()
        if row is None:
            raise KeyError(f"Unknown metric {name} v{version}")
        return MetricSpec.from_dict(json.loads(str(row[0])))

    def list_specs(self) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._open_readonly()
            try:
                rows = conn.execute(
                    """
                    SELECT name, version, definition_hash, spec_json, created_at
                    FROM metric_registry
                    ORDER BY name ASC, version ASC
                    """
                ).fetchall()
            finally:
                conn.close()
        out = []
        for name, ver, dhash, sjson, created in rows:
            d = json.loads(str(sjson))
            d["definition_hash"] = str(dhash)
            d["created_at"] = (
                created.isoformat() if hasattr(created, "isoformat") else str(created)
            )
            out.append(d)
        return out

    def ingest_orders(self, rows: list[tuple[Any, ...]]) -> int:
        if not rows:
            return 0
        with self._lock:
            conn = duckdb.connect(str(self.db_path))
            try:
                conn.executemany(
                    """
                    INSERT INTO raw_orders (
                        record_id, account_id, region, plan, status,
                        gross_amount, refund_amount, net_amount,
                        event_time, ingested_at, is_deleted
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
            finally:
                conn.close()
        return len(rows)

    def ingest_events(self, rows: list[tuple[Any, ...]]) -> int:
        if not rows:
            return 0
        with self._lock:
            conn = duckdb.connect(str(self.db_path))
            try:
                conn.executemany(
                    """
                    INSERT INTO raw_events (
                        record_id, account_id, region, plan, event_type,
                        is_qualified, session_id, event_time, ingested_at, is_deleted
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
            finally:
                conn.close()
        return len(rows)

    def materialize(
        self,
        name: str,
        version: int,
        start_date: date,
        end_date: date,
        as_of: datetime,
    ) -> dict[str, Any]:
        """Compute a bi-temporal series and persist an immutable Parquet snapshot."""
        spec = self.get_spec(name, version)
        raw_table = "raw_orders" if spec.source == "orders" else "raw_events"
        with self._lock:
            conn = duckdb.connect(str(self.db_path))
            try:
                rows = compute_bitemporal_series(
                    conn, spec, start_date, end_date, as_of
                )
                max_ing = conn.execute(
                    f"SELECT MAX(ingested_at) FROM {raw_table} WHERE ingested_at <= ?",
                    [as_of],
                ).fetchone()[0]

                snap_id = make_snapshot_id(
                    spec.name,
                    spec.version,
                    spec.definition_hash,
                    start_date,
                    end_date,
                    as_of,
                )
                pq_path = safe_snapshot_path(self.snapshot_dir, f"{snap_id}.parquet")

                conn.execute(
                    """
                    CREATE OR REPLACE TEMP TABLE _snap_tmp (
                        metric_date VARCHAR,
                        entity_key VARCHAR,
                        metric_value DOUBLE,
                        record_count BIGINT
                    )
                    """
                )
                if rows:
                    conn.executemany(
                        "INSERT INTO _snap_tmp VALUES (?, ?, ?, ?)",
                        [
                            (
                                r["metric_date"],
                                r["entity_key"],
                                r["metric_value"],
                                r["record_count"],
                            )
                            for r in rows
                        ],
                    )
                escaped = str(pq_path).replace("'", "''")
                conn.execute(f"COPY _snap_tmp TO '{escaped}' (FORMAT PARQUET)")

                conn.execute(
                    """
                    INSERT INTO metric_snapshots (
                        snapshot_id, metric_name, version, definition_hash,
                        start_date, end_date, as_of_time, row_count,
                        source_max_ingested_at, parquet_path, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        snap_id,
                        spec.name,
                        spec.version,
                        spec.definition_hash,
                        start_date,
                        end_date,
                        as_of,
                        len(rows),
                        max_ing,
                        str(pq_path),
                        now_utc(),
                    ],
                )
            finally:
                conn.close()

        return {
            "snapshot_id": snap_id,
            "metric_name": spec.name,
            "version": spec.version,
            "definition_hash": spec.definition_hash,
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "as_of_time": as_of.isoformat(),
            "row_count": len(rows),
            "parquet_path": str(pq_path),
        }

    def list_snapshots(self, name: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._open_readonly()
            try:
                if name:
                    rows = conn.execute(
                        """
                        SELECT snapshot_id, metric_name, version, definition_hash,
                               start_date, end_date, as_of_time, row_count,
                               source_max_ingested_at, parquet_path, created_at
                        FROM metric_snapshots
                        WHERE metric_name = ?
                        ORDER BY created_at DESC
                        """,
                        [name],
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT snapshot_id, metric_name, version, definition_hash,
                               start_date, end_date, as_of_time, row_count,
                               source_max_ingested_at, parquet_path, created_at
                        FROM metric_snapshots
                        ORDER BY created_at DESC
                        """
                    ).fetchall()
            finally:
                conn.close()
        cols = [
            "snapshot_id",
            "metric_name",
            "version",
            "definition_hash",
            "start_date",
            "end_date",
            "as_of_time",
            "row_count",
            "source_max_ingested_at",
            "parquet_path",
            "created_at",
        ]
        out = []
        for r in rows:
            d = {}
            for k, v in zip(cols, r, strict=True):
                d[k] = v.isoformat() if hasattr(v, "isoformat") else v
            out.append(d)
        return out

    def query(
        self,
        name: str,
        version: int,
        start_date: date,
        end_date: date,
        as_of: datetime,
        source: Literal["auto", "live", "snapshot"] = "auto",
    ) -> dict[str, Any]:
        spec = self.get_spec(name, version)
        snap_row: tuple[Any, ...] | None = None
        if source in ("auto", "snapshot"):
            with self._lock:
                conn = self._open_readonly()
                try:
                    snap_row = conn.execute(
                        """
                        SELECT snapshot_id, parquet_path
                        FROM metric_snapshots
                        WHERE metric_name = ? AND version = ? AND definition_hash = ?
                          AND start_date = ? AND end_date = ? AND as_of_time = ?
                        ORDER BY created_at DESC LIMIT 1
                        """,
                        [
                            name,
                            version,
                            spec.definition_hash,
                            start_date,
                            end_date,
                            as_of,
                        ],
                    ).fetchone()
                finally:
                    conn.close()

        if snap_row is not None:
            snap_id, pq_str = str(snap_row[0]), str(snap_row[1])
            pq_path = safe_snapshot_path(self.snapshot_dir, Path(pq_str).name)
            with self._lock:
                # Reading a verified Parquet snapshot file inside snapshot_dir
                conn = duckdb.connect(":memory:")
                try:
                    escaped = str(pq_path).replace("'", "''")
                    raw = conn.execute(
                        f"SELECT metric_date, entity_key, metric_value, record_count "
                        f"FROM read_parquet('{escaped}')"
                    ).fetchall()
                finally:
                    conn.close()
            rows = [
                {
                    "metric_date": str(r[0]),
                    "entity_key": str(r[1]),
                    "metric_value": float(r[2]) if r[2] is not None else None,
                    "record_count": int(r[3]),
                }
                for r in raw
            ]
            return {
                "metric": spec.name,
                "version": spec.version,
                "definition_hash": spec.definition_hash,
                "as_of": as_of.isoformat(),
                "source": "snapshot",
                "snapshot_id": snap_id,
                "rows": rows,
            }

        if source == "snapshot":
            raise FileNotFoundError(
                f"No materialized snapshot for {name} v{version} at {as_of.isoformat()}"
            )

        with self._lock:
            conn = self._open_readonly()
            try:
                rows = compute_bitemporal_series(
                    conn, spec, start_date, end_date, as_of
                )
            finally:
                conn.close()
        return {
            "metric": spec.name,
            "version": spec.version,
            "definition_hash": spec.definition_hash,
            "as_of": as_of.isoformat(),
            "source": "live",
            "snapshot_id": None,
            "rows": rows,
        }

    def diff_time(
        self,
        name: str,
        version: int,
        start_date: date,
        end_date: date,
        as_of_a: datetime,
        as_of_b: datetime,
    ) -> dict[str, Any]:
        spec = self.get_spec(name, version)
        with self._lock:
            conn = self._open_readonly()
            try:
                return compute_time_diff_attribution(
                    conn, spec, start_date, end_date, as_of_a, as_of_b
                )
            finally:
                conn.close()

    def diff_versions(
        self,
        name: str,
        version_a: int,
        version_b: int,
        start_date: date,
        end_date: date,
        as_of: datetime,
    ) -> dict[str, Any]:
        spec_a = self.get_spec(name, version_a)
        spec_b = self.get_spec(name, version_b)
        with self._lock:
            conn = self._open_readonly()
            try:
                rows_a = compute_bitemporal_series(
                    conn, spec_a, start_date, end_date, as_of
                )
                rows_b = compute_bitemporal_series(
                    conn, spec_b, start_date, end_date, as_of
                )
            finally:
                conn.close()

        map_a = {(r["metric_date"], r["entity_key"]): r["metric_value"] for r in rows_a}
        map_b = {(r["metric_date"], r["entity_key"]): r["metric_value"] for r in rows_b}
        keys = sorted(set(map_a.keys()) | set(map_b.keys()))
        diffs = []
        deltas = []
        for k in keys:
            va = map_a.get(k)
            vb = map_b.get(k)
            d = round(vb - va, 6) if (va is not None and vb is not None) else None
            if d is not None:
                deltas.append(d)
            diffs.append(
                {
                    "metric_date": k[0],
                    "entity_key": k[1],
                    "value_a": va,
                    "value_b": vb,
                    "delta": d,
                }
            )
        return {
            "metric": name,
            "version_a": version_a,
            "version_b": version_b,
            "as_of": as_of.isoformat(),
            "mean_delta": round(sum(deltas) / len(deltas), 6) if deltas else 0.0,
            "max_abs_delta": round(max(abs(x) for x in deltas), 6) if deltas else 0.0,
            "rows": diffs,
        }
