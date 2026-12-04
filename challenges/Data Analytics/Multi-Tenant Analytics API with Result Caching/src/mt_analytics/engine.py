"""Multi-tenant DuckDB analytics engine combining MV rewriting, SWR caching, and telemetry."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import duckdb

from mt_analytics.cache import CacheStatus, FairTenantCache
from mt_analytics.rewriter import MVQueryRewriter, RewriteResult
from mt_analytics.tenants import TenantContext, TenantRegistry, init_tenant_schema


@dataclass
class TenantTelemetry:
    """Per-tenant request, cache, rewrite, and latency counters."""

    queries: int = 0
    hits: int = 0
    stale_hits: int = 0
    misses: int = 0
    mv_rewrites: int = 0
    base_queries: int = 0
    total_latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "queries": self.queries,
            "hits": self.hits,
            "stale_hits": self.stale_hits,
            "misses": self.misses,
            "mv_rewrites": self.mv_rewrites,
            "base_queries": self.base_queries,
            "avg_latency_ms": round(self.total_latency_ms / self.queries, 3)
            if self.queries
            else 0.0,
        }


@dataclass
class QueryExecutionResult:
    """Response payload for a tenant analytics query."""

    tenant_id: str
    cache_status: CacheStatus
    execution_path: str
    rewrite_reason: str
    executable_sql: str
    columns: list[str]
    rows: list[dict[str, Any]]
    latency_ms: float
    coalesced: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "cache_status": self.cache_status,
            "execution_path": self.execution_path,
            "rewrite_reason": self.rewrite_reason,
            "executable_sql": self.executable_sql,
            "columns": self.columns,
            "rows": self.rows,
            "latency_ms": round(self.latency_ms, 3),
            "coalesced": self.coalesced,
        }


class MultiTenantEngine:
    """Orchestrates per-tenant DuckDB schemas, MV refreshes, and fair SWR result caching."""

    def __init__(
        self,
        db_path: str | Path,
        registry: TenantRegistry,
        global_cache_bytes: int = 4 * 1024 * 1024,
        fresh_ttl: float = 30.0,
        stale_ttl: float = 120.0,
    ) -> None:
        self.db_path = str(db_path)
        self.registry = registry
        self.rewriter = MVQueryRewriter()
        self.cache = FairTenantCache(global_max_bytes=global_cache_bytes)
        self.fresh_ttl = fresh_ttl
        self.stale_ttl = stale_ttl
        self._generations: dict[str, int] = {}
        self._telemetry: dict[str, TenantTelemetry] = {}
        self._db_lock = threading.Lock()
        self._conn = duckdb.connect(self.db_path)
        self._conn.execute("SET enable_external_access = false")
        self._setup_registered_tenants()

    def _setup_registered_tenants(self) -> None:
        with self._db_lock:
            for ctx in self.registry.all_tenants():
                init_tenant_schema(self._conn, ctx.schema_name)
                self.cache.configure_tenant(
                    ctx.tenant_id, ctx.reserved_bytes, ctx.max_bytes
                )
                self._generations.setdefault(ctx.tenant_id, 0)
                self._telemetry.setdefault(ctx.tenant_id, TenantTelemetry())

    def ensure_tenant(self, ctx: TenantContext) -> None:
        if ctx.tenant_id not in self._generations:
            with self._db_lock:
                init_tenant_schema(self._conn, ctx.schema_name)
            self.cache.configure_tenant(
                ctx.tenant_id, ctx.reserved_bytes, ctx.max_bytes
            )
            self._generations[ctx.tenant_id] = 0
            self._telemetry[ctx.tenant_id] = TenantTelemetry()

    def _run_sql_locked(
        self, executable_sql: str
    ) -> tuple[list[str], list[dict[str, Any]]]:
        with self._db_lock:
            cur = self._conn.execute(executable_sql)
            cols = [d[0] for d in cur.description]
            raw = cur.fetchall()
        rows = []
        for r in raw:
            row_dict = {}
            for c, v in zip(cols, r, strict=True):
                row_dict[c] = v.isoformat() if hasattr(v, "isoformat") else v
            rows.append(row_dict)
        return cols, rows

    def query(
        self,
        ctx: TenantContext,
        sql: str,
        bypass_cache: bool = False,
        allow_stale: bool = True,
    ) -> QueryExecutionResult:
        self.ensure_tenant(ctx)
        t0 = time.perf_counter()
        rw: RewriteResult = self.rewriter.validate_and_rewrite(sql, ctx.schema_name)
        gen = self._generations.get(ctx.tenant_id, 0)
        tel = self._telemetry[ctx.tenant_id]

        if not bypass_cache:
            status, cached = self.cache.get(
                ctx.tenant_id,
                rw.canonical_hash,
                current_generation=gen,
                allow_stale=allow_stale,
            )
            if status == "HIT" and cached is not None:
                dt = (time.perf_counter() - t0) * 1000.0
                tel.queries += 1
                tel.hits += 1
                tel.total_latency_ms += dt
                return QueryExecutionResult(
                    tenant_id=ctx.tenant_id,
                    cache_status="HIT",
                    execution_path=cached["execution_path"],
                    rewrite_reason=cached["rewrite_reason"],
                    executable_sql=cached["executable_sql"],
                    columns=cached["columns"],
                    rows=cached["rows"],
                    latency_ms=dt,
                )
            if status == "STALE_HIT" and cached is not None:
                # Serve stale immediately and trigger deduplicated background refresh
                def _bg_refresh() -> dict[str, Any]:
                    c_cols, c_rows = self._run_sql_locked(rw.executable_sql)
                    payload = {
                        "execution_path": rw.execution_path,
                        "rewrite_reason": rw.rewrite_reason,
                        "executable_sql": rw.executable_sql,
                        "columns": c_cols,
                        "rows": c_rows,
                    }
                    self.cache.put(
                        ctx.tenant_id,
                        rw.canonical_hash,
                        payload,
                        fresh_ttl=self.fresh_ttl,
                        stale_ttl=self.stale_ttl,
                        generation=self._generations.get(ctx.tenant_id, 0),
                    )
                    return payload

                self.cache.trigger_background_refresh(
                    ctx.tenant_id, rw.canonical_hash, _bg_refresh
                )
                dt = (time.perf_counter() - t0) * 1000.0
                tel.queries += 1
                tel.stale_hits += 1
                tel.total_latency_ms += dt
                return QueryExecutionResult(
                    tenant_id=ctx.tenant_id,
                    cache_status="STALE_HIT",
                    execution_path=cached["execution_path"],
                    rewrite_reason=cached["rewrite_reason"],
                    executable_sql=cached["executable_sql"],
                    columns=cached["columns"],
                    rows=cached["rows"],
                    latency_ms=dt,
                )

        def _compute() -> dict[str, Any]:
            c_cols, c_rows = self._run_sql_locked(rw.executable_sql)
            payload = {
                "execution_path": rw.execution_path,
                "rewrite_reason": rw.rewrite_reason,
                "executable_sql": rw.executable_sql,
                "columns": c_cols,
                "rows": c_rows,
            }
            if not bypass_cache:
                self.cache.put(
                    ctx.tenant_id,
                    rw.canonical_hash,
                    payload,
                    fresh_ttl=self.fresh_ttl,
                    stale_ttl=self.stale_ttl,
                    generation=self._generations.get(ctx.tenant_id, 0),
                )
            return payload

        if bypass_cache:
            payload = _compute()
            coalesced = False
        else:
            payload, coalesced = self.cache.run_single_flight(
                ctx.tenant_id, rw.canonical_hash, _compute
            )

        dt = (time.perf_counter() - t0) * 1000.0
        tel.queries += 1
        tel.misses += 1
        if rw.execution_path == "base_table":
            tel.base_queries += 1
        else:
            tel.mv_rewrites += 1
        tel.total_latency_ms += dt

        return QueryExecutionResult(
            tenant_id=ctx.tenant_id,
            cache_status="MISS",
            execution_path=payload["execution_path"],
            rewrite_reason=payload["rewrite_reason"],
            executable_sql=payload["executable_sql"],
            columns=payload["columns"],
            rows=payload["rows"],
            latency_ms=dt,
            coalesced=coalesced,
        )

    def ingest_orders(
        self,
        ctx: TenantContext,
        orders: list[tuple[int, int, str, str, str, str, int, float]],
        refresh_mvs: bool = True,
    ) -> int:
        """Insert orders into tenant's schema, optionally incrementally updating MVs, and bump generation."""
        self.ensure_tenant(ctx)
        if not orders:
            return 0
        s = f'"{ctx.schema_name}"'
        dates = sorted({row[2] for row in orders})
        months = sorted({row[2][:7] + "-01" for row in orders})
        with self._db_lock:
            self._conn.executemany(
                f"INSERT OR REPLACE INTO {s}.orders VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                orders,
            )
            if refresh_mvs:
                self._refresh_mvs_for_dates_locked(self._conn, s, dates, months)
        self._generations[ctx.tenant_id] = self._generations.get(ctx.tenant_id, 0) + 1
        return len(orders)

    def refresh_mvs(self, ctx: TenantContext) -> None:
        self.ensure_tenant(ctx)
        s = f'"{ctx.schema_name}"'
        with self._db_lock:
            self._conn.execute(f"DELETE FROM {s}.mv_daily_region_category")
            self._conn.execute(
                f"""
                INSERT INTO {s}.mv_daily_region_category
                SELECT
                    order_date,
                    region,
                    category,
                    COUNT(*) AS order_count,
                    SUM(quantity) AS total_quantity,
                    SUM(revenue) AS total_revenue
                FROM {s}.orders
                GROUP BY order_date, region, category
                """
            )
            self._conn.execute(f"DELETE FROM {s}.mv_monthly_status")
            self._conn.execute(
                f"""
                INSERT INTO {s}.mv_monthly_status
                SELECT
                    CAST(DATE_TRUNC('month', order_date) AS DATE) AS order_month,
                    status,
                    COUNT(*) AS order_count,
                    SUM(revenue) AS total_revenue
                FROM {s}.orders
                GROUP BY CAST(DATE_TRUNC('month', order_date) AS DATE), status
                """
            )
        self._generations[ctx.tenant_id] = self._generations.get(ctx.tenant_id, 0) + 1

    def _refresh_mvs_for_dates_locked(
        self,
        conn: duckdb.DuckDBPyConnection,
        quoted_schema: str,
        dates: list[str],
        months: list[str],
    ) -> None:
        if dates:
            placeholders = ", ".join("?" for _ in dates)
            conn.execute(
                f"DELETE FROM {quoted_schema}.mv_daily_region_category "
                f"WHERE order_date IN ({placeholders})",
                dates,
            )
            conn.execute(
                f"""
                INSERT INTO {quoted_schema}.mv_daily_region_category
                SELECT
                    order_date,
                    region,
                    category,
                    COUNT(*) AS order_count,
                    SUM(quantity) AS total_quantity,
                    SUM(revenue) AS total_revenue
                FROM {quoted_schema}.orders
                WHERE order_date IN ({placeholders})
                GROUP BY order_date, region, category
                """,
                dates,
            )
        if months:
            m_placeholders = ", ".join("?" for _ in months)
            conn.execute(
                f"DELETE FROM {quoted_schema}.mv_monthly_status "
                f"WHERE order_month IN ({m_placeholders})",
                months,
            )
            conn.execute(
                f"""
                INSERT INTO {quoted_schema}.mv_monthly_status
                SELECT
                    CAST(DATE_TRUNC('month', order_date) AS DATE) AS order_month,
                    status,
                    COUNT(*) AS order_count,
                    SUM(revenue) AS total_revenue
                FROM {quoted_schema}.orders
                WHERE CAST(DATE_TRUNC('month', order_date) AS DATE) IN ({m_placeholders})
                GROUP BY CAST(DATE_TRUNC('month', order_date) AS DATE), status
                """,
                months,
            )

    def stats(self, ctx: TenantContext) -> dict[str, Any]:
        self.ensure_tenant(ctx)
        tel = self._telemetry[ctx.tenant_id].to_dict()
        return {
            "tenant_id": ctx.tenant_id,
            "tier": ctx.tier,
            "schema_name": ctx.schema_name,
            "generation": self._generations.get(ctx.tenant_id, 0),
            "cache_bytes_used": self.cache.tenant_usage(ctx.tenant_id),
            "cache_reserved_bytes": ctx.reserved_bytes,
            "cache_max_bytes": ctx.max_bytes,
            "cache_evictions": self.cache.evictions_by_tenant.get(ctx.tenant_id, 0),
            "single_flight_coalesced": self.cache.single_flight_coalesced,
            "telemetry": tel,
        }

    def close(self) -> None:
        self.cache.close()
        with self._db_lock:
            self._conn.close()
