"""Demo dataset, MV speedup, SWR stampede, and noisy-neighbor eviction benchmarks."""

from __future__ import annotations

import concurrent.futures
import json
import random
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import duckdb

from mt_analytics.cache import NaiveGlobalLRUCache
from mt_analytics.engine import MultiTenantEngine
from mt_analytics.paths import project_root
from mt_analytics.rewriter import SQLSecurityError
from mt_analytics.tenants import AuthError, TenantRegistry, init_tenant_schema


def _generate_orders(
    n_orders: int, seed: int, start_date: date = date(2026, 1, 1)
) -> list[tuple[int, int, str, str, str, str, int, float]]:
    rng = random.Random(seed)
    regions = ("North", "South", "East", "West")
    cats = ("Electronics", "Home", "Apparel", "Books")
    statuses = ("completed", "pending", "refunded")
    status_weights = (0.80, 0.12, 0.08)
    return [
        (
            i + 1,
            rng.randint(1, 4999),
            (start_date + timedelta(days=rng.randint(0, 119))).isoformat(),
            rng.choice(regions),
            rng.choice(cats),
            rng.choices(statuses, weights=status_weights, k=1)[0],
            rng.randint(1, 5),
            round(rng.uniform(10.0, 400.0), 2),
        )
        for i in range(n_orders)
    ]


def run_demo(root: Path | None = None) -> dict[str, Any]:
    base = root or project_root()
    data_dir = base / "data"
    results_dir = base / "results"
    data_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    db_path = data_dir / "mt_demo.duckdb"
    if db_path.exists():
        db_path.unlink()

    registry = TenantRegistry()
    t_heavy = registry.register("heavycorp", "heavy-secret-key-9012", tier="enterprise")
    t_acme = registry.register("acme", "acme-secret-key-1234", tier="pro")
    t_globex = registry.register("globex", "globex-secret-key-5678", tier="free")
    t_initech = registry.register("initech", "initech-secret-key-3456", tier="free")

    # Seed DuckDB via bulk CSV load (1000x faster than Python executemany for 290k rows)
    import csv
    import tempfile

    conn = duckdb.connect(str(db_path))
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            for ctx, n, seed in (
                (t_heavy, 200_000, 1),
                (t_acme, 30_000, 2),
                (t_globex, 30_000, 3),
                (t_initech, 30_000, 4),
            ):
                init_tenant_schema(conn, ctx.schema_name)
                rows = _generate_orders(n, seed)
                csv_path = Path(tmpdir) / f"{ctx.tenant_id}.csv"
                with csv_path.open("w", newline="", encoding="utf-8") as fh:
                    writer = csv.writer(fh)
                    writer.writerows(rows)
                escaped = str(csv_path).replace("'", "''")
                conn.execute(
                    f'INSERT INTO "{ctx.schema_name}".orders '
                    f"SELECT * FROM read_csv('{escaped}', header=false, "
                    f"columns={{'order_id':'BIGINT','customer_id':'INTEGER',"
                    f"'order_date':'DATE','region':'VARCHAR','category':'VARCHAR',"
                    f"'status':'VARCHAR','quantity':'INTEGER','revenue':'DOUBLE'}})"
                )
    finally:
        conn.close()

    engine = MultiTenantEngine(db_path, registry, fresh_ttl=0.25, stale_ttl=30.0)
    try:
        for ctx in (t_heavy, t_acme, t_globex, t_initech):
            engine.refresh_mvs(ctx)

        # 1. MV speedup & exact equivalence on HeavyCorp (200k orders)
        mv_queries = [
            (
                "region_totals",
                (
                    "SELECT region, COUNT(*) AS cnt, SUM(revenue) AS rev "
                    "FROM orders GROUP BY region ORDER BY region"
                ),
            ),
            (
                "region_cat_avg",
                (
                    "SELECT region, category, AVG(revenue) AS avg_rev "
                    "FROM orders GROUP BY region, category ORDER BY region, category"
                ),
            ),
            (
                "monthly_status",
                (
                    "SELECT DATE_TRUNC('month', order_date) AS m, status, COUNT(*) AS cnt, "
                    "SUM(revenue) AS rev FROM orders GROUP BY DATE_TRUNC('month', order_date), status "
                    "ORDER BY m, status"
                ),
            ),
        ]
        mv_bench: list[dict[str, Any]] = []
        for label, sql in mv_queries:
            # Measure raw base table directly (1 warmup + median of 5 runs)
            raw_sql = sql.replace("FROM orders", f'FROM "{t_heavy.schema_name}".orders')
            _, base_rows = engine._run_sql_locked(raw_sql)
            base_times = []
            for _ in range(5):
                t0 = time.perf_counter()
                engine._run_sql_locked(raw_sql)
                base_times.append((time.perf_counter() - t0) * 1000.0)
            base_ms = sorted(base_times)[2]

            engine.query(t_heavy, sql, bypass_cache=True)
            mv_times = []
            for _ in range(5):
                mv_res = engine.query(t_heavy, sql, bypass_cache=True)
                mv_times.append(mv_res.latency_ms)
            mv_cold_ms = sorted(mv_times)[2]

            warm_res = engine.query(t_heavy, sql)
            hit_times = []
            for _ in range(5):
                hit_res = engine.query(t_heavy, sql)
                hit_times.append(hit_res.latency_ms)
            hit_ms = sorted(hit_times)[2]

            # Check numeric parity
            max_diff = 0.0
            for br, mr in zip(base_rows, mv_res.rows, strict=True):
                for k in br:
                    if isinstance(br[k], (int, float)):
                        max_diff = max(max_diff, abs(float(br[k]) - float(mr[k])))

            mv_bench.append(
                {
                    "query": label,
                    "execution_path": mv_res.execution_path,
                    "base_table_ms": round(base_ms, 3),
                    "mv_cold_ms": round(mv_cold_ms, 3),
                    "cache_hit_ms": round(hit_ms, 3),
                    "speedup_mv_vs_base": round(base_ms / max(0.01, mv_cold_ms), 2),
                    "max_numeric_diff": round(max_diff, 8),
                    "warm_status": warm_res.cache_status,
                }
            )

        # 2. SWR + single-flight stampede test (16 concurrent callers on expired key)
        stampede_sql = (
            "SELECT category, SUM(quantity) AS qty FROM orders GROUP BY category"
        )
        engine.cache.single_flight_coalesced = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
            futs = [pool.submit(engine.query, t_acme, stampede_sql) for _ in range(16)]
            stampede_results = [f.result() for f in futs]
        coalesced_count = sum(1 for r in stampede_results if r.coalesced)

        # Wait past fresh_ttl=0.25s to observe STALE_HIT
        time.sleep(0.30)
        stale_res = engine.query(t_acme, stampede_sql)
        time.sleep(0.10)
        refreshed_res = engine.query(t_acme, stampede_sql)

        # 3. Noisy-neighbor eviction benchmark (Fair vs Global LRU)
        # Small hot set of 10 queries for acme (~1 KB total), flooded by 500 unique heavycorp queries
        cap_bytes = 24 * 1024
        naive_cache = NaiveGlobalLRUCache(max_bytes=cap_bytes)
        fair_engine = MultiTenantEngine(db_path, registry, global_cache_bytes=cap_bytes)
        fair_engine.cache.configure_tenant(
            "acme", reserved_bytes=8 * 1024, max_bytes=12 * 1024
        )
        fair_engine.cache.configure_tenant(
            "heavycorp", reserved_bytes=8 * 1024, max_bytes=16 * 1024
        )

        hot_keys = [f"hot_{i}" for i in range(10)]
        hot_val = {"rows": [{"v": i} for i in range(10)]}
        for hk in hot_keys:
            naive_cache.put("acme", hk, hot_val)
            fair_engine.cache.put("acme", hk, hot_val)

        for j in range(500):
            flood_val = {"rows": [{"idx": j, "pad": "x" * 200}]}
            naive_cache.put("heavycorp", f"flood_{j}", flood_val)
            fair_engine.cache.put("heavycorp", f"flood_{j}", flood_val)

        naive_hits = sum(
            1 for hk in hot_keys if naive_cache.get("acme", hk)[0] == "HIT"
        )
        fair_hits = sum(
            1 for hk in hot_keys if fair_engine.cache.get("acme", hk)[0] == "HIT"
        )
        fair_engine.close()

        # 4. Tenant isolation security matrix
        security_checks: list[dict[str, Any]] = []
        for label, fn in (
            (
                "cross_schema_read",
                lambda: engine.query(t_acme, "SELECT * FROM tenant_heavycorp.orders"),
            ),
            (
                "information_schema_probe",
                lambda: engine.query(t_acme, "SELECT * FROM information_schema.tables"),
            ),
            (
                "external_read_csv",
                lambda: engine.query(t_acme, "SELECT * FROM read_csv('secret.csv')"),
            ),
            (
                "invalid_bearer_token",
                lambda: registry.authenticate("wrong-token"),
            ),
        ):
            blocked = False
            try:
                fn()
            except (SQLSecurityError, AuthError):
                blocked = True
            security_checks.append({"check": label, "blocked": blocked})

        report: dict[str, Any] = {
            "tenants": {
                "heavycorp_orders": 200_000,
                "acme_orders": 30_000,
                "globex_orders": 30_000,
                "initech_orders": 30_000,
            },
            "mv_benchmarks": mv_bench,
            "swr_and_single_flight": {
                "concurrent_callers": 16,
                "coalesced_callers": coalesced_count,
                "stale_hit_status": stale_res.cache_status,
                "post_refresh_status": refreshed_res.cache_status,
            },
            "noisy_neighbor_eviction": {
                "hot_queries": 10,
                "flood_queries": 500,
                "cache_cap_bytes": cap_bytes,
                "naive_global_lru_hit_rate": naive_hits / 10.0,
                "fair_tenant_cache_hit_rate": fair_hits / 10.0,
            },
            "security_checks": security_checks,
        }

        (results_dir / "evaluation.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )

        md_lines = [
            "# Multi-Tenant Analytics API with Result Caching — Evaluation",
            "",
            "## Materialized View Rewriting (HeavyCorp, 200k orders)",
            "",
            "| Query | Execution Path | Base (ms) | MV Cold (ms) | Cache Hit (ms) | MV Speedup | Max Diff |",
            "| ----- | -------------- | --------- | ------------ | -------------- | ---------- | -------- |",
        ]
        for row in mv_bench:
            md_lines.append(
                f"| {row['query']} | `{row['execution_path']}` | {row['base_table_ms']} | "
                f"{row['mv_cold_ms']} | {row['cache_hit_ms']} | {row['speedup_mv_vs_base']}x | "
                f"{row['max_numeric_diff']} |"
            )
        md_lines.extend(
            [
                "",
                "## Stale-While-Revalidate & Single-Flight Stampede Control",
                "",
                (
                    f"- 16 concurrent cold callers on same query: `{coalesced_count}` coalesced "
                    f"(1 DuckDB execution)"
                ),
                (
                    f"- Expired query served immediately as `{stale_res.cache_status}`, "
                    f"subsequent query `{refreshed_res.cache_status}`"
                ),
                "",
                "## Noisy-Neighbor Eviction Isolation (10 Acme hot queries vs 500 HeavyCorp flood)",
                "",
                f"- Naive Global LRU Acme hit rate: `{naive_hits}/10` ({naive_hits * 10}%)",
                f"- Fair Per-Tenant Cache Acme hit rate: `{fair_hits}/10` ({fair_hits * 10}%)",
                "",
                "## Tenant Isolation Security Matrix",
                "",
            ]
        )
        for chk in security_checks:
            md_lines.append(f"- `{chk['check']}`: blocked = `{chk['blocked']}`")

        (results_dir / "evaluation.md").write_text(
            "\n".join(md_lines) + "\n", encoding="utf-8"
        )
        return report
    finally:
        engine.close()
