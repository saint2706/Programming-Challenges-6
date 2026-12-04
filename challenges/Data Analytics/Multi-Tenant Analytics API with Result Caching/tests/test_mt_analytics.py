"""Comprehensive tests for Multi-Tenant Analytics API with Result Caching."""

from __future__ import annotations

import concurrent.futures
import time

import pytest
from fastapi.testclient import TestClient
from mt_analytics.cache import NaiveGlobalLRUCache
from mt_analytics.engine import MultiTenantEngine
from mt_analytics.rewriter import MVQueryRewriter, SQLSecurityError
from mt_analytics.server import app, configure_runtime
from mt_analytics.tenants import AuthError, TenantContext, TenantRegistry, validate_slug


def test_slug_validation_and_hmac_auth() -> None:
    assert validate_slug("acme_corp_1") == "acme_corp_1"
    for bad in ("", "Acme", "acme-1", "a; DROP TABLE", "../etc"):
        with pytest.raises(ValueError):
            validate_slug(bad)

    reg = TenantRegistry()
    ctx = reg.register("acme", "acme-secret-key-1234")
    assert reg.authenticate("acme-secret-key-1234") == ctx
    with pytest.raises(AuthError):
        reg.authenticate("wrong-key")
    with pytest.raises(AuthError):
        reg.authenticate(None)


@pytest.mark.parametrize(
    "bad_sql",
    [
        "SELECT * FROM tenant_globex.orders",
        "SELECT * FROM main.orders",
        "SELECT * FROM information_schema.tables",
        "SELECT * FROM read_csv('secret.csv')",
        "SELECT * FROM duckdb_tables()",
        "DROP TABLE orders",
        "SELECT 1; SELECT 2",
        "SELECT * FROM secret_table",
    ],
)
def test_sql_guard_blocks_cross_schema_and_external_access(bad_sql: str) -> None:
    rw = MVQueryRewriter()
    with pytest.raises(SQLSecurityError):
        rw.validate_and_rewrite(bad_sql, "tenant_acme")


def test_mv_rewrite_parity_with_base_table(
    engine: MultiTenantEngine, acme_ctx: TenantContext
) -> None:
    q1 = (
        "SELECT region, COUNT(*) AS cnt, SUM(revenue) AS rev, AVG(revenue) AS avg_rev "
        "FROM orders GROUP BY region ORDER BY region"
    )
    mv_res = engine.query(acme_ctx, q1, bypass_cache=True)
    assert mv_res.execution_path == "mv_daily_region_category"

    raw_sql = q1.replace("FROM orders", f'FROM "{acme_ctx.schema_name}".orders')
    _, raw_rows = engine._run_sql_locked(raw_sql)
    assert len(mv_res.rows) == len(raw_rows)
    for mr, br in zip(mv_res.rows, raw_rows, strict=True):
        assert mr["region"] == br["region"]
        assert mr["cnt"] == br["cnt"]
        assert mr["rev"] == pytest.approx(br["rev"])
        assert mr["avg_rev"] == pytest.approx(br["avg_rev"])


def test_monthly_mv_rewrite_and_base_fallback(
    engine: MultiTenantEngine, acme_ctx: TenantContext
) -> None:
    q_month = (
        "SELECT DATE_TRUNC('month', order_date) AS m, status, COUNT(*) AS cnt, SUM(revenue) AS rev "
        "FROM orders GROUP BY DATE_TRUNC('month', order_date), status ORDER BY m, status"
    )
    res_m = engine.query(acme_ctx, q_month, bypass_cache=True)
    assert res_m.execution_path == "mv_monthly_status"
    assert len(res_m.rows) == 2

    q_distinct = (
        "SELECT region, COUNT(DISTINCT customer_id) AS uniq FROM orders GROUP BY region"
    )
    res_d = engine.query(acme_ctx, q_distinct, bypass_cache=True)
    assert res_d.execution_path == "base_table"


def test_identical_sql_across_tenants_never_bleeds_cache(
    engine: MultiTenantEngine, acme_ctx: TenantContext, globex_ctx: TenantContext
) -> None:
    sql = "SELECT SUM(revenue) AS total_rev FROM orders"
    r_acme = engine.query(acme_ctx, sql)
    r_globex = engine.query(globex_ctx, sql)
    assert r_acme.rows[0]["total_rev"] == pytest.approx(300.0)
    assert r_globex.rows[0]["total_rev"] == pytest.approx(999.0)
    # Second call hits each tenant's own cache entry
    assert engine.query(acme_ctx, sql).cache_status == "HIT"
    assert engine.query(globex_ctx, sql).rows[0]["total_rev"] == pytest.approx(999.0)


def test_canonical_ast_shares_cache_key(
    engine: MultiTenantEngine, acme_ctx: TenantContext
) -> None:
    r1 = engine.query(acme_ctx, "SELECT COUNT(*) AS c FROM orders")
    r2 = engine.query(acme_ctx, "  select   count(*)  as c   from   orders  ")
    assert r1.cache_status == "MISS"
    assert r2.cache_status == "HIT"


def test_incremental_ingest_updates_mvs_and_triggers_swr(
    engine: MultiTenantEngine, acme_ctx: TenantContext
) -> None:
    sql = "SELECT COUNT(*) AS cnt, SUM(revenue) AS rev FROM orders"
    r1 = engine.query(acme_ctx, sql)
    assert r1.rows[0]["cnt"] == 3

    # Ingest a new order: bumps generation, updates MV incrementally
    engine.ingest_orders(
        acme_ctx,
        [(4, 13, "2026-01-15", "North", "Books", "completed", 1, 200.0)],
        refresh_mvs=True,
    )
    # Immediate query with allow_stale=True returns STALE_HIT (old value) and refreshes async
    r_stale = engine.query(acme_ctx, sql, allow_stale=True)
    assert r_stale.cache_status == "STALE_HIT"

    time.sleep(0.15)
    r_fresh = engine.query(acme_ctx, sql)
    assert r_fresh.rows[0]["cnt"] == 4
    assert r_fresh.rows[0]["rev"] == pytest.approx(500.0)


def test_single_flight_stampede_coalescing(
    engine: MultiTenantEngine, acme_ctx: TenantContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    orig_run = engine._run_sql_locked

    def slow_run(sql_str: str) -> tuple[list[str], list[dict]]:
        time.sleep(0.08)
        return orig_run(sql_str)

    monkeypatch.setattr(engine, "_run_sql_locked", slow_run)
    sql = "SELECT region, SUM(quantity) AS q FROM orders GROUP BY region"
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(engine.query, acme_ctx, sql) for _ in range(8)]
        results = [f.result() for f in futs]
    assert sum(1 for r in results if not r.coalesced) == 1
    assert sum(1 for r in results if r.coalesced) == 7


def test_noisy_neighbor_eviction_isolation(
    engine: MultiTenantEngine, registry: TenantRegistry
) -> None:
    # Small global cache: acme reserved 4KB, globex reserved 4KB, global 10KB
    engine.cache.global_max_bytes = 10 * 1024
    hot_keys = [f"k{i}" for i in range(5)]
    hot_val = {"rows": [{"x": i} for i in range(5)]}
    naive = NaiveGlobalLRUCache(max_bytes=10 * 1024)

    for k in hot_keys:
        engine.cache.put("acme", k, hot_val)
        naive.put("acme", k, hot_val)

    for j in range(150):
        flood = {"rows": [{"j": j, "pad": "a" * 180}]}
        engine.cache.put("globex", f"f{j}", flood)
        naive.put("globex", f"f{j}", flood)

    fair_hits = sum(1 for k in hot_keys if engine.cache.get("acme", k)[0] == "HIT")
    naive_hits = sum(1 for k in hot_keys if naive.get("acme", k)[0] == "HIT")
    assert fair_hits == 5
    assert naive_hits == 0


def test_fastapi_auth_isolation_and_dns_rebinding(
    engine: MultiTenantEngine, registry: TenantRegistry
) -> None:
    configure_runtime(engine, registry)
    client = TestClient(app, base_url="http://localhost")

    assert client.get("/").status_code == 200
    assert client.get("/api/stats").status_code == 401
    assert (
        client.get("/api/stats", headers={"Authorization": "Bearer bad"}).status_code
        == 401
    )

    r_acme = client.post(
        "/api/query",
        headers={"Authorization": "Bearer acme-secret-key-1234"},
        json={"sql": "SELECT SUM(revenue) AS s FROM orders"},
    )
    assert r_acme.status_code == 200
    assert r_acme.json()["rows"][0]["s"] == pytest.approx(300.0)

    r_cross = client.post(
        "/api/query",
        headers={"Authorization": "Bearer acme-secret-key-1234"},
        json={"sql": "SELECT * FROM tenant_globex.orders"},
    )
    assert r_cross.status_code == 403

    r_ing = client.post(
        "/api/ingest",
        headers={"Authorization": "Bearer globex-secret-key-5678"},
        json={
            "orders": [
                {
                    "order_id": 2,
                    "customer_id": 100,
                    "order_date": "2026-01-16",
                    "region": "West",
                    "category": "Books",
                    "status": "completed",
                    "quantity": 1,
                    "revenue": 1.0,
                }
            ]
        },
    )
    assert r_ing.status_code == 200
    assert (
        client.post(
            "/api/mvs/refresh",
            headers={"Authorization": "Bearer globex-secret-key-5678"},
        ).status_code
        == 200
    )

    evil = TestClient(app, base_url="http://evil.example.com")
    assert evil.get("/").status_code == 400
