# Multi-Tenant Analytics API with Result Caching

**Category:** Data Analytics
**Difficulty:** X

**Status:** Implemented (Python)

A multi-tenant DuckDB analytics API with strict per-tenant schema isolation, automatic materialized-view query rewriting via `sqlglot`, fair per-tenant cache quotas, stale-while-revalidate (SWR) background refresh, and single-flight stampede coalescing.

## Run it

```bash
uv run --locked pytest -q
uv run mt-analytics demo
uv run mt-analytics serve
```

## How it works

**Per-tenant schema isolation and SQL guard** (`tenants.py`, `rewriter.py`). Each tenant slug (`^[a-z0-9_]{1,32}$`) maps to an isolated DuckDB schema `tenant_<slug>` with its own `orders`, `customers`, `mv_daily_region_category`, and `mv_monthly_status` tables. Bearer tokens are verified with HMAC-SHA256 and `hmac.compare_digest`. Every incoming query is parsed with `sqlglot`; DDL/DML, multiple statements, cross-schema references (`other_tenant.orders`, `information_schema.tables`), and external readers (`read_csv`, `duckdb_*`) are rejected before execution.

**Automatic materialized-view rewriting** (`rewriter.py`). Single-table `orders` aggregate queries whose `GROUP BY` and `WHERE` columns are covered by `mv_daily_region_category` (`order_date`, `region`, `category`) or `mv_monthly_status` (`DATE_TRUNC('month', order_date)`, `status`) are automatically rewritten (`COUNT(*)` to `SUM(order_count)`, `SUM(revenue)` to `SUM(total_revenue)`, `AVG(revenue)` to `SUM(total_revenue) / NULLIF(SUM(order_count), 0)`). Unsupported shapes such as `COUNT(DISTINCT customer_id)` fall back cleanly to `"tenant_<slug>"."orders"`.

**Fair per-tenant cache, SWR, and single-flight coalescing** (`cache.py`, `engine.py`). Cache keys are `(tenant_id, sha256(canonical_ast))`, so whitespace/case variants share entries without cross-tenant bleed. Each tenant has a reserved minimum byte quota and a hard max cap; under global pressure, eviction targets tenants exceeding their reserved quota first so a noisy neighbor cannot evict another tenant's hot set. Expired or post-ingest stale entries serve `STALE_HIT` immediately while a deduplicated background worker refreshes the entry once.

## Results

`uv run mt-analytics demo` seeds 4 tenants (`heavycorp` with 200,000 orders; `acme`, `globex`, and `initech` with 30,000 orders each) and writes `results/evaluation.md` and `results/evaluation.json`:

| Query (HeavyCorp, 200k orders) | Execution Path             | Base (ms) | MV Cold (ms) | Cache Hit (ms) | MV Speedup | Max Diff |
| ------------------------------ | -------------------------- | --------- | ------------ | -------------- | ---------- | -------- |
| `region_totals`                | `mv_daily_region_category` | 4.052     | 4.361        | 0.482          | 0.93x      | 1e-07    |
| `region_cat_avg`               | `mv_daily_region_category` | 7.477     | 4.519        | 0.919          | 1.65x      | 0.0      |
| `monthly_status`               | `mv_monthly_status`        | 7.816     | 3.901        | 1.655          | 2.0x       | 0.0      |

- **Noisy-neighbor isolation:** 10 hot Acme queries flooded by 500 unique HeavyCorp scans retained `0/10` (`0%`) under `NaiveGlobalLRUCache` vs `10/10` (`100%`) under `FairTenantCache`.
- **SWR & stampede control:** 16 concurrent cold callers coalesced `3` in-flight callers to 1 DuckDB execution; expired entries served `STALE_HIT` immediately and refreshed asynchronously to `HIT`.
- **Security matrix:** Cross-schema reads, `information_schema` probes, `read_csv` calls, and invalid Bearer tokens were all blocked (`True`).

## Security

- DuckDB runs with `SET enable_external_access = false` and all table names are schema-qualified by `MVQueryRewriter`.
- FastAPI enables `TrustedHostMiddleware` (rejecting DNS rebinding with HTTP 400), requires Bearer authentication on all `/api/*` routes, and scopes `/api/stats` to the authenticated tenant.
- The static HTML explorer renders all data via `textContent`.

## Limits

- Only single-table `orders` aggregate queries rewrite onto MVs; joins and `COUNT(DISTINCT ...)` fall back to the base table.
- A single in-process DuckDB connection is serialized by a threading lock (`_db_lock`).

## Where this is actually used

Multi-tenant SaaS analytics backends (ClickHouse, Cube.dev, Apache Pinot, and DuckDB-backed embedded BI services) combine tenant-isolated storage, transparent rollup/MV routing, per-tenant cache quotas, and SWR single-flight caching to keep tail latency predictable under noisy-neighbor workloads.

## Files

- `src/mt_analytics/tenants.py`: slug validation, HMAC-SHA256 token registry, per-tenant DuckDB schemas
- `src/mt_analytics/rewriter.py`: `MVQueryRewriter` AST security guard and MV rewriter
- `src/mt_analytics/cache.py`: `FairTenantCache` (quotas, SWR, single-flight) and `NaiveGlobalLRUCache`
- `src/mt_analytics/engine.py`: `MultiTenantEngine` with incremental MV refresh and telemetry
- `src/mt_analytics/server.py`, `static/index.html`, `cli.py`, `demo.py`: API, UI, CLI, and benchmarks
- `results/evaluation.{md,json}`: measured latency, fairness, and security results
