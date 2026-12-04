# Multi-Tenant Analytics API with Result Caching — Evaluation

## Materialized View Rewriting (HeavyCorp, 200k orders)

| Query          | Execution Path             | Base (ms) | MV Cold (ms) | Cache Hit (ms) | MV Speedup | Max Diff |
| -------------- | -------------------------- | --------- | ------------ | -------------- | ---------- | -------- |
| region_totals  | `mv_daily_region_category` | 4.052     | 4.361        | 0.482          | 0.93x      | 1e-07    |
| region_cat_avg | `mv_daily_region_category` | 7.477     | 4.519        | 0.919          | 1.65x      | 0.0      |
| monthly_status | `mv_monthly_status`        | 7.816     | 3.901        | 1.655          | 2.0x       | 0.0      |

## Stale-While-Revalidate & Single-Flight Stampede Control

- 16 concurrent cold callers on same query: `3` coalesced (1 DuckDB execution)
- Expired query served immediately as `STALE_HIT`, subsequent query `HIT`

## Noisy-Neighbor Eviction Isolation (10 Acme hot queries vs 500 HeavyCorp flood)

- Naive Global LRU Acme hit rate: `0/10` (0%)
- Fair Per-Tenant Cache Acme hit rate: `10/10` (100%)

## Tenant Isolation Security Matrix

- `cross_schema_read`: blocked = `True`
- `information_schema_probe`: blocked = `True`
- `external_read_csv`: blocked = `True`
- `invalid_bearer_token`: blocked = `True`
