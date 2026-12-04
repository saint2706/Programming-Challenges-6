# Feature Store for Analytics Metrics

**Category:** Data Analytics
**Difficulty:** X

**Status:** Implemented (Python)

A bi-temporal feature store for versioned, time-travel-queryable analytics metrics over DuckDB and immutable Parquet snapshots. Unlike Practical ML #16 (online/offline ML feature serving consistency), this store models **two time axes** — `event_time` (when a fact occurred) and `ingested_at` (when the store learned about it, including late arrivals, refunds, and restatements) — alongside immutable SHA-256-hashed metric versions.

## Run it

```bash
uv run --locked pytest -q
uv run metric-store demo
uv run metric-store query net_revenue_7d --version 2 --start 2026-01-01 --end 2026-02-15 --as-of 2026-02-15T00:00:00
uv run metric-store diff-time net_revenue_7d --version 2 --start 2026-01-01 --end 2026-01-30 --as-of-a 2026-01-31T00:00:00 --as-of-b 2026-02-15T00:00:00
uv run metric-store diff-versions net_revenue_7d --version-a 1 --version-b 2 --start 2026-01-01 --end 2026-02-15 --as-of 2026-02-15T00:00:00
uv run metric-store serve
```

## How it works

**Declarative immutable specs** (`specs.py`). Metrics are defined in YAML or TOML (`specs/analytics_metrics.yaml`) with strict identifier and operator allowlists (`=`, `!=`, `<`, `<=`, `>`, `>=`, `in`, `not_in`). Each `(name, version)` is hashed with SHA-256 (`definition_hash`); re-registering an identical definition is idempotent, while mutating a published version raises `ImmutableVersionError`.

**Bi-temporal point-in-time resolution** (`bitemporal.py`). Raw `orders` and `events` tables are append-only logs carrying `(record_id, ..., event_time, ingested_at, is_deleted)`. A query for `as_of` first reconstructs the latest non-deleted state of each `record_id` with `ingested_at <= as_of` via `QUALIFY row_number() ... = 1`, then aggregates rolling `window_days` windows over `event_time` — preventing both future event-time leakage and future ingestion-time leakage.

**Materialized Parquet snapshots and diff attribution** (`store.py`, `bitemporal.py`). `materialize()` writes an immutable Parquet file inside `snapshots/` and records lineage (`definition_hash`, `as_of_time`, `source_max_ingested_at`). `diff_time()` compares two `as_of` timestamps and attributes restatement drift to late-arriving `record_id`s versus revised existing `record_id`s. `diff_versions()` evaluates v1 and v2 on the exact same frozen `as_of` state to separate definition drift from data arrival drift.

## Results

`uv run metric-store demo` seeds 6,042 order log rows and 16,200 event log rows across 90 days (with 1–7 day mobile event lag, 5–14 day delayed refunds, and a Day-40 billing correction batch) and writes `results/evaluation.md` and `results/evaluation.json`:

| Check                                                       | Measured Result                                                              |
| ----------------------------------------------------------- | ---------------------------------------------------------------------------- |
| Snapshot vs live numeric parity (`net_revenue_7d` v2)       | Max diff `0.00e+00` (`83.457 ms` live vs `105.894 ms` snapshot)              |
| Immutable version overwrite check                           | Blocked (`ImmutableVersionError` raised)                                     |
| Time-travel diff `net_revenue_7d` v2 (Day 30 vs Day 45)     | `68` late arrivals, `67` revisions, `57` changed points, max drift `2637.63` |
| Time-travel diff `active_accounts_7d` v2 (Day 30 vs Day 45) | `122` late arrivals, `0` revisions, `5` changed points, max drift `14.0`     |
| Version diff `net_revenue_7d` v1 vs v2 (frozen Day 45)      | Mean delta `-1111.637283`, max abs delta `5484.68`                           |
| Version diff `active_accounts_7d` v1 vs v2 (frozen Day 45)  | Mean delta `-98.804348`, max abs delta `125.0`                               |
| Version diff `daily_aov` v1 vs v2 (frozen Day 45)           | Mean delta `-9.679792`, max abs delta `20.445453`                            |

## Security

- Spec filters validate column names against `SOURCE_COLUMNS` and operators against `_ALLOWED_OPS`, binding all filter values as parameterized DuckDB query arguments.
- Snapshot paths are canonicalized and checked with `safe_snapshot_path` to prevent directory traversal.
- Read-only queries set `enable_external_access = false`; the FastAPI explorer enforces `TrustedHostMiddleware` (HTTP 400 on untrusted `Host`) and renders all UI elements with `textContent` and SVG DOM APIs.

## Limits

- Metric specs target single-source (`orders` or `events`) rolling window aggregations rather than arbitrary multi-table joins.
- Snapshot materialization writes one Parquet file per `(metric, version, date_range, as_of)` request without incremental partition compaction.

## Where this is actually used

Bi-temporal metric and feature stores (such as Feast point-in-time joins, Tecton, and dbt Semantic Layer / MetricFlow with snapshot backfills) solve the two-clock problem in finance, growth, and experimentation analytics: reproducing exact historical KPIs for audits while cleanly separating late-data restatements from metric-definition changes.

## Files

- `src/metric_store/specs.py`: YAML/TOML spec loader, strict validation, SHA-256 hashing, `ImmutableVersionError`
- `src/metric_store/bitemporal.py`: bi-temporal DuckDB queries, time-travel diff attribution, safe snapshot paths
- `src/metric_store/store.py`: `MetricStore` registry, ingestion, materialization, queries, diffs
- `src/metric_store/server.py`, `static/index.html`, `cli.py`, `demo.py`: API, SVG explorer UI, CLI, demo
- `specs/analytics_metrics.yaml`: 4 metrics across v1 and v2 revisions (8 total specs)
- `results/evaluation.{md,json}`: measured parity, time-travel, and version-diff results
