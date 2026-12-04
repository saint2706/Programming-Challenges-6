# Feature Store for Analytics Metrics — Evaluation

Seeded `6042` order log rows and `16200` event log rows across 90 days with 8 registered metric versions.

## Snapshot Materialization & Parity

- Live compute latency: `83.457 ms` vs Parquet snapshot read: `105.894 ms`
- Max numeric parity diff: `0.00e+00`
- Immutable version overwrite blocked: `True`

## Time-Travel Diffs (Jan 1–30 evaluated at Day 30 vs Day 45)

| Metric                  | Late Arrivals | Revisions | Changed Points | Max Abs Drift |
| ----------------------- | ------------- | --------- | -------------- | ------------- |
| `net_revenue_7d` v2     | 68            | 67        | 57             | 2637.63       |
| `active_accounts_7d` v2 | 122           | 0         | 5              | 14.0          |

## Version Diffs on Frozen Knowledge State (Day 45)

| Metric               | Mean Delta (v2 - v1) | Max Abs Delta |
| -------------------- | -------------------- | ------------- |
| `net_revenue_7d`     | -1111.637283         | 5484.68       |
| `active_accounts_7d` | -98.804348           | 125.0         |
| `daily_aov`          | -9.679792            | 20.445453     |
