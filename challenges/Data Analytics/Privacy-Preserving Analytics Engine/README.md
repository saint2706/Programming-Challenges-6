# Privacy-Preserving Analytics Engine

**Category:** Data Analytics
**Difficulty:** X

**Status:** Implemented (Python)

A differential-privacy SQL query engine over DuckDB. It parses incoming `SELECT` queries with `sqlglot`, rejects unbounded or unsafe AST constructs, rewrites queries to enforce per-user contribution bounds and column clamping, calibrates Laplace, Discrete Laplace, or Gaussian (zCDP) noise, gates open-domain `GROUP BY` partitions with stability thresholding, tracks cumulative spend in an atomic SQLite ledger, and cross-checks its mechanisms against OpenDP 0.16.0.

## Run it

```bash
uv run --locked pytest -q
uv run dp-analytics demo
uv run dp-analytics query "SELECT region, COUNT(*) AS orders, SUM(amount) AS revenue FROM orders GROUP BY region" --epsilon 1.0
uv run dp-analytics budget orders
uv run dp-analytics serve
```

## How it works

**AST validation and user-level rewriting** (`rewriter.py`). Every query is parsed as a single DuckDB `SELECT` via `sqlglot`. CTEs, joins, subqueries, `SELECT *`, `HAVING`, `ORDER BY`, `COUNT(DISTINCT ...)`, unbounded aggregates (`MIN`, `MAX`, `MEDIAN`), and external table functions (`read_*`, `glob`, `duckdb_*`) are rejected. Accepted queries are rewritten into a CTE pipeline that caps each `privacy_unit` (`customer_id`) to at most `max_partitions` distinct groups via `DENSE_RANK()` and at most `max_contributions` rows total via `QUALIFY row_number() ... <= k`, then clamps `SUM`/`AVG` inputs to `[lower, upper]`. `AVG(col)` is decomposed into clamped `SUM` and `COUNT` with a 50/50 budget split and post-processed ratio clamping.

**Noise mechanisms and OpenDP cross-check** (`mechanisms.py`). Supports continuous Laplace, float-safe Discrete Laplace (exact two-sided geometric draws), and Gaussian noise calibrated via zero-concentrated DP ($\rho = \Delta_2^2 / 2\sigma^2$) converted to $(\varepsilon, \delta)$-DP. `cross_check_opendp` verifies exact privacy-map agreement and runs two-sample Kolmogorov-Smirnov tests against `opendp.m.make_laplace` and `opendp.m.make_gaussian`.

**Open-domain vs public-domain `GROUP BY`**. When all grouping columns declare `public_domains`, the output key space is enumerated directly and zero-filled without spending $\delta$ on partition selection. When any grouping column is open-domain, a noisy `COUNT(*)` gates release against the user-level stability threshold $\tau$ so singleton partitions cannot leak.

**Atomic privacy budget ledger** (`accounting.py`). SQLite with `BEGIN IMMEDIATE` transactions checks and deducts budget atomically before returning results, preventing concurrent race overspend. Supports linear `basic` composition and `zcdp` composition.

## Results

`uv run dp-analytics demo` builds a 50,001-order / 10,001-customer DuckDB dataset (`max_contributions = 3`, `max_partitions = 2`, `amount` clamped to `[0, 500]`, plus a 300-order whale customer and a planted `VIP_SINGLETON` region) and writes `results/evaluation.md` and `results/evaluation.json`:

| Check                                                          | Outcome                                                    | Notes                                                                                       |
| -------------------------------------------------------------- | ---------------------------------------------------------- | ------------------------------------------------------------------------------------------- |
| Differencing attack (Customer #1, 300 orders)                  | Raw error `0.0` vs DP error `20331.9572`                   | True bounded spend `23724.09`; DP at $\varepsilon = 1.0$                                    |
| Open-domain partition leak (`VIP_SINGLETON`, n=1)              | `0 / 100` DP leaks (`0.0%`)                                | Raw SQL leaked `True`; stability threshold $\tau = 30.6310$                                 |
| Empirical DP audit (2,000 trials, claimed $\varepsilon = 1.0$) | Valid: $\hat{\varepsilon}_{LB} = 0.7489$ (`passed = True`) | Broken half-sensitivity engine caught: $\hat{\varepsilon}_{LB} = 1.3804$ (`passed = False`) |
| OpenDP 0.16.0 Laplace cross-check                              | Map diff `0.00e+00`, KS p = `0.2595`                       | 5,000 samples                                                                               |
| OpenDP 0.16.0 Gaussian zCDP cross-check                        | Map diff `1.11e-16`, KS p = `0.1701`                       | 5,000 samples                                                                               |

Composition savings across $T$ queries (per-query $\varepsilon = 0.2$, $\delta = 10^{-5}$):

| Queries | Basic Epsilon | zCDP Epsilon | Savings |
| ------- | ------------- | ------------ | ------- |
| 1       | 0.2           | 0.2          | 0.0%    |
| 5       | 1.0           | 0.4496       | 55.04%  |
| 10      | 2.0           | 0.6383       | 68.08%  |
| 25      | 5.0           | 1.0172       | 79.66%  |
| 50      | 10.0          | 1.4512       | 85.49%  |

## Security

- DuckDB connections open `read_only=True` and immediately execute `SET enable_external_access = false`.
- The `sqlglot` AST allowlist blocks multi-statement SQL, DDL/DML, external readers, and undeclared columns.
- The FastAPI explorer enables `TrustedHostMiddleware` (blocking DNS rebinding with HTTP 400) and renders all table cells and SQL output via `textContent`.

## Limits

- Joins across multiple tables and `COUNT(DISTINCT ...)` are rejected rather than bounded via Lipschitz-extended sensitivities.
- Floating-point addition on `SUM` uses continuous Laplace/Gaussian; only `COUNT` uses integer Discrete Laplace.
- The FastAPI server shares one SQLite ledger file per deployment without multi-user authentication.

## Where this is actually used

Production SQL DP systems such as Tumult Analytics, OpenDP, Google's Privacy on Beam / ZetaSQL DP, and Chorus all rely on the same three building blocks: user-level contribution bounding before aggregation, clamping numeric values to declared bounds, and stability-based partition thresholding for open-domain `GROUP BY`.

## Files

- `src/dp_analytics/schema.py`: `ColumnBounds`, `TableSpec`, `PrivacyCatalog`
- `src/dp_analytics/mechanisms.py`: Laplace, Discrete Laplace, Gaussian, zCDP, stability threshold, OpenDP 0.16.0 cross-check
- `src/dp_analytics/accounting.py`: `BudgetLedger` with `BEGIN IMMEDIATE` atomic accounting
- `src/dp_analytics/rewriter.py`: `SQLDPRewriter` AST validator, CTE rewriter, and executor
- `src/dp_analytics/audit.py`: differencing, partition-leak, empirical DP, and utility benchmarks
- `src/dp_analytics/cli.py`, `server.py`, `static/index.html`, `demo.py`: CLI, FastAPI UI, and demo runner
- `results/evaluation.{md,json}`: measured audit and benchmark results
