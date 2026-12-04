"""Deterministic e-commerce demo dataset, audit runner, and evaluation report writer."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import duckdb
import numpy as np

from dp_analytics.accounting import BudgetLedger
from dp_analytics.audit import (
    run_differencing_attack,
    run_empirical_dp_audit,
    run_partition_leak_audit,
    run_utility_and_composition_benchmarks,
)
from dp_analytics.paths import project_root
from dp_analytics.schema import ColumnBounds, PrivacyCatalog, TableSpec


def default_demo_catalog() -> PrivacyCatalog:
    """Return the privacy catalog for the synthetic e-commerce orders dataset."""
    cat = PrivacyCatalog()
    cat.register(
        TableSpec(
            name="orders",
            privacy_unit="customer_id",
            max_contributions=3,
            max_partitions=2,
            columns={
                "order_id": ColumnBounds(1.0, 100000.0),
                "amount": ColumnBounds(0.0, 500.0),
                "items": ColumnBounds(1.0, 20.0),
            },
            groupable_columns={"region", "category"},
            public_domains={
                "region": ["North", "South", "East", "West", "Central"],
                "category": ["Electronics", "Home", "Apparel", "Books"],
            },
        )
    )
    return cat


def build_demo_dataset(db_path: Path, seed: int = 42) -> Path:
    """Create a deterministic 10,000-customer / 50,000-order DuckDB database."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    rng = np.random.default_rng(seed)
    n_orders = 50_000
    n_customers = 10_000

    # Customer 1 is a heavy whale (300 orders) to test contribution bounding; others get Zipf-like
    customer_ids = rng.integers(2, n_customers + 1, size=n_orders)
    customer_ids[:300] = 1

    regions = np.array(["North", "South", "East", "West", "Central"])
    categories = np.array(["Electronics", "Home", "Apparel", "Books"])

    reg_col = rng.choice(
        regions, size=n_orders, p=[0.30, 0.25, 0.20, 0.15, 0.10]
    ).tolist()
    cat_col = rng.choice(categories, size=n_orders, p=[0.35, 0.25, 0.25, 0.15]).tolist()

    # Heavy-tailed spend with outliers up to $2,500 (clamped to [0, 500] by spec)
    amounts = np.round(rng.lognormal(mean=4.0, sigma=0.9, size=n_orders), 2)
    items = rng.integers(1, 10, size=n_orders).astype(int)

    # Plant a singleton VIP region on customer_id = 99999 so open-domain GROUP BY must suppress it
    order_ids = list(range(1, n_orders + 2))
    cust_list = customer_ids.tolist() + [99_999]
    reg_col.append("VIP_SINGLETON")
    cat_col.append("Electronics")
    amt_list = amounts.tolist() + [499.0]
    item_list = items.tolist() + [2]

    import csv
    import tempfile

    conn = duckdb.connect(str(db_path))
    try:
        conn.execute(
            """
            CREATE TABLE orders (
                order_id INTEGER,
                customer_id INTEGER,
                region VARCHAR,
                category VARCHAR,
                amount DOUBLE,
                items INTEGER
            )
            """
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "orders.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerows(
                    zip(
                        order_ids,
                        cust_list,
                        reg_col,
                        cat_col,
                        amt_list,
                        item_list,
                        strict=True,
                    )
                )
            escaped = str(csv_path).replace("'", "''")
            conn.execute(
                f"INSERT INTO orders SELECT * FROM read_csv('{escaped}', header=false, "
                f"columns={{'order_id':'INTEGER','customer_id':'INTEGER','region':'VARCHAR',"
                f"'category':'VARCHAR','amount':'DOUBLE','items':'INTEGER'}})"
            )
    finally:
        conn.close()
    return db_path


def run_demo(root: Path | None = None) -> dict[str, Any]:
    """Build demo data, run all privacy audits & benchmarks, write results/evaluation.{json,md}."""
    base = root or project_root()
    data_dir = base / "data"
    results_dir = base / "results"
    data_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    db_path = data_dir / "demo.duckdb"
    spec_path = data_dir / "catalog.json"
    ledger_path = data_dir / "ledger.sqlite"

    catalog = default_demo_catalog()
    spec_path.write_text(catalog.to_json(), encoding="utf-8")
    build_demo_dataset(db_path)
    if ledger_path.exists():
        ledger_path.unlink()
    BudgetLedger(ledger_path)

    diff_attack = run_differencing_attack(
        db_path, catalog, target_customer_id=1, epsilon=1.0
    )
    part_leak = run_partition_leak_audit(db_path, catalog, trials=100)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        emp_pass = run_empirical_dp_audit(
            tmp_path, claimed_epsilon=1.0, trials=2000, broken_half_sensitivity=False
        )
        emp_broken = run_empirical_dp_audit(
            tmp_path, claimed_epsilon=1.0, trials=2000, broken_half_sensitivity=True
        )
    benchmarks = run_utility_and_composition_benchmarks(db_path, catalog)

    report: dict[str, Any] = {
        "dataset": {
            "orders": 50_001,
            "customers": 10_001,
            "max_contributions": 3,
            "max_partitions": 2,
            "amount_bounds": [0.0, 500.0],
        },
        "differencing_attack": diff_attack,
        "partition_leak_audit": part_leak,
        "empirical_dp_audit": {
            "valid_engine": emp_pass.to_dict(),
            "broken_half_sensitivity": emp_broken.to_dict(),
        },
        "benchmarks": benchmarks,
    }

    (results_dir / "evaluation.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )

    odp = benchmarks["opendp_crosscheck"]
    md_lines = [
        "# Privacy-Preserving Analytics Engine — Evaluation",
        "",
        "## Differencing Attack (Target Customer #1, 300 orders)",
        "",
        f"- True bounded customer spend: `{diff_attack['true_target_sum']}`",
        f"- Raw SQL differencing error: `{diff_attack['raw_error']}` (exact recovery)",
        f"- DP engine (eps={diff_attack['epsilon']}) error: `{diff_attack['dp_error']}`",
        "",
        "## Open-Domain Partition Leak Audit (`VIP_SINGLETON`, n=1)",
        "",
        f"- Raw SQL leaked singleton: `{part_leak['raw_sql_leaked']}`",
        f"- DP stability threshold tau: `{part_leak['stability_threshold_tau']:.4f}`",
        (
            f"- DP singleton leaks across {part_leak['dp_trials']} trials: "
            f"`{part_leak['dp_leaks']}` ({part_leak['dp_leak_rate']:.1%})"
        ),
        "",
        "## Empirical Distinguishing Audit (2,000 trials, claimed eps=1.0)",
        "",
        (
            f"- Valid DP engine: empirical eps LB = `{emp_pass.empirical_epsilon_lb:.4f}`, "
            f"passed = `{emp_pass.passed}`"
        ),
        (
            f"- Broken half-sensitivity engine: empirical eps LB = "
            f"`{emp_broken.empirical_epsilon_lb:.4f}`, passed = `{emp_broken.passed}`"
        ),
        "",
        "## OpenDP 0.16.0 Cross-Check",
        "",
        (
            f"- Laplace privacy map diff: `{odp['laplace_map_diff']:.2e}`, "
            f"KS p-value = `{odp['laplace_ks_pvalue']:.4f}`"
        ),
        (
            f"- Gaussian zCDP rho diff: `{odp['gaussian_map_diff']:.2e}`, "
            f"KS p-value = `{odp['gaussian_ks_pvalue']:.4f}`"
        ),
        "",
        "## Utility vs Epsilon (`SELECT SUM(amount) FROM orders`, 30 trials each)",
        "",
        "| Epsilon | Median Relative Error | P90 Relative Error |",
        "| ------- | --------------------- | ------------------ |",
    ]
    for row in benchmarks["utility_curve"]:
        md_lines.append(
            f"| {row['epsilon']} | {row['median_rel_error']:.5f} | {row['p90_rel_error']:.5f} |"
        )
    md_lines.extend(
        [
            "",
            "## Composition Accounting (per-query eps=0.2, delta=1e-5)",
            "",
            "| Queries | Basic Epsilon | zCDP Epsilon | Savings |",
            "| ------- | ------------- | ------------ | ------- |",
        ]
    )
    for row in benchmarks["composition_curve"]:
        md_lines.append(
            f"| {row['queries']} | {row['basic_epsilon']} | "
            f"{row['zcdp_epsilon']} | {row['savings_pct']}% |"
        )

    (results_dir / "evaluation.md").write_text(
        "\n".join(md_lines) + "\n", encoding="utf-8"
    )
    return report
