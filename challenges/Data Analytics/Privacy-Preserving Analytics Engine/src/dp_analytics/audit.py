"""Privacy attack audits (differencing, partition leak, empirical DP) and benchmarks."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
from scipy import stats

from dp_analytics.mechanisms import (
    cross_check_opendp,
    default_rng,
    laplace_noise,
    zcdp_to_approx_dp,
)
from dp_analytics.rewriter import SQLDPRewriter
from dp_analytics.schema import ColumnBounds, PrivacyCatalog, TableSpec


@dataclass(frozen=True)
class EmpiricalAuditResult:
    """Result of an empirical DP distinguishing audit on neighboring datasets."""

    mechanism: str
    claimed_epsilon: float
    empirical_epsilon_lb: float
    trials: int
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "mechanism": self.mechanism,
            "claimed_epsilon": self.claimed_epsilon,
            "empirical_epsilon_lb": round(self.empirical_epsilon_lb, 4),
            "trials": self.trials,
            "passed": self.passed,
        }


def run_differencing_attack(
    db_path: str | Path,
    catalog: PrivacyCatalog,
    target_customer_id: int = 1,
    epsilon: float = 1.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Demonstrate exact user-spend recovery on raw SQL vs DP protection."""
    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        conn.execute("SET enable_external_access = false")
        true_target_sum = float(
            conn.execute(
                "SELECT COALESCE(SUM(amount), 0.0) FROM orders WHERE customer_id = ?",
                [target_customer_id],
            ).fetchone()[0]
        )
        raw_all = float(conn.execute("SELECT SUM(amount) FROM orders").fetchone()[0])
        raw_excl = float(
            conn.execute(
                "SELECT SUM(amount) FROM orders WHERE customer_id != ?",
                [target_customer_id],
            ).fetchone()[0]
        )
    finally:
        conn.close()

    raw_recovered = raw_all - raw_excl
    raw_error = abs(raw_recovered - true_target_sum)

    rewriter = SQLDPRewriter(db_path, catalog, rng=default_rng(seed))
    dp_all = rewriter.execute(
        "SELECT SUM(amount) AS total FROM orders", epsilon=epsilon / 2.0
    )
    dp_excl = rewriter.execute(
        f"SELECT SUM(amount) AS total FROM orders WHERE customer_id != {target_customer_id}",
        epsilon=epsilon / 2.0,
    )
    dp_recovered = dp_all.rows[0]["total"] - dp_excl.rows[0]["total"]
    dp_error = abs(dp_recovered - true_target_sum)

    return {
        "target_customer_id": target_customer_id,
        "true_target_sum": round(true_target_sum, 4),
        "raw_recovered": round(raw_recovered, 4),
        "raw_error": round(raw_error, 6),
        "dp_recovered": round(dp_recovered, 4),
        "dp_error": round(dp_error, 4),
        "epsilon": epsilon,
    }


def run_partition_leak_audit(
    db_path: str | Path,
    catalog: PrivacyCatalog,
    singleton_region: str = "VIP_SINGLETON",
    epsilon: float = 1.0,
    delta: float = 1e-4,
    trials: int = 100,
    seed: int = 7,
) -> dict[str, Any]:
    """Verify open-domain GROUP BY stability thresholding suppresses a singleton partition."""
    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        conn.execute("SET enable_external_access = false")
        raw_rows = conn.execute(
            "SELECT region, COUNT(*) AS cnt FROM orders GROUP BY region"
        ).fetchall()
    finally:
        conn.close()
    raw_leaked = any(r[0] == singleton_region for r in raw_rows)

    # Create an open-domain copy of the table spec (no public_domains on region)
    base_spec = catalog.get("orders")
    assert base_spec is not None
    open_spec = TableSpec(
        name=base_spec.name,
        privacy_unit=base_spec.privacy_unit,
        max_contributions=base_spec.max_contributions,
        max_partitions=base_spec.max_partitions,
        columns=base_spec.columns,
        groupable_columns={"region", "category"},
        public_domains={},
    )
    open_cat = PrivacyCatalog()
    open_cat.register(open_spec)

    rng = default_rng(seed)
    dp_leaks = 0
    tau_seen = 0.0
    with SQLDPRewriter(db_path, open_cat, rng=rng) as rewriter:
        for _ in range(trials):
            res = rewriter.execute(
                "SELECT region, COUNT(*) AS cnt FROM orders GROUP BY region",
                epsilon=epsilon,
                delta=delta,
                mechanism="laplace",
            )
            tau_seen = res.stability_threshold_tau or 0.0
            if any(r["region"] == singleton_region for r in res.rows):
                dp_leaks += 1

    return {
        "singleton_region": singleton_region,
        "raw_sql_leaked": raw_leaked,
        "dp_trials": trials,
        "dp_leaks": dp_leaks,
        "dp_leak_rate": dp_leaks / trials,
        "stability_threshold_tau": tau_seen,
    }


def _clopper_pearson_lb(k: int, n: int, alpha: float = 0.01) -> float:
    if k <= 0:
        return 0.0
    return float(stats.beta.ppf(alpha, k, n - k + 1))


def run_empirical_dp_audit(
    tmp_dir: Path,
    claimed_epsilon: float = 1.0,
    trials: int = 2000,
    seed: int = 123,
    broken_half_sensitivity: bool = False,
) -> EmpiricalAuditResult:
    """Empirical distinguishing audit on neighboring 1-user-difference databases."""
    d0 = tmp_dir / "audit_d0.duckdb"
    d1 = tmp_dir / "audit_d1.duckdb"
    for p, n_rows in ((d0, 10), (d1, 11)):
        if p.exists():
            p.unlink()
        conn = duckdb.connect(str(p))
        try:
            conn.execute("CREATE TABLE items (user_id INT, val DOUBLE)")
            for uid in range(1, n_rows + 1):
                conn.execute("INSERT INTO items VALUES (?, ?)", [uid, 100.0])
        finally:
            conn.close()

    cat = PrivacyCatalog()
    cat.register(
        TableSpec(
            name="items",
            privacy_unit="user_id",
            max_contributions=1,
            columns={"val": ColumnBounds(0.0, 100.0)},
        )
    )

    rng = default_rng(seed)
    sql = "SELECT COUNT(*) AS c FROM items"
    if not broken_half_sensitivity:
        with (
            SQLDPRewriter(d0, cat, rng=rng) as r0,
            SQLDPRewriter(d1, cat, rng=rng) as r1,
        ):
            s0 = np.array(
                [
                    r0.execute(sql, epsilon=claimed_epsilon).rows[0]["c"]
                    for _ in range(trials)
                ]
            )
            s1 = np.array(
                [
                    r1.execute(sql, epsilon=claimed_epsilon).rows[0]["c"]
                    for _ in range(trials)
                ]
            )
    else:
        # Deliberately broken mechanism: uses half sensitivity (2x too little noise)
        scale = 0.5 / claimed_epsilon
        s0 = np.array([10.0 + laplace_noise(scale, rng) for _ in range(trials)])
        s1 = np.array([11.0 + laplace_noise(scale, rng) for _ in range(trials)])

    # Threshold at midpoint 10.5 to distinguish D0 (true=10) from D1 (true=11)
    p1_hits = int(np.sum(s1 >= 10.5))
    p0_hits = int(np.sum(s0 >= 10.5))
    # Lower bound on P(S(D1) >= 10.5) and upper bound on P(S(D0) >= 10.5)
    p1_lb = _clopper_pearson_lb(p1_hits, trials, alpha=0.005)
    p0_ub = 1.0 - _clopper_pearson_lb(trials - p0_hits, trials, alpha=0.005)
    emp_eps = math.log(max(p1_lb, 1e-12) / max(p0_ub, 1e-12))
    emp_eps = max(0.0, emp_eps)

    label = "broken_half_sensitivity" if broken_half_sensitivity else "laplace"
    return EmpiricalAuditResult(
        mechanism=label,
        claimed_epsilon=claimed_epsilon,
        empirical_epsilon_lb=emp_eps,
        trials=trials,
        passed=emp_eps <= claimed_epsilon + 1e-6,
    )


def run_utility_and_composition_benchmarks(
    db_path: str | Path,
    catalog: PrivacyCatalog,
    seed: int = 99,
) -> dict[str, Any]:
    """Measure utility across epsilon values and Basic vs zCDP composition savings."""
    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        conn.execute("SET enable_external_access = false")
        # Ground truth using exact same deterministic hash ordering as rewriter.py
        true_sum = float(
            conn.execute(
                """
                WITH _b AS (
                    SELECT LEAST(GREATEST(CAST("amount" AS DOUBLE), 0.0), 500.0) AS amt
                    FROM "orders"
                    QUALIFY row_number() OVER (
                        PARTITION BY "customer_id" ORDER BY hash("amount", "customer_id")
                    ) <= 3
                )
                SELECT COALESCE(SUM(amt), 0.0) FROM _b
                """
            ).fetchone()[0]
        )
        true_unbounded_sum = float(
            conn.execute(
                'SELECT COALESCE(SUM("amount"), 0.0) FROM "orders"'
            ).fetchone()[0]
        )
    finally:
        conn.close()

    rng = default_rng(seed)
    utility_curve: list[dict[str, Any]] = []
    with SQLDPRewriter(db_path, catalog, rng=rng) as rewriter:
        for eps in (0.1, 0.5, 1.0, 2.0, 5.0):
            errs = []
            for _ in range(30):
                res = rewriter.execute(
                    "SELECT SUM(amount) AS s FROM orders",
                    epsilon=eps,
                    mechanism="laplace",
                )
                errs.append(abs(res.rows[0]["s"] - true_sum) / max(1.0, true_sum))
            utility_curve.append(
                {
                    "epsilon": eps,
                    "median_rel_error": round(float(np.median(errs)), 5),
                    "p90_rel_error": round(float(np.percentile(errs, 90)), 5),
                }
            )

    # Composition: T queries each with per-query epsilon_0 = 0.2, delta = 1e-5
    # Under Gaussian calibrated to per-query (eps_0, delta_0=1e-5): rho_0 = rho_for_approx_dp(0.2, 1e-5)
    # Wait: compare Basic (T * eps_0) vs zCDP (T * rho_0 converted at delta=1e-5)
    per_q_eps = 0.2
    delta = 1e-5
    # Per-query zCDP rho matching Gaussian at eps=0.2, delta=1e-5
    c = math.sqrt(math.log(1.0 / delta))
    per_q_rho = (-c + math.sqrt(c * c + per_q_eps)) ** 2
    composition_curve: list[dict[str, Any]] = []
    for t_queries in (1, 5, 10, 25, 50):
        basic_eps = round(t_queries * per_q_eps, 4)
        zcdp_eps = round(zcdp_to_approx_dp(t_queries * per_q_rho, delta), 4)
        composition_curve.append(
            {
                "queries": t_queries,
                "basic_epsilon": basic_eps,
                "zcdp_epsilon": zcdp_eps,
                "savings_pct": round(100.0 * (1.0 - zcdp_eps / basic_eps), 2)
                if basic_eps
                else 0.0,
            }
        )

    opendp_check = cross_check_opendp(seed=seed).to_dict()
    return {
        "true_bounded_sum": round(true_sum, 2),
        "true_unbounded_sum": round(true_unbounded_sum, 2),
        "bounding_bias_pct": round(
            100.0 * abs(true_unbounded_sum - true_sum) / max(1.0, true_unbounded_sum), 2
        ),
        "utility_curve": utility_curve,
        "composition_curve": composition_curve,
        "opendp_crosscheck": opendp_check,
    }
