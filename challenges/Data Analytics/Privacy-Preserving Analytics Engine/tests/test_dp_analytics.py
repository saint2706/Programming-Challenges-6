"""Comprehensive tests for Privacy-Preserving Analytics Engine."""

from __future__ import annotations

import concurrent.futures
from pathlib import Path

import pytest
from dp_analytics.accounting import BudgetExhaustedError, BudgetLedger
from dp_analytics.audit import (
    run_differencing_attack,
    run_empirical_dp_audit,
    run_partition_leak_audit,
)
from dp_analytics.mechanisms import (
    cross_check_opendp,
    discrete_laplace_noise,
    gaussian_noise,
    laplace_noise,
    noise_confidence_interval,
    rho_for_approx_dp,
    stability_threshold,
    zcdp_rho,
    zcdp_to_approx_dp,
)
from dp_analytics.rewriter import SQLDPRewriter, SQLValidationError
from dp_analytics.schema import ColumnBounds, PrivacyCatalog
from dp_analytics.server import app
from fastapi.testclient import TestClient


def test_column_bounds_validation() -> None:
    b = ColumnBounds(0.0, 100.0)
    assert b.max_abs == 100.0
    assert ColumnBounds(-50.0, 10.0).max_abs == 50.0
    with pytest.raises(ValueError):
        ColumnBounds(10.0, 10.0)
    with pytest.raises(ValueError):
        ColumnBounds(10.0, 5.0)
    with pytest.raises(ValueError):
        ColumnBounds(float("nan"), 10.0)


def test_catalog_json_roundtrip(sample_catalog: PrivacyCatalog) -> None:
    raw = sample_catalog.to_json()
    loaded = PrivacyCatalog.from_json(raw)
    assert loaded.get("orders") is not None
    assert loaded.get("orders").max_contributions == 2
    assert loaded.get("orders").public_domains["region"] == ["North", "South", "East"]


def test_opendp_cross_check_matches_maps_and_distribution() -> None:
    res = cross_check_opendp(
        sensitivity=2.0, laplace_scale=2.0, gaussian_sigma=1.5, n_samples=4000
    )
    assert res.laplace_map_diff < 1e-12
    assert res.gaussian_map_diff < 1e-12
    assert res.laplace_ks_pvalue > 0.01
    assert res.gaussian_ks_pvalue > 0.01


def test_discrete_laplace_returns_integers() -> None:
    draws = [discrete_laplace_noise(3.0) for _ in range(200)]
    assert all(isinstance(x, int) for x in draws)
    assert any(x != 0 for x in draws)


def test_zcdp_roundtrip_conversion() -> None:
    rho = rho_for_approx_dp(1.5, 1e-5)
    eps_back = zcdp_to_approx_dp(rho, 1e-5)
    assert abs(eps_back - 1.5) < 1e-9
    assert zcdp_rho(2.0, 1.0) == pytest.approx(2.0)


def test_stability_threshold_and_ci() -> None:
    tau_lap = stability_threshold(2, 1.0, 1e-5, mechanism="laplace")
    tau_gauss = stability_threshold(2, 1.0, 1e-5, mechanism="gaussian")
    assert tau_lap > 2.0
    assert tau_gauss > 2.0
    assert noise_confidence_interval(1.0, "laplace") > 0
    assert noise_confidence_interval(1.0, "gaussian") > 0


@pytest.mark.parametrize(
    "bad_sql",
    [
        "SELECT * FROM orders",
        "DROP TABLE orders",
        "SELECT COUNT(*) FROM orders; SELECT 1",
        "SELECT MIN(amount) FROM orders",
        "SELECT MAX(amount) FROM orders",
        "SELECT MEDIAN(amount) FROM orders",
        "SELECT COUNT(DISTINCT customer_id) FROM orders",
        "SELECT COUNT(*) FROM read_csv('secret.csv')",
        "SELECT COUNT(*) FROM orders JOIN orders o2 ON orders.order_id = o2.order_id",
        "WITH c AS (SELECT * FROM orders) SELECT COUNT(*) FROM c",
        "SELECT region, COUNT(*) FROM orders GROUP BY region HAVING COUNT(*) > 5",
        "SELECT region, COUNT(*) FROM orders GROUP BY region ORDER BY COUNT(*) DESC",
        "SELECT COUNT(*) FROM nonexistent",
        "SELECT SUM(unknown_col) FROM orders",
        "SELECT amount, COUNT(*) FROM orders GROUP BY amount",
    ],
)
def test_ast_rejects_unsafe_or_unbounded_queries(
    rewriter: SQLDPRewriter, bad_sql: str
) -> None:
    with pytest.raises(SQLValidationError):
        rewriter.execute(bad_sql, epsilon=1.0)


def test_user_contribution_bounding_and_clamping(
    sample_db: Path, sample_catalog: PrivacyCatalog
) -> None:
    # Use huge epsilon so noise is negligible and we can verify deterministic bounding + clamping
    rw = SQLDPRewriter(sample_db, sample_catalog)
    res = rw.execute(
        "SELECT COUNT(*) AS cnt, SUM(amount) AS total FROM orders", epsilon=1e6
    )
    # 200 normal users (1 row each, amount=50) + 1 VIP (1 row, 90) + whale capped to 2 rows * 100 = 200
    # Total bounded rows = 203, total bounded clamped sum = 200*50 + 90 + 200 = 10,290
    assert res.rows[0]["cnt"] == pytest.approx(203.0, abs=1.0)
    assert res.rows[0]["total"] == pytest.approx(10290.0, abs=1.0)


def test_public_domain_group_by_includes_zero_bucket(rewriter: SQLDPRewriter) -> None:
    res = rewriter.execute(
        "SELECT region, COUNT(*) AS cnt FROM orders GROUP BY region",
        epsilon=1.0,
    )
    regions = {r["region"] for r in res.rows}
    assert regions == {"North", "South", "East"}
    assert res.suppressed_partitions == 0
    assert res.stability_threshold_tau is None


def test_open_domain_group_by_suppresses_singleton(
    sample_db: Path, sample_catalog: PrivacyCatalog
) -> None:
    rw = SQLDPRewriter(sample_db, sample_catalog)
    res = rw.execute(
        "SELECT category, COUNT(*) AS cnt FROM orders GROUP BY category",
        epsilon=1.0,
        delta=1e-5,
    )
    cats = {r["category"] for r in res.rows}
    assert "VIP_ONLY" not in cats
    assert res.suppressed_partitions >= 1
    assert res.stability_threshold_tau is not None


def test_avg_decomposition_and_clamping(rewriter: SQLDPRewriter) -> None:
    res = rewriter.execute(
        "SELECT AVG(amount) AS avg_amt FROM orders",
        epsilon=2.0,
        mechanism="gaussian",
    )
    val = res.rows[0]["avg_amt"]
    assert 0.0 <= val <= 100.0


def test_discrete_laplace_and_gaussian_execution(rewriter: SQLDPRewriter) -> None:
    r1 = rewriter.execute(
        "SELECT COUNT(*) AS c FROM orders", epsilon=1.0, mechanism="discrete_laplace"
    )
    r2 = rewriter.execute(
        "SELECT COUNT(*) AS c FROM orders", epsilon=1.0, mechanism="gaussian"
    )
    assert r1.rows[0]["c"] > 150
    assert r2.rows[0]["c"] > 150
    assert r2.rho_used > 0.0


def test_budget_ledger_basic_vs_zcdp_and_exhaustion(tmp_path: Path) -> None:
    basic = BudgetLedger(
        tmp_path / "basic.sqlite",
        default_epsilon_cap=2.0,
        accounting_mode="basic",
    )
    zcdp = BudgetLedger(
        tmp_path / "zcdp.sqlite",
        default_epsilon_cap=2.0,
        default_delta_cap=1e-4,
        accounting_mode="zcdp",
    )
    rho = rho_for_approx_dp(0.4, 1e-4)
    for _ in range(5):
        basic.charge("orders", "SELECT 1", "gaussian", epsilon=0.4, delta=0.0, rho=rho)
        zcdp.charge("orders", "SELECT 1", "gaussian", epsilon=0.4, delta=0.0, rho=rho)

    assert basic.status("orders").epsilon_spent == pytest.approx(2.0)
    assert zcdp.status("orders").epsilon_spent < 2.0

    with pytest.raises(BudgetExhaustedError):
        basic.charge("orders", "SELECT 1", "laplace", epsilon=0.1)


def test_budget_ledger_concurrent_no_overspend(tmp_path: Path) -> None:
    ledger = BudgetLedger(
        tmp_path / "race.sqlite",
        default_epsilon_cap=5.0,
        accounting_mode="basic",
    )

    def try_charge(_: int) -> bool:
        try:
            ledger.charge(
                "orders", "SELECT COUNT(*) FROM orders", "laplace", epsilon=1.0
            )
            return True
        except BudgetExhaustedError:
            return False

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(try_charge, range(12)))

    assert sum(outcomes) == 5
    assert ledger.status("orders").epsilon_spent == pytest.approx(5.0)
    assert ledger.status("orders").query_count == 5


def test_audits_differencing_partition_and_empirical(
    sample_db: Path, sample_catalog: PrivacyCatalog, tmp_path: Path
) -> None:
    diff = run_differencing_attack(
        sample_db, sample_catalog, target_customer_id=1, epsilon=1.0
    )
    assert diff["raw_error"] == 0.0
    assert diff["dp_error"] > 0.0

    part = run_partition_leak_audit(
        sample_db, sample_catalog, singleton_region="VIP_SINGLETON", trials=20
    )
    assert part["raw_sql_leaked"] is False or part["dp_leaks"] == 0

    emp_ok = run_empirical_dp_audit(tmp_path, claimed_epsilon=1.0, trials=1000)
    assert emp_ok.passed is True
    emp_bad = run_empirical_dp_audit(
        tmp_path, claimed_epsilon=1.0, trials=1000, broken_half_sensitivity=True
    )
    assert emp_bad.passed is False


def test_fastapi_endpoints_and_security(
    sample_db: Path,
    sample_catalog: PrivacyCatalog,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec_file = tmp_path / "catalog.json"
    spec_file.write_text(sample_catalog.to_json(), encoding="utf-8")
    ledger_file = tmp_path / "ledger.sqlite"

    monkeypatch.setenv("DP_ANALYTICS_DB", str(sample_db))
    monkeypatch.setenv("DP_ANALYTICS_SPEC", str(spec_file))
    monkeypatch.setenv("DP_ANALYTICS_LEDGER", str(ledger_file))

    client = TestClient(app, base_url="http://localhost")
    assert client.get("/").status_code == 200
    assert "orders" in client.get("/api/schema").json()["tables"]

    q_res = client.post(
        "/api/query",
        json={
            "sql": "SELECT region, COUNT(*) AS cnt FROM orders GROUP BY region",
            "epsilon": 1.0,
        },
    )
    assert q_res.status_code == 200
    assert len(q_res.json()["rows"]) == 3

    bad_res = client.post(
        "/api/query", json={"sql": "SELECT * FROM orders", "epsilon": 1.0}
    )
    assert bad_res.status_code == 400

    # DNS rebinding check
    evil = TestClient(app, base_url="http://evil.example.com")
    assert evil.get("/api/schema").status_code == 400
    assert len(client.get("/api/history").json()) == 1
    assert laplace_noise(1.0) != gaussian_noise(1.0)
