"""Shared pytest fixtures for DP Analytics tests."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest
from dp_analytics.accounting import BudgetLedger
from dp_analytics.mechanisms import default_rng
from dp_analytics.rewriter import SQLDPRewriter
from dp_analytics.schema import ColumnBounds, PrivacyCatalog, TableSpec


@pytest.fixture
def sample_catalog() -> PrivacyCatalog:
    cat = PrivacyCatalog()
    cat.register(
        TableSpec(
            name="orders",
            privacy_unit="customer_id",
            max_contributions=2,
            max_partitions=2,
            columns={
                "amount": ColumnBounds(0.0, 100.0),
                "items": ColumnBounds(1.0, 10.0),
            },
            groupable_columns={"region", "category"},
            public_domains={"region": ["North", "South", "East"]},
        )
    )
    return cat


@pytest.fixture
def sample_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "test.duckdb"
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
        rows = []
        oid = 1
        # Customer 1: whale with 50 rows of amount=500 (should be capped to 2 rows * 100 = 200)
        for _ in range(50):
            rows.append((oid, 1, "North", "Electronics", 500.0, 5))
            oid += 1
        # 200 normal customers in North/South
        for cid in range(2, 202):
            reg = "North" if cid % 2 == 0 else "South"
            rows.append((oid, cid, reg, "Home", 50.0, 2))
            oid += 1
        # 1 singleton in open-domain category "VIP_ONLY"
        rows.append((oid, 999, "North", "VIP_ONLY", 90.0, 1))
        conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?)", rows)
    finally:
        conn.close()
    return db_path


@pytest.fixture
def ledger(tmp_path: Path) -> BudgetLedger:
    return BudgetLedger(
        tmp_path / "ledger.sqlite", default_epsilon_cap=5.0, default_delta_cap=1e-4
    )


@pytest.fixture
def rewriter(
    sample_db: Path, sample_catalog: PrivacyCatalog, ledger: BudgetLedger
) -> SQLDPRewriter:
    return SQLDPRewriter(sample_db, sample_catalog, ledger=ledger, rng=default_rng(42))
