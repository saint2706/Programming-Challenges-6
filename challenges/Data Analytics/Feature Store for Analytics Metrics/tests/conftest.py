"""Shared pytest fixtures for Feature Store for Analytics Metrics."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest
from metric_store.paths import project_root
from metric_store.specs import load_specs_from_file
from metric_store.store import MetricStore


@pytest.fixture
def store(tmp_path: Path) -> MetricStore:
    st = MetricStore(tmp_path / "ms_test.duckdb", tmp_path / "snapshots")
    for spec in load_specs_from_file(
        project_root() / "specs" / "analytics_metrics.yaml"
    ):
        st.register_spec(spec)

    # Day 1..3 orders:
    # ord_1: Day 1 event, ingested Day 1 ($100) -> restated Day 10 ($60 due to $40 refund)
    # ord_2: Day 2 event, ingested Day 2 ($200) -> deleted/tombstoned Day 12
    # ord_3: Day 2 event, late-arriving on Day 8 ($50)
    # ord_4: Day 5 event, ingested Day 5 ($300) (future relative to Day 2!)
    st.ingest_orders(
        [
            (
                "ord_1",
                "acc_1",
                "North",
                "pro",
                "completed",
                100.0,
                0.0,
                100.0,
                datetime(2026, 1, 1, 10, 0),
                datetime(2026, 1, 1, 10, 5),
                False,
            ),
            (
                "ord_2",
                "acc_2",
                "North",
                "pro",
                "completed",
                200.0,
                0.0,
                200.0,
                datetime(2026, 1, 2, 10, 0),
                datetime(2026, 1, 2, 10, 5),
                False,
            ),
            (
                "ord_3",
                "acc_3",
                "North",
                "free",
                "completed",
                50.0,
                0.0,
                50.0,
                datetime(2026, 1, 2, 14, 0),
                datetime(2026, 1, 8, 9, 0),
                False,
            ),
            (
                "ord_1",
                "acc_1",
                "North",
                "pro",
                "completed",
                100.0,
                40.0,
                60.0,
                datetime(2026, 1, 1, 10, 0),
                datetime(2026, 1, 10, 12, 0),
                False,
            ),
            (
                "ord_2",
                "acc_2",
                "North",
                "pro",
                "cancelled",
                200.0,
                200.0,
                0.0,
                datetime(2026, 1, 2, 10, 0),
                datetime(2026, 1, 12, 12, 0),
                True,
            ),
            (
                "ord_4",
                "acc_4",
                "South",
                "enterprise",
                "completed",
                300.0,
                0.0,
                300.0,
                datetime(2026, 1, 5, 10, 0),
                datetime(2026, 1, 5, 10, 5),
                False,
            ),
        ]
    )

    st.ingest_events(
        [
            (
                "ev_1",
                "acc_1",
                "North",
                "pro",
                "pageview",
                False,
                "s1",
                datetime(2026, 1, 1, 9, 0),
                datetime(2026, 1, 1, 9, 1),
                False,
            ),
            (
                "ev_2",
                "acc_2",
                "North",
                "pro",
                "checkout",
                True,
                "s2",
                datetime(2026, 1, 2, 9, 0),
                datetime(2026, 1, 2, 9, 1),
                False,
            ),
            (
                "ev_3",
                "acc_3",
                "North",
                "free",
                "api_call",
                True,
                "s3",
                datetime(2026, 1, 2, 11, 0),
                datetime(2026, 1, 7, 9, 0),
                False,
            ),
        ]
    )
    return st
