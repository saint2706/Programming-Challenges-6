"""SQLite-backed atomic privacy budget ledger with basic and zCDP composition."""

from __future__ import annotations

import hashlib
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from dp_analytics.mechanisms import zcdp_to_approx_dp


class BudgetExhaustedError(RuntimeError):
    """Raised when a query would exceed the dataset's privacy budget."""


@dataclass(frozen=True)
class BudgetSnapshot:
    """Current privacy spend and remaining budget for a dataset."""

    dataset: str
    epsilon_cap: float
    delta_cap: float
    epsilon_spent: float
    delta_spent: float
    rho_spent: float
    accounting_mode: str
    query_count: int

    @property
    def epsilon_remaining(self) -> float:
        return max(0.0, self.epsilon_cap - self.epsilon_spent)

    @property
    def delta_remaining(self) -> float:
        return max(0.0, self.delta_cap - self.delta_spent)

    def to_dict(self) -> dict[str, float | str | int]:
        return {
            "dataset": self.dataset,
            "epsilon_cap": self.epsilon_cap,
            "delta_cap": self.delta_cap,
            "epsilon_spent": round(self.epsilon_spent, 8),
            "delta_spent": self.delta_spent,
            "rho_spent": round(self.rho_spent, 8),
            "epsilon_remaining": round(self.epsilon_remaining, 8),
            "delta_remaining": self.delta_remaining,
            "accounting_mode": self.accounting_mode,
            "query_count": self.query_count,
        }


class BudgetLedger:
    """Concurrent-safe SQLite privacy budget ledger using BEGIN IMMEDIATE."""

    def __init__(
        self,
        db_path: str | Path,
        default_epsilon_cap: float = 10.0,
        default_delta_cap: float = 1e-4,
        accounting_mode: Literal["basic", "zcdp"] = "zcdp",
    ) -> None:
        self.db_path = str(db_path)
        self.default_epsilon_cap = default_epsilon_cap
        self.default_delta_cap = default_delta_cap
        self.accounting_mode = accounting_mode
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS dataset_budgets (
                    dataset TEXT PRIMARY KEY,
                    epsilon_cap REAL NOT NULL,
                    delta_cap REAL NOT NULL,
                    accounting_mode TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS query_ledger (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dataset TEXT NOT NULL,
                    sql_hash TEXT NOT NULL,
                    sql_text TEXT NOT NULL,
                    mechanism TEXT NOT NULL,
                    epsilon REAL NOT NULL,
                    delta REAL NOT NULL,
                    rho REAL NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    def ensure_dataset(
        self,
        dataset: str,
        epsilon_cap: float | None = None,
        delta_cap: float | None = None,
        accounting_mode: Literal["basic", "zcdp"] | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO dataset_budgets
                        (dataset, epsilon_cap, delta_cap, accounting_mode)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        dataset,
                        epsilon_cap
                        if epsilon_cap is not None
                        else self.default_epsilon_cap,
                        delta_cap if delta_cap is not None else self.default_delta_cap,
                        accounting_mode or self.accounting_mode,
                    ),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def _compute_spent(
        self,
        conn: sqlite3.Connection,
        dataset: str,
        delta_cap: float,
        mode: str,
    ) -> tuple[float, float, float, int]:
        row = conn.execute(
            """
            SELECT
                COALESCE(SUM(epsilon), 0.0) AS sum_eps,
                COALESCE(SUM(delta), 0.0) AS sum_delta,
                COALESCE(SUM(rho), 0.0) AS sum_rho,
                COUNT(*) AS cnt
            FROM query_ledger
            WHERE dataset = ? AND status = 'committed'
            """,
            (dataset,),
        ).fetchone()
        sum_eps = float(row["sum_eps"])
        sum_delta = float(row["sum_delta"])
        sum_rho = float(row["sum_rho"])
        cnt = int(row["cnt"])
        if mode == "zcdp" and sum_rho > 0.0:
            # Pure/Laplace queries have rho=0 and compose linearly; Gaussian queries compose in rho
            pure_eps = float(
                conn.execute(
                    """
                    SELECT COALESCE(SUM(epsilon), 0.0) AS pure_eps
                    FROM query_ledger
                    WHERE dataset = ? AND status = 'committed' AND rho = 0.0
                    """,
                    (dataset,),
                ).fetchone()["pure_eps"]
            )
            # Reserve half of delta_cap for zCDP conversion if pure delta is also used
            target_delta = max(1e-12, delta_cap - sum_delta)
            eps_from_rho = zcdp_to_approx_dp(sum_rho, target_delta)
            total_eps = pure_eps + eps_from_rho
            total_delta = sum_delta + target_delta
            return total_eps, total_delta, sum_rho, cnt
        return sum_eps, sum_delta, sum_rho, cnt

    def status(self, dataset: str) -> BudgetSnapshot:
        self.ensure_dataset(dataset)
        with self._connect() as conn:
            cfg = conn.execute(
                "SELECT * FROM dataset_budgets WHERE dataset = ?", (dataset,)
            ).fetchone()
            eps_cap = float(cfg["epsilon_cap"])
            delta_cap = float(cfg["delta_cap"])
            mode = str(cfg["accounting_mode"])
            eps_spent, delta_spent, rho_spent, cnt = self._compute_spent(
                conn, dataset, delta_cap, mode
            )
            return BudgetSnapshot(
                dataset=dataset,
                epsilon_cap=eps_cap,
                delta_cap=delta_cap,
                epsilon_spent=eps_spent,
                delta_spent=delta_spent,
                rho_spent=rho_spent,
                accounting_mode=mode,
                query_count=cnt,
            )

    def charge(
        self,
        dataset: str,
        sql_text: str,
        mechanism: str,
        epsilon: float,
        delta: float = 0.0,
        rho: float = 0.0,
    ) -> BudgetSnapshot:
        """Atomically verify remaining budget and record the query charge."""
        if epsilon < 0 or delta < 0 or rho < 0:
            raise ValueError("Budget charges must be non-negative")
        self.ensure_dataset(dataset)
        sql_hash = hashlib.sha256(sql_text.encode("utf-8")).hexdigest()[:16]
        now = datetime.now(UTC).isoformat()

        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cfg = conn.execute(
                    "SELECT * FROM dataset_budgets WHERE dataset = ?", (dataset,)
                ).fetchone()
                eps_cap = float(cfg["epsilon_cap"])
                delta_cap = float(cfg["delta_cap"])
                mode = str(cfg["accounting_mode"])

                row = conn.execute(
                    """
                    SELECT
                        COALESCE(SUM(epsilon), 0.0) AS sum_eps,
                        COALESCE(SUM(delta), 0.0) AS sum_delta,
                        COALESCE(SUM(rho), 0.0) AS sum_rho,
                        COALESCE(SUM(CASE WHEN rho = 0.0 THEN epsilon ELSE 0.0 END), 0.0)
                            AS pure_eps,
                        COUNT(*) AS cnt
                    FROM query_ledger
                    WHERE dataset = ? AND status = 'committed'
                    """,
                    (dataset,),
                ).fetchone()

                new_sum_delta = float(row["sum_delta"]) + delta
                new_sum_rho = float(row["sum_rho"]) + rho
                new_pure_eps = float(row["pure_eps"]) + (epsilon if rho == 0.0 else 0.0)

                if mode == "zcdp" and new_sum_rho > 0.0:
                    # Need delta headroom for zCDP conversion
                    if new_sum_delta >= delta_cap:
                        raise BudgetExhaustedError(
                            f"Delta budget exhausted for {dataset}: "
                            f"{new_sum_delta:.2e} >= {delta_cap:.2e}"
                        )
                    target_delta = delta_cap - new_sum_delta
                    projected_eps = new_pure_eps + zcdp_to_approx_dp(
                        new_sum_rho, target_delta
                    )
                    projected_delta = delta_cap
                else:
                    projected_eps = float(row["sum_eps"]) + epsilon
                    projected_delta = new_sum_delta

                if projected_eps > eps_cap + 1e-12:
                    raise BudgetExhaustedError(
                        f"Epsilon budget exhausted for {dataset}: "
                        f"projected {projected_eps:.4f} > cap {eps_cap:.4f}"
                    )
                if projected_delta > delta_cap + 1e-15:
                    raise BudgetExhaustedError(
                        f"Delta budget exhausted for {dataset}: "
                        f"projected {projected_delta:.2e} > cap {delta_cap:.2e}"
                    )

                conn.execute(
                    """
                    INSERT INTO query_ledger
                        (dataset, sql_hash, sql_text, mechanism, epsilon, delta, rho, status,
                         created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, 'committed', ?)
                    """,
                    (dataset, sql_hash, sql_text, mechanism, epsilon, delta, rho, now),
                )
                conn.execute("COMMIT")
                return BudgetSnapshot(
                    dataset=dataset,
                    epsilon_cap=eps_cap,
                    delta_cap=delta_cap,
                    epsilon_spent=projected_eps,
                    delta_spent=projected_delta,
                    rho_spent=new_sum_rho,
                    accounting_mode=mode,
                    query_count=int(row["cnt"]) + 1,
                )
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def history(self, dataset: str | None = None, limit: int = 50) -> list[dict]:
        with self._connect() as conn:
            if dataset:
                rows = conn.execute(
                    """
                    SELECT id, dataset, sql_hash, sql_text, mechanism, epsilon, delta, rho,
                           status, created_at
                    FROM query_ledger
                    WHERE dataset = ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (dataset, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, dataset, sql_hash, sql_text, mechanism, epsilon, delta, rho,
                           status, created_at
                    FROM query_ledger
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]
