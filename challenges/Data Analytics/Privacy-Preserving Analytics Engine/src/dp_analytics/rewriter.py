"""SQL AST validation, user-level contribution bounding, and DP query execution."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from typing import Any, Literal, Self

import duckdb
import numpy as np
import sqlglot
from sqlglot import exp

from dp_analytics.accounting import BudgetLedger, BudgetSnapshot
from dp_analytics.mechanisms import (
    default_rng,
    discrete_laplace_noise,
    gaussian_noise,
    laplace_noise,
    noise_confidence_interval,
    rho_for_approx_dp,
    sigma_for_zcdp,
    stability_threshold,
)
from dp_analytics.schema import PrivacyCatalog, TableSpec


class SQLValidationError(ValueError):
    """Raised when a SQL query violates security or differential-privacy AST rules."""


_FORBIDDEN_FUNCTIONS = {
    "read_csv",
    "read_csv_auto",
    "read_parquet",
    "read_json",
    "read_json_auto",
    "read_ndjson",
    "read_text",
    "read_blob",
    "glob",
    "iceberg_scan",
    "delta_scan",
    "sqlite_scan",
    "postgres_scan",
    "http_get",
    "duckdb_tables",
    "duckdb_columns",
    "duckdb_views",
    "duckdb_databases",
    "pragma_table_info",
    "current_setting",
}

_FORBIDDEN_AGGREGATES = {
    "MIN",
    "MAX",
    "MEDIAN",
    "QUANTILE",
    "QUANTILE_CONT",
    "STDDEV",
    "VARIANCE",
}


@dataclass(frozen=True)
class AggregatePlan:
    """Internal representation of a requested aggregate output column."""

    alias: str
    kind: Literal["count", "sum", "avg"]
    column: str | None
    lower: float | None = None
    upper: float | None = None


@dataclass
class DPQueryResult:
    """Result of executing a differentially private SQL query."""

    dataset: str
    original_sql: str
    rewritten_sql: str
    mechanism: str
    epsilon_requested: float
    delta_used: float
    rho_used: float
    columns: list[str]
    rows: list[dict[str, Any]]
    sensitivities: dict[str, float]
    noise_ci_95: dict[str, float]
    suppressed_partitions: int
    stability_threshold_tau: float | None
    budget_after: BudgetSnapshot | None = None
    raw_row_count_bounded: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "original_sql": self.original_sql,
            "rewritten_sql": self.rewritten_sql,
            "mechanism": self.mechanism,
            "epsilon_requested": self.epsilon_requested,
            "delta_used": self.delta_used,
            "rho_used": self.rho_used,
            "columns": self.columns,
            "rows": self.rows,
            "sensitivities": self.sensitivities,
            "noise_ci_95": self.noise_ci_95,
            "suppressed_partitions": self.suppressed_partitions,
            "stability_threshold_tau": self.stability_threshold_tau,
            "budget_after": self.budget_after.to_dict() if self.budget_after else None,
        }


def _quote_ident(name: str) -> str:
    escaped = name.replace('"', '""')
    return f'"{escaped}"'


def _open_readonly_duckdb(db_path: str | Path) -> duckdb.DuckDBPyConnection:
    conn = duckdb.connect(str(db_path), read_only=True)
    conn.execute("SET enable_external_access = false")
    return conn


class SQLDPRewriter:
    """Parses, validates, rewrites, and executes SQL queries with user-level DP."""

    def __init__(
        self,
        db_path: str | Path,
        catalog: PrivacyCatalog,
        ledger: BudgetLedger | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.db_path = str(db_path)
        self.catalog = catalog
        self.ledger = ledger
        self.rng = rng
        self._conn: duckdb.DuckDBPyConnection | None = None

    def __enter__(self) -> Self:
        self._conn = _open_readonly_duckdb(self.db_path)
        return self

    def __exit__(self, *_: object) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def _validate_ast(
        self, sql: str
    ) -> tuple[exp.Select, TableSpec, list[str], list[AggregatePlan]]:
        try:
            statements = sqlglot.parse(sql, read="duckdb")
        except sqlglot.errors.ParseError as exc:
            raise SQLValidationError(f"SQL parse error: {exc}") from exc

        if len(statements) != 1 or statements[0] is None:
            raise SQLValidationError("Exactly one SQL SELECT statement is required")

        tree = statements[0]
        if not isinstance(tree, exp.Select):
            raise SQLValidationError(
                f"Only SELECT queries are allowed, got {type(tree).__name__}"
            )

        # Reject CTEs, subqueries, joins, having, limit, order by, set ops, star
        if tree.args.get("with_"):
            raise SQLValidationError("CTEs (WITH) are not permitted")
        if tree.args.get("joins"):
            raise SQLValidationError("JOINs are not permitted")
        if tree.args.get("having"):
            raise SQLValidationError("HAVING is not permitted on raw aggregates")
        if tree.args.get("order"):
            raise SQLValidationError(
                "ORDER BY is not permitted in DP SQL; sort results client-side"
            )

        for node in tree.walk():
            if isinstance(node, (exp.Subquery, exp.Union, exp.Intersect, exp.Except)):
                raise SQLValidationError(
                    f"Unsupported SQL construct: {type(node).__name__}"
                )
            if isinstance(node, exp.Star) and not isinstance(node.parent, exp.Count):
                raise SQLValidationError("SELECT * is not permitted")
            if isinstance(node, (exp.Func, exp.Anonymous)):
                fname = (
                    node.sql_name() if hasattr(node, "sql_name") else node.name
                ).lower()
                if fname in _FORBIDDEN_FUNCTIONS or fname.startswith("read_"):
                    raise SQLValidationError(f"Forbidden function: {fname}")
                if fname.upper() in _FORBIDDEN_AGGREGATES:
                    raise SQLValidationError(
                        f"Aggregate {fname.upper()} has unbounded sensitivity and is not permitted"
                    )

        from_clause = tree.args.get("from_")
        if not from_clause or not isinstance(from_clause.this, exp.Table):
            raise SQLValidationError("Query must select from a single registered table")

        table_expr = from_clause.this
        if table_expr.db or table_expr.catalog:
            raise SQLValidationError(
                "Cross-database or schema-qualified tables are not permitted"
            )

        table_name = table_expr.name
        spec = self.catalog.get(table_name)
        if spec is None:
            raise SQLValidationError(f"Unknown or unregistered table: {table_name!r}")

        allowed_cols = spec.all_allowed_columns()
        for col_node in tree.find_all(exp.Column):
            if col_node.table and col_node.table.lower() != spec.name.lower():
                raise SQLValidationError(
                    f"Unexpected table qualifier on column: {col_node.sql()}"
                )
            if col_node.name not in allowed_cols:
                raise SQLValidationError(
                    f"Column {col_node.name!r} is not declared in privacy spec for {spec.name!r}"
                )

        # Validate GROUP BY columns
        group_cols: list[str] = []
        group_clause = tree.args.get("group")
        if group_clause:
            for g_expr in group_clause.expressions:
                if not isinstance(g_expr, exp.Column):
                    raise SQLValidationError(
                        "GROUP BY expressions must be plain column names"
                    )
                if g_expr.name not in spec.groupable_columns:
                    raise SQLValidationError(
                        f"Column {g_expr.name!r} is not marked groupable in privacy spec"
                    )
                if g_expr.name not in group_cols:
                    group_cols.append(g_expr.name)

        # Validate SELECT projections: must match group_cols or supported aggregates
        agg_plans: list[AggregatePlan] = []
        seen_group_selects: list[str] = []
        for idx, sel in enumerate(tree.expressions):
            alias = sel.alias if isinstance(sel, exp.Alias) else None
            inner = sel.this if isinstance(sel, exp.Alias) else sel

            if isinstance(inner, exp.Column):
                if inner.name not in group_cols:
                    raise SQLValidationError(
                        f"Non-aggregated column {inner.name!r} must appear in GROUP BY"
                    )
                seen_group_selects.append(inner.name)
                continue

            if isinstance(inner, exp.Count):
                if inner.args.get("distinct") or isinstance(inner.this, exp.Distinct):
                    raise SQLValidationError("COUNT(DISTINCT ...) is not permitted")
                col_name: str | None = None
                if isinstance(inner.this, exp.Column):
                    col_name = inner.this.name
                elif not isinstance(inner.this, exp.Star) and inner.this is not None:
                    raise SQLValidationError(
                        "COUNT argument must be * or a column name"
                    )
                out_name = alias or (f"count_{col_name}" if col_name else "count_star")
                agg_plans.append(
                    AggregatePlan(alias=out_name, kind="count", column=col_name)
                )
                continue

            if isinstance(inner, (exp.Sum, exp.Avg)):
                kind: Literal["sum", "avg"] = (
                    "sum" if isinstance(inner, exp.Sum) else "avg"
                )
                if not isinstance(inner.this, exp.Column):
                    raise SQLValidationError(
                        f"{kind.upper()} argument must be a column name"
                    )
                col_name = inner.this.name
                bounds = spec.columns.get(col_name)
                if bounds is None:
                    raise SQLValidationError(
                        f"Column {col_name!r} has no numeric clamping bounds in privacy spec"
                    )
                out_name = alias or f"{kind}_{col_name}"
                agg_plans.append(
                    AggregatePlan(
                        alias=out_name,
                        kind=kind,
                        column=col_name,
                        lower=bounds.lower,
                        upper=bounds.upper,
                    )
                )
                continue

            raise SQLValidationError(
                f"Unsupported SELECT expression #{idx + 1}: {sel.sql(dialect='duckdb')}"
            )

        if not agg_plans:
            raise SQLValidationError(
                "Query must include at least one aggregate (COUNT, SUM, AVG)"
            )

        if set(seen_group_selects) != set(group_cols):
            raise SQLValidationError("All GROUP BY columns must be selected")

        return tree, spec, group_cols, agg_plans

    def _build_rewritten_sql(
        self,
        tree: exp.Select,
        spec: TableSpec,
        group_cols: list[str],
        agg_plans: list[AggregatePlan],
        need_stability_count: bool,
    ) -> tuple[str, list[tuple[str, str]]]:
        """Build user-bounded, clamped DuckDB SQL and return (sql, primitive_columns)."""
        table_q = _quote_ident(spec.name)
        unit_q = _quote_ident(spec.privacy_unit)

        where_clause = tree.args.get("where")
        where_sql = (
            f" WHERE {where_clause.this.sql(dialect='duckdb')}" if where_clause else ""
        )

        # Collect columns needed from base table
        needed = {spec.privacy_unit} | set(group_cols)
        for plan in agg_plans:
            if plan.column:
                needed.add(plan.column)
        needed_sql = ", ".join(_quote_ident(c) for c in sorted(needed))
        order_hash_cols = ", ".join(_quote_ident(c) for c in sorted(needed))

        ctes = [f"_filtered AS (SELECT {needed_sql} FROM {table_q}{where_sql})"]

        source_cte = "_filtered"
        if group_cols and spec.max_partitions is not None:
            grp_hash = ", ".join(_quote_ident(c) for c in group_cols)
            ctes.append(
                f"_part_ranked AS ("
                f"SELECT *, DENSE_RANK() OVER (PARTITION BY {unit_q} ORDER BY hash({grp_hash})) "
                f"AS _prank FROM _filtered)"
            )
            ctes.append(
                f"_part_bounded AS ("
                f"SELECT {needed_sql} FROM _part_ranked WHERE _prank <= {spec.max_partitions})"
            )
            source_cte = "_part_bounded"

        ctes.append(
            f"_bounded AS ("
            f"SELECT {needed_sql} FROM {source_cte} "
            f"QUALIFY row_number() OVER (PARTITION BY {unit_q} ORDER BY hash({order_hash_cols})) "
            f"<= {spec.max_contributions})"
        )

        # Build aggregate projections (splitting AVG into clamped SUM + COUNT)
        select_parts = [_quote_ident(c) for c in group_cols]
        primitives: list[tuple[str, str]] = []  # (sql_col_alias, kind_key)
        prim_seen: set[str] = set()

        def add_prim(expr_sql: str, alias: str, kind_key: str) -> None:
            if alias not in prim_seen:
                select_parts.append(f"{expr_sql} AS {_quote_ident(alias)}")
                primitives.append((alias, kind_key))
                prim_seen.add(alias)

        for plan in agg_plans:
            if plan.kind == "count":
                if plan.column is None:
                    add_prim("COUNT(*)", f"_p_{plan.alias}", f"count:{plan.alias}")
                else:
                    col_q = _quote_ident(plan.column)
                    add_prim(
                        f"COUNT({col_q})", f"_p_{plan.alias}", f"count:{plan.alias}"
                    )
            elif plan.kind == "sum":
                assert (
                    plan.column is not None
                    and plan.lower is not None
                    and plan.upper is not None
                )
                col_q = _quote_ident(plan.column)
                clamped = f"LEAST(GREATEST(CAST({col_q} AS DOUBLE), {plan.lower}), {plan.upper})"
                add_prim(
                    f"COALESCE(SUM({clamped}), 0.0)",
                    f"_p_{plan.alias}",
                    f"sum:{plan.alias}",
                )
            elif plan.kind == "avg":
                assert (
                    plan.column is not None
                    and plan.lower is not None
                    and plan.upper is not None
                )
                col_q = _quote_ident(plan.column)
                clamped = f"LEAST(GREATEST(CAST({col_q} AS DOUBLE), {plan.lower}), {plan.upper})"
                add_prim(
                    f"COALESCE(SUM({clamped}), 0.0)",
                    f"_p_{plan.alias}_sum",
                    f"sum:{plan.alias}",
                )
                add_prim(
                    f"COUNT({col_q})",
                    f"_p_{plan.alias}_cnt",
                    f"count:{plan.alias}",
                )

        if need_stability_count:
            add_prim("COUNT(*)", "_p_stability_count", "stability_count")

        group_sql = (
            f" GROUP BY {', '.join(_quote_ident(c) for c in group_cols)}"
            if group_cols
            else ""
        )
        final_sql = (
            f"WITH {', '.join(ctes)} "
            f"SELECT {', '.join(select_parts)} FROM _bounded{group_sql}"
        )
        return final_sql, primitives

    def execute(
        self,
        sql: str,
        epsilon: float = 1.0,
        delta: float = 1e-5,
        mechanism: Literal["laplace", "discrete_laplace", "gaussian"] = "laplace",
        charge_budget: bool = True,
    ) -> DPQueryResult:
        """Validate, rewrite, execute, noise, and charge a DP SQL query."""
        if epsilon <= 0:
            raise ValueError("epsilon must be positive")
        if not (0.0 < delta < 1.0):
            raise ValueError("delta must be in (0, 1)")

        tree, spec, group_cols, agg_plans = self._validate_ast(sql)
        all_public = bool(group_cols) and all(
            c in spec.public_domains for c in group_cols
        )
        open_domain_group = bool(group_cols) and not all_public

        has_count_star = any(p.kind == "count" and p.column is None for p in agg_plans)
        need_stability_count = open_domain_group and not has_count_star

        rewritten_sql, primitives = self._build_rewritten_sql(
            tree, spec, group_cols, agg_plans, need_stability_count
        )

        # Count primitive mechanisms that consume privacy budget
        n_prims = len(primitives)
        k = spec.max_contributions

        # Map each primitive alias to its sensitivity
        prim_sens: dict[str, float] = {}
        for plan in agg_plans:
            if plan.kind == "count":
                prim_sens[f"_p_{plan.alias}"] = float(k)
            elif plan.kind == "sum":
                bounds = spec.columns[plan.column]  # type: ignore[index]
                prim_sens[f"_p_{plan.alias}"] = float(k) * bounds.max_abs
            elif plan.kind == "avg":
                bounds = spec.columns[plan.column]  # type: ignore[index]
                prim_sens[f"_p_{plan.alias}_sum"] = float(k) * bounds.max_abs
                prim_sens[f"_p_{plan.alias}_cnt"] = float(k)
        if need_stability_count:
            prim_sens["_p_stability_count"] = float(k)

        # Calibrate noise parameters
        prim_scales: dict[str, float] = {}
        rho_used = 0.0
        delta_used = delta if open_domain_group or mechanism == "gaussian" else 0.0

        if mechanism in ("laplace", "discrete_laplace"):
            eps_per_prim = epsilon / n_prims
            for alias, _ in primitives:
                prim_scales[alias] = prim_sens[alias] / eps_per_prim
        elif mechanism == "gaussian":
            # Reserve half of delta for open-domain thresholding if needed, rest for zCDP->DP
            delta_conv = delta * 0.5 if open_domain_group else delta
            rho_total = rho_for_approx_dp(epsilon, delta_conv)
            rho_per_prim = rho_total / n_prims
            rho_used = rho_total
            for alias, _ in primitives:
                prim_scales[alias] = sigma_for_zcdp(prim_sens[alias], rho_per_prim)
        else:
            raise ValueError(f"Unsupported mechanism: {mechanism!r}")

        # Charge budget BEFORE returning results (and before/around execution)
        budget_after: BudgetSnapshot | None = None
        if charge_budget and self.ledger is not None:
            # Verify and charge atomically
            ledger_delta = (
                (delta * 0.5 if open_domain_group else 0.0)
                if mechanism == "gaussian"
                else delta_used
            )
            budget_after = self.ledger.charge(
                dataset=spec.name,
                sql_text=sql,
                mechanism=mechanism,
                epsilon=epsilon,
                delta=ledger_delta
                if mechanism != "gaussian"
                else (delta * 0.5 if open_domain_group else 0.0),
                rho=rho_used,
            )

        # Execute bounded query on read-only DuckDB with external access disabled
        if self._conn is not None:
            cur = self._conn.execute(rewritten_sql)
            col_names = [d[0] for d in cur.description]
            raw_rows = [dict(zip(col_names, r, strict=True)) for r in cur.fetchall()]
        else:
            conn = _open_readonly_duckdb(self.db_path)
            try:
                cur = conn.execute(rewritten_sql)
                col_names = [d[0] for d in cur.description]
                raw_rows = [
                    dict(zip(col_names, r, strict=True)) for r in cur.fetchall()
                ]
            finally:
                conn.close()

        # If all group columns have public domains, enumerate Cartesian product for zero-fill
        if all_public:
            existing = {tuple(str(r[c]) for c in group_cols): r for r in raw_rows}
            filled_rows: list[dict[str, Any]] = []
            for key_tuple in product(*(spec.public_domains[c] for c in group_cols)):
                if key_tuple in existing:
                    filled_rows.append(existing[key_tuple])
                else:
                    row: dict[str, Any] = {
                        c: val for c, val in zip(group_cols, key_tuple, strict=True)
                    }
                    for alias, _ in primitives:
                        row[alias] = 0.0
                    filled_rows.append(row)
            raw_rows = filled_rows
        elif not group_cols and not raw_rows:
            # Global aggregate on empty table -> single zero row
            raw_rows = [{alias: 0.0 for alias, _ in primitives}]

        # Stability threshold for open-domain GROUP BY
        tau: float | None = None
        stability_col: str | None = None
        if open_domain_group:
            if need_stability_count:
                stability_col = "_p_stability_count"
            else:
                first_count = next(
                    p for p in agg_plans if p.kind == "count" and p.column is None
                )
                stability_col = f"_p_{first_count.alias}"
            stab_delta = delta * 0.5 if mechanism == "gaussian" else delta
            eps_for_stab = epsilon / n_prims
            mech_kind: Literal["laplace", "gaussian"] = (
                "gaussian" if mechanism == "gaussian" else "laplace"
            )
            tau = stability_threshold(
                max_contributions=k,
                epsilon=eps_for_stab,
                delta=stab_delta,
                mechanism=mech_kind,
                max_partitions=spec.max_partitions,
                sigma=prim_scales[stability_col] if mech_kind == "gaussian" else None,
                scale=prim_scales[stability_col] if mech_kind == "laplace" else None,
            )

        rng = self.rng if self.rng is not None else default_rng()
        out_rows: list[dict[str, Any]] = []
        suppressed = 0

        for raw in raw_rows:
            noisy_prims: dict[str, float] = {}
            for alias, _ in primitives:
                val = float(raw[alias])
                scale = prim_scales[alias]
                if mechanism == "discrete_laplace":
                    noise = float(discrete_laplace_noise(scale, rng))
                elif mechanism == "laplace":
                    noise = laplace_noise(scale, rng)
                else:
                    noise = gaussian_noise(scale, rng)
                noisy_prims[alias] = val + noise

            if (
                tau is not None
                and stability_col is not None
                and noisy_prims[stability_col] < tau
            ):
                suppressed += 1
                continue

            out_row: dict[str, Any] = {c: raw[c] for c in group_cols}
            for plan in agg_plans:
                if plan.kind == "count":
                    out_row[plan.alias] = max(
                        0.0, round(noisy_prims[f"_p_{plan.alias}"], 2)
                    )
                elif plan.kind == "sum":
                    out_row[plan.alias] = round(noisy_prims[f"_p_{plan.alias}"], 4)
                elif plan.kind == "avg":
                    assert plan.lower is not None and plan.upper is not None
                    n_sum = noisy_prims[f"_p_{plan.alias}_sum"]
                    n_cnt = max(1.0, noisy_prims[f"_p_{plan.alias}_cnt"])
                    ratio = max(plan.lower, min(plan.upper, n_sum / n_cnt))
                    out_row[plan.alias] = round(ratio, 4)
            out_rows.append(out_row)

        out_columns = list(group_cols) + [p.alias for p in agg_plans]
        ci_mech: Literal["laplace", "gaussian"] = (
            "gaussian" if mechanism == "gaussian" else "laplace"
        )
        noise_ci_95 = {
            p.alias: round(
                noise_confidence_interval(
                    prim_scales[
                        f"_p_{p.alias}" if p.kind != "avg" else f"_p_{p.alias}_sum"
                    ],
                    ci_mech,
                ),
                4,
            )
            for p in agg_plans
        }
        sensitivities = {
            p.alias: prim_sens[
                f"_p_{p.alias}" if p.kind != "avg" else f"_p_{p.alias}_sum"
            ]
            for p in agg_plans
        }

        return DPQueryResult(
            dataset=spec.name,
            original_sql=sql,
            rewritten_sql=rewritten_sql,
            mechanism=mechanism,
            epsilon_requested=epsilon,
            delta_used=delta_used,
            rho_used=rho_used,
            columns=out_columns,
            rows=out_rows,
            sensitivities=sensitivities,
            noise_ci_95=noise_ci_95,
            suppressed_partitions=suppressed,
            stability_threshold_tau=round(tau, 4) if tau is not None else None,
            budget_after=budget_after,
            raw_row_count_bounded=len(raw_rows),
        )
