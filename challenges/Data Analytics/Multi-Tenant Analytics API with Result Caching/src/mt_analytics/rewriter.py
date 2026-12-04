"""Tenant SQL isolation guard and automatic materialized-view query rewriter."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Literal

import sqlglot
from sqlglot import exp


class SQLSecurityError(ValueError):
    """Raised when a query attempts cross-schema access, DDL/DML, or external reads."""


_FORBIDDEN_FUNCTIONS = {
    "glob",
    "http_get",
    "current_setting",
    "iceberg_scan",
    "delta_scan",
    "sqlite_scan",
    "postgres_scan",
    "getenv",
}

_ALLOWED_BASE_TABLES = {"orders", "customers"}
_MV_DAILY_COLS = {"order_date", "region", "category"}
_MV_MONTHLY_COLS = {"status"}


@dataclass(frozen=True)
class RewriteResult:
    """Result of validating and optionally rewriting a tenant SQL query."""

    original_sql: str
    canonical_sql: str
    canonical_hash: str
    executable_sql: str
    execution_path: Literal[
        "mv_daily_region_category", "mv_monthly_status", "base_table"
    ]
    rewrite_reason: str


def _is_date_trunc_month(node: exp.Expression) -> bool:
    if not isinstance(node, (exp.DateTrunc, exp.TimestampTrunc)):
        return False
    unit = node.args.get("unit")
    col = node.this
    return (
        isinstance(unit, (exp.Literal, exp.Var))
        and str(unit.this).lower() == "month"
        and isinstance(col, exp.Column)
        and col.name.lower() == "order_date"
    )


def _rewrite_agg_expr(
    inner: exp.Expression, allow_quantity: bool
) -> exp.Expression | None:
    if isinstance(inner, exp.Count):
        if inner.args.get("distinct") or isinstance(inner.this, exp.Distinct):
            return None
        if isinstance(inner.this, exp.Star) or inner.this is None:
            return exp.Sum(this=exp.column("order_count"))
        return None
    if isinstance(inner, exp.Sum) and isinstance(inner.this, exp.Column):
        cname = inner.this.name.lower()
        if cname == "revenue":
            return exp.Sum(this=exp.column("total_revenue"))
        if cname == "quantity" and allow_quantity:
            return exp.Sum(this=exp.column("total_quantity"))
        return None
    if isinstance(inner, exp.Avg) and isinstance(inner.this, exp.Column):
        if inner.this.name.lower() == "revenue":
            num = exp.Sum(this=exp.column("total_revenue"))
            den = exp.Nullif(
                this=exp.Sum(this=exp.column("order_count")),
                expression=exp.Literal.number(0),
            )
            return exp.Div(this=num, expression=den)
        return None
    return None


class MVQueryRewriter:
    """Enforces per-tenant schema isolation and rewrites eligible queries onto MVs."""

    def validate_and_rewrite(self, sql: str, schema_name: str) -> RewriteResult:
        try:
            statements = sqlglot.parse(sql, read="duckdb")
        except sqlglot.errors.ParseError as exc:
            raise SQLSecurityError(f"SQL parse error: {exc}") from exc

        if len(statements) != 1 or statements[0] is None:
            raise SQLSecurityError("Exactly one SELECT statement is required")

        tree = statements[0]
        if not isinstance(tree, exp.Select):
            raise SQLSecurityError(
                f"Only SELECT statements are allowed, got {type(tree).__name__}"
            )

        # Security walk: reject cross-schema/catalog refs, unknown tables, external functions
        for node in tree.walk():
            if isinstance(node, exp.Table):
                if node.db or node.catalog:
                    raise SQLSecurityError(
                        f"Cross-schema or catalog reference is forbidden: {node.sql(dialect='duckdb')}"
                    )
                if node.name.lower() not in _ALLOWED_BASE_TABLES:
                    raise SQLSecurityError(f"Unknown or forbidden table: {node.name!r}")
            if isinstance(node, (exp.Func, exp.Anonymous)):
                fname = (
                    node.sql_name() if hasattr(node, "sql_name") else node.name
                ).lower()
                if fname in _FORBIDDEN_FUNCTIONS or fname.startswith(
                    ("read_", "duckdb_", "pragma_", "sqlite_", "postgres_")
                ):
                    raise SQLSecurityError(f"Forbidden function: {fname}")

        canonical_sql = tree.sql(dialect="duckdb")
        canonical_hash = hashlib.sha256(canonical_sql.encode("utf-8")).hexdigest()

        # Attempt MV rewrites only for single-table orders queries without CTE/joins/having/subqueries
        mv_res = self._try_rewrite_daily_mv(tree, schema_name)
        if mv_res is not None:
            return RewriteResult(
                original_sql=sql,
                canonical_sql=canonical_sql,
                canonical_hash=canonical_hash,
                executable_sql=mv_res,
                execution_path="mv_daily_region_category",
                rewrite_reason="Matched orders aggregates/dimensions in mv_daily_region_category",
            )

        mv_monthly = self._try_rewrite_monthly_mv(tree, schema_name)
        if mv_monthly is not None:
            return RewriteResult(
                original_sql=sql,
                canonical_sql=canonical_sql,
                canonical_hash=canonical_hash,
                executable_sql=mv_monthly,
                execution_path="mv_monthly_status",
                rewrite_reason="Matched monthly status aggregates in mv_monthly_status",
            )

        # Fallback: qualify all base tables to tenant schema
        base_tree = tree.copy()
        for tbl in base_tree.find_all(exp.Table):
            tbl.set("db", exp.to_identifier(schema_name, quoted=True))

        return RewriteResult(
            original_sql=sql,
            canonical_sql=canonical_sql,
            canonical_hash=canonical_hash,
            executable_sql=base_tree.sql(dialect="duckdb"),
            execution_path="base_table",
            rewrite_reason="Non-MV-covered columns, joins, or non-decomposable aggregates",
        )

    def _is_simple_orders_select(self, tree: exp.Select) -> bool:
        if tree.args.get("with_") or tree.args.get("joins") or tree.args.get("having"):
            return False
        if any(
            isinstance(n, (exp.Subquery, exp.Union, exp.Intersect, exp.Except))
            for n in tree.walk()
        ):
            return False
        from_clause = tree.args.get("from_")
        if not from_clause or not isinstance(from_clause.this, exp.Table):
            return False
        return from_clause.this.name.lower() == "orders"

    def _try_rewrite_daily_mv(self, tree: exp.Select, schema_name: str) -> str | None:
        if not self._is_simple_orders_select(tree):
            return None

        # Check WHERE columns
        where_clause = tree.args.get("where")
        if where_clause:
            for col in where_clause.find_all(exp.Column):
                if col.name.lower() not in _MV_DAILY_COLS:
                    return None

        # Check GROUP BY columns
        group_clause = tree.args.get("group")
        if group_clause:
            for g in group_clause.expressions:
                if (
                    not isinstance(g, exp.Column)
                    or g.name.lower() not in _MV_DAILY_COLS
                ):
                    return None

        # Rewrite SELECT expressions
        rw = tree.copy()
        new_exprs: list[exp.Expression] = []
        has_agg = False
        for sel in rw.expressions:
            alias = sel.alias if isinstance(sel, exp.Alias) else None
            inner = sel.this if isinstance(sel, exp.Alias) else sel

            if isinstance(inner, exp.Column) and inner.name.lower() in _MV_DAILY_COLS:
                new_exprs.append(sel)
                continue

            agg_rw = _rewrite_agg_expr(inner, allow_quantity=True)
            if agg_rw is None:
                return None
            has_agg = True
            if alias:
                new_exprs.append(exp.alias_(agg_rw, alias, copy=False))
            else:
                new_exprs.append(agg_rw)

        if not has_agg:
            return None

        # Check ORDER BY columns (only aliases or _MV_DAILY_COLS)
        order_clause = rw.args.get("order")
        if order_clause:
            aliases = {
                e.alias.lower()
                for e in new_exprs
                if isinstance(e, exp.Alias) and e.alias
            }
            for o in order_clause.expressions:
                for col in o.find_all(exp.Column):
                    cname = col.name.lower()
                    if cname not in _MV_DAILY_COLS and cname not in aliases:
                        return None

        rw.set("expressions", new_exprs)
        from_tbl = rw.args["from_"].this
        from_tbl.set(
            "this", exp.to_identifier("mv_daily_region_category", quoted=False)
        )
        from_tbl.set("db", exp.to_identifier(schema_name, quoted=True))
        return rw.sql(dialect="duckdb")

    def _try_rewrite_monthly_mv(self, tree: exp.Select, schema_name: str) -> str | None:
        if not self._is_simple_orders_select(tree):
            return None

        where_clause = tree.args.get("where")
        if where_clause:
            for col in where_clause.find_all(exp.Column):
                if col.name.lower() not in _MV_MONTHLY_COLS:
                    return None

        group_clause = tree.args.get("group")
        if group_clause:
            for g in group_clause.expressions:
                if isinstance(g, exp.Column) and g.name.lower() in _MV_MONTHLY_COLS:
                    continue
                if _is_date_trunc_month(g):
                    continue
                return None

        rw = tree.copy()
        new_exprs: list[exp.Expression] = []
        has_agg = False
        for sel in rw.expressions:
            alias = sel.alias if isinstance(sel, exp.Alias) else None
            inner = sel.this if isinstance(sel, exp.Alias) else sel

            if isinstance(inner, exp.Column) and inner.name.lower() in _MV_MONTHLY_COLS:
                new_exprs.append(sel)
                continue
            if _is_date_trunc_month(inner):
                col_expr = exp.column("order_month")
                new_exprs.append(
                    exp.alias_(col_expr, alias, copy=False) if alias else col_expr
                )
                continue

            agg_rw = _rewrite_agg_expr(inner, allow_quantity=False)
            if agg_rw is None:
                return None
            has_agg = True
            new_exprs.append(exp.alias_(agg_rw, alias, copy=False) if alias else agg_rw)

        if not has_agg:
            return None

        # Rewrite DATE_TRUNC('month', order_date) in GROUP BY and ORDER BY
        if rw.args.get("group"):
            new_groups = [
                exp.column("order_month") if _is_date_trunc_month(g) else g
                for g in rw.args["group"].expressions
            ]
            rw.args["group"].set("expressions", new_groups)

        if rw.args.get("order"):
            aliases = {
                e.alias.lower()
                for e in new_exprs
                if isinstance(e, exp.Alias) and e.alias
            }
            for o in rw.args["order"].expressions:
                if _is_date_trunc_month(o.this):
                    o.set("this", exp.column("order_month"))
                    continue
                for col in o.find_all(exp.Column):
                    cname = col.name.lower()
                    if (
                        cname not in _MV_MONTHLY_COLS
                        and cname != "order_month"
                        and cname not in aliases
                    ):
                        return None

        rw.set("expressions", new_exprs)
        from_tbl = rw.args["from_"].this
        from_tbl.set("this", exp.to_identifier("mv_monthly_status", quoted=False))
        from_tbl.set("db", exp.to_identifier(schema_name, quoted=True))
        return rw.sql(dialect="duckdb")
