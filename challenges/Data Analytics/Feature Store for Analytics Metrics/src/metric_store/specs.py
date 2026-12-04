"""Declarative YAML/TOML metric specifications with strict validation and SHA-256 hashing."""

from __future__ import annotations

import hashlib
import json
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

_IDENT_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_ALLOWED_OPS = {"=", "!=", "<", "<=", ">", ">=", "in", "not_in"}
_ALLOWED_ENTITIES = {"global", "region", "plan", "account_id"}
_ALLOWED_GRAINS = {"day", "week", "month"}
_ALLOWED_SOURCES = {"orders", "events"}
_ALLOWED_AGGS = {"sum", "count", "count_distinct", "ratio", "avg"}

SOURCE_COLUMNS: dict[str, set[str]] = {
    "orders": {
        "record_id",
        "account_id",
        "region",
        "plan",
        "status",
        "gross_amount",
        "refund_amount",
        "net_amount",
        "event_time",
    },
    "events": {
        "record_id",
        "account_id",
        "region",
        "plan",
        "event_type",
        "is_qualified",
        "session_id",
        "event_time",
    },
}


class ImmutableVersionError(ValueError):
    """Raised when attempting to overwrite an existing (name, version) with a different definition."""


class SpecValidationError(ValueError):
    """Raised when a metric specification is malformed or contains unsafe identifiers."""


@dataclass(frozen=True)
class MetricFilter:
    """Structured predicate with allowlisted operator and column."""

    column: str
    op: Literal["=", "!=", "<", "<=", ">", ">=", "in", "not_in"]
    value: Any

    def __post_init__(self) -> None:
        if not _IDENT_RE.match(self.column):
            raise SpecValidationError(f"Invalid filter column: {self.column!r}")
        if self.op not in _ALLOWED_OPS:
            raise SpecValidationError(f"Unsupported filter operator: {self.op!r}")
        if self.op in ("in", "not_in") and not isinstance(self.value, (list, tuple)):
            raise SpecValidationError(f"Operator {self.op!r} requires a list value")

    def to_dict(self) -> dict[str, Any]:
        return {"column": self.column, "op": self.op, "value": self.value}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MetricFilter:
        return cls(column=str(data["column"]), op=data["op"], value=data["value"])


@dataclass(frozen=True)
class MetricSpec:
    """Immutable versioned metric definition."""

    name: str
    version: int
    description: str
    entity: Literal["global", "region", "plan", "account_id"]
    grain: Literal["day", "week", "month"]
    window_days: int
    source: Literal["orders", "events"]
    aggregation: Literal["sum", "count", "count_distinct", "ratio", "avg"]
    value_column: str | None = None
    numerator_column: str | None = None
    denominator_column: str | None = None
    filters: tuple[MetricFilter, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not _IDENT_RE.match(self.name):
            raise SpecValidationError(f"Invalid metric name: {self.name!r}")
        if self.version < 1:
            raise SpecValidationError("version must be >= 1")
        if self.entity not in _ALLOWED_ENTITIES:
            raise SpecValidationError(f"Unsupported entity: {self.entity!r}")
        if self.grain not in _ALLOWED_GRAINS:
            raise SpecValidationError(f"Unsupported grain: {self.grain!r}")
        if self.window_days < 1 or self.window_days > 365:
            raise SpecValidationError("window_days must be between 1 and 365")
        if self.source not in _ALLOWED_SOURCES:
            raise SpecValidationError(f"Unsupported source: {self.source!r}")
        if self.aggregation not in _ALLOWED_AGGS:
            raise SpecValidationError(f"Unsupported aggregation: {self.aggregation!r}")

        valid_cols = SOURCE_COLUMNS[self.source]
        for f in self.filters:
            if f.column not in valid_cols:
                raise SpecValidationError(
                    f"Filter column {f.column!r} does not exist on source {self.source!r}"
                )

        if self.aggregation in ("sum", "avg", "count_distinct"):
            if not self.value_column or self.value_column not in valid_cols:
                raise SpecValidationError(
                    f"Aggregation {self.aggregation!r} requires valid value_column on {self.source!r}"
                )
        elif self.aggregation == "ratio" and (
            not self.numerator_column
            or self.numerator_column not in valid_cols
            or not self.denominator_column
            or self.denominator_column not in valid_cols
        ):
            raise SpecValidationError(
                "Ratio aggregation requires valid numerator_column and denominator_column"
            )

    def canonical_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "entity": self.entity,
            "grain": self.grain,
            "window_days": self.window_days,
            "source": self.source,
            "aggregation": self.aggregation,
            "value_column": self.value_column,
            "numerator_column": self.numerator_column,
            "denominator_column": self.denominator_column,
            "filters": [f.to_dict() for f in self.filters],
        }

    @property
    def definition_hash(self) -> str:
        canonical_json = json.dumps(
            self.canonical_dict(), sort_keys=True, separators=(",", ":")
        )
        return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MetricSpec:
        filters = tuple(MetricFilter.from_dict(f) for f in data.get("filters", []))
        return cls(
            name=str(data["name"]),
            version=int(data["version"]),
            description=str(data.get("description", "")),
            entity=data.get("entity", "global"),
            grain=data.get("grain", "day"),
            window_days=int(data.get("window_days", 1)),
            source=data["source"],
            aggregation=data["aggregation"],
            value_column=data.get("value_column"),
            numerator_column=data.get("numerator_column"),
            denominator_column=data.get("denominator_column"),
            filters=filters,
        )


def load_specs_from_file(path: Path) -> list[MetricSpec]:
    """Load and validate metric specs from a .yaml/.yml or .toml file."""
    raw = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    if suffix in (".yaml", ".yml"):
        parsed = yaml.safe_load(raw) or {}
    elif suffix == ".toml":
        parsed = tomllib.loads(raw)
    else:
        raise SpecValidationError(f"Unsupported spec file extension: {suffix!r}")

    items = parsed.get("metrics", [])
    if not isinstance(items, list):
        raise SpecValidationError("'metrics' must be a list of metric definitions")
    return [MetricSpec.from_dict(item) for item in items]
