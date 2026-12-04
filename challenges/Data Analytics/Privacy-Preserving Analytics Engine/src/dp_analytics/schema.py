"""Privacy catalog schema: table metadata, user-level bounds, and public domains."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ColumnBounds:
    """Clamping bounds [lower, upper] for a numeric column."""

    lower: float
    upper: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.lower) and math.isfinite(self.upper)):
            raise ValueError("Column bounds must be finite numbers")
        if self.lower >= self.upper:
            raise ValueError(
                f"lower ({self.lower}) must be strictly less than upper ({self.upper})"
            )

    @property
    def max_abs(self) -> float:
        """Per-row L1/L2 contribution magnitude for SUM."""
        return max(abs(self.lower), abs(self.upper))

    def to_dict(self) -> dict[str, float]:
        return {"lower": self.lower, "upper": self.upper}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ColumnBounds:
        return cls(lower=float(data["lower"]), upper=float(data["upper"]))


@dataclass
class TableSpec:
    """Privacy contract for a single table."""

    name: str
    privacy_unit: str
    max_contributions: int = 1
    max_partitions: int | None = None
    columns: dict[str, ColumnBounds] = field(default_factory=dict)
    groupable_columns: set[str] = field(default_factory=set)
    public_domains: dict[str, list[str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name or not self.name.replace("_", "").isalnum():
            raise ValueError(f"Invalid table name: {self.name!r}")
        if not self.privacy_unit or not self.privacy_unit.replace("_", "").isalnum():
            raise ValueError(f"Invalid privacy_unit: {self.privacy_unit!r}")
        if self.max_contributions < 1:
            raise ValueError("max_contributions must be >= 1")
        if self.max_partitions is not None and self.max_partitions < 1:
            raise ValueError("max_partitions must be >= 1 when set")
        # Ensure public_domains keys are also groupable
        self.groupable_columns = set(self.groupable_columns) | set(
            self.public_domains.keys()
        )

    def all_allowed_columns(self) -> set[str]:
        return set(self.columns.keys()) | self.groupable_columns | {self.privacy_unit}

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "privacy_unit": self.privacy_unit,
            "max_contributions": self.max_contributions,
            "max_partitions": self.max_partitions,
            "columns": {k: v.to_dict() for k, v in self.columns.items()},
            "groupable_columns": sorted(self.groupable_columns),
            "public_domains": self.public_domains,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TableSpec:
        return cls(
            name=str(data["name"]),
            privacy_unit=str(data["privacy_unit"]),
            max_contributions=int(data.get("max_contributions", 1)),
            max_partitions=(
                int(data["max_partitions"])
                if data.get("max_partitions") is not None
                else None
            ),
            columns={
                k: ColumnBounds.from_dict(v) for k, v in data.get("columns", {}).items()
            },
            groupable_columns=set(data.get("groupable_columns", [])),
            public_domains={
                k: [str(x) for x in v]
                for k, v in data.get("public_domains", {}).items()
            },
        )


@dataclass
class PrivacyCatalog:
    """Collection of registered tables and their privacy contracts."""

    tables: dict[str, TableSpec] = field(default_factory=dict)

    def register(self, spec: TableSpec) -> None:
        self.tables[spec.name.lower()] = spec

    def get(self, name: str) -> TableSpec | None:
        return self.tables.get(name.lower())

    def to_json(self) -> str:
        return json.dumps(
            {"tables": {k: v.to_dict() for k, v in self.tables.items()}},
            indent=2,
        )

    @classmethod
    def from_json(cls, raw: str) -> PrivacyCatalog:
        data = json.loads(raw)
        cat = cls()
        for spec_dict in data.get("tables", {}).values():
            cat.register(TableSpec.from_dict(spec_dict))
        return cat

    @classmethod
    def from_file(cls, path: Path) -> PrivacyCatalog:
        return cls.from_json(path.read_text(encoding="utf-8"))
