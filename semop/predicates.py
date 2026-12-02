"""Structured value predicates.

Predicates are data, not lambdas, so the optimizer can see which columns they use
and rename columns when it moves a predicate across a join.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

_OPS = {"==", "!=", "<", "<=", ">", ">=", "between", "in", "notna", "isna"}


@dataclass(frozen=True)
class Pred:
    col: str
    op: str
    value: Any = None

    def __post_init__(self) -> None:
        if self.op not in _OPS:
            raise ValueError(f"Unsupported op {self.op!r}; use one of {sorted(_OPS)}")

    def columns(self) -> set[str]:
        return {self.col}

    def conjuncts(self) -> list["Pred"]:
        return [self]

    def rename(self, mapping: dict[str, str]) -> "Pred":
        return Pred(mapping.get(self.col, self.col), self.op, self.value)

    def evaluate(self, df: pd.DataFrame) -> pd.Series:
        s = df[self.col]
        op, v = self.op, self.value
        if op == "==":
            r = s == v
        elif op == "!=":
            r = s != v
        elif op == "<":
            r = s < v
        elif op == "<=":
            r = s <= v
        elif op == ">":
            r = s > v
        elif op == ">=":
            r = s >= v
        elif op == "between":
            r = s.between(v[0], v[1])
        elif op == "in":
            r = s.isin(list(v))
        elif op == "notna":
            r = s.notna()
        else:
            r = s.isna()
        return r.fillna(False).astype(bool)

    def __str__(self) -> str:
        if self.op == "between":
            return f"{self.value[0]} <= {self.col} <= {self.value[1]}"
        if self.op in ("notna", "isna"):
            return f"{self.col} {self.op}"
        return f"{self.col} {self.op} {self.value!r}"


@dataclass(frozen=True)
class And:
    preds: tuple

    def columns(self) -> set[str]:
        return set().union(*(p.columns() for p in self.preds))

    def conjuncts(self) -> list:
        out = []
        for p in self.preds:
            out.extend(p.conjuncts())
        return out

    def rename(self, mapping: dict[str, str]) -> "And":
        return And(tuple(p.rename(mapping) for p in self.preds))

    def evaluate(self, df: pd.DataFrame) -> pd.Series:
        mask = pd.Series(True, index=df.index)
        for p in self.preds:
            mask &= p.evaluate(df)
        return mask

    def __str__(self) -> str:
        return " AND ".join(f"({p})" for p in self.preds)


def conj(preds: list) -> "Pred | And | None":
    preds = [p for p in preds if p is not None]
    if not preds:
        return None
    return preds[0] if len(preds) == 1 else And(tuple(preds))
