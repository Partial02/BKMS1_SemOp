"""Non-semantic operators. No LLM calls; every result is a DataFrame."""

from __future__ import annotations

import pandas as pd

from semop.predicates import And, Pred

AGG_FUNCS = {"count", "sum", "mean", "size"}


def filter_df(df: pd.DataFrame, pred: Pred | And) -> pd.DataFrame:
    return df[pred.evaluate(df)].reset_index(drop=True)


def assign_df(df: pd.DataFrame, col: str, pred: Pred | And) -> pd.DataFrame:
    """Add a boolean column computed from a predicate (e.g. matched = n_matches > 0)."""
    out = df.copy()
    out[col] = pred.evaluate(df).to_numpy()
    return out


def groupby_df(df: pd.DataFrame, keys: list[str], aggs: dict[str, tuple[str, str]]) -> pd.DataFrame:
    """aggs: {output_name: (column, func)} with func in count|sum|mean|size.

    ``count`` counts non-null values (so it counts matches after a left join);
    ``size`` counts rows. Empty ``keys`` aggregates the whole frame into one row.
    """
    for name, (col, func) in aggs.items():
        if func not in AGG_FUNCS:
            raise ValueError(f"{name}: unsupported aggregation {func!r}")
    named = {name: pd.NamedAgg(column=col, aggfunc=func) for name, (col, func) in aggs.items()}
    if not keys:
        row = {}
        for name, (col, func) in aggs.items():
            s = df[col]
            row[name] = {"count": s.count(), "sum": s.sum(), "mean": s.mean(), "size": len(s)}[func]
        return pd.DataFrame([row])
    return df.groupby(keys, dropna=False).agg(**named).reset_index()


def count(df: pd.DataFrame, col: str | None = None) -> pd.DataFrame:
    """Row count (or non-null count of ``col``) as a one-row DataFrame."""
    return pd.DataFrame([{"count": int(df[col].count() if col else len(df))}])


def sum_(df: pd.DataFrame, col: str) -> pd.DataFrame:
    return pd.DataFrame([{f"sum_{col}": df[col].sum()}])
