"""Gold label files: schema, loading with normalisation, and validation.

q1_gold.csv  Recall Number, hazard_type, harm_reported
             One row per 2026 recall of a children's product. A 2026 recall that is not in the
             file is not a children's product.
q2_gold.csv  Recall Number, repeated, hazard_type   (optional: matched_recall)
             One row per labelled 2026 recall; recalls not in the file are not scored.

hazard_type may hold several labels separated by ';' (e.g. "fall/tip-over; entrapment/strangulation").
The order matters: the first label is the primary hazard. Metrics report @1 (the prediction equals the
primary label) and @K (the prediction is one of the first K labels); see semop.eval.metrics.

Values are normalised on load: booleans accept True/False, TRUE/FALSE, 1/0, yes/no, y/n, t/f, O/X;
labels are matched ignoring case and surrounding spaces. Any other column
(note, source, ...) is ignored.

Loaded frames (load_gold):
  q1  every 2026 recall of the data: Recall Number, is_child (derived: listed or not),
      hazard_type (primary label, NA for non-children's products), hazard_types (tuple), harm_reported
  q2  the listed rows: Recall Number, repeated, hazard_type (primary), hazard_types (tuple), matched_recall
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from pipelines.recalls import HAZARD_LABELS

ID = "Recall Number"
GOLD_DIR = Path(__file__).resolve().parents[2] / "gold"
SEP = re.compile(r"\s*[;|]\s*")

REQUIRED = {"q1": ["hazard_type", "harm_reported"], "q2": ["repeated", "hazard_type"]}

_TRUE = {"true", "1", "1.0", "yes", "y", "t", "o"}
_FALSE = {"false", "0", "0.0", "no", "n", "f", "x"}


@dataclass
class GoldCheck:
    query: str
    path: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    n_rows: int = 0          # rows in the file
    n_labelled: int = 0      # 2026 recalls the gold scores (q1: every 2026 recall)
    n_target: int | None = None  # 2026 recalls in the data

    @property
    def ok(self) -> bool:
        return not self.errors

    def summary(self) -> str:
        cov = f" of {self.n_target} 2026 recalls" if self.n_target else ""
        lines = [f"{self.query.upper()} gold {self.path}: {self.n_labelled} scored{cov} ({self.n_rows} rows in file)"]
        lines += [f"  ERROR   {e}" for e in self.errors]
        lines += [f"  warning {w}" for w in self.warnings]
        return "\n".join(lines)


def _text(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str).str.strip()


def _to_bool(s: pd.Series) -> tuple[pd.Series, pd.Series]:
    """(values as bool or NA, mask of values that could not be read, blanks included)."""
    t = _text(s).str.lower()
    out = pd.Series(pd.NA, index=s.index, dtype="boolean")
    out[t.isin(_TRUE)] = True
    out[t.isin(_FALSE)] = False
    return out, out.isna()


def _to_label(s: pd.Series, allowed: list[str]) -> tuple[pd.Series, pd.Series]:
    canon = {a.lower(): a for a in allowed}
    out = _text(s).str.lower().map(canon)
    return out, out.isna()


def _to_labels(s: pd.Series, allowed: list[str]) -> tuple[pd.Series, pd.Series]:
    """';'-separated labels -> tuple in the written order (duplicates dropped); bad mask (blank or unknown)."""
    canon = {a.lower(): a for a in allowed}

    def parse(v: str):
        parts = [p for p in SEP.split(v.strip().lower()) if p]
        if not parts or any(p not in canon for p in parts):
            return None
        return tuple(dict.fromkeys(canon[p] for p in parts))

    out = _text(s).map(parse)
    return out, out.isna()


def _bad_examples(raw: pd.DataFrame, mask: pd.Series, col: str) -> list[str]:
    return raw.loc[mask[mask].index, col].unique().tolist()[:5]


def load_gold(path: str | Path, query: str, data: pd.DataFrame | None = None) -> tuple[pd.DataFrame, GoldCheck]:
    """Read, normalise and validate a gold file. Returns (frame described in the module docstring, check).

    data: the loaded recall listing (semop.data.load_recalls). Required for q1, whose negatives are the
    2026 recalls not in the file; for q2 it is optional and only used to check the ids.
    """
    query = query.lower()
    chk = GoldCheck(query, str(path))
    raw = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    raw.columns = [c.strip().lstrip("﻿") for c in raw.columns]
    chk.n_rows = len(raw)
    cols = [ID] + REQUIRED[query]
    empty = pd.DataFrame(columns=cols + ["hazard_types"] + (["is_child"] if query == "q1" else []))
    missing = [c for c in cols if c not in raw.columns]
    if missing:
        chk.errors.append(f"missing column(s) {missing}; required: {cols}")
        return empty, chk
    if query == "q1" and data is None:
        chk.errors.append("q1 gold needs the recall data (the 2026 recalls not in the file are the negatives)")
        return empty, chk

    df = raw.copy()
    df[ID] = _text(df[ID])
    df = df[df[ID] != ""]
    dup = df[ID][df[ID].duplicated()].unique().tolist()
    if dup:
        chk.errors.append(f"{len(dup)} duplicated Recall Number(s), e.g. {dup[:5]}")

    if query == "q2":
        df["repeated"], bad = _to_bool(df["repeated"])
        if bad.any():
            chk.errors.append(f"repeated: {int(bad.sum())} value(s) not TRUE/FALSE, "
                              f"e.g. {_bad_examples(raw, bad, 'repeated')}")
    df["hazard_types"], bad = _to_labels(df["hazard_type"], HAZARD_LABELS)
    if bad.any():
        chk.errors.append(f"hazard_type: {int(bad.sum())} value(s) blank or outside the allowed labels, "
                          f"e.g. {_bad_examples(raw, bad, 'hazard_type')}; labels separated by ';', "
                          f"allowed: {HAZARD_LABELS}")
    df["hazard_type"] = df["hazard_types"].map(lambda t: t[0] if isinstance(t, tuple) else pd.NA)
    if query == "q1":
        df["harm_reported"], bad = _to_label(df["harm_reported"], ["yes", "no"])
        if bad.any():
            chk.errors.append(f"harm_reported: {int(bad.sum())} value(s) not yes/no, "
                              f"e.g. {_bad_examples(raw, bad, 'harm_reported')}")
    elif "matched_recall" in df.columns:
        no_ev = df["repeated"].fillna(False).astype(bool) & (_text(df["matched_recall"]) == "")
        if no_ev.any():
            chk.warnings.append(f"{int(no_ev.sum())} repeated row(s) without matched_recall (evidence)")

    if data is not None:
        years = data.set_index(ID)["year"]
        chk.n_target = int((years == 2026).sum())
        unknown = df.loc[~df[ID].isin(years.index), ID].tolist()
        if unknown:
            chk.errors.append(f"{len(unknown)} Recall Number(s) not in the data, e.g. {unknown[:5]}")
        not_2026 = df.loc[df[ID].isin(years.index) & (df[ID].map(years) != 2026), ID].tolist()
        if not_2026:
            chk.errors.append(f"{len(not_2026)} Recall Number(s) not from 2026, e.g. {not_2026[:5]}")
        if query == "q2" and "matched_recall" in df.columns:
            ids = _text(df["matched_recall"]).str.split(r"[;,\s]+").explode().str.strip()
            ids = ids[ids != ""]
            bad_ev = ids[~ids.map(years).between(2016, 2025).fillna(False).astype(bool)].tolist()
            if bad_ev:
                chk.warnings.append(f"{len(bad_ev)} matched_recall id(s) not a 2016-2025 recall, e.g. {bad_ev[:5]}")

    if not chk.ok:
        return empty, chk

    if query == "q2":
        out = df.assign(repeated=df["repeated"].astype(bool))
        keep = [ID, "repeated", "hazard_type", "hazard_types"] + (["matched_recall"] if "matched_recall" in df else [])
        out = out[keep].reset_index(drop=True)
    else:
        # every 2026 recall: listed -> children's product, not listed -> not
        listed = df.set_index(ID)
        out = pd.DataFrame({ID: data.loc[data["year"] == 2026, ID].to_numpy()})
        out["is_child"] = out[ID].isin(listed.index)
        for c in ("hazard_type", "hazard_types", "harm_reported"):
            out[c] = out[ID].map(listed[c])
        out["hazard_type"] = out["hazard_type"].astype(object).where(out["is_child"], pd.NA)
    chk.n_labelled = len(out)
    return out, chk


def _short(p: Path) -> str:
    try:
        return p.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return str(p)


def resolve_gold(query: str, arg: str | None) -> str | None:
    """Gold path from a CLI argument: a path, 'none', or None/'auto' (gold/qN_gold.csv if it exists)."""
    if arg is not None and arg.lower() != "auto":
        return None if arg.lower() == "none" else arg
    final = GOLD_DIR / f"{query.lower()}_gold.csv"
    return _short(final) if final.exists() else None


def gold_files() -> list[tuple[str, str]]:
    """(query, path) of the committed gold files gold/q1_gold.csv and gold/q2_gold.csv."""
    return [(q, _short(GOLD_DIR / f"{q}_gold.csv")) for q in ("q1", "q2") if (GOLD_DIR / f"{q}_gold.csv").exists()]
