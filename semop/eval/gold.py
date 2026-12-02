"""Gold label files: schema, loading with normalisation, validation, and inter-annotator agreement.

Gold files are hand-edited (often in Excel / Google Sheets), so values are normalised on load:
booleans accept True/False, TRUE/FALSE, 1/0, yes/no, y/n, t/f, O/X; labels are matched to the
allowed values ignoring case and surrounding spaces. A row whose required label is blank is
treated as "not labelled yet" and left out, so a partly labelled file can already be scored.

q1_gold.csv  Recall Number, is_child, hazard_type, harm_reported
             hazard_type / harm_reported are required only where is_child is true.
q2_gold.csv  Recall Number, repeated, hazard_type
             optional: matched_recall (a 2016-2025 Recall Number that shows the repeat)
Any other column (note, annotator, source, context copied from the label sheet) is ignored.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from pipelines.recalls import HAZARD_LABELS

ID = "Recall Number"
GOLD_DIR = Path(__file__).resolve().parents[2] / "gold"

SCHEMA = {
    "q1": {"required": ["is_child", "hazard_type", "harm_reported"], "bool": ["is_child"],
           "labels": {"hazard_type": HAZARD_LABELS, "harm_reported": ["yes", "no"]}},
    "q2": {"required": ["repeated", "hazard_type"], "bool": ["repeated"],
           "labels": {"hazard_type": HAZARD_LABELS}},
}

_TRUE = {"true", "1", "1.0", "yes", "y", "t", "o"}
_FALSE = {"false", "0", "0.0", "no", "n", "f", "x"}


@dataclass
class GoldCheck:
    query: str
    path: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    n_rows: int = 0
    n_labelled: int = 0
    n_target: int | None = None  # 2026 recalls in the data

    @property
    def ok(self) -> bool:
        return not self.errors

    def summary(self) -> str:
        cov = f" of {self.n_target} 2026 recalls" if self.n_target else ""
        lines = [f"{self.query.upper()} gold {self.path}: {self.n_labelled} labelled{cov} ({self.n_rows} rows in file)"]
        lines += [f"  ERROR   {e}" for e in self.errors]
        lines += [f"  warning {w}" for w in self.warnings]
        return "\n".join(lines)


def _blank(s: pd.Series) -> pd.Series:
    return s.isna() | s.astype(str).str.strip().isin(["", "nan", "None", "NaN"])


def _to_bool(s: pd.Series) -> tuple[pd.Series, pd.Series]:
    """(values as bool or NA, mask of non-blank values that could not be read)."""
    if s.dtype == bool:
        return s.astype("boolean"), pd.Series(False, index=s.index)
    t = s.astype(str).str.strip().str.lower()
    out = pd.Series(pd.NA, index=s.index, dtype="boolean")
    out[t.isin(_TRUE)] = True
    out[t.isin(_FALSE)] = False
    bad = ~_blank(s) & out.isna()
    return out, bad


def _to_label(s: pd.Series, allowed: list[str]) -> tuple[pd.Series, pd.Series]:
    canon = {a.lower(): a for a in allowed}
    t = s.astype(str).str.strip().str.lower()
    out = t.map(canon)
    out[_blank(s)] = pd.NA
    bad = ~_blank(s) & out.isna()
    return out, bad


def load_gold(path: str | Path, query: str, data: pd.DataFrame | None = None) -> tuple[pd.DataFrame, GoldCheck]:
    """Read, normalise and validate a gold file. Returns (labelled rows only, check result).

    data: the loaded recall listing (semop.data.load_recalls); when given, ids are checked against it.
    """
    query = query.lower()
    spec = SCHEMA[query]
    chk = GoldCheck(query, str(path))
    raw = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    raw.columns = [c.strip().lstrip("﻿") for c in raw.columns]
    chk.n_rows = len(raw)
    missing = [c for c in [ID] + spec["required"] if c not in raw.columns]
    if missing:
        chk.errors.append(f"missing column(s) {missing}; required: {[ID] + spec['required']}")
        return pd.DataFrame(columns=[ID] + spec["required"]), chk

    df = raw.copy()
    df[ID] = df[ID].str.strip()
    df = df[df[ID] != ""]
    dup = df[ID][df[ID].duplicated()].unique().tolist()
    if dup:
        chk.errors.append(f"{len(dup)} duplicated Recall Number(s), e.g. {dup[:5]}")

    for col in spec["bool"]:
        df[col], bad = _to_bool(df[col])
        if bad.any():
            chk.errors.append(f"{col}: {int(bad.sum())} value(s) not readable as true/false, "
                              f"e.g. {raw.loc[bad[bad].index, col].unique().tolist()[:5]}")
    for col, allowed in spec["labels"].items():
        df[col], bad = _to_label(df[col], allowed)
        if bad.any():
            chk.errors.append(f"{col}: {int(bad.sum())} value(s) outside the allowed labels, "
                              f"e.g. {raw.loc[bad[bad].index, col].unique().tolist()[:5]}; allowed: {allowed}")

    key = spec["bool"][0]
    unlabelled = df[key].isna()
    if unlabelled.any():
        chk.warnings.append(f"{int(unlabelled.sum())} row(s) with blank {key}: not labelled yet, left out")
    df = df[~unlabelled]

    if query == "q1":
        child = df["is_child"].astype(bool)
        for col in ("hazard_type", "harm_reported"):
            gap = child & df[col].isna()
            if gap.any():
                chk.warnings.append(f"{int(gap.sum())} children's product row(s) with blank {col}, e.g. "
                                    f"{df.loc[gap, ID].tolist()[:5]}: counted for is_child only")
    else:
        gap = df["hazard_type"].isna()
        if gap.any():
            chk.warnings.append(f"{int(gap.sum())} row(s) with blank hazard_type: counted for repeated only")
        if "matched_recall" in df.columns:
            no_ev = df["repeated"].astype(bool) & _blank(df["matched_recall"])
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
            ev = df.loc[~_blank(df["matched_recall"]), ["matched_recall"]]
            ids = ev["matched_recall"].str.split(r"[;,\s]+").explode().str.strip()
            ids = ids[ids != ""]
            bad = ids[~ids.map(years).between(2016, 2025).fillna(False).astype(bool)].tolist()
            if bad:
                chk.warnings.append(f"{len(bad)} matched_recall id(s) not a 2016-2025 recall, e.g. {bad[:5]}")

    chk.n_labelled = len(df)
    out = df.copy()
    for col in spec["bool"]:
        out[col] = out[col].astype(bool)
    return out.reset_index(drop=True), chk


def _short(p: Path) -> str:
    try:
        return p.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return str(p)


def resolve_gold(query: str, arg: str | None, allow_draft: bool = True) -> str | None:
    """Gold path from a CLI argument: a path, 'none', or None/'auto' (gold/qN_gold.csv, else the Q1 draft)."""
    if arg is not None and arg.lower() != "auto":
        return None if arg.lower() == "none" else arg
    final = GOLD_DIR / f"{query.lower()}_gold.csv"
    if final.exists():
        return _short(final)
    draft = GOLD_DIR / f"{query.lower()}_gold_draft.csv"
    if allow_draft and draft.exists():
        print(f"Note: {final.name} not found; using the unreviewed {draft.name}.")
        return _short(draft)
    return None


def gold_files() -> list[tuple[str, str]]:
    """(query, path) of the committed gold files: gold/qN_gold.csv and gold/annotators/qN_*.csv."""
    out = []
    for q in ("q1", "q2"):
        if (GOLD_DIR / f"{q}_gold.csv").exists():
            out.append((q, _short(GOLD_DIR / f"{q}_gold.csv")))
        out += [(q, _short(p)) for p in sorted((GOLD_DIR / "annotators").glob(f"{q}_*.csv"))]
    return out


# --------------------------------------------------------------------------- agreement
def cohen_kappa(a: pd.Series, b: pd.Series) -> float | None:
    a, b = a.astype(str), b.astype(str)
    n = len(a)
    if n == 0:
        return None
    po = float((a.to_numpy() == b.to_numpy()).mean())
    labels = set(a) | set(b)
    pe = sum((a == lab).mean() * (b == lab).mean() for lab in labels)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def annotator_agreement(a: pd.DataFrame, b: pd.DataFrame, query: str) -> dict:
    """Agreement between two annotators' gold files on the rows both labelled."""
    m = a.merge(b, on=ID, suffixes=("_a", "_b"))
    out = {"n_common": int(len(m))}
    fields = ["is_child", "hazard_type", "harm_reported"] if query == "q1" else ["repeated", "hazard_type"]
    for f in fields:
        rows = m
        if query == "q1" and f != "is_child":  # attribute labels only where both say children's product
            rows = m[m["is_child_a"].astype(bool) & m["is_child_b"].astype(bool)]
        rows = rows[rows[f"{f}_a"].notna() & rows[f"{f}_b"].notna()]
        same = rows[f"{f}_a"].astype(str) == rows[f"{f}_b"].astype(str)
        out[f] = {"n": int(len(rows)), "agreement": float(same.mean()) if len(rows) else None,
                  "kappa": cohen_kappa(rows[f"{f}_a"], rows[f"{f}_b"]),
                  "disagree_ids": rows.loc[~same, ID].tolist()}
    return out
