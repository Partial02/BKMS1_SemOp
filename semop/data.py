"""Loading and sampling the CPSC recall listing (recalls_recall_listing.csv)."""

from __future__ import annotations

import html
import re
from pathlib import Path

import pandas as pd

TEXT_COLS = ["Recall Heading", "Name of product", "Description", "Hazard Description", "Incidents"]
KEEP_COLS = ["Recall Number", "Date", "year"] + TEXT_COLS + ["Units"]


def clean_text(v) -> str:
    if v is None or (isinstance(v, float) and v != v):
        return ""
    s = html.unescape(str(v))
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"https?://\S+", "", s)
    return re.sub(r"\s+", " ", s).strip()


def load_recalls(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["year"] = pd.to_datetime(df["Date"], errors="coerce").dt.year.astype("Int64")
    for c in TEXT_COLS:
        df[c] = df[c].map(clean_text)
    df = df[[c for c in KEEP_COLS if c in df.columns]]
    df = df[df["Recall Number"].notna()].drop_duplicates("Recall Number").reset_index(drop=True)
    return df


def year_band(year: int) -> str:
    if year == 2026:
        return "2026"
    if 2016 <= year <= 2025:
        return "2016-2025"
    return "other"


def stratified_sample(df: pd.DataFrame, n_2026: int, n_2016_2025: int, n_other: int, seed: int = 0) -> pd.DataFrame:
    """Year-stratified sample, used to run the unoptimised Q2 plan at small scale."""
    band = df["year"].map(lambda y: year_band(int(y)) if pd.notna(y) else "other")
    parts = []
    for name, n in (("2026", n_2026), ("2016-2025", n_2016_2025), ("other", n_other)):
        pool = df[band == name]
        parts.append(pool.sample(min(n, len(pool)), random_state=seed))
    return pd.concat(parts).sort_index().reset_index(drop=True)


# ---- Q2 left side: the 2026 recalls of gold/q2_gold.csv -------------------------------------------
Q2_LEFT_GOLD = Path(__file__).resolve().parents[1] / "gold" / "q2_gold.csv"


def q2_left_subset(df: pd.DataFrame, ids_path: str | Path | None = None) -> tuple[pd.DataFrame, dict]:
    """Rows for a Q2 run whose left side is fixed: the 2026 recalls listed in ``ids_path``
    (default gold/q2_gold.csv, the 100 labelled recalls) and every 2016-2025 recall.

    Each left recall is still compared with the whole right side, so its decision is the same as in
    a full run; only the number of left recalls shrinks. Cost and time of the full run scale with the
    left side (scripts.evaluate extrapolates by n_left_all / n_left)."""
    path = Path(ids_path) if ids_path else Q2_LEFT_GOLD
    ids = set(pd.read_csv(path, dtype=str)["Recall Number"].str.strip())
    is_2026 = df["year"] == 2026
    left = is_2026 & df["Recall Number"].isin(ids)
    right = df["year"].between(2016, 2025)
    missing = ids - set(df.loc[is_2026, "Recall Number"])
    if missing:
        raise ValueError(f"{len(missing)} ids in {path} are not 2026 recalls of the data: {sorted(missing)[:5]}")
    try:
        shown = str(path.resolve().relative_to(Q2_LEFT_GOLD.parents[1]))
    except ValueError:
        shown = str(path)
    desc = {"q2_left": shown.replace("\\", "/"), "n_left": int(left.sum()), "n_left_all": int(is_2026.sum()),
            "n_right": int(right.sum()), "rows": int((left | right).sum())}
    return df[left | right].reset_index(drop=True), desc
