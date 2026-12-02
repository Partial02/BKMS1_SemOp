"""Loading and sampling the CPSC recall listing (recalls_recall_listing.csv)."""

from __future__ import annotations

import html
import re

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
