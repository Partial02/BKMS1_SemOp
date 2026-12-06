"""Validate the gold label files (format in semop.eval.gold and gold/README.md).

python -m scripts.gold_tools check                         # gold/q1_gold.csv and gold/q2_gold.csv
python -m scripts.gold_tools check q1 gold/q1_gold.csv     # one file

Prints coverage and label counts; exit code 1 if a file has errors (used by GitHub Actions).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipelines.recalls import HAZARD_LABELS  # noqa: E402
from semop.data import load_recalls  # noqa: E402
from semop.eval.gold import gold_files, load_gold  # noqa: E402


def _counts(s: pd.Series) -> str:
    return ", ".join(f"{k} {int(v)}" for k, v in s.value_counts().items())


def _hazard_lines(types: pd.Series) -> list[str]:
    multi = types.map(len) > 1
    return [f"  primary hazard_type: {_counts(types.map(lambda t: t[0]))}",
            f"  multi-label rows: {int(multi.sum())} / {len(types)}"
            + (f" (up to {int(types.map(len).max())} labels)" if multi.any() else "")]


def cmd_check(args) -> int:
    df = load_recalls(args.data)
    targets = [(args.query, args.path)] if args.path else gold_files()
    if args.query and not args.path:
        targets = [t for t in targets if t[0] == args.query]
    if not targets:
        print("No gold file to check (gold/q1_gold.csv, gold/q2_gold.csv not found).")
        return 0
    status = 0
    for q, path in targets:
        gold, chk = load_gold(path, q, data=df)
        print(chk.summary())
        if not chk.ok:
            status = 1
            continue
        if q == "q1":
            child = gold[gold["is_child"]]
            print(f"  children's products: {len(child)} / {len(gold)} scored 2026 recalls")
            lines = _hazard_lines(child["hazard_types"])
            lines.append(f"  harm_reported: {_counts(child['harm_reported'])}")
            used = child["hazard_types"]
        else:
            rep = gold["repeated"]
            print(f"  repeated: {int(rep.sum())} / {len(rep)} ({rep.mean():.1%})")
            lines = _hazard_lines(gold["hazard_types"])
            lines.append(f"  repeated by primary hazard_type: {_counts(gold.loc[rep, 'hazard_type'])}")
            used = gold["hazard_types"]
        print("\n".join(lines))
        unused = sorted(set(HAZARD_LABELS) - {h for t in used for h in t})
        if unused:
            print(f"  hazard labels never used: {unused}")
    return status


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/recalls_recall_listing.csv")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="validate gold files")
    c.add_argument("query", nargs="?", choices=["q1", "q2"])
    c.add_argument("path", nargs="?")
    args = ap.parse_args(argv)
    if args.path and not args.query:
        ap.error("check: give the query (q1/q2) before the path")
    return cmd_check(args)


if __name__ == "__main__":
    sys.exit(main())
