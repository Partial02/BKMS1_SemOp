"""Tools for hand-made gold labels: label sheets, validation, inter-annotator agreement.

# 1. Label sheet: every 2026 recall with the text a labeller needs and empty label columns
python -m scripts.gold_tools sheet q1 --out gold/sheets/q1_sheet.csv [--prefill gold/q1_gold_draft.csv]
python -m scripts.gold_tools sheet q2 --out gold/sheets/q2_sheet.csv [--candidates gold/q2_pairs_model.csv]
python -m scripts.gold_tools sheet q1 --out gold/sheets/q1_overlap.csv --sample 30   # double-labelled subset

# 2. Check a gold file (columns, ids, label values, coverage); exit code 1 on errors
python -m scripts.gold_tools check q1 gold/q1_gold.csv
python -m scripts.gold_tools check            # gold/q1_gold.csv, gold/q2_gold.csv, gold/annotators/q*_*.csv

# 3. Agreement between two annotators on the rows both labelled (percent and Cohen's kappa)
python -m scripts.gold_tools agree q1 gold/annotators/q1_A.csv gold/annotators/q1_B.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipelines.recalls import HAZARD_LABELS  # noqa: E402
from semop.data import load_recalls  # noqa: E402
from semop.eval.gold import ID, SCHEMA, annotator_agreement, gold_files, load_gold  # noqa: E402

CONTEXT = {
    "q1": ["Date", "Name of product", "Description", "Recall Heading", "Hazard Description", "Incidents"],
    "q2": ["Date", "Name of product", "Description", "Hazard Description"],
}
EXTRA = {"q1": [], "q2": ["matched_recall"]}


def cmd_sheet(args) -> int:
    df = load_recalls(args.data)
    y = df[df["year"] == 2026]
    if args.sample:
        y = y.sample(min(args.sample, len(y)), random_state=args.seed)
    q = args.query
    sheet = y[[ID] + CONTEXT[q]].copy()
    for c in SCHEMA[q]["required"] + EXTRA[q] + ["annotator", "note"]:
        sheet[c] = ""
    if args.prefill:
        pre, chk = load_gold(args.prefill, q)
        print(chk.summary())
        pre = pre.set_index(ID)
        for c in SCHEMA[q]["required"] + [c for c in EXTRA[q] if c in pre.columns]:
            vals = sheet[ID].map(pre[c])
            sheet[c] = vals.where(vals.notna(), "").astype(str).replace({"True": "TRUE", "False": "FALSE"})
    if args.candidates and q == "q2":
        pairs = pd.read_csv(args.candidates)
        hit = pairs[pairs["match"].astype(str).str.lower().isin(["true", "1"])]
        cand = hit.groupby("left_id")["right_id"].agg(lambda s: "; ".join(s.astype(str)))
        right = df.set_index(ID)["Name of product"]
        names = hit.assign(n=hit["right_id"].map(right)).groupby("left_id").apply(
            lambda g: " | ".join(f"{r}: {n}" for r, n in zip(g["right_id"], g["n"])), include_groups=False)
        sheet["model_candidates"] = sheet[ID].map(cand).fillna("")
        sheet["model_candidate_names"] = sheet[ID].map(names).fillna("")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(out, index=False, encoding="utf-8-sig")  # BOM so Excel opens it as UTF-8
    print(f"{len(sheet)} rows -> {out}")
    print(f"Fill: {SCHEMA[q]['required'] + EXTRA[q]}")
    for c, allowed in SCHEMA[q]["labels"].items():
        print(f"  {c}: {allowed}")
    print(f"  {SCHEMA[q]['bool'][0]}: TRUE / FALSE (blank = not labelled yet)")
    return 0


def cmd_check(args) -> int:
    df = load_recalls(args.data)
    targets = [(args.query, args.path)] if args.path else gold_files()
    if args.query and not args.path:
        targets = [t for t in targets if t[0] == args.query]
    if not targets:
        print("No gold file to check (gold/q1_gold.csv, gold/q2_gold.csv, gold/annotators/q*_*.csv not found).")
        return 0
    status = 0
    for q, path in targets:
        gold, chk = load_gold(path, q, data=df)
        print(chk.summary())
        if not chk.ok:
            status = 1
            continue
        if q == "q1":
            child = gold["is_child"]
            print(f"  is_child: {int(child.sum())} true / {int((~child).sum())} false")
            print("  hazard_type (children's products): "
                  + ", ".join(f"{k} {v}" for k, v in gold.loc[child, "hazard_type"].value_counts().items()))
            print("  harm_reported (children's products): "
                  + ", ".join(f"{k} {v}" for k, v in gold.loc[child, "harm_reported"].value_counts().items()))
        else:
            rep = gold["repeated"]
            print(f"  repeated: {int(rep.sum())} / {len(rep)} ({rep.mean():.1%})")
            print("  repeated by hazard_type: " + ", ".join(
                f"{k} {int(v)}" for k, v in gold[rep]["hazard_type"].value_counts().items()))
        unused = sorted(set(HAZARD_LABELS) - set(gold["hazard_type"].dropna()))
        if unused:
            print(f"  hazard labels never used: {unused}")
    return status


def cmd_agree(args) -> int:
    df = load_recalls(args.data)
    frames = []
    for p in (args.a, args.b):
        g, chk = load_gold(p, args.query, data=df)
        print(chk.summary())
        if not chk.ok:
            return 1
        frames.append(g)
    res = annotator_agreement(frames[0], frames[1], args.query)
    print(f"\nRows labelled by both: {res['n_common']}")
    print("| field | n | agreement | Cohen's kappa | disagreeing Recall Numbers |\n|---|---|---|---|---|")
    for f, r in res.items():
        if f == "n_common":
            continue
        agr = "-" if r["agreement"] is None else f"{r['agreement']:.1%}"
        kap = "-" if r["kappa"] is None else f"{r['kappa']:.3f}"
        ids = ", ".join(r["disagree_ids"][:10]) + (" ..." if len(r["disagree_ids"]) > 10 else "")
        print(f"| {f} | {r['n']} | {agr} | {kap} | {ids} |")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/recalls_recall_listing.csv")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sheet", help="write a label sheet of 2026 recalls")
    s.add_argument("query", choices=["q1", "q2"])
    s.add_argument("--out", required=True)
    s.add_argument("--prefill", help="existing gold/draft file whose labels are copied in")
    s.add_argument("--candidates", help="(q2) gold/q2_pairs_model.csv from scripts.build_gold q2")
    s.add_argument("--sample", type=int, help="only N random 2026 recalls (e.g. the double-labelled subset)")
    s.add_argument("--seed", type=int, default=0)

    c = sub.add_parser("check", help="validate gold files")
    c.add_argument("query", nargs="?", choices=["q1", "q2"])
    c.add_argument("path", nargs="?")

    g = sub.add_parser("agree", help="inter-annotator agreement")
    g.add_argument("query", choices=["q1", "q2"])
    g.add_argument("a")
    g.add_argument("b")

    args = ap.parse_args(argv)
    if args.cmd == "check" and args.path and not args.query:
        ap.error("check: give the query (q1/q2) before the path")
    return {"sheet": cmd_sheet, "check": cmd_check, "agree": cmd_agree}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
