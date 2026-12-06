"""Helpers for building gold labels with a second, stronger model, followed by human review.

q1  Label every 2026 recall (children's product?, hazard_type, harm_reported) with --model (default
    claude-sonnet-5-5); the children's products go to gold/q1_gold_model.csv in the q1_gold.csv format.
    If gold/q1_gold.csv exists, the recalls where the model disagrees with it (children's product,
    hazard type not among the gold labels, harm reported) go to gold/q1_review.csv.

    python -m scripts.build_gold q1 --budget 3

q2  Build a candidate pool of (2026 recall, 2016-2025 recall) pairs: every pair any given
    run matched, plus the top-k TF-IDF neighbours of each 2026 recall (product name, hazard).
    Pairs are judged with --model; a 2026 recall is "repeated" if any candidate is judged a match.
    Recall outside the pool is not measurable (pooling, as in IR evaluation).

    python -m scripts.build_gold q2 --runs runs/<Q2+O1 run> --topk 10 --budget 15

Both write drafts; review a sample by hand before using them as gold.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import semop  # noqa: E402
from pipelines import recalls as Q  # noqa: E402
from semop.data import load_recalls  # noqa: E402
from semop.env import load_env  # noqa: E402
from semop.eval.gold import load_gold  # noqa: E402
from semop.llm import make_client  # noqa: E402
from semop.runlog import RunLogger  # noqa: E402

ID = "Recall Number"


def gold_q1(args, df: pd.DataFrame) -> None:
    y = df[df["year"] == 2026]
    logger = RunLogger(args.out_runs, plan_name="gold_q1", log_prompts=True, budget_usd=args.budget)
    rec = logger.op("SemFilter", "gold child", "child_filter")
    child = semop.sem_filter(y, Q.CHILD_PRODUCT, return_all=True, out_col="is_child", rec=rec)
    rec.finish(len(y), len(child))
    rec = logger.op("SemExtract", "gold extract", "q1_extract")
    ext = semop.sem_extract(child[child["is_child"]], Q.Q1_EXTRACT_INPUT, Q.Q1_EXTRACT_OUTPUT,
                            allowed_values=Q.Q1_ALLOWED, rec=rec)
    rec.finish(int(child["is_child"].sum()), len(ext))
    lab = child[[ID, "is_child"]].merge(ext[[ID, "hazard_type", "harm_reported"]], on=ID, how="left")
    logger.finish(lab, {"model": semop.settings.lm.describe()})
    model = lab[lab["is_child"]][[ID, "hazard_type", "harm_reported"]]
    model.to_csv(Path(args.gold_dir) / "q1_gold_model.csv", index=False)
    gold_path = Path(args.gold_dir) / "q1_gold.csv"
    if gold_path.exists():
        gold, chk = load_gold(gold_path, "q1", data=df)
        if not chk.ok:
            print(chk.summary())
            return
        m = gold.merge(lab, on=ID, how="left", suffixes=("_gold", "_model"))
        m["is_child_model"] = m["is_child_model"].fillna(False).astype(bool)
        both = m["is_child_gold"] & m["is_child_model"]
        hz_off = [isinstance(h, str) and h not in g if isinstance(g, tuple) else False
                  for g, h in zip(m["hazard_types"], m["hazard_type_model"])]
        diff = (m["is_child_gold"] != m["is_child_model"]) | (
            both & (pd.Series(hz_off, index=m.index) | (m["harm_reported_gold"] != m["harm_reported_model"])))
        review = m[diff].drop(columns=["hazard_types"]).merge(y, on=ID)
        review.to_csv(Path(args.gold_dir) / "q1_review.csv", index=False)
        print(f"{int(diff.sum())} of {len(m)} rows disagree -> {args.gold_dir}/q1_review.csv")


def _tfidf_candidates(left: pd.DataFrame, right: pd.DataFrame, k: int) -> pd.DataFrame:
    from sklearn.feature_extraction.text import TfidfVectorizer

    text = lambda d: (d["Name of product"] + " " + d["Hazard Description"]).fillna("")  # noqa: E731
    vec = TfidfVectorizer(stop_words="english", min_df=1).fit(pd.concat([text(left), text(right)]))
    sim = vec.transform(text(left)) @ vec.transform(text(right)).T
    rows = []
    for i in range(sim.shape[0]):
        row = sim.getrow(i).toarray().ravel()
        for j in row.argsort()[::-1][:k]:
            rows.append((left[ID].iloc[i], right[ID].iloc[j]))
    return pd.DataFrame(rows, columns=["left_id", "right_id"])


def gold_q2(args, df: pd.DataFrame) -> None:
    left = df[df["year"] == 2026].reset_index(drop=True)
    right = df[df["year"].between(2016, 2025)].reset_index(drop=True)
    pools = [_tfidf_candidates(left, right, args.topk)]
    for r in args.runs or []:
        for p in Path(r, "outputs").glob("*_q2_join.csv*"):
            j = pd.read_csv(p)
            pools.append(j[j["decision"].astype(bool)][["left_id", "right_id"]])
    cand = pd.concat(pools).drop_duplicates()
    cand = cand[cand["left_id"].isin(left[ID]) & cand["right_id"].isin(right[ID])]
    cols = [ID, "Name of product", "Description", "Hazard Description"]
    pairs = (cand.merge(left[cols].add_suffix(":left"), left_on="left_id", right_on=f"{ID}:left")
                 .merge(right[cols].add_suffix(":right"), left_on="right_id", right_on=f"{ID}:right"))
    pairs[ID] = pairs["left_id"] + "|" + pairs["right_id"]
    instr = ("{Name of product:left} ({Hazard Description:left}) and {Name of product:right} "
             "({Hazard Description:right}) are the same kind of product recalled for the same way of causing harm.")
    logger = RunLogger(args.out_runs, plan_name="gold_q2", log_prompts=True, budget_usd=args.budget)
    rec = logger.op("SemFilter", "gold pairs", "q2_pairs")
    judged = semop.sem_filter(pairs, instr, return_all=True, out_col="match", rec=rec)
    rec.finish(len(pairs), len(judged))
    rep = judged.groupby("left_id")["match"].any()
    rec = logger.op("SemExtract", "gold hazard", "q2_hazard")
    haz = semop.sem_extract(left, Q.Q2_EXTRACT_INPUT, {"hazard_type": Q.Q2_EXTRACT_OUTPUT["hazard_type"]},
                            allowed_values=Q.Q2_ALLOWED, rec=rec)
    rec.finish(len(left), len(haz))
    gold = haz[[ID, "hazard_type"]].assign(repeated=haz[ID].map(rep).fillna(False).astype(bool))
    logger.finish(judged[["left_id", "right_id", "match"]], {"model": semop.settings.lm.describe(),
                                                             "candidates": len(pairs)})
    judged[["left_id", "right_id", "match"]].to_csv(Path(args.gold_dir) / "q2_pairs_model.csv", index=False)
    print(f"{len(pairs)} candidate pairs judged; {gold['repeated'].mean():.1%} of 2026 recalls repeated")
    gold.to_csv(Path(args.gold_dir) / "q2_gold_model.csv", index=False)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which", choices=["q1", "q2"])
    ap.add_argument("--data", default="data/recalls_recall_listing.csv")
    ap.add_argument("--provider", default="anthropic", choices=["anthropic", "openai", "gemini"])
    ap.add_argument("--model", default="claude-sonnet-5-5")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--budget", type=float, default=None)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--runs", nargs="*", help="(q2) run dirs whose matched pairs join the pool")
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--gold-dir", default="gold")
    ap.add_argument("--out-runs", default="runs/gold")
    args = ap.parse_args(argv)
    load_env()
    semop.configure(lm=make_client(args.provider, args.model, args.effort), concurrency=args.concurrency,
                    budget_usd=args.budget)
    df = load_recalls(args.data)
    (gold_q1 if args.which == "q1" else gold_q2)(args, df)


if __name__ == "__main__":
    main()
