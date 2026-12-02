"""Compute quality, cost and plan-agreement metrics for finished runs.

python -m scripts.evaluate --runs runs/2026* --gold-q1 gold/q1_gold.csv --gold-q2 gold/q2_gold.csv

Writes <out>/metrics.json (everything) and <out>/report.md (summary tables).
Agreement is computed against the unoptimised plan of the same query (Q1 or Q2) when
it is among the given runs. For Q2, if the unoptimised run used a sample, the full-data
cost is extrapolated from its per-call costs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from semop.eval import metrics as M  # noqa: E402


def _fmt(v, nd=3):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--gold-q1", default=None)
    ap.add_argument("--gold-q2", default=None)
    ap.add_argument("--n-all", type=int, default=None, help="rows in the full data, for Q2 extrapolation")
    ap.add_argument("--out", default="reports")
    args = ap.parse_args(argv)

    runs = [M.load_run(r) for r in args.runs if (Path(r) / "meta.json").exists()]
    gold_q1 = pd.read_csv(args.gold_q1) if args.gold_q1 else None
    gold_q2 = pd.read_csv(args.gold_q2) if args.gold_q2 else None
    def base_for(run: dict, q: str) -> dict | None:
        """Unoptimised run of the same query on the same data (same sample, or both full)."""
        key = json.dumps(run["meta"].get("sample"), sort_keys=True)
        return next((r for r in runs if r["meta"]["plan"] == q and r["meta"]["status"] == "ok"
                     and json.dumps(r["meta"].get("sample"), sort_keys=True) == key), None)

    results = {}
    for run in runs:
        plan = run["meta"]["plan"]
        res = {"run_id": run["meta"]["run_id"], "plan": plan, "status": run["meta"]["status"],
               "sample": run["meta"].get("sample"), "cost": M.cost_summary(run)}
        if run["meta"]["status"] == "ok":
            if "Q1" in plan:
                if gold_q1 is not None:
                    res["quality"] = M.q1_metrics(run, gold_q1)
                b = base_for(run, "Q1")
                if b is not None and b is not run:
                    ids = pd.Index(gold_q1["Recall Number"]) if gold_q1 is not None else None
                    res["agreement_vs_Q1"] = M.q1_agreement(b, run, ids)
            else:
                if gold_q2 is not None:
                    res["quality"] = M.q2_metrics(run, gold_q2)
                b = base_for(run, "Q2")
                if b is not None and b is not run:
                    res["agreement_vs_Q2"] = M.q2_agreement(b, run)
                if plan == "Q2" and run["meta"].get("sample") and args.n_all:
                    res["full_data_cost_estimate"] = M.extrapolate_q2_baseline(run, args.n_all)
        results[run["meta"]["run_id"]] = res

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False, default=str))

    lines = ["# Experiment report", "", "## Cost", "",
             "| plan | run | sample | LLM calls | input tok | output tok | cost (USD) | runtime (s) | parse fail |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in results.values():
        c = r["cost"]
        lines.append(f"| {r['plan']} | {r['run_id']} | {'yes' if r['sample'] else 'full'} | {c['llm_calls']} | "
                     f"{c['input_tokens']} | {c['output_tokens']} | {_fmt(c['cost_usd'], 4)} | {_fmt(c['runtime_s'], 1)} | "
                     f"{_fmt(c['parse_failure_rate'])} |")
    q1 = [r for r in results.values() if "Q1" in r["plan"] and "quality" in r]
    if q1:
        lines += ["", "## Q1 quality", "",
                  "| plan | child F1 (P / R) | hazard Macro-F1 | count MAE | harm rate err (%p) |", "|---|---|---|---|---|"]
        for r in q1:
            q = r["quality"]
            cf, fa = q["child_filter"], q["final_answer"]
            lines.append(f"| {r['plan']} | {_fmt(cf['f1'])} ({_fmt(cf['precision'])} / {_fmt(cf['recall'])}) | "
                         f"{_fmt(q['hazard_type']['macro_f1'])} | {_fmt(fa['count_mae'], 2)} | "
                         f"{_fmt(fa['harm_rate_abs_err_pp'], 2)} |")
    q2 = [r for r in results.values() if "Q2" in r["plan"] and "quality" in r]
    if q2:
        lines += ["", "## Q2 quality", "",
                  "| plan | 2026 recalls | repeated F1 (P / R) | repeated rate err (%p) | top hazard match |",
                  "|---|---|---|---|---|"]
        for r in q2:
            q = r["quality"]
            rp, fa = q["repeated"], q["final_answer"]
            lines.append(f"| {r['plan']} | {q['evaluated_2026_recalls']} | {_fmt(rp['f1'])} "
                         f"({_fmt(rp['precision'])} / {_fmt(rp['recall'])}) | {_fmt(fa['repeated_rate_abs_err_pp'], 2)} | "
                         f"{fa['top_hazard_match']} |")
    agr = [(r, k) for r in results.values() for k in r if k.startswith("agreement_vs_")]
    if agr:
        lines += ["", "## Agreement with the unoptimised plan", "", "| plan | judgement | agreement | n | disagreements |",
                  "|---|---|---|---|---|"]
        for r, k in agr:
            for what, a in r[k].items():
                lines.append(f"| {r['plan']} | {what} | {_fmt(a['agreement'])} | {a['n']} | {a['n_disagree']} |")
    est = [r for r in results.values() if r.get("full_data_cost_estimate")]
    for r in est:
        e = r["full_data_cost_estimate"]
        lines += ["", f"Q2 unoptimised on full data (extrapolated): {e['join_pairs']:,} join pairs, "
                      f"about ${e['total_cost_usd']:.0f}."]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return results


if __name__ == "__main__":
    main()
