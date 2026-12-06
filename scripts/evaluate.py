"""Compute quality, cost and plan-agreement metrics for finished runs, and tabulate the answers.

python -m scripts.evaluate --runs runs --n-all 10114

Gold files default to gold/q1_gold.csv and gold/q2_gold.csv; pass a path to use another file, or
"none" to skip. They are validated and normalised on load (semop.eval.gold). Q1 is scored on every
2026 recall (not listed = not a children's product); Q2 on the recalls listed in its gold file.

Hazard types may have several gold labels. --k (default 3) sets K for the @K scores; @1 is always
reported too (definition in semop.eval.metrics).

--runs takes run directories, glob patterns (expanded here, so they also work in PowerShell)
or parent directories such as ``runs`` (searched recursively, so runs/B0/Q1/<run> etc. are found;
sub-directories named dry_run or gold are skipped unless given directly).
``scripts.run_experiment --evaluate`` calls this automatically on the runs it just made.

Writes to --out:
  report.md       summary tables (also printed)
  metrics.json    everything, per run
  summary.csv     one row per run: cost, quality, optimisation effect
  operators.csv   one row per operator of every run (LLM calls, tokens, cost, parse failures, time)
  q1_answers.csv  Q1 final answer per run: hazard type x (count, harm-reported rate), plus gold
                  (gold counts a multi-label recall under its primary hazard)
  q2_answers.csv  Q2 final answer per run: hazard type x (repeated, new), plus gold (primary hazard)

Agreement and optimisation effect compare each optimised plan (Q1+O1, ...) with the
unoptimised plan of the same query run on the same data (same sample, or both full).
For Q2, if the unoptimised run used a sample, the full-data cost is extrapolated from its
per-call costs (--n-all). A Q2 run with a fixed left side (run_experiment / b3_lotus --q2-left, default:
the 100 recalls of gold/q2_gold.csv against every 2016-2025 recall) is extrapolated to all 2026 recalls
by scaling the left extraction and the join by n_left_all / n_left.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from semop.eval import metrics as M  # noqa: E402
from semop.eval.gold import load_gold, resolve_gold  # noqa: E402

ID = M.ID


def _fmt(v, nd=3):
    if v is None or (isinstance(v, float) and v != v):
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def _pct(v, nd=1):
    return "-" if v is None or v != v else f"{100 * v:.{nd}f}%"


SKIP_DIRS = {"dry_run", "gold", "outputs"}


def find_runs(patterns: list[str]) -> list[Path]:
    """Run directories from paths, globs, or parent directories (searched recursively)."""
    found: list[Path] = []

    def walk(d: Path) -> None:
        for c in sorted(d.iterdir()):
            if not c.is_dir():
                continue
            if (c / "meta.json").exists():
                found.append(c)
            elif c.name not in SKIP_DIRS:
                walk(c)

    for pat in patterns:
        paths = [Path(p) for p in sorted(glob.glob(pat))] if any(ch in pat for ch in "*?[") else [Path(pat)]
        for p in paths:
            if (p / "meta.json").exists():
                found.append(p)
            elif p.is_dir():
                walk(p)
    seen, out = set(), []
    for p in found:
        key = p.resolve()
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def _query(plan: str) -> str:
    return "Q1" if "Q1" in plan else "Q2"


def _is_baseline(plan: str) -> bool:
    return plan.startswith("B")


def _labels(results: dict) -> dict[str, str]:
    """Column label per run: the plan name, plus the run id when a plan appears more than once."""
    plans = [r["plan"] for r in results.values()]
    return {rid: (r["plan"] if plans.count(r["plan"]) == 1 else f"{r['plan']} [{rid.split('_')[0]}]")
            for rid, r in results.items()}


def _change(new, old) -> str:
    if new is None or old in (None, 0):
        return "-"
    return f"{(new - old) / old * 100:+.1f}%"


# --------------------------------------------------------------------------- answers
def q1_answer_table(runs: list[dict], labels: dict[str, str], gold: pd.DataFrame | None) -> pd.DataFrame:
    cols, covered = {}, set()
    for run in runs:
        f = run["final"]
        if f is None or not {"hazard_type", "n", "harm_rate"} <= set(f.columns):
            continue
        cols[labels[run["meta"]["run_id"]]] = f.set_index("hazard_type")[["n", "harm_rate"]]
        if "child_filter" in run["outputs"]:
            covered |= set(run["outputs"]["child_filter"][ID])
    if gold is not None:
        # gold on the recalls the runs saw (all 2026 recalls for full runs, the sampled ones otherwise)
        g = gold[gold[ID].isin(covered)] if covered else gold
        cols["gold"] = M.q1_gold_answer(g).set_index("hazard_type")[["n", "harm_rate"]]
    if not cols:
        return pd.DataFrame()
    table = pd.concat(cols, axis=1)
    table.index.name = "hazard_type"
    for name in cols:
        table[(name, "n")] = table[(name, "n")].fillna(0).astype(int)
    return table.sort_values(table.columns[0], ascending=False)


def q2_answer_table(runs: list[dict], labels: dict[str, str], gold: pd.DataFrame | None) -> pd.DataFrame:
    def per_type(rep: pd.Series, haz: pd.Series) -> pd.DataFrame:
        t = pd.DataFrame({"hazard_type": haz.to_numpy(), "repeated": rep.to_numpy().astype(bool)})
        g = t.groupby("hazard_type")["repeated"].agg(repeated="sum", total="count")
        g["new"] = g["total"] - g["repeated"]
        return g[["repeated", "new"]].astype(int)

    cols, covered = {}, set()
    for run in runs:
        pl = run["outputs"].get("q2_per_left")
        if pl is None:
            continue
        cols[labels[run["meta"]["run_id"]]] = per_type(pl["n_matches"] > 0, pl["hazard_type:left"])
        covered |= set(pl[f"{ID}:left"])
    if gold is not None:
        g = gold[gold[ID].isin(covered)] if covered else gold
        cols["gold"] = per_type(g["repeated"].astype(bool), g["hazard_type"])
    if not cols:
        return pd.DataFrame()
    table = pd.concat(cols, axis=1).fillna(0).astype(int)
    table.index.name = "hazard_type"
    return table.sort_values(table.columns[0], ascending=False)


def _answer_markdown(table: pd.DataFrame, cell) -> list[str]:
    names = list(dict.fromkeys(c[0] for c in table.columns))
    lines = ["| hazard type | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for haz, row in table.iterrows():
        lines.append(f"| {haz} | " + " | ".join(cell(row, n) for n in names) + " |")
    return lines


# --------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="run dirs, globs, or parent dirs (e.g. runs)")
    ap.add_argument("--gold-q1", default="auto", help="path, 'auto' (default) or 'none'")
    ap.add_argument("--gold-q2", default="auto", help="path, 'auto' (default) or 'none'")
    ap.add_argument("--data", default="data/recalls_recall_listing.csv",
                    help="recall data: Q1 gold negatives (2026 recalls not in the file) and id checks")
    ap.add_argument("--k", type=int, default=M.DEFAULT_K, help="K for the multi-label hazard scores (@1 and @K)")
    ap.add_argument("--n-all", type=int, default=None, help="rows in the full data, for Q2 extrapolation")
    ap.add_argument("--out", default="reports")
    args = ap.parse_args(argv)

    run_dirs = find_runs(args.runs)
    if not run_dirs:
        ap.error(f"no run directory with a meta.json found in {args.runs}")
    runs = [M.load_run(r) for r in run_dirs]
    print(f"Evaluating {len(runs)} run(s): " + ", ".join(r["meta"]["run_id"] for r in runs))
    args.gold_q1, args.gold_q2 = resolve_gold("q1", args.gold_q1), resolve_gold("q2", args.gold_q2)
    data = None
    if Path(args.data).exists():
        from semop.data import load_recalls

        data = load_recalls(args.data)
    golds, args.gold_notes = {}, {}
    for q, path in (("q1", args.gold_q1), ("q2", args.gold_q2)):
        if not path:
            golds[q] = None
            continue
        if q == "q1" and data is None:
            ap.error(f"Q1 gold needs the recall data ({args.data} not found); pass --data or --gold-q1 none")
        g, chk = load_gold(path, q, data=data)
        print(chk.summary())
        if not chk.ok:
            ap.error(f"{path} has errors; fix them (python -m scripts.gold_tools check {q} {path}) or pass --gold-{q} none")
        golds[q] = g
        cov = f" of {chk.n_target} 2026 recalls" if chk.n_target else ""
        args.gold_notes[q] = f"`{path}` ({chk.n_labelled} scored{cov})"
    gold_q1, gold_q2 = golds["q1"], golds["q2"]
    ids_2026 = pd.Index(data.loc[data["year"] == 2026, ID]) if data is not None else None

    def base_for(run: dict, q: str) -> dict | None:
        """Unoptimised run of the same query on the same data (same sample, or both full)."""
        key = json.dumps(run["meta"].get("sample"), sort_keys=True)
        return next((r for r in runs if r["meta"]["plan"] == q and r["meta"]["status"] == "ok"
                     and json.dumps(r["meta"].get("sample"), sort_keys=True) == key), None)

    results = {}
    for run in runs:
        plan = run["meta"]["plan"]
        q = _query(plan)
        res = {"run_id": run["meta"]["run_id"], "plan": plan, "query": q, "status": run["meta"]["status"],
               "sample": run["meta"].get("sample"), "cost": M.cost_summary(run)}
        if run["meta"]["status"] == "ok":
            gold = gold_q1 if q == "Q1" else gold_q2
            if gold is not None:
                res["quality"] = (M.q1_metrics if q == "Q1" else M.q2_metrics)(run, gold, k=args.k)
            b = base_for(run, q)
            if b is not None and b is not run and not _is_baseline(plan):
                if q == "Q1":
                    res[f"agreement_vs_{q}"] = M.q1_agreement(b, run, ids_2026)
                else:
                    res[f"agreement_vs_{q}"] = M.q2_agreement(b, run)
                bc = M.cost_summary(b)
                res["vs_unoptimised"] = {"base_run": b["meta"]["run_id"],
                                         **{k: {"base": bc[k], "this": res["cost"][k]}
                                            for k in ("llm_calls", "input_tokens", "output_tokens", "cost_usd",
                                                      "runtime_s")}}
            if "q2_left" in (run["meta"].get("sample") or {}):
                res["full_data_cost_estimate"] = M.extrapolate_q2_left(run)
            elif plan == "Q2" and run["meta"].get("sample") and args.n_all:
                res["full_data_cost_estimate"] = M.extrapolate_q2_baseline(run, args.n_all)
        results[run["meta"]["run_id"]] = res

    labels = _labels(results)
    ok_runs = [r for r in runs if r["meta"]["status"] == "ok"]
    q1_table = q1_answer_table([r for r in ok_runs if _query(r["meta"]["plan"]) == "Q1"], labels, gold_q1)
    q2_table = q2_answer_table([r for r in ok_runs if _query(r["meta"]["plan"]) == "Q2"], labels, gold_q2)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False, default=str),
                                      encoding="utf-8")
    _write_csvs(out, runs, results, q1_table, q2_table, args.k)

    lines = _report(results, labels, q1_table, q2_table, args)
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n-> {out}/report.md, metrics.json, summary.csv, operators.csv, q1_answers.csv, q2_answers.csv")
    return results


def _hazard_cols(hz: dict, fa: dict) -> dict:
    row = {}
    for kk in M.ks_for(hz["k"]):
        row[f"hazard_acc@{kk}"] = hz[f"@{kk}"]["accuracy"]
        row[f"hazard_macro_f1@{kk}"] = hz[f"@{kk}"]["macro_f1"]
        for name in ("count_mae", "top_hazard_match"):
            if f"{name}@{kk}" in fa:
                row[f"{name}@{kk}"] = fa[f"{name}@{kk}"]
    return row


def _write_csvs(out: Path, runs: list[dict], results: dict, q1_table: pd.DataFrame, q2_table: pd.DataFrame,
                k: int) -> None:
    rows = []
    for r in results.values():
        c = r["cost"]
        row = {"run_id": r["run_id"], "plan": r["plan"], "status": r["status"],
               "sample": json.dumps(r["sample"]) if r["sample"] else "full",
               **{k: c[k] for k in ("llm_calls", "input_tokens", "output_tokens", "cost_usd", "runtime_s",
                                    "parse_failure_rate")}}
        q = r.get("quality") or {}
        if "child_filter" in q:
            row.update({"child_precision": q["child_filter"]["precision"], "child_recall": q["child_filter"]["recall"],
                        "child_f1": q["child_filter"]["f1"], **_hazard_cols(q["hazard_type"], q["final_answer"]),
                        "harm_f1": q["harm_reported"]["f1"],
                        "harm_rate_err_pp": q["final_answer"]["harm_rate_abs_err_pp"]})
        if "repeated" in q:
            row.update({"repeated_precision": q["repeated"]["precision"], "repeated_recall": q["repeated"]["recall"],
                        "repeated_f1": q["repeated"]["f1"],
                        "repeated_rate_err_pp": q["final_answer"]["repeated_rate_abs_err_pp"],
                        **_hazard_cols(q["hazard_type"], q["final_answer"])})
        for k, a in (r.get("agreement_vs_Q1") or r.get("agreement_vs_Q2") or {}).items():
            row[f"agreement_{k}"] = a["agreement"]
            row[f"disagree_{k}"] = a["n_disagree"]
        v = r.get("vs_unoptimised")
        if v:
            row["base_run"] = v["base_run"]
            for k in ("llm_calls", "cost_usd", "runtime_s"):
                row[f"{k}_vs_base"] = (v[k]["this"] / v[k]["base"]) if v[k]["base"] else None
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)

    ops = []
    for run in runs:
        if not run["ops"].empty:
            ops.append(run["ops"].assign(run_id=run["meta"]["run_id"], plan=run["meta"]["plan"]))
    if ops:
        df = pd.concat(ops, ignore_index=True)
        front = ["run_id", "plan"]
        df[front + [c for c in df.columns if c not in front]].to_csv(out / "operators.csv", index=False)
    for name, table in (("q1_answers.csv", q1_table), ("q2_answers.csv", q2_table)):
        if not table.empty:
            flat = table.copy()
            flat.columns = [f"{a}|{b}" for a, b in flat.columns]
            flat.to_csv(out / name)


def _report(results: dict, labels: dict[str, str], q1_table: pd.DataFrame, q2_table: pd.DataFrame,
            args) -> list[str]:
    lines = ["# Experiment report", "",
             f"Gold: Q1 = {args.gold_notes.get('q1', '-')}, Q2 = {args.gold_notes.get('q2', '-')}", "", "## Cost", "",
             "| plan | run | status | sample | LLM calls | input tok | output tok | cost (USD) | runtime (s) | parse fail |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in results.values():
        c = r["cost"]
        lines.append(f"| {r['plan']} | {r['run_id']} | {r['status']} | {'yes' if r['sample'] else 'full'} | "
                     f"{_fmt(c['llm_calls'])} | {_fmt(c['input_tokens'])} | {_fmt(c['output_tokens'])} | "
                     f"{_fmt(c['cost_usd'], 4)} | {_fmt(c['runtime_s'], 1)} | {_pct(c['parse_failure_rate'], 2)} |")

    eff = [r for r in results.values() if r.get("vs_unoptimised")]
    if eff:
        lines += ["", "## Optimisation effect (vs the unoptimised plan on the same data)", "",
                  "| plan | LLM calls | cost (USD) | runtime (s) |", "|---|---|---|---|"]
        for r in eff:
            v = r["vs_unoptimised"]
            cells = []
            for k, nd in (("llm_calls", 0), ("cost_usd", 4), ("runtime_s", 1)):
                b, t = v[k]["base"], v[k]["this"]
                fb, ft = (f"{b:,}", f"{t:,}") if nd == 0 else (_fmt(b, nd), _fmt(t, nd))
                cells.append(f"{fb} -> {ft} ({_change(t, b)})")
            lines.append(f"| {r['plan']} | " + " | ".join(cells) + " |")

    lines += ["", "## Cost per LLM operator", "",
              "| plan | operator | rows in -> out | calls | failed calls | input tok | output tok | cost (USD) | time (s) | parse fail |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in results.values():
        for op, o in r["cost"]["per_operator"].items():
            lines.append(f"| {labels[r['run_id']]} | {op} | {o['rows_in']:,} -> {o['rows_out']:,} | {o['calls']:,} | "
                         f"{o['failed_calls']} | {o['input_tokens']:,} | {o['output_tokens']:,} | "
                         f"{_fmt(o['cost_usd'], 4)} | {_fmt(o['runtime_s'], 1)} | {_pct(o['parse_failure_rate'], 2)} |")

    ks = M.ks_for(args.k)
    at = " / ".join(f"@{kk}" for kk in ks)

    def hz_cell(hz: dict) -> str:
        return " / ".join(f"{_fmt(hz[f'@{kk}']['accuracy'])} ({_fmt(hz[f'@{kk}']['macro_f1'])})" for kk in ks)

    q1 = [r for r in results.values() if r["query"] == "Q1" and "quality" in r]
    if q1:
        lines += ["", "## Q1 quality", "",
                  f"Hazard type: accuracy (Macro-F1) {at}; @1 = the primary gold hazard, @{args.k} = one of the first "
                  f"{args.k} gold hazards.", "",
                  f"| plan | 2026 recalls | child F1 (P / R) | hazard acc (Macro-F1) {at} | harm F1 | count MAE {at} | "
                  "harm rate pred / gold (err %p) |", "|---|---|---|---|---|---|---|"]
        for r in q1:
            q = r["quality"]
            cf, fa, hz = q["child_filter"], q["final_answer"], q["hazard_type"]
            mae = " / ".join(_fmt(fa[f"count_mae@{kk}"], 2) for kk in ks)
            lines.append(f"| {labels[r['run_id']]} | {q['evaluated_2026_recalls']} | {_fmt(cf['f1'])} "
                         f"({_fmt(cf['precision'])} / {_fmt(cf['recall'])}) | {hz_cell(hz)} | "
                         f"{_fmt(q['harm_reported']['f1'])} | {mae} | "
                         f"{fa['pred_harm_rate_pct']:.1f}% / {fa['gold_harm_rate_pct']:.1f}% "
                         f"({_fmt(fa['harm_rate_abs_err_pp'], 2)}) |")
    q2 = [r for r in results.values() if r["query"] == "Q2" and "quality" in r]
    if q2:
        lines += ["", "## Q2 quality", "",
                  f"| plan | 2026 recalls | repeated F1 (P / R) | repeated rate pred / gold (err %p) | "
                  f"hazard acc (Macro-F1) {at} | top repeated hazard pred / gold {at} |", "|---|---|---|---|---|---|"]
        for r in q2:
            q = r["quality"]
            rp, fa = q["repeated"], q["final_answer"]
            gold_top = " / ".join(f"{fa[f'gold_top_repeated_hazard@{kk}']} "
                                  f"({'match' if fa[f'top_hazard_match@{kk}'] else 'differ'})" for kk in ks)
            lines.append(f"| {labels[r['run_id']]} | {q['evaluated_2026_recalls']} | {_fmt(rp['f1'])} "
                         f"({_fmt(rp['precision'])} / {_fmt(rp['recall'])}) | {fa['pred_repeated_rate_pct']:.1f}% / "
                         f"{fa['gold_repeated_rate_pct']:.1f}% ({_fmt(fa['repeated_rate_abs_err_pp'], 2)}) | "
                         f"{hz_cell(q['hazard_type'])} | {fa['pred_top_repeated_hazard']} / {gold_top} |")

    agr = [(r, k) for r in results.values() for k in r if k.startswith("agreement_vs_")]
    if agr:
        lines += ["", "## Agreement with the unoptimised plan", "",
                  "| plan | judgement | agreement | n | disagreements |", "|---|---|---|---|---|"]
        for r, k in agr:
            for what, a in r[k].items():
                lines.append(f"| {labels[r['run_id']]} | {what} | {_pct(a['agreement'], 2)} | {a['n']} | "
                             f"{a['n_disagree']} |")

    if not q1_table.empty:
        lines += ["", "## Q1 answer: children's-product recalls in 2026 per hazard type (count, harm reported)", "",
                  "Gold counts a multi-label recall under its primary hazard.", ""]
        lines += _answer_markdown(q1_table, lambda row, n: (
            f"{int(row[(n, 'n')])} ({_pct(row[(n, 'harm_rate')], 0)})" if row[(n, "n")] else "-"))
        totals = []
        for n in dict.fromkeys(c[0] for c in q1_table.columns):
            cnt = q1_table[(n, "n")]
            rate = (cnt * q1_table[(n, "harm_rate")].fillna(0)).sum() / cnt.sum() if cnt.sum() else float("nan")
            totals.append(f"**{int(cnt.sum())} ({_pct(rate, 0)})**")
        lines.append("| **total** | " + " | ".join(totals) + " |")
    if not q2_table.empty:
        lines += ["", "## Q2 answer: 2026 recalls per hazard type (repeated / new)", "",
                  "Gold counts a multi-label recall under its primary hazard.", ""]
        lines += _answer_markdown(q2_table, lambda row, n: f"{row[(n, 'repeated')]} / {row[(n, 'new')]}")
        totals = []
        for n in dict.fromkeys(c[0] for c in q2_table.columns):
            rep, new = int(q2_table[(n, "repeated")].sum()), int(q2_table[(n, "new")].sum())
            totals.append(f"**{rep} / {new} ({_pct(rep / (rep + new) if rep + new else float('nan'))} repeated)**")
        lines.append("| **total** | " + " | ".join(totals) + " |")

    for r in results.values():
        e = r.get("full_data_cost_estimate")
        if e and e.get("basis") == "q2_left":
            lines += ["", f"{r['plan']} on all {e['n_left_all']} 2026 recalls (extrapolated x{e['scale']:.2f} from "
                          f"{r['run_id']}, left side = {e['n_left']} recalls of `{e['q2_left']}`): "
                          f"{e['join_pairs']:,} join pairs, about {e.get('llm_calls', 0):,.0f} LLM calls, "
                          f"${e['total_cost_usd']:.2f}, {e.get('runtime_s', 0) / 3600:.1f} h."]
        elif e:
            lines += ["", f"Q2 unoptimised on full data (extrapolated from {r['run_id']}): "
                          f"{e['join_pairs']:,} join pairs, about ${e['total_cost_usd']:.0f}."]
    return lines


if __name__ == "__main__":
    main()
