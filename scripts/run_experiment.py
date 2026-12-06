"""Run one or more experiment plans and write a run directory per plan.

Examples
--------
# Cost estimate without any API call (mock answers, priced as Haiku 5.5)
python -m scripts.run_experiment --plans all --dry-run

# Real run of the four Q1 plans
python -m scripts.run_experiment --plans Q1 Q1+O1 Q1+O2 Q1+O1+O2 --provider anthropic --budget 5

# Q2 unoptimised vs optimised on the same small stratified sample (identity check)
python -m scripts.run_experiment --plans Q2 Q2+O1 --sample 10 300 100 --provider anthropic --budget 10

# Full Q2+O1 (about 1.5M join pairs): drop prompts from the call log to keep it small
python -m scripts.run_experiment --plans Q2+O1 --provider anthropic --no-log-prompts --budget 40

# Add --evaluate to score the new runs right away (scripts.evaluate; report in reports/<timestamp>/)
python -m scripts.run_experiment --plans Q1 Q1+O1 Q1+O2 Q1+O1+O2 --budget 5 --evaluate
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import semop  # noqa: E402
from semop.env import load_env  # noqa: E402
from pipelines.recalls import PLAN_RULES, build_plan  # noqa: E402
from semop.data import load_recalls, q2_left_subset, stratified_sample  # noqa: E402
from semop.llm import MockLLM, make_client  # noqa: E402
from semop.mock import keyword_responder  # noqa: E402
from semop.pricing import PRICES_PER_MTOK, is_priced  # noqa: E402
from semop.runlog import BudgetExceeded, RunLogger  # noqa: E402


def main(argv: list[str] | None = None) -> list[dict]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plans", nargs="+", default=["all"], help=f"{list(PLAN_RULES)} or 'all'")
    ap.add_argument("--data", default="data/recalls_recall_listing.csv")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--provider", choices=["anthropic", "openai", "gemini"], default="anthropic")
    ap.add_argument("--model", default=None, help="default: claude-haiku-5-5 / gpt-6-luna / gemini-2.5-flash-lite")
    ap.add_argument("--effort", default="low", help="low|medium|high|... or 'none' to send no effort parameter")
    ap.add_argument("--thinking", choices=["off", "default", "adaptive"], default="off",
                    help="(anthropic) 'off' (default) disables thinking; 'default' sends nothing "
                         "(Haiku 5.5 then thinks adaptively); 'adaptive' turns it on explicitly")
    ap.add_argument("--price", nargs=2, type=float, metavar=("IN", "OUT"),
                    help="USD per 1M input/output tokens for a model not listed in semop/pricing.py")
    ap.add_argument("--env-file", default=None, help="file with API keys (default: <repo>/.env)")
    ap.add_argument("--concurrency", type=int, default=70,
                    help="requests in flight; 70 = 80%% of 4,000 RPM at ~1.3 s per call. Keep equal across plans")
    ap.add_argument("--rpm", type=int, default=3200,
                    help="cap on requests started per minute, retries included (default 3,200 = 80%% of 4,000 RPM); "
                         "0 = no cap. Not applied to --dry-run")
    ap.add_argument("--max-retries", type=int, default=3)
    ap.add_argument("--budget", type=float, default=None, help="USD; stop a run when reached")
    ap.add_argument("--sample", nargs=3, type=int, metavar=("N2026", "N2016_2025", "NOTHER"),
                    help="year-stratified sample instead of the full data")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--q2-left", default="gold",
                    help="Q2 plans without --sample: left side = the 2026 recalls listed in this file, right side = "
                         "every 2016-2025 recall. 'gold' (default) = gold/q2_gold.csv (100 recalls); 'all' = every "
                         "2026 recall (Q2+O1 then judges about 1.5M pairs)")
    ap.add_argument("--dry-run", action="store_true", help="mock LLM; estimates calls, tokens and cost")
    ap.add_argument("--price-model", default="claude-haiku-5-5", help="price used for --dry-run")
    ap.add_argument("--no-log-prompts", action="store_true")
    ap.add_argument("--no-progress", action="store_true")
    ap.add_argument("--force-full-q2", action="store_true",
                    help="allow the unoptimised Q2 plan on the full data (about 1e8 join pairs)")
    ap.add_argument("--evaluate", action="store_true",
                    help="after the runs, compute metrics on them (scripts.evaluate) and write a report")
    ap.add_argument("--gold-q1", default=None, help="for --evaluate: path, auto (gold/q1_gold.csv) or none")
    ap.add_argument("--gold-q2", default=None, help="for --evaluate: path, auto (gold/q2_gold.csv) or none")
    ap.add_argument("--k", type=int, default=3, help="for --evaluate: K of the multi-label hazard scores (@1, @K)")
    ap.add_argument("--report-out", default=None, help="for --evaluate; default reports/<timestamp>")
    args = ap.parse_args(argv)

    plans = list(PLAN_RULES) if args.plans == ["all"] else args.plans
    load_env(args.env_file)
    if args.dry_run:
        lm = MockLLM(keyword_responder, price_model=args.price_model)
    else:
        lm = make_client(args.provider, args.model, args.effort,
                         thinking=None if args.thinking == "default" else args.thinking)
    if args.price:
        PRICES_PER_MTOK[lm.price_model] = tuple(args.price)
    if not is_priced(lm.price_model):
        ap.error(f"no price for {lm.price_model!r}: add it to semop/pricing.py or pass --price IN OUT "
                 "(otherwise cost is logged as $0 and --budget never stops the run)")
    semop.configure(lm=lm, concurrency=args.concurrency, max_retries=args.max_retries,
                    rpm_limit=None if args.dry_run or not args.rpm else args.rpm,
                    log_prompts=not args.no_log_prompts, progress_bar=not args.no_progress,
                    budget_usd=None if args.dry_run else args.budget)

    df = load_recalls(args.data)
    n_full = len(df)
    sample_desc = None
    if args.sample:
        df = stratified_sample(df, *args.sample, seed=args.seed)
        sample_desc = {"n_2026": args.sample[0], "n_2016_2025": args.sample[1], "n_other": args.sample[2],
                       "seed": args.seed, "rows": len(df)}

    # Q2 without --sample: fixed left side (gold recalls) against the whole 2016-2025 right side
    df_q2, q2_desc = df, sample_desc
    if not args.sample and args.q2_left != "all" and any(n.startswith("Q2") for n in plans):
        df_q2, q2_desc = q2_left_subset(df, None if args.q2_left == "gold" else args.q2_left)

    out_dir = Path(args.out) / ("dry_run" if args.dry_run else "")
    summaries, run_dirs = [], []
    for name in plans:
        data, desc = (df_q2, q2_desc) if name.startswith("Q2") else (df, sample_desc)
        if name == "Q2" and not args.sample and not args.force_full_q2:
            print(f"\n=== Q2 skipped: unsampled it would judge {len(data) ** 2:,} join pairs. Run it with --sample "
                  "and extrapolate (scripts.evaluate --n-all), or pass --force-full-q2.")
            continue
        written, plan = build_plan(name, data)
        logger = RunLogger(out_dir, plan_name=name, log_prompts=not args.no_log_prompts,
                           budget_usd=None if args.dry_run else args.budget)
        meta = {"model": lm.describe(), "dry_run": args.dry_run, "data": args.data, "sample": desc,
                "input_rows": len(data), "concurrency": args.concurrency,
                "rpm_limit": None if args.dry_run or not args.rpm else args.rpm, "rules": list(PLAN_RULES[name]),
                "plan_written": written.explain(), "plan_executed": plan.explain()}
        print(f"\n=== {name} ===\n{plan.explain()}")
        status, final = "ok", None
        try:
            final = plan.execute(logger)
        except BudgetExceeded as e:
            status = f"budget_exceeded: {e}"
            print(status)
        summary = logger.finish(final, meta, status)
        summaries.append(summary)
        run_dirs.append(str(logger.dir))
        print(f"-> {logger.dir}  calls={summary['llm_calls']}  in={summary['input_tokens']}  "
              f"out={summary['output_tokens']}  cost=${summary['cost_usd']:.4f}  time={summary['runtime_s']}s")
        if final is not None:
            print(final.to_string(index=False))
    if args.evaluate and summaries:
        evaluate_runs(run_dirs, args, n_full)
    return summaries


def evaluate_runs(run_dirs: list[str], args, n_all: int) -> None:
    from datetime import datetime

    from scripts.evaluate import main as evaluate_main

    report = args.report_out or str(Path("reports") / datetime.now().strftime("%Y%m%d-%H%M%S"))
    argv = ["--runs", *run_dirs, "--n-all", str(n_all), "--out", report]
    argv += ["--gold-q1", args.gold_q1 or "auto", "--gold-q2", args.gold_q2 or "auto", "--data", args.data,
             "--k", str(args.k)]
    print("\n=== evaluate ===")
    evaluate_main(argv)


if __name__ == "__main__":
    main()
