"""B3: the same Q1 / Q2 in LOTUS, as a public reference implementation (baseline only).

LOTUS needs pandas<3 and numpy<2, so it lives in its own virtual environment:

    python -m venv .venv-b3
    .\\.venv-b3\\Scripts\\Activate.ps1                 # macOS/Linux: source .venv-b3/bin/activate
    pip install -r requirements-b3.txt

    python -m baselines.b3_lotus --query q1                             # Claude Haiku 5.5 (key from .env)
    python -m baselines.b3_lotus --query q1 --sample 20 0 0 --budget 0.05 --out runs_smoke   # smoke test
    python -m baselines.b3_lotus --query q2 --budget 10                 # Q2 (cascade): 100 gold recalls x all 2016-25
    python -m baselines.b3_lotus --query q2 --no-cascade --sample 10 300 0 --budget 2

Plans (already in the optimised order, as agreed for B3):
  Q1  filter(2026) -> sem_filter(children's product) -> sem_extract(hazard_type, harm_reported) -> groupby
      (no filter cascade: our system has no model cascade)
  Q2  filter(2026) / filter(2016-2025) -> sem_extract(product_type, hazard_mechanism, hazard_type; both sides)
      -> assign(summary) -> sem_join(summary:left, summary:right) -> left join via merge -> groupby
      LOTUS sem_join reads one column per side (hence `summary`) and is inner-only (hence the merge).
      By default the join uses LOTUS's cascade with an embedding proxy (--no-cascade for the plain join).

Settings kept equal to our engine where LOTUS allows it: no cache, the same concurrency
(--concurrency, LOTUS max_batch_size) and requests-per-minute cap (--rpm, LOTUS rate_limit), max_tokens 1024, a parse failure counts as False
(sem_filter/sem_join default=False; LOTUS's default is True) and an out-of-list hazard label
becomes "other". temperature is not sent (Claude Haiku 5.5 rejects it).

Q2 without --sample uses the same fixed left side as scripts.run_experiment (--q2-left, default the
100 recalls of gold/q2_gold.csv, against every 2016-2025 recall).

Writes runs/B3/Q1/<id>_B3-Q1 or runs/B3/Q2/<id>_B3-Q2 with the same tags as our plans (child_filter, q1_extract,
q1_final, q2_extract, q2_per_left, q2_final) and one operators.csv row per LOTUS operator, so
scripts/evaluate.py can score it next to the LLM plans.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipelines import recalls as Q  # noqa: E402
from semop.data import load_recalls, q2_left_subset, stratified_sample  # noqa: E402
from semop.env import load_env  # noqa: E402
from semop.parsing import parse_json_object  # noqa: E402
from semop.pricing import cost_usd, is_priced  # noqa: E402
from semop.runlog import new_run_dir  # noqa: E402

ID = "Recall Number"


class Tracker:
    """Per-operator LLM calls, tokens, cost and wall time, read from the LOTUS LM's counters."""

    def __init__(self, lm, price_model: str):
        self.lm, self.price_model, self.rows = lm, price_model, []

    def _snap(self):
        u = self.lm.stats.physical_usage
        return self.lm.n_calls, u.prompt_tokens, u.completion_tokens, u.total_cost

    def run(self, tag: str, op_type: str, rows_in: int, fn):
        c0, i0, o0, k0 = self._snap()
        t0 = time.perf_counter()
        try:
            return fn()
        finally:
            c1, i1, o1, k1 = self._snap()
            calls, tin, tout = c1 - c0, i1 - i0, o1 - o0
            self.rows.append({
                "op_id": f"{len(self.rows) + 1:02d}_{op_type}", "op_type": op_type, "tag": tag, "rows_in": rows_in,
                "rows_out": None, "llm_calls": calls, "failed_calls": 0, "input_tokens": tin, "output_tokens": tout,
                # our price table (same as the LLM runs) when the model is listed, else LiteLLM's
                "cost_usd": cost_usd(self.price_model, tin, tout) if is_priced(self.price_model) else k1 - k0,
                "litellm_cost_usd": k1 - k0, "runtime_s": round(time.perf_counter() - t0, 3),
                "parse_failure_rate": None})

    def last(self, **kw):
        self.rows[-1].update(kw)


def make_lm(args):
    from lotus.models import LM
    from lotus.types import UsageLimit

    class CountingLM(LM):
        n_calls = 0

        def __call__(self, messages, *a, **kw):
            type(self).n_calls += len(messages)
            return super().__call__(messages, *a, **kw)

    extra = {}
    provider = args.model.split("/", 1)[0] if "/" in args.model else ""
    if provider == "anthropic":
        if args.effort != "none":
            extra["output_config"] = {"effort": args.effort}
        if args.thinking == "off":
            extra["thinking"] = {"type": "disabled"}
    elif args.effort != "none":
        extra["reasoning_effort"] = args.effort
    limit = UsageLimit(total_cost_limit=args.budget) if args.budget else UsageLimit()
    lm = CountingLM(model=args.model, max_tokens=1024, max_batch_size=args.concurrency,
                    rate_limit=args.rpm or None, physical_usage_limit=limit, **extra)
    lm.kwargs.pop("temperature", None)  # Claude Haiku 5.5 returns 400 for temperature
    return lm


def _labels(desc: str, allowed: list[str]) -> str:
    return f"{desc} Use exactly one of: {', '.join(allowed)}."


def _normalise(s: pd.Series, allowed: list[str], default: str) -> tuple[pd.Series, pd.Series]:
    """Same rule as our engine: case/space differences allowed, anything else -> default (parse failure)."""
    canon = {a.lower(): a for a in allowed}
    raw = s.astype("string").str.strip().str.lower()
    ok = raw.isin(list(canon))
    return raw.map(canon).where(ok, default), ok


def _extract_post(answers: list[str], model, cot_reasoning: bool = False):
    """LOTUS's extract postprocessor with our engine's JSON rule (semop.parsing): ```json fences and text
    around the object are allowed. LOTUS's default json.loads fails on the fenced answers Haiku 5.5 gives,
    which turned every Q2 extraction into a parse failure."""
    from lotus.sem_ops.postprocessors import extract_postprocess
    from lotus.types import SemanticExtractPostprocessOutput

    if cot_reasoning:
        return extract_postprocess(answers, model, cot_reasoning)
    outs = [{k: str(v) for k, v in (parse_json_object(a) or {}).items()} for a in answers]
    return SemanticExtractPostprocessOutput(raw_outputs=answers, outputs=outs, explanations=[None] * len(answers))


def run_q1(df, tr: Tracker):
    y = df[df["year"] == 2026]
    child = tr.run("child_filter", "SemFilter", len(y),
                   lambda: y.sem_filter(Q.CHILD_PRODUCT, return_all=True, default=False, suffix="_child"))
    child["decision"] = child["_child"].astype(bool)
    kids = child[child["decision"]].drop(columns=["_child", "decision"])
    tr.last(rows_out=len(kids))
    out_cols = {"hazard_type": _labels(Q.Q1_EXTRACT_OUTPUT["hazard_type"], Q.HAZARD_LABELS),
                "harm_reported": _labels(Q.Q1_EXTRACT_OUTPUT["harm_reported"], ["yes", "no"])}
    ext = tr.run("q1_extract", "SemExtract", len(kids), lambda: kids.sem_extract(Q.Q1_EXTRACT_INPUT, out_cols,
                                                     postprocessor=_extract_post))
    for col in out_cols:
        if col not in ext.columns:
            ext[col] = None
    ext["hazard_type"], ok_h = _normalise(ext["hazard_type"], Q.HAZARD_LABELS, "other")
    ext["harm_reported"], ok_r = _normalise(ext["harm_reported"], ["yes", "no"], "no")
    ext["parse_ok"] = ok_h & ok_r
    tr.last(rows_out=len(ext), parse_failure_rate=float((~ext["parse_ok"]).mean()) if len(ext) else None)
    final = (ext.assign(harm=ext["harm_reported"].eq("yes"))
                .groupby("hazard_type").agg(n=(ID, "count"), harm_rate=("harm", "mean")).reset_index()
                .sort_values("n", ascending=False))
    outputs = {"child_filter": child[[ID, "decision"]],
               "q1_extract": ext[[ID, "hazard_type", "harm_reported", "parse_ok"]], "q1_final": final}
    return outputs, final, {}


def run_q2(df, tr: Tracker, cascade: bool, recall_target: float, precision_target: float):
    from lotus.types import CascadeArgs, ProxyModel

    out_cols = {"product_type": Q.Q2_EXTRACT_OUTPUT["product_type"],
                "hazard_mechanism": Q.Q2_EXTRACT_OUTPUT["hazard_mechanism"],
                "hazard_type": _labels(Q.Q2_EXTRACT_OUTPUT["hazard_type"], Q.HAZARD_LABELS)}
    sides = {}
    for side, frame in (("left", df[df["year"] == 2026]), ("right", df[df["year"].between(2016, 2025)])):
        t = tr.run("q2_extract", "SemExtract", len(frame), lambda f=frame: f.sem_extract(Q.Q2_EXTRACT_INPUT, out_cols,
                                                                      postprocessor=_extract_post))
        for col in out_cols:
            if col not in t.columns:
                t[col] = None
        t["hazard_type"], ok = _normalise(t["hazard_type"], Q.HAZARD_LABELS, "other")
        t["parse_ok"] = ok & t["product_type"].notna() & t["hazard_mechanism"].notna()
        t["summary"] = t["product_type"].fillna("").astype(str) + " that " + t["hazard_mechanism"].fillna("").astype(str)
        tr.last(rows_out=len(t), parse_failure_rate=float((~t["parse_ok"]).mean()) if len(t) else None)
        sides[side] = t
    left, right = sides["left"], sides["right"]

    instr = ("{summary:left} and {summary:right} describe the same kind of product "
             "recalled for the same way of causing harm")
    kwargs = {"default": False}
    if cascade:
        kwargs.update(cascade_args=CascadeArgs(recall_target=recall_target, precision_target=precision_target,
                                               proxy_model=ProxyModel.EMBEDDING_MODEL), return_stats=True)
    res = tr.run("q2_join", "SemJoin", len(left) * len(right),
                 lambda: left[[ID, "summary", "hazard_type"]].sem_join(right[[ID, "summary"]], instr, **kwargs))
    pairs, stats = res if isinstance(res, tuple) else (res, {})
    tr.last(rows_out=len(pairs))
    lcol = f"{ID}:left" if f"{ID}:left" in pairs.columns else ID
    rcol = f"{ID}:right" if f"{ID}:right" in pairs.columns else ID
    n = pairs.groupby(lcol)[rcol].count()
    per_left = left[[ID, "hazard_type"]].rename(columns={ID: f"{ID}:left", "hazard_type": "hazard_type:left"})
    per_left["n_matches"] = per_left[f"{ID}:left"].map(n).fillna(0).astype(int)  # left join via merge
    final = (per_left.assign(repeated=per_left["n_matches"] > 0)
                     .groupby(["repeated", "hazard_type:left"]).size().rename("n").reset_index())
    extract = pd.concat([left, right])[[ID, "product_type", "hazard_mechanism", "hazard_type", "parse_ok"]]
    return {"q2_extract": extract, "q2_per_left": per_left, "q2_final": final}, final, stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--query", choices=["q1", "q2"], required=True)
    ap.add_argument("--model", default="anthropic/claude-haiku-5-5",
                    help="LiteLLM model name, e.g. anthropic/claude-haiku-5-5, openai/gpt-6-luna, "
                         "gemini/gemini-2.5-flash-lite")
    ap.add_argument("--effort", default="low", help="Anthropic output_config.effort / others reasoning_effort; 'none'")
    ap.add_argument("--thinking", choices=["off", "default"], default="off",
                    help="(anthropic) 'off' (default) disables thinking; 'default' sends nothing")
    ap.add_argument("--concurrency", type=int, default=70, help="LOTUS max_batch_size; keep equal to our runs")
    ap.add_argument("--rpm", type=int, default=3200,
                    help="LOTUS rate_limit (requests per minute), default 3,200 = 80%% of 4,000 RPM; 0 = no cap")
    ap.add_argument("--budget", type=float, default=None, help="USD (LiteLLM prices); LOTUS stops when exceeded")
    ap.add_argument("--sample", nargs=3, type=int, metavar=("N2026", "N2016_2025", "NOTHER"),
                    help="year-stratified sample, same as scripts.run_experiment --sample")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--q2-left", default="gold",
                    help="(q2, without --sample) left side = the 2026 recalls in this file, right = every 2016-2025 "
                         "recall; 'gold' (default) = gold/q2_gold.csv, 'all' = every 2026 recall")
    ap.add_argument("--data", default=str(ROOT / "data" / "recalls_recall_listing.csv"))
    ap.add_argument("--no-cascade", action="store_true", help="(q2) run the join without a cascade")
    ap.add_argument("--recall-target", type=float, default=0.9)
    ap.add_argument("--precision-target", type=float, default=0.9)
    ap.add_argument("--embedding-model", default="intfloat/e5-base-v2")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args(argv)

    load_env()
    import litellm
    import lotus
    from lotus.types import LotusUsageLimitException

    litellm.drop_params = True
    lm = make_lm(args)
    settings = {"lm": lm, "enable_cache": False}
    if args.query == "q2" and not args.no_cascade:
        from lotus.models import SentenceTransformersRM
        from lotus.vector_store import FaissVS

        settings.update(rm=SentenceTransformersRM(model=args.embedding_model), vs=FaissVS())
    lotus.settings.configure(**settings)

    df = load_recalls(args.data)
    sample_desc = None
    if args.sample:
        df = stratified_sample(df, *args.sample, seed=args.seed)
        sample_desc = {"n_2026": args.sample[0], "n_2016_2025": args.sample[1], "n_other": args.sample[2],
                       "seed": args.seed, "rows": len(df)}
    elif args.query == "q2" and args.q2_left != "all":
        df, sample_desc = q2_left_subset(df, None if args.q2_left == "gold" else args.q2_left)
    tr = Tracker(lm, args.model.split("/", 1)[-1])

    t0 = time.perf_counter()
    status, outputs, final, stats = "ok", {}, None, {}
    try:
        if args.query == "q1":
            outputs, final, stats = run_q1(df, tr)
        else:
            outputs, final, stats = run_q2(df, tr, not args.no_cascade, args.recall_target, args.precision_target)
    except LotusUsageLimitException as e:
        status = f"budget_exceeded: {e}"
        print(status)
    runtime = round(time.perf_counter() - t0, 3)

    plan = f"B3-{args.query.upper()}"
    run_id, d = new_run_dir(args.out, plan)  # runs/B3/Q1/<stamp>_B3-Q1[_vN], never overwritten
    tags = {}
    for i, (tag, frame) in enumerate(outputs.items(), 1):
        tags[f"{i:02d}_LOTUS"] = tag
        frame.to_csv(d / "outputs" / f"{i:02d}_LOTUS_{tag}.csv", index=False)
    if final is not None:
        final.to_csv(d / "final.csv", index=False)
    ops = pd.DataFrame(tr.rows)
    ops.to_csv(d / "operators.csv", index=False)
    meta = {"run_id": run_id, "plan": plan, "status": status, "runtime_s": runtime,
            "llm_calls": int(ops["llm_calls"].sum()) if len(ops) else 0,
            "input_tokens": int(ops["input_tokens"].sum()) if len(ops) else 0,
            "output_tokens": int(ops["output_tokens"].sum()) if len(ops) else 0,
            "cost_usd": float(ops["cost_usd"].sum()) if len(ops) else 0.0,
            "litellm_cost_usd": lm.stats.physical_usage.total_cost, "op_tags": tags,
            "model": {"client": "lotus", "model": args.model, "effort": args.effort, "thinking": args.thinking,
                      "lotus": getattr(lotus, "__version__", None), "litellm": getattr(litellm, "__version__", None)},
            "sample": sample_desc, "input_rows": len(df), "concurrency": args.concurrency,
            "rpm_limit": args.rpm or None,
            "cascade": args.query == "q2" and not args.no_cascade, "cascade_stats": stats}
    (d / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    if final is not None:
        print(final.to_string(index=False))
    print(f"-> {d}  " + json.dumps({k: meta[k] for k in ("llm_calls", "input_tokens", "output_tokens",
                                                         "cost_usd", "runtime_s")}))


if __name__ == "__main__":
    main()
