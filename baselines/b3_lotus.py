"""B3: the same Q1 / Q2 in LOTUS, as a public reference implementation (baseline only).

pip install lotus-ai sentence-transformers faiss-cpu
python -m baselines.b3_lotus --query q1 --model anthropic/claude-haiku-5-5
python -m baselines.b3_lotus --query q2 --model anthropic/claude-haiku-5-5

Plans (already in the optimised order, as agreed for B3):
  Q1  filter(2026) -> sem_filter(children's product) -> sem_extract(hazard_type, harm_reported) -> groupby
      (no cascade, to match our system, which has no model cascade)
  Q2  filter(2026) / filter(2016-2025) -> sem_extract(product_type, hazard_mechanism, hazard_type; both)
      -> assign(summary) -> sem_join(summary:left, summary:right, join cascade) -> left join -> groupby
      LOTUS sem_join reads one column per side (hence `summary`) and is inner-only (hence the merge).

Writes a run directory with the same tags as our plans (child_filter, q1_extract, q1_final,
q2_per_left, q2_final) so scripts/evaluate.py can score it.

Untested in this repository (LOTUS is not a dependency). Two things to check on first use:
- LOTUS's LM sends temperature=0 by default; Claude Haiku 5.5 rejects temperature, so the
  call may need litellm's drop_params (set here) or a different default.
- Column names of the joined frame (`Recall Number:left`, ...) follow LOTUS's suffix rules;
  print `pairs.columns` once to confirm.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipelines import recalls as Q  # noqa: E402
from semop.data import load_recalls  # noqa: E402

ID = "Recall Number"


def _labels(desc: str, allowed: list[str]) -> str:
    return f"{desc} Use exactly one of: {', '.join(allowed)}."


def run_q1(df, lotus):
    y = df[df["year"] == 2026]
    child = y.sem_filter(Q.CHILD_PRODUCT, return_all=True)
    flag = "filter_label" if "filter_label" in child.columns else child.columns[-1]
    kids = child[child[flag].astype(bool)]
    out_cols = {"hazard_type": _labels(Q.Q1_EXTRACT_OUTPUT["hazard_type"], Q.HAZARD_LABELS),
                "harm_reported": _labels(Q.Q1_EXTRACT_OUTPUT["harm_reported"], ["yes", "no"])}
    ext = kids.sem_extract(Q.Q1_EXTRACT_INPUT, out_cols)
    final = (ext.assign(harm=ext["harm_reported"].str.strip().str.lower().eq("yes"))
                .groupby("hazard_type").agg(n=(ID, "count"), harm_rate=("harm", "mean")).reset_index())
    outputs = {"child_filter": child[[ID]].assign(decision=child[flag].astype(bool)),
               "q1_extract": ext[[ID, "hazard_type", "harm_reported"]], "q1_final": final}
    return outputs, final, {}


def run_q2(df, lotus, cascade: bool):
    from lotus.types import CascadeArgs, ProxyModel

    out_cols = {"product_type": Q.Q2_EXTRACT_OUTPUT["product_type"],
                "hazard_mechanism": Q.Q2_EXTRACT_OUTPUT["hazard_mechanism"],
                "hazard_type": _labels(Q.Q2_EXTRACT_OUTPUT["hazard_type"], Q.HAZARD_LABELS)}
    left = df[df["year"] == 2026].sem_extract(Q.Q2_EXTRACT_INPUT, out_cols)
    right = df[df["year"].between(2016, 2025)].sem_extract(Q.Q2_EXTRACT_INPUT, out_cols)
    for t in (left, right):
        t["summary"] = t["product_type"].astype(str) + " that " + t["hazard_mechanism"].astype(str)
    instr = ("{summary:left} and {summary:right} describe the same kind of product "
             "recalled for the same way of causing harm")
    stats = {}
    kwargs = {}
    if cascade:
        kwargs = {"cascade_args": CascadeArgs(recall_target=0.9, precision_target=0.9,
                                              proxy_model=ProxyModel.EMBEDDING_MODEL), "return_stats": True}
    res = left[[ID, "summary", "hazard_type"]].sem_join(right[[ID, "summary"]], instr, **kwargs)
    pairs, stats = (res if isinstance(res, tuple) else (res, {}))
    lcol = f"{ID}:left" if f"{ID}:left" in pairs.columns else ID
    rcol = f"{ID}:right" if f"{ID}:right" in pairs.columns else ID
    n = pairs.groupby(lcol)[rcol].count()
    per_left = left[[ID, "hazard_type"]].rename(columns={ID: f"{ID}:left", "hazard_type": "hazard_type:left"})
    per_left["n_matches"] = per_left[f"{ID}:left"].map(n).fillna(0).astype(int)  # left join via merge
    final = (per_left.assign(repeated=per_left["n_matches"] > 0)
                     .groupby(["repeated", "hazard_type:left"]).size().rename("n").reset_index())
    return {"q2_per_left": per_left, "q2_final": final}, final, stats


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", choices=["q1", "q2"], required=True)
    ap.add_argument("--model", default="anthropic/claude-haiku-5-5")
    ap.add_argument("--data", default="data/recalls_recall_listing.csv")
    ap.add_argument("--no-cascade", action="store_true", help="(q2) run the join without a cascade")
    ap.add_argument("--embedding-model", default="intfloat/e5-base-v2")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args(argv)

    import litellm
    import lotus
    from lotus.models import LM, SentenceTransformersRM
    from lotus.vector_store import FaissVS

    litellm.drop_params = True
    lm = LM(model=args.model)
    lotus.settings.configure(lm=lm, rm=SentenceTransformersRM(model=args.embedding_model), vs=FaissVS())
    df = load_recalls(args.data)

    t0 = time.perf_counter()
    if args.query == "q1":
        outputs, final, stats = run_q1(df, lotus)
    else:
        outputs, final, stats = run_q2(df, lotus, cascade=not args.no_cascade)
    runtime = round(time.perf_counter() - t0, 3)
    usage = lm.stats.physical_usage

    plan = f"B3-{args.query.upper()}"
    run_id = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{plan}"
    d = Path(args.out) / run_id
    (d / "outputs").mkdir(parents=True, exist_ok=True)
    tags = {}
    for i, (tag, frame) in enumerate(outputs.items(), 1):
        tags[f"{i:02d}_LOTUS"] = tag
        frame.to_csv(d / "outputs" / f"{i:02d}_LOTUS_{tag}.csv", index=False)
    final.to_csv(d / "final.csv", index=False)
    meta = {"run_id": run_id, "plan": plan, "status": "ok", "runtime_s": runtime,
            "llm_calls": None, "input_tokens": usage.prompt_tokens, "output_tokens": usage.completion_tokens,
            "cost_usd": usage.total_cost, "op_tags": tags, "model": {"client": "lotus", "model": args.model},
            "cascade_stats": stats}
    (d / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(final.to_string(index=False))
    print(json.dumps({k: meta[k] for k in ("runtime_s", "input_tokens", "output_tokens", "cost_usd")}))


if __name__ == "__main__":
    main()
