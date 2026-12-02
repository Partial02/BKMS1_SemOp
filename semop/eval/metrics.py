"""Metrics for the experiments.

Quality  Q1: children's-product filter F1, hazard-type Macro-F1, final-answer absolute error
         Q2: per-2026-recall "repeated" F1, final-answer absolute error
Cost     LLM calls, input/output tokens, cost (list price), end-to-end runtime, parse-failure rate
Plans    row-level agreement between two plans that should give the same answer (O1/O2)

Final-answer errors: count MAE over hazard types (union of predicted and gold types,
a missing type counts as 0), and absolute differences of rates in percentage points (%p).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ID = "Recall Number"


# --------------------------------------------------------------------------- generic
def binary_prf(y_true, y_pred) -> dict:
    t = pd.Series(y_true).astype(bool).to_numpy()
    p = pd.Series(y_pred).astype(bool).to_numpy()
    tp = int((t & p).sum())
    fp = int((~t & p).sum())
    fn = int((t & ~p).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn, "n": len(t)}


def macro_f1(y_true, y_pred) -> dict:
    t, p = pd.Series(list(y_true)), pd.Series(list(y_pred))
    labels = sorted(set(t) | set(p))
    per = {}
    for lab in labels:
        per[lab] = binary_prf(t == lab, p == lab)["f1"]
    return {"macro_f1": sum(per.values()) / len(per) if per else 0.0,
            "accuracy": float((t.to_numpy() == p.to_numpy()).mean()) if len(t) else 0.0,
            "n": len(t), "per_class_f1": per}


def agreement(a: pd.Series, b: pd.Series) -> dict:
    """a, b indexed by row id. Compared on the ids both contain."""
    common = a.index.intersection(b.index)
    same = (a.loc[common].astype(str) == b.loc[common].astype(str))
    return {"agreement": float(same.mean()) if len(common) else None, "n": int(len(common)),
            "n_disagree": int((~same).sum()), "disagree_ids": list(common[~same.to_numpy()])[:50]}


# --------------------------------------------------------------------------- runs
def load_run(run_dir: str | Path) -> dict:
    d = Path(run_dir)
    meta = json.loads((d / "meta.json").read_text())
    ops = pd.read_csv(d / "operators.csv") if (d / "operators.csv").exists() else pd.DataFrame()
    outputs = {}
    for op_id, tag in meta.get("op_tags", {}).items():
        if not tag:
            continue
        for suffix in (".csv", ".csv.gz"):
            p = d / "outputs" / f"{op_id}_{tag}{suffix}"
            if p.exists():
                df = pd.read_csv(p)
                # The same tag can appear on several operators (e.g. Q2+O1 extracts each join side
                # separately); their row-level outputs cover disjoint rows, so stack them.
                outputs[tag] = pd.concat([outputs[tag], df], ignore_index=True) if tag in outputs else df
    final = pd.read_csv(d / "final.csv") if (d / "final.csv").exists() else None
    return {"dir": d, "meta": meta, "ops": ops, "outputs": outputs, "final": final}


def cost_summary(run: dict) -> dict:
    m, ops = run["meta"], run["ops"]
    parsed = sum(len(df) for tag, df in run["outputs"].items() if "parse_ok" in df.columns)
    failed = sum(int((~df["parse_ok"].astype(bool)).sum()) for df in run["outputs"].values() if "parse_ok" in df.columns)
    per_op = {}
    if not ops.empty:
        for _, r in ops[ops["llm_calls"].fillna(0) > 0].iterrows():
            pfr = r.get("parse_failure_rate")
            per_op[f"{r['op_id']}:{r['tag']}"] = {
                "calls": int(r["llm_calls"]), "failed_calls": int(r.get("failed_calls", 0) or 0),
                "rows_in": int(r["rows_in"]), "rows_out": int(r["rows_out"]),
                "input_tokens": int(r.get("input_tokens", 0) or 0), "output_tokens": int(r.get("output_tokens", 0) or 0),
                "cost_usd": float(r["cost_usd"]), "runtime_s": float(r["runtime_s"]),
                "parse_failure_rate": None if pfr is None or pfr != pfr else float(pfr)}
    return {"llm_calls": m.get("llm_calls"), "input_tokens": m.get("input_tokens"),
            "output_tokens": m.get("output_tokens"), "cost_usd": m.get("cost_usd"), "runtime_s": m.get("runtime_s"),
            "parse_failure_rate": failed / parsed if parsed else None, "per_operator": per_op}


# --------------------------------------------------------------------------- Q1
def _harm(s: pd.Series) -> pd.Series:
    """'yes' -> 1.0, 'no' -> 0.0, blank -> NaN (left out of the rate)."""
    t = s.astype(str).str.strip().str.lower()
    return t.map({"yes": 1.0, "no": 0.0})


def q1_answer(rows: pd.DataFrame) -> pd.DataFrame:
    """Q1 answer from row-level labels (children's-product rows with hazard_type, harm_reported)."""
    r = rows[rows["hazard_type"].notna()]
    return (r.assign(harm=_harm(r["harm_reported"]))
             .groupby("hazard_type").agg(n=(ID, "count"), harm_rate=("harm", "mean")).reset_index())


def q1_gold_answer(gold: pd.DataFrame) -> pd.DataFrame:
    return q1_answer(gold[gold["is_child"].astype(bool)])


def q1_metrics(run: dict, gold: pd.DataFrame) -> dict:
    """gold: semop.eval.gold.load_gold output (labelled rows only; may cover part of 2026)."""
    gold = gold.set_index(ID)
    out = {}
    filt = run["outputs"]["child_filter"].set_index(ID)["decision"].astype(bool)
    # Every plan's SemFilter sees all 2026 rows of its input, so the rows it judged tell which gold
    # rows the run covered. On a sampled run this keeps the score to the sampled 2026 recalls.
    gold = gold[gold.index.isin(filt.index)]
    out["evaluated_2026_recalls"] = int(len(gold))
    pred_child = filt.reindex(gold.index).fillna(False).astype(bool)
    out["child_filter"] = binary_prf(gold["is_child"].astype(bool), pred_child)

    ext = run["outputs"]["q1_extract"].drop_duplicates(ID).set_index(ID)
    both = gold.index[gold["is_child"].astype(bool) & pred_child]
    both = both.intersection(ext.index)
    hz = both[gold.loc[both, "hazard_type"].notna().to_numpy()]
    out["hazard_type"] = macro_f1(gold.loc[hz, "hazard_type"], ext.loc[hz, "hazard_type"])
    hm = both[gold.loc[both, "harm_reported"].notna().to_numpy()]
    out["harm_reported"] = binary_prf(_harm(gold.loc[hm, "harm_reported"]).eq(1.0),
                                      _harm(ext.loc[hm, "harm_reported"]).eq(1.0))

    # The predicted answer is rebuilt from row-level outputs on the evaluated recalls, so a gold
    # file that covers only part of 2026 is compared with the run's answer on the same part.
    # On full coverage this equals the run's final.csv.
    pred_ids = gold.index[pred_child.to_numpy()].intersection(ext.index)
    pred_final = q1_answer(ext.loc[pred_ids, ["hazard_type", "harm_reported"]].reset_index())
    gold_final = q1_gold_answer(gold.reset_index())
    pc = pred_final.set_index("hazard_type")["n"]
    gc = gold_final.set_index("hazard_type")["n"]
    types = pc.index.union(gc.index)
    mae = float((pc.reindex(types, fill_value=0) - gc.reindex(types, fill_value=0)).abs().mean())
    pred_rate = _harm(ext.loc[pred_ids, "harm_reported"]).mean() if len(pred_ids) else 0.0
    gold_child = gold[gold["is_child"].astype(bool)]
    gold_rate = _harm(gold_child["harm_reported"]).mean() if len(gold_child) else 0.0
    pred_rate = 0.0 if pred_rate != pred_rate else float(pred_rate)
    gold_rate = 0.0 if gold_rate != gold_rate else float(gold_rate)
    out["final_answer"] = {"count_mae": mae, "n_types": len(types),
                           "pred_children": int(pred_final["n"].sum()), "gold_children": int(gold_final["n"].sum()),
                           "pred_harm_rate_pct": 100 * pred_rate, "gold_harm_rate_pct": 100 * gold_rate,
                           "harm_rate_abs_err_pp": abs(pred_rate - gold_rate) * 100}
    return out


# --------------------------------------------------------------------------- Q2
def q2_metrics(run: dict, gold: pd.DataFrame) -> dict:
    per_left = run["outputs"]["q2_per_left"].rename(columns={f"{ID}:left": ID, "hazard_type:left": "hazard_type"})
    per_left = per_left.set_index(ID)
    pred_rep = per_left["n_matches"] > 0
    gold = gold.set_index(ID)
    ids = gold.index.intersection(per_left.index)
    out = {"evaluated_2026_recalls": int(len(ids))}
    out["repeated"] = binary_prf(gold.loc[ids, "repeated"].astype(bool), pred_rep.loc[ids])

    def top(rep: pd.Series, haz: pd.Series):
        h = haz[rep].dropna()
        return h.value_counts().idxmax() if len(h) else None

    p_rate, g_rate = float(pred_rep.loc[ids].mean()), float(gold.loc[ids, "repeated"].astype(bool).mean())
    p_top = top(pred_rep.loc[ids], per_left.loc[ids, "hazard_type"])
    g_top = top(gold.loc[ids, "repeated"].astype(bool), gold.loc[ids, "hazard_type"])
    out["final_answer"] = {"pred_repeated_rate_pct": 100 * p_rate, "gold_repeated_rate_pct": 100 * g_rate,
                           "repeated_rate_abs_err_pp": abs(p_rate - g_rate) * 100,
                           "pred_top_repeated_hazard": p_top, "gold_top_repeated_hazard": g_top,
                           "top_hazard_match": p_top == g_top}
    return out


# --------------------------------------------------------------------------- plan agreement
def q1_agreement(base: dict, other: dict, ids: pd.Index | None = None) -> dict:
    a = base["outputs"]["child_filter"].set_index(ID)["decision"].astype(bool)
    b = other["outputs"]["child_filter"].set_index(ID)["decision"].astype(bool)
    if ids is not None:
        a, b = a[a.index.isin(ids)], b[b.index.isin(ids)]
    res = {"child_filter": agreement(a, b)}
    both_child = a[a].index.intersection(b[b].index)
    ea = base["outputs"]["q1_extract"].set_index(ID)
    eb = other["outputs"]["q1_extract"].set_index(ID)
    common = both_child.intersection(ea.index).intersection(eb.index)
    for col in ("hazard_type", "harm_reported"):
        res[col] = agreement(ea.loc[common, col], eb.loc[common, col])
    return res


def q2_agreement(base: dict, other: dict) -> dict:
    def rep(run):
        t = run["outputs"]["q2_per_left"]
        return (t.set_index(f"{ID}:left")["n_matches"] > 0)

    return {"repeated": agreement(rep(base), rep(other))}


def extrapolate_q2_baseline(run: dict, n_all: int) -> dict | None:
    """Full-data cost of the unoptimised Q2 plan from a sampled run: n_all extractions and n_all^2 join pairs."""
    ops = run["ops"]
    if ops.empty:
        return None
    est = {"n_all": n_all, "extract_calls": n_all, "join_pairs": n_all * n_all}
    total = 0.0
    for tag, calls in (("q2_extract", n_all), ("q2_join", n_all * n_all)):
        r = ops[ops["tag"] == tag]
        if r.empty or r["llm_calls"].sum() == 0:
            return None
        per_call = r["cost_usd"].sum() / r["llm_calls"].sum()
        est[f"{tag}_cost_usd"] = per_call * calls
        total += per_call * calls
    est["total_cost_usd"] = total
    return est
