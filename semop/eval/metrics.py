"""Metrics for the experiments.

Quality  Q1: children's-product filter F1, hazard-type accuracy / Macro-F1 @1 and @K, harm-reported F1,
             final-answer errors
         Q2: per-2026-recall "repeated" F1, hazard-type accuracy / Macro-F1 @1 and @K, final-answer errors
Cost     LLM calls, input/output tokens, cost (list price), end-to-end runtime, parse-failure rate
Plans    row-level agreement between two plans that should give the same answer (O1/O2)

Multi-label hazard gold (semop.eval.gold): a gold row has an ordered label list G (first = primary hazard);
the system predicts one label p. At K, the row's gold label is p if p is among the first K labels of G,
otherwise G[0]. Accuracy@K, Macro-F1@K, count MAE@K and the top-hazard match @K all use that label, so
@1 is the strict primary-label score and @K (K >= the longest list) accepts any listed hazard. A gold row
the system gave no label (e.g. judged not a children's product) uses G[0].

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


# --------------------------------------------------------------------------- multi-label hazard
DEFAULT_K = 3


def gold_at_k(gold_lists: pd.Series, preds: pd.Series, k: int) -> pd.Series:
    """Gold label per row at K: the prediction if it is among the first k gold labels, else the primary one.

    gold_lists: tuples of labels (first = primary); preds: one label per row or NA (no prediction).
    """
    out = []
    for g, p in zip(gold_lists, preds.reindex(gold_lists.index)):
        out.append(p if isinstance(p, str) and p in g[:k] else g[0])
    return pd.Series(out, index=gold_lists.index, dtype=object)


def ks_for(k: int) -> list[int]:
    return [1] if k <= 1 else [1, k]


def hazard_scores(gold_lists: pd.Series, preds: pd.Series, k: int = DEFAULT_K) -> dict:
    """Accuracy and Macro-F1 of single-label predictions against ordered multi-label gold, @1 and @k."""
    out = {"k": k, "n": int(len(gold_lists)), "multi_label_rows": int(sum(len(g) > 1 for g in gold_lists))}
    for kk in ks_for(k):
        out[f"@{kk}"] = macro_f1(gold_at_k(gold_lists, preds, kk), preds.reindex(gold_lists.index))
    return out


def _count_mae(pred: pd.Series, gold: pd.Series) -> tuple[float, int]:
    pc, gc = pred.value_counts(), gold.value_counts()
    types = pc.index.union(gc.index)
    if not len(types):
        return 0.0, 0
    return float((pc.reindex(types, fill_value=0) - gc.reindex(types, fill_value=0)).abs().mean()), len(types)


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
    """Gold Q1 answer; a multi-label recall is counted under its primary hazard."""
    return q1_answer(gold[gold["is_child"].astype(bool)])


def q1_metrics(run: dict, gold: pd.DataFrame, k: int = DEFAULT_K) -> dict:
    """gold: semop.eval.gold.load_gold output for q1 (every 2026 recall)."""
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
    gold_child = gold[gold["is_child"].astype(bool)]
    both = gold_child.index[pred_child.loc[gold_child.index].to_numpy()].intersection(ext.index)
    out["hazard_type"] = hazard_scores(gold.loc[both, "hazard_types"], ext.loc[both, "hazard_type"], k)
    out["harm_reported"] = binary_prf(_harm(gold.loc[both, "harm_reported"]).eq(1.0),
                                      _harm(ext.loc[both, "harm_reported"]).eq(1.0))

    # The predicted answer is rebuilt from row-level outputs on the evaluated recalls, so it matches
    # the gold coverage (e.g. a sample). On a full run it equals final.csv.
    pred_ids = gold.index[pred_child.to_numpy()].intersection(ext.index)
    pred_final = q1_answer(ext.loc[pred_ids, ["hazard_type", "harm_reported"]].reset_index())
    pred_haz = ext.loc[pred_ids, "hazard_type"].dropna()
    fa = {"pred_children": int(pred_final["n"].sum()), "gold_children": int(len(gold_child))}
    # a gold children's product the run did not keep has no predicted label (-> primary gold label)
    child_pred_haz = ext["hazard_type"].reindex(gold_child.index).where(pred_child.loc[gold_child.index])
    for kk in ks_for(k):
        g = gold_at_k(gold_child["hazard_types"], child_pred_haz, kk)
        fa[f"count_mae@{kk}"], fa["n_types"] = _count_mae(pred_haz, g)
    pred_rate = _harm(ext.loc[pred_ids, "harm_reported"]).mean() if len(pred_ids) else 0.0
    gold_rate = _harm(gold_child["harm_reported"]).mean() if len(gold_child) else 0.0
    pred_rate = 0.0 if pred_rate != pred_rate else float(pred_rate)
    gold_rate = 0.0 if gold_rate != gold_rate else float(gold_rate)
    fa.update({"pred_harm_rate_pct": 100 * pred_rate, "gold_harm_rate_pct": 100 * gold_rate,
               "harm_rate_abs_err_pp": abs(pred_rate - gold_rate) * 100})
    out["final_answer"] = fa
    return out


# --------------------------------------------------------------------------- Q2
def _top(labels: pd.Series):
    h = labels.dropna()
    return h.value_counts().idxmax() if len(h) else None


def q2_metrics(run: dict, gold: pd.DataFrame, k: int = DEFAULT_K) -> dict:
    """gold: semop.eval.gold.load_gold output for q2 (the labelled 2026 recalls)."""
    per_left = run["outputs"]["q2_per_left"].rename(columns={f"{ID}:left": ID, "hazard_type:left": "hazard_type"})
    per_left = per_left.drop_duplicates(ID).set_index(ID)
    pred_rep = per_left["n_matches"] > 0
    gold = gold.set_index(ID)
    ids = gold.index.intersection(per_left.index)
    g_rep = gold.loc[ids, "repeated"].astype(bool)
    p_rep = pred_rep.loc[ids]
    out = {"evaluated_2026_recalls": int(len(ids))}
    out["repeated"] = binary_prf(g_rep, p_rep)
    out["hazard_type"] = hazard_scores(gold.loc[ids, "hazard_types"], per_left.loc[ids, "hazard_type"], k)

    p_rate, g_rate = float(p_rep.mean()) if len(ids) else 0.0, float(g_rep.mean()) if len(ids) else 0.0
    p_top = _top(per_left.loc[ids, "hazard_type"][p_rep])
    fa = {"pred_repeated_rate_pct": 100 * p_rate, "gold_repeated_rate_pct": 100 * g_rate,
          "repeated_rate_abs_err_pp": abs(p_rate - g_rate) * 100, "pred_top_repeated_hazard": p_top}
    rep_ids = g_rep.index[g_rep.to_numpy()]
    for kk in ks_for(k):
        g_top = _top(gold_at_k(gold.loc[rep_ids, "hazard_types"], per_left["hazard_type"], kk))
        fa[f"gold_top_repeated_hazard@{kk}"] = g_top
        fa[f"top_hazard_match@{kk}"] = p_top == g_top
    out["final_answer"] = fa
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


def extrapolate_q2_left(run: dict) -> dict | None:
    """All-2026 cost and time of a Q2 run whose left side was fixed (meta['sample']['q2_left']).

    The left extraction (first q2_extract operator) and the join grow with the number of left
    recalls, so they are scaled by n_left_all / n_left; the right extraction and the rest are kept."""
    info = run["meta"].get("sample") or {}
    ops = run["ops"]
    if "q2_left" not in info or ops.empty or not info.get("n_left") or "tag" not in ops:
        return None
    k = info["n_left_all"] / info["n_left"]
    ext = ops.index[ops["tag"] == "q2_extract"]
    scaled = ops.index[ops["tag"] == "q2_join"].union(ext[:1])
    est = {"basis": "q2_left", "q2_left": info["q2_left"], "n_left": info["n_left"],
           "n_left_all": info["n_left_all"], "scale": round(k, 4),
           "join_pairs": info["n_left_all"] * info.get("n_right", 0)}
    for col in ("llm_calls", "input_tokens", "output_tokens", "cost_usd"):
        if col in ops:
            est[col] = float(ops[col].sum() + (k - 1) * ops.loc[scaled, col].sum())
    if "runtime_s" in ops:  # run wall time, with the scaled operators' share stretched
        est["runtime_s"] = float(run["meta"].get("runtime_s", 0) + (k - 1) * ops.loc[scaled, "runtime_s"].sum())
    est["total_cost_usd"] = est.get("cost_usd", 0.0)
    return est
