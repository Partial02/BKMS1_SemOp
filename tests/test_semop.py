"""Offline tests (mock LLM, no API calls)."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pandas as pd
import pytest

import semop
from pipelines.recalls import build_plan
from semop.llm import MockLLM
from semop.mock import keyword_responder
from semop.parsing import parse_bool, parse_extraction
from semop.plan import Filter, SemExtract, SemFilter, SemJoin, Source
from semop.predicates import Pred
from semop.runlog import BudgetExceeded, RunLogger

DATA = Path(__file__).resolve().parents[1] / "data" / "recalls_recall_listing.csv"


@pytest.fixture(autouse=True)
def mock_lm():
    semop.configure(lm=MockLLM(keyword_responder), progress_bar=False, concurrency=4, max_retries=2,
                    backoff_base_s=0.0, budget_usd=None)
    yield


@pytest.fixture
def toy():
    return pd.DataFrame({
        "Recall Number": ["a", "b", "c", "d"],
        "year": [2026, 2026, 2020, 2026],
        "Name of product": ["Baby teether toy", "Adult bike helmet", "Kids crib", "Pressure washer"],
        "Description": ["for infants", "for adults", "for babies", "garden tool"],
        "Recall Heading": ["Choking hazard", "Head injury hazard", "Fall hazard", "Burn hazard"],
    })


# ----------------------------------------------------------------- parsing
def test_parse_bool():
    assert parse_bool("True") == (True, True)
    assert parse_bool(" false.") == (False, True)
    assert parse_bool("Reasoning... it is not.\nAnswer: False") == (False, True)
    assert parse_bool("maybe") == (None, False)
    assert parse_bool("") == (None, False)


def test_parse_extraction_labels():
    allowed = {"h": ["burn/fire", "other"]}
    v, ok, _ = parse_extraction('```json\n{"h": "Burn / Fire", "x": "dresser"}\n```', ["h", "x"], allowed, "other")
    assert ok and v["h"] == "burn/fire"  # case and spaces around '/' are tolerated
    v, ok, _ = parse_extraction('{"h": "BURN/FIRE", "x": "dresser"}', ["h", "x"], allowed, "other")
    assert ok and v == {"h": "burn/fire", "x": "dresser"}
    v, ok, err = parse_extraction('{"h": "explosion"}', ["h", "x"], allowed, "other")
    assert not ok and v["h"] == "other" and "missing x" in err
    v, ok, _ = parse_extraction("no json here", ["h"], allowed, "other")
    assert not ok and v == {"h": "other"}


# ----------------------------------------------------------------- operators
def test_sem_filter_and_return_all(toy):
    instr = "{Name of product} described as {Description} is a children's product"
    out = semop.sem_filter(toy, instr)
    assert list(out["Recall Number"]) == ["a", "c"]
    allr = semop.sem_filter(toy, instr, return_all=True, out_col="kid")
    assert list(allr["kid"]) == [True, False, True, False]
    with pytest.raises(KeyError):
        semop.sem_filter(toy, "{nope} is a children's product")


def test_sem_extract(toy):
    out = semop.sem_extract(toy, ["Recall Heading"], {"hazard": "primary hazard", "kind": "product kind"},
                            allowed_values={"hazard": ["choking (small parts)", "burn/fire", "other"]})
    assert list(out["hazard"]) == ["choking (small parts)", "other", "other", "burn/fire"]
    assert "kind" in out.columns and len(out) == 4


def test_sem_join_inner_left_and_extra(toy):
    left = toy[toy["year"] == 2026][["Recall Number", "year", "Name of product"]].assign(kind=["teether", "helmet", "washer"])
    right = pd.DataFrame({"Recall Number": ["x", "y", "z"], "year": [2019, 2010, 2018],
                          "kind": ["teether", "teether", "drill"]})
    instr = "{kind:left} and {kind:right} are the same kind of product"
    inner = semop.sem_join(left, right, instr)
    assert set(zip(inner["Recall Number:left"], inner["Recall Number:right"])) == {("a", "x"), ("a", "y")}
    cond = semop.sem_join(left, right, instr, extra_condition=Pred("year:right", "between", (2016, 2025)))
    assert list(cond["Recall Number:right"]) == ["x"]
    lj = semop.sem_join(left, right, instr, how="left", extra_condition=Pred("year:right", ">=", 2016))
    assert list(lj["Recall Number:left"]) == ["a", "b", "d"]
    assert lj["Recall Number:right"].isna().tolist() == [False, True, True]
    # Name of product exists only on the left, so it keeps its name
    assert "Name of product" in lj.columns


def test_groupby_count_sum_mean():
    df = pd.DataFrame({"k": ["a", "a", "b"], "v": [1, 2, None], "f": [True, False, True]})
    g = semop.groupby_df(df, ["k"], {"n": ("v", "count"), "s": ("v", "sum"), "m": ("f", "mean"), "rows": ("k", "size")})
    assert g.set_index("k").loc["a"].tolist() == [2, 3.0, 0.5, 2]
    assert g.set_index("k").loc["b", "n"] == 0  # count ignores nulls (unmatched left-join rows)
    assert semop.count(df).iloc[0, 0] == 3 and semop.sum_(df, "v").iloc[0, 0] == 3.0


# ----------------------------------------------------------------- optimizer
def _chain(node):
    out = []
    while node is not None:
        out.append(type(node).__name__)
        node = node.child if hasattr(node, "child") else None
    return out


def test_q1_rewrites(toy):
    df = toy.assign(**{"Hazard Description": "", "Incidents": ""})
    expect = {
        "Q1": ["GroupBy", "Assign", "Filter", "SemFilter", "SemExtract", "Source"],
        "Q1+O1": ["GroupBy", "Assign", "SemFilter", "SemExtract", "Filter", "Source"],
        "Q1+O2": ["GroupBy", "Assign", "Filter", "SemExtract", "SemFilter", "Source"],
        "Q1+O1+O2": ["GroupBy", "Assign", "SemExtract", "SemFilter", "Filter", "Source"],
    }
    for name, chain in expect.items():
        _, plan = build_plan(name, df)
        assert _chain(plan.node) == chain, name


def test_q2_rewrite_pushes_both_sides(toy):
    df = toy.assign(**{"Hazard Description": "", "Incidents": ""})
    base, opt = build_plan("Q2", df)[0], build_plan("Q2+O1", df)[1]
    j0 = base.node.child.child.child.child
    assert isinstance(j0, SemJoin) and j0.left is j0.right  # one shared extraction
    j = opt.node.child.child.child
    assert isinstance(j, SemJoin) and j.extra_condition is None
    for side, pred in ((j.left, Pred("year", "==", 2026)), (j.right, Pred("year", "between", (2016, 2025)))):
        assert isinstance(side, SemExtract) and isinstance(side.child, Filter) and side.child.pred == pred
        assert isinstance(side.child.child, Source)


def test_right_filter_not_pushed_through_left_join(toy):
    lf = semop.LazyFrame.source(toy, "t")
    j = lf.sem_join(lf, "{Name of product:left} and {Name of product:right} match", how="left")
    plan = j.filter(Pred("year:right", "==", 2020)).optimize(("O1",))
    assert isinstance(plan.node, Filter)  # stays above: pushing would drop unmatched left rows
    plan = j.filter(Pred("year:left", "==", 2026)).optimize(("O1",))
    assert isinstance(plan.node, SemJoin) and isinstance(plan.node.left, Filter)


def test_semfilter_not_reordered_when_it_reads_extracted_column(toy):
    lf = (semop.LazyFrame.source(toy).sem_extract(["Recall Heading"], {"hazard": None})
          .sem_filter("{hazard} is about children"))
    assert isinstance(lf.optimize(("O2",)).node, SemFilter)


# ----------------------------------------------------------------- plans give the same answer
def _sample():
    from semop.data import load_recalls, stratified_sample

    return stratified_sample(load_recalls(str(DATA)), 6, 25, 8, seed=1)


@pytest.mark.skipif(not DATA.exists(), reason="data file missing")
def test_optimised_plans_same_answer_and_cheaper():
    df = _sample()
    results = {}
    for name in ["Q1", "Q1+O1", "Q1+O2", "Q1+O1+O2", "Q2", "Q2+O1"]:
        logger = RunLogger(None, name)
        out = build_plan(name, df)[1].execute(logger)
        sort_cols = list(out.columns[:2])
        results[name] = (out.sort_values(sort_cols).reset_index(drop=True), logger.totals()["llm_calls"])
    for opt in ["Q1+O1", "Q1+O2", "Q1+O1+O2"]:
        pd.testing.assert_frame_equal(results["Q1"][0], results[opt][0])
        assert results[opt][1] < results["Q1"][1]
    pd.testing.assert_frame_equal(results["Q2"][0], results["Q2+O1"][0])
    assert results["Q2+O1"][1] < results["Q2"][1] / 3


# ----------------------------------------------------------------- logging, retries, budget
def test_run_directory_and_retries(tmp_path, toy):
    semop.configure(lm=MockLLM(keyword_responder, fail_every=3))
    lf = semop.LazyFrame.source(toy).sem_filter("{Name of product} is a children's product", tag="child_filter")
    logger = RunLogger(tmp_path, "test")
    out = lf.execute(logger)
    summary = logger.finish(out)
    d = tmp_path / summary["run_id"]
    calls = [json.loads(line) for line in gzip.open(d / "calls.jsonl.gz", "rt")]
    assert any(c["error"] for c in calls) and len(calls) > len(toy)  # failed attempts are logged too
    assert {"row_id", "raw_response", "parse_ok", "input_tokens", "latency_ms", "prompt"} <= calls[0].keys()
    ops = pd.read_csv(d / "operators.csv")
    assert ops.loc[ops["op_type"] == "SemFilter", "llm_calls"].item() == len(calls)
    assert (d / "outputs" / "02_SemFilter_child_filter.csv").exists()
    assert json.loads((d / "meta.json").read_text())["op_tags"]["02_SemFilter"] == "child_filter"


def test_budget_stops_run(toy):
    big = pd.concat([toy] * 50, ignore_index=True)
    logger = RunLogger(None, "budget", budget_usd=1e-5)
    with pytest.raises(BudgetExceeded):
        semop.sem_filter(big, "{Name of product} is a children's product", rec=logger.op("SemFilter", "x"))


# ----------------------------------------------------------------- evaluation
@pytest.mark.skipif(not DATA.exists(), reason="data file missing")
def test_run_experiment_evaluate_writes_report(tmp_path):
    from scripts.run_experiment import main as run_main

    plans = ["Q1", "Q1+O1+O2", "Q2", "Q2+O1"]
    run_main(["--plans", *plans, "--sample", "8", "20", "5", "--dry-run", "--no-progress",
              "--out", str(tmp_path / "runs"), "--evaluate", "--report-out", str(tmp_path / "rep")])
    rep = tmp_path / "rep"
    for name in ("report.md", "metrics.json", "summary.csv", "operators.csv", "q1_answers.csv", "q2_answers.csv"):
        assert (rep / name).exists(), name
    summary = pd.read_csv(rep / "summary.csv").set_index("plan")
    assert set(summary.index) == set(plans)
    # optimised plans: same judgements as the unoptimised plan, fewer calls
    assert summary.loc["Q1+O1+O2", "agreement_child_filter"] == 1.0
    assert summary.loc["Q2+O1", "agreement_repeated"] == 1.0
    assert summary.loc["Q1+O1+O2", "llm_calls_vs_base"] < 1
    # Q1 scored only on the sampled 2026 recalls, not on all gold rows
    metrics = json.loads((rep / "metrics.json").read_text(encoding="utf-8"))
    q1 = next(m for m in metrics.values() if m["plan"] == "Q1")
    assert q1["quality"]["evaluated_2026_recalls"] == 8
    # Q2+O1 runs two SemExtract operators with the same tag; both count toward parse statistics
    q2o1 = next(m for m in metrics.values() if m["plan"] == "Q2+O1")
    assert sum(o["calls"] for k, o in q2o1["cost"]["per_operator"].items() if k.endswith("q2_extract")) == 8 + 20


# ----------------------------------------------------------------- gold files
def test_gold_loader_q1_listed_and_multilabel(tmp_path):
    from semop.eval.gold import load_gold

    data = pd.DataFrame({"Recall Number": ["a", "b", "c", "d", "e"], "year": [2026, 2026, 2026, 2026, 2020]})
    p = tmp_path / "q1.csv"
    pd.DataFrame({
        "Recall Number": [" a", "b"],
        "hazard_type": ["Choking (small parts) ", "fall/tip-over; entrapment/strangulation"],
        "harm_reported": ["YES", "no"],
        "note": ["x", ""],
    }).to_csv(p, index=False, encoding="utf-8-sig")
    gold, chk = load_gold(p, "q1", data=data)
    assert chk.ok and chk.n_rows == 2 and chk.n_target == 4
    g = gold.set_index("Recall Number")
    assert list(g.index) == ["a", "b", "c", "d"] and chk.n_labelled == 4  # c, d: not listed -> not children's
    assert g["is_child"].to_dict() == {"a": True, "b": True, "c": False, "d": False}
    assert g.loc["a", "hazard_type"] == "choking (small parts)" and g.loc["a", "harm_reported"] == "yes"
    assert g.loc["b", "hazard_types"] == ("fall/tip-over", "entrapment/strangulation")
    assert g.loc["b", "hazard_type"] == "fall/tip-over" and pd.isna(g.loc["d", "hazard_type"])

    bad = tmp_path / "bad.csv"
    pd.DataFrame({"Recall Number": ["a", "a", "e", "zz"], "hazard_type": ["choking", "burn/fire", "", "other"],
                  "harm_reported": ["no", "N/A", "no", "no"]}).to_csv(bad, index=False)
    _, chk = load_gold(bad, "q1", data=data)
    text = " ".join(chk.errors)
    assert not chk.ok
    for part in ("duplicated", "allowed labels", "yes/no", "not in the data", "not from 2026"):
        assert part in text, part
    legacy = tmp_path / "legacy.csv"
    pd.DataFrame({"Recall Number": ["a"], "is_child": ["TRUE"], "hazard_type": ["other"]}).to_csv(legacy, index=False)
    _, chk = load_gold(legacy, "q1", data=data)
    assert any("missing column" in e for e in chk.errors)
    _, chk = load_gold(p, "q1")                                           # q1 negatives need the data
    assert not chk.ok


def test_gold_loader_q2(tmp_path):
    from semop.eval.gold import load_gold

    data = pd.DataFrame({"Recall Number": ["a", "b", "c", "old"], "year": [2026, 2026, 2026, 2019]})
    p = tmp_path / "q2.csv"
    pd.DataFrame({"Recall Number": ["a", "b"], "repeated": ["TRUE", "false"],
                  "hazard_type": ["burn/fire; other", "crash"], "matched_recall": ["old", ""]}).to_csv(p, index=False)
    gold, chk = load_gold(p, "q2", data=data)
    assert chk.ok and chk.n_labelled == 2 and not chk.warnings
    assert gold["repeated"].tolist() == [True, False]
    assert gold["hazard_types"].tolist() == [("burn/fire", "other"), ("crash",)]
    pd.DataFrame({"Recall Number": ["a"], "repeated": [""], "hazard_type": ["N/A"]}).to_csv(p, index=False)
    _, chk = load_gold(p, "q2", data=data)
    assert len(chk.errors) == 2                                           # blank repeated; N/A not a label


def test_hazard_scores_at_k():
    from semop.eval.metrics import gold_at_k, hazard_scores

    gold = pd.Series([("a", "b", "c"), ("a",), ("b", "c")], index=["r1", "r2", "r3"])
    pred = pd.Series({"r1": "c", "r2": "b", "r3": "c"})
    assert gold_at_k(gold, pred, 1).tolist() == ["a", "a", "b"]
    assert gold_at_k(gold, pred, 2).tolist() == ["a", "a", "c"]
    assert gold_at_k(gold, pred, 3).tolist() == ["c", "a", "c"]
    assert gold_at_k(gold, pd.Series({"r1": None}), 3).tolist() == ["a", "a", "b"]   # no prediction -> primary
    s = hazard_scores(gold, pred, k=3)
    assert s["multi_label_rows"] == 2
    assert s["@1"]["accuracy"] == 0 and abs(s["@3"]["accuracy"] - 2 / 3) < 1e-9


@pytest.mark.skipif(not DATA.exists(), reason="data file missing")
def test_q1_gold_unlisted_recalls_are_negatives(tmp_path):
    from scripts.evaluate import main as evaluate_main
    from scripts.run_experiment import main as run_main

    run_main(["--plans", "Q1+O1+O2", "--sample", "12", "0", "0", "--dry-run", "--no-progress",
              "--out", str(tmp_path / "runs")])
    run_ids = pd.read_csv(next((tmp_path / "runs" / "dry_run" / "B1" / "Q1").glob("*/outputs/*child_filter.csv")))["Recall Number"]
    run_ids = sorted(set(run_ids))
    gold = pd.DataFrame({"Recall Number": run_ids[:2], "hazard_type": ["burn/fire; other", "crash"],
                         "harm_reported": ["no", "yes"]})
    gold.to_csv(tmp_path / "q1_gold.csv", index=False)
    res = evaluate_main(["--runs", str(tmp_path / "runs" / "dry_run"), "--gold-q1", str(tmp_path / "q1_gold.csv"),
                         "--gold-q2", "none", "--k", "2", "--out", str(tmp_path / "rep")])
    q = next(iter(res.values()))["quality"]
    assert q["evaluated_2026_recalls"] == len(run_ids)
    assert q["final_answer"]["gold_children"] == 2 and q["hazard_type"]["k"] == 2
    summary = pd.read_csv(tmp_path / "rep" / "summary.csv")
    for col in ("hazard_acc@1", "hazard_acc@2", "hazard_macro_f1@2", "count_mae@1", "count_mae@2"):
        assert col in summary.columns, col


def test_rpm_limit_spaces_request_starts():
    import threading
    import time

    from semop.executor import LLMRequest, run_requests

    starts, lock = [], threading.Lock()

    class Clock(MockLLM):
        def complete(self, messages, max_tokens):
            with lock:
                starts.append(time.perf_counter())
            return super().complete(messages, max_tokens)

    semop.configure(lm=Clock(lambda m: "yes"), concurrency=8, rpm_limit=1200)  # one start per 50 ms
    try:
        logger = RunLogger(None, "pace")
        reqs = [LLMRequest([{"role": "user", "content": "x"}], {"row_id": i}, 16) for i in range(8)]
        run_requests(reqs, logger.op("SemFilter", "pace"), lambda t: (True, True), False, progress_bar=False)
    finally:
        semop.configure(rpm_limit=None)
    starts.sort()
    gaps = [b - a for a, b in zip(starts, starts[1:])]
    assert len(starts) == 8 and min(gaps) >= 0.045  # 8 concurrent workers, yet starts are 50 ms apart
