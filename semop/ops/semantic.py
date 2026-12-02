"""Semantic operators: SemFilter, SemExtract, SemJoin.

API shapes follow LOTUS (sem_filter / sem_extract / sem_join) with only the basic
options: return_all, examples, strategy (None or "cot"), progress_bar. Not implemented
on purpose: cascades, caching, safe_mode, multimodal inputs, embeddings.

Every function returns a DataFrame and writes a row-level output through ``rec``
(ids, decision or extracted values, parse_ok), which the metrics code joins with gold labels.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from semop.executor import LLMRequest, _progress, run_requests
from semop.parsing import parse_bool, parse_extraction
from semop.predicates import And, Pred
from semop.prompts import claim_text, context_block, extract_messages, filter_messages, parse_cols
from semop.runlog import OpRecorder, RunLogger
from semop.schema import join_rename, to_output_name
from semop.settings import settings


def _ids(df: pd.DataFrame) -> list:
    return df[settings.id_col].tolist() if settings.id_col in df.columns else df.index.tolist()


def _recorder(rec: OpRecorder | None, op_type: str, label: str) -> OpRecorder:
    return rec if rec is not None else RunLogger().op(op_type, label)


def _check_strategy(strategy: str | None) -> None:
    if strategy not in (None, "cot"):
        raise ValueError("strategy must be None or 'cot'")


def _parse_bool(text: str) -> tuple[Any, bool]:
    return parse_bool(text)


# --------------------------------------------------------------------------- SemFilter
def sem_filter(df: pd.DataFrame, instruction: str, *, return_all: bool = False, out_col: str = "_filter",
               examples: pd.DataFrame | None = None, strategy: str | None = None, default: bool = False,
               progress_bar: bool | None = None, rec: OpRecorder | None = None) -> pd.DataFrame:
    """Keep rows for which the natural-language claim is true.

    ``examples``: DataFrame with the referenced columns, a boolean ``Answer`` column and,
    for strategy="cot", a ``Reasoning`` column. A parse failure counts as ``default`` (False).
    """
    _check_strategy(strategy)
    rec = _recorder(rec, "SemFilter", instruction)
    names = [c for c, _ in parse_cols(instruction)]
    missing = [c for c in names if c not in df.columns]
    if missing:
        raise KeyError(f"Columns not in DataFrame: {missing}")
    claim = claim_text(instruction)
    ex = None
    if examples is not None:
        ex = [{"context": context_block([(c, r[c]) for c in names]), "answer": bool(r["Answer"]),
               "reasoning": r.get("Reasoning")} for _, r in examples.iterrows()]
    df = df.reset_index(drop=True)
    ids = _ids(df)
    reqs = [LLMRequest(filter_messages(context_block([(c, row[c]) for c in names]), claim, strategy, ex),
                       {"row_id": ids[i]}, settings.max_tokens_filter)
            for i, row in enumerate(df.to_dict("records"))]
    res = run_requests(reqs, rec, _parse_bool, default, progress_bar)
    decisions = [bool(r.parsed) for r in res]
    rec.save_output(pd.DataFrame({settings.id_col: ids, "decision": decisions,
                                  "parse_ok": [r.parse_ok for r in res]}))
    if return_all:
        return df.assign(**{out_col: decisions})
    return df[pd.Series(decisions, index=df.index)].reset_index(drop=True)


# --------------------------------------------------------------------------- SemExtract
def sem_extract(df: pd.DataFrame, input_cols: list[str], output_cols: dict[str, str | None], *,
                allowed_values: dict[str, list[str]] | None = None, invalid_value: str = "other",
                examples: pd.DataFrame | None = None, strategy: str | None = None,
                progress_bar: bool | None = None, rec: OpRecorder | None = None) -> pd.DataFrame:
    """Add one column per key of ``output_cols`` (name -> description).

    ``allowed_values`` closes a column to a label set; anything outside it becomes
    ``invalid_value`` and is recorded as a parse failure.
    """
    _check_strategy(strategy)
    allowed = allowed_values or {}
    rec = _recorder(rec, "SemExtract", ",".join(output_cols))
    missing = [c for c in input_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Columns not in DataFrame: {missing}")
    keys = list(output_cols)
    ex = None
    if examples is not None:
        ex = [{"context": context_block([(c, r[c]) for c in input_cols]),
               "answer": {k: r[k] for k in keys}, "reasoning": r.get("Reasoning")}
              for _, r in examples.iterrows()]

    def parse(text: str) -> tuple[Any, bool]:
        values, ok, err = parse_extraction(text, keys, allowed, invalid_value)
        return {**values, "_error": err}, ok

    default = {**{k: (invalid_value if k in allowed else None) for k in keys}, "_error": "call failed"}
    df = df.reset_index(drop=True)
    ids = _ids(df)
    reqs = [LLMRequest(extract_messages(context_block([(c, row[c]) for c in input_cols]), output_cols, allowed,
                                        strategy, ex), {"row_id": ids[i]}, settings.max_tokens_extract)
            for i, row in enumerate(df.to_dict("records"))]
    res = run_requests(reqs, rec, parse, default, progress_bar)
    out = df.copy()
    for k in keys:
        out[k] = [r.parsed.get(k) for r in res]
    rows = pd.DataFrame({settings.id_col: ids, **{k: out[k] for k in keys},
                         "parse_ok": [r.parse_ok for r in res], "parse_error": [r.parsed.get("_error") for r in res]})
    rec.save_output(rows)
    return out


# --------------------------------------------------------------------------- SemJoin
def _resolve_refs(instruction: str, lcols: list[str], rcols: list[str]) -> list[tuple[str, str]]:
    refs = []
    for col, side in parse_cols(instruction):
        if side is None:
            in_l, in_r = col in lcols, col in rcols
            if in_l and in_r:
                raise ValueError(f"Column {col!r} is in both DataFrames; use {{{col}:left}} or {{{col}:right}}")
            if not (in_l or in_r):
                raise KeyError(f"Column {col!r} not found in either DataFrame")
            side = "left" if in_l else "right"
        elif col not in (lcols if side == "left" else rcols):
            raise KeyError(f"Column {col!r} not found in the {side} DataFrame")
        refs.append((side, col))
    return refs


def sem_join(left: pd.DataFrame, right: pd.DataFrame, instruction: str, *, how: str = "inner",
             extra_condition: Pred | And | None = None, examples: pd.DataFrame | None = None,
             strategy: str | None = None, default: bool = False, progress_bar: bool | None = None,
             rec: OpRecorder | None = None) -> pd.DataFrame:
    """Join on a natural-language predicate over (left row, right row) pairs.

    how="left" keeps left rows with no match, with right columns empty.
    ``extra_condition`` is an ordinary predicate that is part of the join condition: it
    is applied after the LLM judgement (so every pair is still judged) and, for a left
    join, a pair failing it simply does not count as a match. Its columns use join
    output names (``year:right``) or plain names that exist on one side only.
    Overlapping column names get ``:left`` / ``:right`` suffixes, as in LOTUS.
    """
    if how not in ("inner", "left"):
        raise NotImplementedError("Only inner and left joins are supported")
    _check_strategy(strategy)
    rec = _recorder(rec, "SemJoin", instruction)
    left, right = left.reset_index(drop=True), right.reset_index(drop=True)
    lcols, rcols = list(left.columns), list(right.columns)
    refs = _resolve_refs(instruction, lcols, rcols)
    claim = claim_text(instruction)

    def ctx(side: str, row: dict) -> str:
        return context_block([(f"{c} ({side})", row[c]) for s, c in refs if s == side])

    lctx = [ctx("left", r) for r in left.to_dict("records")]
    rctx = [ctx("right", r) for r in right.to_dict("records")]
    ex = None
    if examples is not None:
        ex = [{"context": "\n".join(x for x in (
                   context_block([(f"{c} (left)", r[f"{c}:left"]) for s, c in refs if s == "left"]),
                   context_block([(f"{c} (right)", r[f"{c}:right"]) for s, c in refs if s == "right"])) if x),
               "answer": bool(r["Answer"]), "reasoning": r.get("Reasoning")} for _, r in examples.iterrows()]
    lids, rids = _ids(left), _ids(right)

    total = len(left) * len(right)
    chunk = max(1, settings.join_chunk_size)
    bar = _progress(total, rec.op_id, settings.progress_bar if progress_bar is None else progress_bar)
    match_i: list[int] = []
    match_j: list[int] = []
    log_rows: list[pd.DataFrame] = []
    pairs = ((i, j) for i in range(len(left)) for j in range(len(right)))
    done = 0
    while done < total:
        batch = [next(pairs) for _ in range(min(chunk, total - done))]
        reqs = [LLMRequest(filter_messages(f"{lctx[i]}\n{rctx[j]}", claim, strategy, ex),
                           {"left_id": lids[i], "right_id": rids[j]}, settings.max_tokens_filter) for i, j in batch]
        res = run_requests(reqs, rec, _parse_bool, default, progress_bar=False)
        dec = [bool(r.parsed) for r in res]
        for (i, j), d in zip(batch, dec):
            if d:
                match_i.append(i)
                match_j.append(j)
        log_rows.append(pd.DataFrame({"left_id": [lids[i] for i, _ in batch], "right_id": [rids[j] for _, j in batch],
                                      "decision": dec, "parse_ok": [r.parse_ok for r in res]}))
        done += len(batch)
        if bar is not None:
            bar.update(len(batch))
    if bar is not None:
        bar.close()
    rec.save_output(pd.concat(log_rows, ignore_index=True) if log_rows else
                    pd.DataFrame(columns=["left_id", "right_id", "decision", "parse_ok"]))

    lmap, rmap = join_rename(lcols, rcols)
    out_cols = [lmap[c] for c in lcols] + [rmap[c] for c in rcols]
    matched = pd.concat([left.iloc[match_i].rename(columns=lmap).reset_index(drop=True),
                         right.iloc[match_j].rename(columns=rmap).reset_index(drop=True)], axis=1)
    matched["__li"] = match_i
    if extra_condition is not None and len(matched):
        mapping = {c: to_output_name(c, lcols, rcols) for c in extra_condition.columns()}
        matched = matched[extra_condition.rename(mapping).evaluate(matched)]
    if how == "left":
        unmatched = sorted(set(range(len(left))) - set(matched["__li"]))
        lonely = left.iloc[unmatched].rename(columns=lmap).reset_index(drop=True)
        for c in rcols:
            lonely[rmap[c]] = pd.NA
        lonely["__li"] = unmatched
        matched = pd.concat([matched, lonely], ignore_index=True)
    matched = matched.sort_values("__li", kind="stable").drop(columns="__li").reset_index(drop=True)
    return matched[out_cols]
