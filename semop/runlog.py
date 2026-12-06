"""Run logging: one record per LLM call, one summary per operator, row-level outputs.

Run directories are grouped by baseline and query (``run_group``) and never overwritten
(``new_run_dir`` adds _v2, _v3, ... when the name is taken)::

    runs/B0/Q1/<run_id>/       unoptimised plans Q1, Q2
    runs/B1/Q1/<run_id>/       ablation: Q1+O1, Q1+O2, Q1+O1+O2, Q2+O1
    runs/B2/Q2/<run_id>/       non-LLM SQL baseline (baselines/run_b2.py)
    runs/B3/Q1/<run_id>/       LOTUS baseline (baselines/b3_lotus.py)

Layout of a run directory::

    <run_id>/
        meta.json              plan, settings, model, plan before/after optimisation, totals
        calls.jsonl.gz         one line per LLM call attempt (retries included)
        operators.csv          one line per executed operator
        outputs/<op_id>_<tag>.csv[.gz]   row-level outputs (ids + decisions/extractions + parse_ok)
        final.csv              result of the plan

With ``out_dir=None`` nothing is written; counters still work (useful for eager calls).
"""

from __future__ import annotations

import gzip
import json
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from semop.pricing import cost_usd


def run_group(plan: str) -> Path:
    """Sub-directory for a plan: B0/Q1, B1/Q2, B2/Q1, B3/Q2; '.' for other names (gold, tests)."""
    if plan.startswith(("B2-", "B3-")):
        b, q = plan.split("-", 1)
        return Path(b) / q.upper()
    if plan in ("Q1", "Q2"):
        return Path("B0") / plan
    if plan[:2] in ("Q1", "Q2") and "+O" in plan:
        return Path("B1") / plan[:2]
    return Path(".")


def new_run_dir(out_dir: str | Path, plan: str, stamp: str | None = None) -> tuple[str, Path]:
    """Create <out_dir>/<run_group(plan)>/<stamp>_<plan>[_vN]/outputs; never reuses an existing directory."""
    stamp = stamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    parent = Path(out_dir) / run_group(plan)
    parent.mkdir(parents=True, exist_ok=True)
    base = f"{stamp}_{plan.replace('+', '_')}"
    for n in range(1, 1000):
        run_id = base if n == 1 else f"{base}_v{n}"
        try:
            (parent / run_id).mkdir()
        except FileExistsError:
            continue
        (parent / run_id / "outputs").mkdir()
        return run_id, parent / run_id
    raise RuntimeError(f"too many runs named {base} in {parent}")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class OpRecorder:
    logger: "RunLogger"
    op_id: str
    op_type: str
    label: str
    tag: str | None
    t0: float = field(default_factory=time.perf_counter)
    started_at: str = field(default_factory=_now)
    calls: int = 0
    failed_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    parse_failures: int = 0
    parsed_items: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def log_call(self, *, meta: dict, messages: list[dict] | None, text: str | None, parsed, parse_ok: bool | None,
                 input_tokens: int, output_tokens: int, latency_ms: float, attempt: int, started_at: str,
                 ended_at: str, stop_reason: str | None, error: str | None, model: str, price_model: str) -> None:
        c = cost_usd(price_model, input_tokens, output_tokens)
        with self._lock:
            self.calls += 1
            self.failed_calls += error is not None
            self.input_tokens += input_tokens
            self.output_tokens += output_tokens
            self.cost_usd += c
            if parse_ok is not None:
                self.parsed_items += 1
                self.parse_failures += not parse_ok
        self.logger._add_cost(c)
        self.logger._write_call({
            "run_id": self.logger.run_id, "plan": self.logger.plan_name, "op_id": self.op_id,
            "op_type": self.op_type, **meta, "attempt": attempt, "model": model,
            "prompt": messages if self.logger.log_prompts else None, "raw_response": text,
            "parsed": parsed, "parse_ok": parse_ok, "input_tokens": input_tokens,
            "output_tokens": output_tokens, "cost_usd": c, "latency_ms": round(latency_ms, 2),
            "started_at": started_at, "ended_at": ended_at, "stop_reason": stop_reason, "error": error,
        })

    def save_output(self, df: pd.DataFrame) -> None:
        self.logger.save_output(self, df)

    def finish(self, rows_in: int, rows_out: int) -> dict:
        row = {
            "op_id": self.op_id, "op_type": self.op_type, "tag": self.tag, "label": self.label,
            "rows_in": rows_in, "rows_out": rows_out, "llm_calls": self.calls, "failed_calls": self.failed_calls,
            "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
            "cost_usd": round(self.cost_usd, 6), "parse_failures": self.parse_failures,
            "parse_failure_rate": (self.parse_failures / self.parsed_items) if self.parsed_items else None,
            "runtime_s": round(time.perf_counter() - self.t0, 3), "started_at": self.started_at, "ended_at": _now(),
        }
        self.logger.op_rows.append(row)
        return row


class RunLogger:
    def __init__(self, out_dir: str | Path | None = None, plan_name: str = "adhoc", run_id: str | None = None,
                 log_prompts: bool = True, budget_usd: float | None = None, max_inline_output_rows: int = 200_000):
        self.plan_name = plan_name
        self.run_id = run_id or f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{plan_name.replace('+', '_')}"
        self.log_prompts = log_prompts
        self.budget_usd = budget_usd
        self.max_inline_output_rows = max_inline_output_rows
        self.total_cost = 0.0
        self.op_rows: list[dict] = []
        self.op_tags: dict[str, str | None] = {}
        self._n_ops = 0
        self._cost_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self.t0 = time.perf_counter()
        self.started_at = _now()
        self.dir: Path | None = None
        self._calls_fh = None
        if out_dir is not None:
            if run_id is None:
                self.run_id, self.dir = new_run_dir(out_dir, plan_name)
            else:
                self.dir = Path(out_dir) / self.run_id
                (self.dir / "outputs").mkdir(parents=True, exist_ok=True)
            self._calls_fh = gzip.open(self.dir / "calls.jsonl.gz", "wt", encoding="utf-8")

    # ---- operators -------------------------------------------------------
    def op(self, op_type: str, label: str, tag: str | None = None) -> OpRecorder:
        self._n_ops += 1
        op_id = f"{self._n_ops:02d}_{op_type}"
        self.op_tags[op_id] = tag
        return OpRecorder(self, op_id, op_type, label, tag)

    def save_output(self, rec: OpRecorder, df: pd.DataFrame) -> None:
        if self.dir is None:
            return
        name = f"{rec.op_id}_{rec.tag}" if rec.tag else rec.op_id
        path = self.dir / "outputs" / (name + (".csv.gz" if len(df) > self.max_inline_output_rows else ".csv"))
        df.to_csv(path, index=False)

    # ---- cost / budget ---------------------------------------------------
    def _add_cost(self, c: float) -> None:
        with self._cost_lock:
            self.total_cost += c

    def check_budget(self) -> None:
        if self.budget_usd is not None and self.total_cost >= self.budget_usd:
            raise BudgetExceeded(f"Budget of ${self.budget_usd:.2f} reached (spent ${self.total_cost:.4f}).")

    # ---- writing ---------------------------------------------------------
    def _write_call(self, record: dict) -> None:
        if self._calls_fh is None:
            return
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self._write_lock:
            self._calls_fh.write(line + "\n")

    def operators_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.op_rows)

    def totals(self) -> dict:
        ops = self.operators_frame()
        if ops.empty:
            return {"llm_calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
        return {
            "llm_calls": int(ops["llm_calls"].sum()),
            "input_tokens": int(ops["input_tokens"].sum()),
            "output_tokens": int(ops["output_tokens"].sum()),
            "cost_usd": round(float(ops["cost_usd"].sum()), 6),
        }

    def finish(self, final: pd.DataFrame | None, meta: dict | None = None, status: str = "ok") -> dict:
        summary = {
            "run_id": self.run_id, "plan": self.plan_name, "status": status,
            "started_at": self.started_at, "ended_at": _now(),
            "runtime_s": round(time.perf_counter() - self.t0, 3), **self.totals(),
            "op_tags": self.op_tags, **(meta or {}),
        }
        if self._calls_fh is not None:
            self._calls_fh.close()
            self._calls_fh = None
        if self.dir is not None:
            self.operators_frame().to_csv(self.dir / "operators.csv", index=False)
            if final is not None:
                final.to_csv(self.dir / "final.csv", index=False)
            (self.dir / "meta.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
        return summary
