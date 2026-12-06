"""Runs a batch of LLM requests concurrently with retries, logging and a budget guard."""

from __future__ import annotations

import random
import threading
import time
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable

from semop.runlog import BudgetExceeded, OpRecorder
from semop.settings import settings


@dataclass
class LLMRequest:
    messages: list[dict]
    meta: dict  # row ids etc., copied into the call log
    max_tokens: int


@dataclass
class LLMResult:
    parsed: Any
    parse_ok: bool
    text: str | None
    error: str | None


ParseFn = Callable[[str], tuple[Any, bool]]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _progress(total: int, desc: str, enabled: bool):
    if not enabled:
        return None
    try:
        from tqdm import tqdm

        return tqdm(total=total, desc=desc)
    except ImportError:
        return None


class _Pacer:
    """Spaces request starts at least 60/rpm seconds apart across all worker threads."""

    def __init__(self, rpm: int | None):
        self.interval = 60.0 / rpm if rpm else 0.0
        self.next_t = 0.0
        self.lock = threading.Lock()

    def wait(self) -> None:
        if not self.interval:
            return
        with self.lock:
            now = time.perf_counter()
            t = max(now, self.next_t)
            self.next_t = t + self.interval
        if t > now:
            time.sleep(t - now)


_pacer = _Pacer(None)


def _get_pacer() -> _Pacer:
    """One pacer per rpm value, shared by every operator so the cap holds for the whole run."""
    global _pacer
    rpm = settings.rpm_limit
    if (60.0 / rpm if rpm else 0.0) != _pacer.interval:
        _pacer = _Pacer(rpm)
    return _pacer


def run_requests(requests: list[LLMRequest], rec: OpRecorder, parse: ParseFn, default: Any,
                 progress_bar: bool | None = None) -> list[LLMResult]:
    """Send ``requests`` with ``settings.concurrency`` workers, at most ``settings.rpm_limit`` starts a minute.

    A request that still fails after ``settings.max_retries`` retries gets ``default``
    with ``parse_ok=False``. Each attempt is logged as a separate call.
    """
    lm = settings.lm
    if lm is None:
        raise RuntimeError("No LM configured. Call semop.configure(lm=...) first.")
    logger = rec.logger
    results: list[LLMResult | None] = [None] * len(requests)
    bar = _progress(len(requests), rec.op_id, settings.progress_bar if progress_bar is None else progress_bar)
    pacer = _get_pacer()

    def work(i: int) -> None:
        req = requests[i]
        attempt = 0
        while True:
            logger.check_budget()
            pacer.wait()
            attempt += 1
            started, t0 = _now(), time.perf_counter()
            text = err = stop = None
            in_tok = out_tok = 0
            try:
                c = lm.complete(req.messages, req.max_tokens)
                text, in_tok, out_tok, stop = c.text, c.input_tokens, c.output_tokens, c.stop_reason
            except Exception as e:  # noqa: BLE001 - every provider error is retried and logged
                err = f"{type(e).__name__}: {e}"
            latency = (time.perf_counter() - t0) * 1000
            if err is None:
                parsed, ok = parse(text)
                if parsed is None:  # parsers may return a best-effort value with ok=False; keep it
                    parsed = default
            else:
                parsed, ok = None, None
            give_up = err is not None and attempt > settings.max_retries
            if give_up:
                parsed, ok = default, False
            rec.log_call(meta=req.meta, messages=req.messages, text=text, parsed=parsed, parse_ok=ok,
                         input_tokens=in_tok, output_tokens=out_tok, latency_ms=latency, attempt=attempt,
                         started_at=started, ended_at=_now(), stop_reason=stop, error=err,
                         model=lm.model, price_model=lm.price_model)
            if err is None or give_up:
                results[i] = LLMResult(parsed, bool(ok), text, err)
                if bar is not None:
                    bar.update(1)
                return
            time.sleep(settings.backoff_base_s * (2 ** (attempt - 1)) * (0.5 + random.random()))

    pool = ThreadPoolExecutor(max_workers=max(1, settings.concurrency))
    try:
        futures = [pool.submit(work, i) for i in range(len(requests))]
        done, _ = wait(futures, return_when=FIRST_EXCEPTION)
        for f in done:
            exc = f.exception()
            if exc is not None:
                pool.shutdown(wait=True, cancel_futures=True)
                raise exc
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        if bar is not None:
            bar.close()
    missing = [i for i, r in enumerate(results) if r is None]
    if missing:  # can only happen if a worker was cancelled by a budget stop
        raise BudgetExceeded(f"{len(missing)} requests were not run.")
    return results  # type: ignore[return-value]
