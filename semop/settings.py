"""Global settings, in the spirit of ``lotus.settings``."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from semop.llm import LLMClient


@dataclass
class Settings:
    lm: "LLMClient | None" = None
    # Number of LLM requests in flight at once. Keep it fixed across plans so latency is comparable.
    # 70 = 80% of a 4,000 RPM account at about 1.3 s per call (3,200 x 1.3 / 60).
    concurrency: int = 70
    # Client-side cap on requests started per minute (retries included); None = no cap.
    # scripts/run_experiment.py sets it (default 3,200 = 80% of 4,000 RPM) for real API runs.
    rpm_limit: int | None = None
    # Retries after the first failed attempt. Every attempt is logged as its own call.
    max_retries: int = 3
    backoff_base_s: float = 1.0
    # Stop the run when the accumulated cost (USD, list price) reaches this value. None = no limit.
    budget_usd: float | None = None
    # Column that identifies a row in every DataFrame. Kept through every operator.
    id_col: str = "Recall Number"
    # Store the full prompt of every call in calls.jsonl.gz (large for a full Q2 run).
    log_prompts: bool = True
    # How many join pairs are materialised and sent to the executor at a time.
    join_chunk_size: int = 5000
    progress_bar: bool = True
    # max_tokens per call. Thinking counts toward it on Claude models.
    max_tokens_filter: int = 1024
    max_tokens_extract: int = 1024


settings = Settings()


def configure(**kwargs: Any) -> Settings:
    names = {f.name for f in fields(Settings)}
    for key, value in kwargs.items():
        if key not in names:
            raise ValueError(f"Unknown setting: {key}")
        setattr(settings, key, value)
    return settings
