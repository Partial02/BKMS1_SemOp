"""List prices in USD per 1M tokens (standard, non-batch).

Claude Haiku 5.5 has a higher tier for prompts over 100K tokens; every call in this
project is a few hundred tokens, so only the <=100K tier is used.
Update these numbers if the provider's price list changes (checked 2026-12-04; the
OpenAI and Gemini rows come from third-party price lists, confirm them on the
providers' pricing pages before a large run).

A model that is not listed costs $0 in the logs, which would make --budget useless,
so scripts/run_experiment.py refuses to run an unlisted model unless --price is given.
"""

PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    # Anthropic (platform.claude.com pricing)
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
    # OpenAI
    "gpt-6-luna": (0.10, 0.50),
    "gpt-6.1-terra": (1.00, 5.00),
    # Google Gemini
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-3.1-flash-lite": (0.25, 1.50),
}


def price_for(model: str) -> tuple[float, float]:
    return PRICES_PER_MTOK.get(model, (0.0, 0.0))


def is_priced(model: str) -> bool:
    return model in PRICES_PER_MTOK


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    p_in, p_out = price_for(model)
    return (input_tokens * p_in + output_tokens * p_out) / 1_000_000
