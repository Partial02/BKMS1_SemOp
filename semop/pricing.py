"""List prices in USD per 1M tokens (standard, non-batch).

Claude Haiku 5.5 has a higher tier for prompts over 100K tokens; every call in this
project is a few hundred tokens, so only the <=100K tier is used.
Update these numbers if the provider's price list changes.
"""

PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "gpt-6-luna": (0.10, 0.50),
}


def price_for(model: str) -> tuple[float, float]:
    return PRICES_PER_MTOK.get(model, (0.0, 0.0))


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    p_in, p_out = price_for(model)
    return (input_tokens * p_in + output_tokens * p_out) / 1_000_000
