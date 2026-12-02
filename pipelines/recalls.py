"""Q1 and Q2 on the CPSC recall listing, and the six experiment plans.

Q1  Find all 2026 recalls of children's products (CPSIA: designed or intended primarily
    for children 12 or younger). Extract each one's hazard type and whether an actual
    injury or death was reported; report the count and harm-reported rate per hazard type.
Q2  For every 2026 recall, decide whether a 2016-2025 recall exists for the same kind of
    product with the same way of causing harm (left join); report repeated vs new
    recalls per hazard type.

The unoptimised plans (Q1, Q2) are written in the "extract everything, filter later"
order. Optimised plans are produced by the optimizer, not written by hand; tests check
that the rewrites match the intended operator order.
"""

from __future__ import annotations

import pandas as pd

from semop.plan import LazyFrame
from semop.predicates import Pred

HAZARD_LABELS = [
    "magnet ingestion", "battery ingestion", "water bead ingestion", "drowning", "suffocation",
    "burn/fire", "crash", "head injury", "entrapment/strangulation", "fall/tip-over",
    "choking (small parts)", "hazardous substance", "other",
]

CHILD_PRODUCT = (
    "{Name of product} described as {Description} is a children's product: a consumer product designed "
    "or intended primarily for children 12 years of age or younger (CPSIA definition). Products mainly "
    "used by adults to care for children, such as baby monitors or bottle sterilizers, do not count."
)

Q1_EXTRACT_INPUT = ["Recall Heading", "Hazard Description", "Incidents"]
Q1_EXTRACT_OUTPUT = {
    "hazard_type": "The primary hazard of the recalled product: the first hazard named in the recall heading.",
    "harm_reported": ("'yes' if the incidents text reports at least one actual injury or death, otherwise 'no'. "
                      "Incidents without an injury (for example a near-choking) count as 'no'."),
}
Q1_ALLOWED = {"hazard_type": HAZARD_LABELS, "harm_reported": ["yes", "no"]}

Q2_EXTRACT_INPUT = ["Name of product", "Description", "Hazard Description"]
Q2_EXTRACT_OUTPUT = {
    "product_type": "The general kind of product, without brand or model, in 1-4 words (e.g. 'dresser', 'teething toy').",
    "hazard_mechanism": "How the product causes harm, in a short phrase (e.g. 'tips over onto a child').",
    "hazard_type": "The primary hazard category.",
}
Q2_ALLOWED = {"hazard_type": HAZARD_LABELS}
SAME_PRODUCT_SAME_HAZARD = (
    "{product_type:left} that {hazard_mechanism:left}, and {product_type:right} that {hazard_mechanism:right}, "
    "are the same kind of product recalled for the same way of causing harm."
)

PLAN_RULES: dict[str, tuple[str, ...]] = {
    "Q1": (),
    "Q1+O1": ("O1",),
    "Q1+O2": ("O2",),
    "Q1+O1+O2": ("O1", "O2"),
    "Q2": (),
    "Q2+O1": ("O1",),
}


def q1_plan(df: pd.DataFrame) -> LazyFrame:
    """Unoptimised: SemEx -> SemFilter -> filter(2026) -> groupby."""
    return (
        LazyFrame.source(df, "recalls")
        .sem_extract(Q1_EXTRACT_INPUT, Q1_EXTRACT_OUTPUT, allowed_values=Q1_ALLOWED, tag="q1_extract")
        .sem_filter(CHILD_PRODUCT, tag="child_filter")
        .filter(Pred("year", "==", 2026))
        .assign("harm", Pred("harm_reported", "==", "yes"))
        .groupby(["hazard_type"], {"n": ("Recall Number", "count"), "harm_rate": ("harm", "mean")}, tag="q1_final")
    )


def q2_plan(df: pd.DataFrame) -> LazyFrame:
    """Unoptimised: SemEx (once, shared by both sides) -> SemJoin[left] with the right-side
    year range inside the join condition -> filter(left 2026) -> per-recall match flag -> groupby."""
    ext = LazyFrame.source(df, "recalls").sem_extract(
        Q2_EXTRACT_INPUT, Q2_EXTRACT_OUTPUT, allowed_values=Q2_ALLOWED, tag="q2_extract")
    return (
        ext.sem_join(ext, SAME_PRODUCT_SAME_HAZARD, how="left",
                     extra_condition=Pred("year:right", "between", (2016, 2025)), tag="q2_join")
        .filter(Pred("year:left", "==", 2026))
        .groupby(["Recall Number:left", "hazard_type:left"], {"n_matches": ("Recall Number:right", "count")},
                 tag="q2_per_left")
        .assign("repeated", Pred("n_matches", ">", 0))
        .groupby(["repeated", "hazard_type:left"], {"n": ("Recall Number:left", "count")}, tag="q2_final")
    )


def build_plan(name: str, df: pd.DataFrame) -> tuple[LazyFrame, LazyFrame]:
    """Returns (written plan, plan to execute)."""
    if name not in PLAN_RULES:
        raise ValueError(f"Unknown plan {name!r}; choose from {list(PLAN_RULES)}")
    base = q1_plan(df) if name.startswith("Q1") else q2_plan(df)
    rules = PLAN_RULES[name]
    return base, (base.optimize(rules) if rules else base)
