"""semop: a small semantic-operator engine over pandas DataFrames (BKMS1 project)."""

from semop.llm import AnthropicClient, MockLLM, OpenAIClient, make_client
from semop.ops import assign_df, count, filter_df, groupby_df, sem_extract, sem_filter, sem_join, sum_
from semop.optimizer import optimize
from semop.plan import LazyFrame, execute, format_plan
from semop.predicates import And, Pred
from semop.runlog import BudgetExceeded, RunLogger
from semop.settings import configure, settings

__all__ = [
    "AnthropicClient", "OpenAIClient", "MockLLM", "make_client",
    "sem_filter", "sem_extract", "sem_join", "filter_df", "assign_df", "groupby_df", "count", "sum_",
    "LazyFrame", "execute", "format_plan", "optimize", "Pred", "And",
    "RunLogger", "BudgetExceeded", "configure", "settings",
]
