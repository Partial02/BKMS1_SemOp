"""Deferred execution: operators build a logical plan; ``execute()`` runs it.

Modelled on LOTUS's LazyFrame. A plan is a DAG of immutable nodes. A node used by
several parents (e.g. one SemExtract feeding both sides of a self-join) is executed
once per run.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import pandas as pd

from semop.ops import relational, semantic
from semop.predicates import And, Pred
from semop.prompts import parse_cols
from semop.runlog import OpRecorder, RunLogger
from semop.schema import join_output_columns


@dataclass(frozen=True, eq=False)
class Node:
    tag: str | None = field(default=None, kw_only=True)  # stable name for outputs/metrics

    @property
    def children(self) -> tuple["Node", ...]:
        return ()

    def with_children(self, *children: "Node") -> "Node":
        return self

    def schema(self) -> list[str]:
        raise NotImplementedError

    def run(self, inputs: list[pd.DataFrame], rec: OpRecorder) -> pd.DataFrame:
        raise NotImplementedError

    @property
    def op_type(self) -> str:
        return type(self).__name__

    def label(self) -> str:
        return ""

    def signature(self) -> str:
        inner = ", ".join(c.signature() for c in self.children)
        return f"{self.op_type}[{self.label()}]({inner})"


@dataclass(frozen=True, eq=False)
class Source(Node):
    name: str = "source"
    df: pd.DataFrame | None = None

    def schema(self) -> list[str]:
        return list(self.df.columns)

    def label(self) -> str:
        return self.name

    def run(self, inputs, rec):
        return self.df.reset_index(drop=True)


@dataclass(frozen=True, eq=False)
class Unary(Node):
    child: Node | None = None

    @property
    def children(self):
        return (self.child,)

    def with_children(self, child):
        return replace(self, child=child)


@dataclass(frozen=True, eq=False)
class Filter(Unary):
    pred: Pred | And | None = None

    def schema(self):
        return self.child.schema()

    def label(self):
        return str(self.pred)

    def run(self, inputs, rec):
        return relational.filter_df(inputs[0], self.pred)


@dataclass(frozen=True, eq=False)
class Assign(Unary):
    col: str = ""
    pred: Pred | And | None = None

    def schema(self):
        return self.child.schema() + [self.col]

    def label(self):
        return f"{self.col} = {self.pred}"

    def run(self, inputs, rec):
        return relational.assign_df(inputs[0], self.col, self.pred)


@dataclass(frozen=True, eq=False)
class GroupBy(Unary):
    keys: tuple[str, ...] = ()
    aggs: tuple[tuple[str, str, str], ...] = ()  # (output, column, func)

    def schema(self):
        return list(self.keys) + [a[0] for a in self.aggs]

    def label(self):
        aggs = ", ".join(f"{o}={f}({c})" for o, c, f in self.aggs)
        return f"by {list(self.keys)}; {aggs}"

    def run(self, inputs, rec):
        return relational.groupby_df(inputs[0], list(self.keys), {o: (c, f) for o, c, f in self.aggs})


@dataclass(frozen=True, eq=False)
class SemFilter(Unary):
    instruction: str = ""
    return_all: bool = False
    out_col: str = "_filter"
    examples: pd.DataFrame | None = None
    strategy: str | None = None

    def schema(self):
        return self.child.schema() + ([self.out_col] if self.return_all else [])

    def referenced_columns(self) -> set[str]:
        return {c for c, _ in parse_cols(self.instruction)}

    def label(self):
        return self.instruction

    def run(self, inputs, rec):
        return semantic.sem_filter(inputs[0], self.instruction, return_all=self.return_all, out_col=self.out_col,
                                   examples=self.examples, strategy=self.strategy, rec=rec)


@dataclass(frozen=True, eq=False)
class SemExtract(Unary):
    input_cols: tuple[str, ...] = ()
    output_cols: tuple[tuple[str, str | None], ...] = ()
    allowed_values: tuple[tuple[str, tuple[str, ...]], ...] = ()
    examples: pd.DataFrame | None = None
    strategy: str | None = None

    def outputs(self) -> list[str]:
        return [k for k, _ in self.output_cols]

    def schema(self):
        return self.child.schema() + self.outputs()

    def label(self):
        return f"{list(self.input_cols)} -> {self.outputs()}"

    def run(self, inputs, rec):
        return semantic.sem_extract(inputs[0], list(self.input_cols), dict(self.output_cols),
                                    allowed_values={k: list(v) for k, v in self.allowed_values},
                                    examples=self.examples, strategy=self.strategy, rec=rec)


@dataclass(frozen=True, eq=False)
class SemJoin(Node):
    left: Node | None = None
    right: Node | None = None
    instruction: str = ""
    how: str = "inner"
    extra_condition: Pred | And | None = None
    examples: pd.DataFrame | None = None
    strategy: str | None = None

    @property
    def children(self):
        return (self.left, self.right)

    def with_children(self, left, right):
        return replace(self, left=left, right=right)

    def schema(self):
        return join_output_columns(self.left.schema(), self.right.schema())

    def label(self):
        extra = f"; AND {self.extra_condition}" if self.extra_condition is not None else ""
        return f"{self.how}: {self.instruction}{extra}"

    def run(self, inputs, rec):
        return semantic.sem_join(inputs[0], inputs[1], self.instruction, how=self.how,
                                 extra_condition=self.extra_condition, examples=self.examples,
                                 strategy=self.strategy, rec=rec)


# --------------------------------------------------------------------------- printing
def format_plan(root: Node) -> str:
    """Indented tree, leaf at the bottom. Shared nodes are printed once and referenced afterwards."""
    lines: list[str] = []
    names: dict[int, str] = {}

    def visit(node: Node, depth: int) -> None:
        pad = "  " * depth
        if id(node) in names:
            lines.append(f"{pad}^ {names[id(node)]} (shared, computed once)")
            return
        names[id(node)] = f"#{len(names) + 1}"
        tag = f" <{node.tag}>" if node.tag else ""
        lines.append(f"{pad}{names[id(node)]} {node.op_type}{tag}: {node.label()}")
        for c in node.children:
            visit(c, depth + 1)

    visit(root, 0)
    return "\n".join(lines)


# --------------------------------------------------------------------------- execution
def execute(root: Node, logger: RunLogger | None = None) -> pd.DataFrame:
    logger = logger or RunLogger()
    memo: dict[int, pd.DataFrame] = {}

    def go(node: Node) -> pd.DataFrame:
        if id(node) in memo:
            return memo[id(node)]
        inputs = [go(c) for c in node.children]
        rec = logger.op(node.op_type, node.label(), node.tag)
        out = node.run(inputs, rec)
        if not isinstance(node, (SemFilter, SemExtract, SemJoin, Source)):
            rec.save_output(out)  # semantic ops already saved their row-level outputs
        rec.finish(rows_in=sum(len(x) for x in inputs) if inputs else len(out), rows_out=len(out))
        memo[id(node)] = out
        return out

    return go(root)


class LazyFrame:
    """Chainable builder. Every method returns a new LazyFrame; nothing runs until execute()."""

    def __init__(self, node: Node):
        self.node = node

    @classmethod
    def source(cls, df: pd.DataFrame, name: str = "source") -> "LazyFrame":
        return cls(Source(name=name, df=df))

    def filter(self, pred: Pred | And, tag: str | None = None) -> "LazyFrame":
        return LazyFrame(Filter(child=self.node, pred=pred, tag=tag))

    def assign(self, col: str, pred: Pred | And, tag: str | None = None) -> "LazyFrame":
        return LazyFrame(Assign(child=self.node, col=col, pred=pred, tag=tag))

    def groupby(self, keys: list[str], aggs: dict[str, tuple[str, str]], tag: str | None = None) -> "LazyFrame":
        return LazyFrame(GroupBy(child=self.node, keys=tuple(keys),
                                 aggs=tuple((o, c, f) for o, (c, f) in aggs.items()), tag=tag))

    def sem_filter(self, instruction: str, *, return_all: bool = False, out_col: str = "_filter",
                   examples: pd.DataFrame | None = None, strategy: str | None = None,
                   tag: str | None = None) -> "LazyFrame":
        return LazyFrame(SemFilter(child=self.node, instruction=instruction, return_all=return_all,
                                   out_col=out_col, examples=examples, strategy=strategy, tag=tag))

    def sem_extract(self, input_cols: list[str], output_cols: dict[str, str | None], *,
                    allowed_values: dict[str, list[str]] | None = None, examples: pd.DataFrame | None = None,
                    strategy: str | None = None, tag: str | None = None) -> "LazyFrame":
        allowed = tuple((k, tuple(v)) for k, v in (allowed_values or {}).items())
        return LazyFrame(SemExtract(child=self.node, input_cols=tuple(input_cols),
                                    output_cols=tuple(output_cols.items()), allowed_values=allowed,
                                    examples=examples, strategy=strategy, tag=tag))

    def sem_join(self, other: "LazyFrame", instruction: str, *, how: str = "inner",
                 extra_condition: Pred | And | None = None, examples: pd.DataFrame | None = None,
                 strategy: str | None = None, tag: str | None = None) -> "LazyFrame":
        return LazyFrame(SemJoin(left=self.node, right=other.node, instruction=instruction, how=how,
                                 extra_condition=extra_condition, examples=examples, strategy=strategy, tag=tag))

    def optimize(self, rules: tuple[str, ...] = ("O1", "O2")) -> "LazyFrame":
        from semop.optimizer import optimize

        return LazyFrame(optimize(self.node, rules))

    def explain(self) -> str:
        return format_plan(self.node)

    def print_plan(self) -> None:
        print(self.explain())

    def signature(self) -> str:
        return self.node.signature()

    def execute(self, logger: RunLogger | None = None) -> pd.DataFrame:
        return execute(self.node, logger)

    def __repr__(self) -> str:
        return f"LazyFrame(\n{self.explain()}\n)"
