"""Rule-based plan rewriting. Two rules only.

O1  predicate pushdown
    - A Filter moves below SemFilter / SemExtract / Assign when it does not use a
      column that operator creates.
    - A Filter above a SemJoin is split into conjuncts; a conjunct that uses only
      left columns moves to the left input. A conjunct that uses only right columns
      moves to the right input for an inner join only (for a left join that would
      turn "no match" rows into dropped rows).
    - A SemJoin's extra_condition is split the same way: right-only conjuncts move to
      the right input (safe for inner and left joins, because they are part of the
      join condition), left-only conjuncts move to the left input for inner joins.
    - A Filter above a GroupBy moves below it when it uses only grouping keys.

O2  operation reordering
    - SemFilter(SemExtract(x)) -> SemExtract(SemFilter(x)) when the filter's
      instruction does not reference a column the extraction creates. Filtering first
      means the (more expensive, JSON-producing) extraction runs on fewer rows.

Rules are applied bottom-up until nothing changes. Shared sub-plans stay shared when
they are not rewritten.
"""

from __future__ import annotations

from dataclasses import replace

from semop.plan import Assign, Filter, GroupBy, Node, SemExtract, SemFilter, SemJoin
from semop.predicates import conj
from semop.schema import resolve_join_column


def _push_filter(f: Filter) -> Node | None:
    child = f.child
    cols = f.pred.columns()
    if isinstance(child, SemFilter):
        if child.return_all and child.out_col in cols:
            return None
        return replace(child, child=replace(f, child=child.child))
    if isinstance(child, SemExtract):
        if cols & set(child.outputs()):
            return None
        return replace(child, child=replace(f, child=child.child))
    if isinstance(child, Assign):
        if child.col in cols:
            return None
        return replace(child, child=replace(f, child=child.child))
    if isinstance(child, GroupBy):
        if cols <= set(child.keys):
            return replace(child, child=replace(f, child=child.child))
        return None
    if isinstance(child, SemJoin):
        lcols, rcols = child.left.schema(), child.right.schema()
        to_left, to_right, keep = [], [], []
        for p in f.pred.conjuncts():
            sides = {resolve_join_column(c, lcols, rcols) for c in p.columns()}
            side_names = {s for s, _ in sides}
            mapping = {c: resolve_join_column(c, lcols, rcols)[1] for c in p.columns()}
            if side_names == {"left"}:
                to_left.append(p.rename(mapping))
            elif side_names == {"right"} and child.how == "inner":
                to_right.append(p.rename(mapping))
            else:
                keep.append(p)
        if not to_left and not to_right:
            return None
        left = Filter(child=child.left, pred=conj(to_left)) if to_left else child.left
        right = Filter(child=child.right, pred=conj(to_right)) if to_right else child.right
        new_join = replace(child, left=left, right=right)
        rest = conj(keep)
        return replace(f, child=new_join, pred=rest) if rest is not None else new_join
    return None


def _push_join_condition(j: SemJoin) -> Node | None:
    if j.extra_condition is None:
        return None
    lcols, rcols = j.left.schema(), j.right.schema()
    to_left, to_right, keep = [], [], []
    for p in j.extra_condition.conjuncts():
        sides = {resolve_join_column(c, lcols, rcols)[0] for c in p.columns()}
        mapping = {c: resolve_join_column(c, lcols, rcols)[1] for c in p.columns()}
        if sides == {"right"}:
            to_right.append(p.rename(mapping))
        elif sides == {"left"} and j.how == "inner":
            to_left.append(p.rename(mapping))
        else:
            keep.append(p)
    if not to_left and not to_right:
        return None
    left = Filter(child=j.left, pred=conj(to_left)) if to_left else j.left
    right = Filter(child=j.right, pred=conj(to_right)) if to_right else j.right
    return replace(j, left=left, right=right, extra_condition=conj(keep))


def _reorder_semfilter(n: SemFilter) -> Node | None:
    child = n.child
    if not isinstance(child, SemExtract):
        return None
    if n.referenced_columns() & set(child.outputs()):
        return None
    return replace(child, child=replace(n, child=child.child))


def _rewrite_here(node: Node, rules: tuple[str, ...]) -> Node | None:
    if "O1" in rules:
        if isinstance(node, Filter):
            r = _push_filter(node)
            if r is not None:
                return r
        if isinstance(node, SemJoin):
            r = _push_join_condition(node)
            if r is not None:
                return r
    if "O2" in rules and isinstance(node, SemFilter):
        return _reorder_semfilter(node)
    return None


def optimize(root: Node, rules: tuple[str, ...] = ("O1", "O2"), max_passes: int = 50) -> Node:
    unknown = set(rules) - {"O1", "O2"}
    if unknown:
        raise ValueError(f"Unknown rules: {unknown}")

    def one_pass(node: Node, memo: dict[int, Node], changed: list[bool]) -> Node:
        if id(node) in memo:
            return memo[id(node)]
        kids = tuple(one_pass(c, memo, changed) for c in node.children)
        new = node.with_children(*kids) if any(a is not b for a, b in zip(kids, node.children)) else node
        r = _rewrite_here(new, rules)
        if r is not None:
            changed[0] = True
            new = r
        memo[id(node)] = new
        return new

    for _ in range(max_passes):
        changed = [False]
        root = one_pass(root, {}, changed)
        if not changed[0]:
            return root
    raise RuntimeError("Optimizer did not reach a fixed point")
