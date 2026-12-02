"""Column naming for joins, shared by the join operator and the optimizer.

As in LOTUS, a column present on both sides is renamed ``col:left`` / ``col:right``;
a column present on one side keeps its name.
"""

from __future__ import annotations


def join_rename(left_cols: list[str], right_cols: list[str]) -> tuple[dict[str, str], dict[str, str]]:
    both = set(left_cols) & set(right_cols)
    lmap = {c: (f"{c}:left" if c in both else c) for c in left_cols}
    rmap = {c: (f"{c}:right" if c in both else c) for c in right_cols}
    return lmap, rmap


def join_output_columns(left_cols: list[str], right_cols: list[str]) -> list[str]:
    lmap, rmap = join_rename(left_cols, right_cols)
    return [lmap[c] for c in left_cols] + [rmap[c] for c in right_cols]


def resolve_join_column(name: str, left_cols: list[str], right_cols: list[str]) -> tuple[str, str]:
    """Map an output (or ``col:side``) column name to (side, input column)."""
    for side, cols in (("left", left_cols), ("right", right_cols)):
        suffix = f":{side}"
        if name.endswith(suffix) and name[: -len(suffix)] in cols:
            return side, name[: -len(suffix)]
    in_l, in_r = name in left_cols, name in right_cols
    if in_l and in_r:
        raise ValueError(f"Column {name!r} is on both sides; write {name}:left or {name}:right")
    if in_l:
        return "left", name
    if in_r:
        return "right", name
    raise KeyError(f"Column {name!r} not found on either side of the join")


def to_output_name(name: str, left_cols: list[str], right_cols: list[str]) -> str:
    side, col = resolve_join_column(name, left_cols, right_cols)
    lmap, rmap = join_rename(left_cols, right_cols)
    return lmap[col] if side == "left" else rmap[col]
