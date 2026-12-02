"""Parsing of raw LLM outputs. A parse failure is reported, never silently hidden."""

from __future__ import annotations

import json
import re
from typing import Any

_BOOL_RE = re.compile(r"\b(true|false)\b", re.IGNORECASE)


def parse_bool(text: str | None) -> tuple[bool | None, bool]:
    """Returns (value, ok). Looks after the last 'Answer:' if present (CoT output)."""
    if not text:
        return None, False
    t = text.strip()
    idx = t.lower().rfind("answer:")
    if idx >= 0:
        t = t[idx + len("answer:"):]
    head = re.match(r"^\W*(true|false)\b", t.strip(), re.IGNORECASE)
    if head:
        return head.group(1).lower() == "true", True
    found = {m.lower() for m in _BOOL_RE.findall(t)}
    if len(found) == 1:
        return found.pop() == "true", True
    return None, False


def _json_candidates(text: str) -> list[str]:
    t = re.sub(r"```(?:json)?", "", text)
    out, depth, start = [], 0, None
    for i, ch in enumerate(t):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                out.append(t[start:i + 1])
    return out


def parse_json_object(text: str | None) -> dict | None:
    """Last parseable top-level JSON object in the text (CoT puts it last)."""
    if not text:
        return None
    for cand in reversed(_json_candidates(text)):
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def _norm(s: str) -> str:
    s = re.sub(r"\s*([/()])\s*", r"\1", s.strip().lower())
    return re.sub(r"[\s_\-]+", " ", s).strip()


def normalize_label(value: Any, allowed: list[str]) -> str | None:
    """Map a value onto an allowed label, tolerating case/space/underscore/hyphen differences."""
    if value is None:
        return None
    v = _norm(str(value))
    for label in allowed:
        if _norm(label) == v:
            return label
    return None


def parse_extraction(text: str | None, output_cols: list[str], allowed: dict[str, list[str]],
                     invalid_value: str) -> tuple[dict[str, Any], bool, str | None]:
    """Returns (values, ok, error). Missing keys or values outside the allowed labels -> invalid_value."""
    obj = parse_json_object(text)
    if obj is None:
        return {c: (invalid_value if c in allowed else None) for c in output_cols}, False, "no JSON object"
    lower = {str(k).strip().lower(): v for k, v in obj.items()}
    values, problems = {}, []
    for col in output_cols:
        raw = obj.get(col, lower.get(col.lower()))
        if raw is None:
            problems.append(f"missing {col}")
            values[col] = invalid_value if col in allowed else None
        elif col in allowed:
            lab = normalize_label(raw, allowed[col])
            if lab is None:
                problems.append(f"{col}={raw!r} not allowed")
                values[col] = invalid_value
            else:
                values[col] = lab
        else:
            values[col] = raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False)
    return values, not problems, "; ".join(problems) or None
