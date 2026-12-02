"""Prompt construction. Modelled on lotus/templates/task_instructions.py.

A natural-language instruction refers to columns with ``{col}``; join instructions
use ``{col:left}`` / ``{col:right}``. As in LOTUS, the instruction becomes a *claim*
with the braces removed, and the referenced values are given as a context block.
"""

from __future__ import annotations

import json
import re
from typing import Any

COL_RE = re.compile(r"\{([^{}]+?)(?::(left|right))?\}")

FILTER_SYSTEM = (
    "The user will provide a claim and some relevant context.\n"
    "Your job is to determine whether the claim is true for the given context."
)
FILTER_ANSWER = "Respond with only True or False."
FILTER_COT = (
    "First reason step by step in a few sentences. Then, on the last line, write "
    "'Answer: True' or 'Answer: False'."
)

EXTRACT_SYSTEM = (
    "The user will provide some context. Extract the requested attributes from it.\n"
    "Respond with a single JSON object whose keys are exactly the attribute names below."
)
EXTRACT_COT = (
    "First reason step by step in a few sentences. Then, on the last line, write the JSON object."
)


def parse_cols(instruction: str) -> list[tuple[str, str | None]]:
    """Columns referenced in an instruction, as (name, side) with side in {None, 'left', 'right'}."""
    seen: list[tuple[str, str | None]] = []
    for m in COL_RE.finditer(instruction):
        key = (m.group(1).strip(), m.group(2))
        if key not in seen:
            seen.append(key)
    return seen


def claim_text(instruction: str) -> str:
    def repl(m: re.Match) -> str:
        return f"{m.group(1).strip()} ({m.group(2)})" if m.group(2) else m.group(1).strip()

    return COL_RE.sub(repl, instruction)


def clean_value(v: Any) -> str:
    if v is None or (isinstance(v, float) and v != v):
        return ""
    return re.sub(r"\s+", " ", str(v)).strip()


def context_block(items: list[tuple[str, Any]]) -> str:
    return "\n".join(f"[{label}]: {clean_value(v)}" for label, v in items)


def filter_messages(context: str, claim: str, strategy: str | None = None,
                    examples: list[dict] | None = None) -> list[dict]:
    """examples: [{"context": str, "answer": bool, "reasoning": str | None}]"""
    system = FILTER_SYSTEM + "\n" + (FILTER_COT if strategy == "cot" else FILTER_ANSWER)
    msgs = [{"role": "system", "content": system}]
    for ex in examples or []:
        msgs.append({"role": "user", "content": f"Context:\n{ex['context']}\n\nClaim: {claim}"})
        ans = "True" if ex["answer"] else "False"
        if strategy == "cot":
            msgs.append({"role": "assistant", "content": f"{ex.get('reasoning') or ''}\nAnswer: {ans}".strip()})
        else:
            msgs.append({"role": "assistant", "content": ans})
    msgs.append({"role": "user", "content": f"Context:\n{context}\n\nClaim: {claim}"})
    return msgs


def attribute_spec(output_cols: dict[str, str | None], allowed: dict[str, list[str]]) -> str:
    lines = []
    for name, desc in output_cols.items():
        line = f"- {name}: {desc or 'extract this attribute'}"
        if name in allowed:
            line += f" Allowed values: {json.dumps(allowed[name])}. Use exactly one of them."
        lines.append(line)
    return "Attributes:\n" + "\n".join(lines)


def extract_messages(context: str, output_cols: dict[str, str | None], allowed: dict[str, list[str]],
                     strategy: str | None = None, examples: list[dict] | None = None) -> list[dict]:
    """examples: [{"context": str, "answer": dict, "reasoning": str | None}]"""
    system = EXTRACT_SYSTEM + "\n" + attribute_spec(output_cols, allowed)
    system += "\n" + (EXTRACT_COT if strategy == "cot" else "Output only the JSON object.")
    msgs = [{"role": "system", "content": system}]
    for ex in examples or []:
        msgs.append({"role": "user", "content": f"Context:\n{ex['context']}"})
        body = json.dumps(ex["answer"], ensure_ascii=False)
        if strategy == "cot" and ex.get("reasoning"):
            body = f"{ex['reasoning']}\n{body}"
        msgs.append({"role": "assistant", "content": body})
    msgs.append({"role": "user", "content": f"Context:\n{context}"})
    return msgs
