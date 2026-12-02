"""Deterministic keyword-based responder for MockLLM (tests and --dry-run).

It reads the prompts built by semop.prompts, so its answers are plausible enough
to give realistic selectivities and token counts without calling an API.
It is not a baseline and its accuracy is not meaningful.
"""

from __future__ import annotations

import json
import re

CHILD_WORDS = re.compile(r"\b(child|children|kids?|toys?|bab(y|ies)|infants?|toddlers?|youth|crib|teeth(er|ing))\b", re.I)


def _context(messages: list[dict]) -> str:
    return messages[-1]["content"]


def _field(ctx: str, label: str) -> str:
    m = re.search(rf"^\[{re.escape(label)}\]: (.*)$", ctx, re.M)
    return m.group(1).strip().lower() if m else ""


def _filter(system: str, user: str) -> str:
    ctx, _, claim = user.rpartition("Claim:")
    if "children" in claim.lower():
        hit = bool(CHILD_WORDS.search(ctx)) and not re.search(r"\badults?\b", ctx, re.I)
        return "True" if hit else "False"
    if "(left)" in ctx and "(right)" in ctx:
        left = {m.group(1): m.group(2).strip().lower() for m in re.finditer(r"^\[(.+?) \(left\)\]: (.*)$", ctx, re.M)}
        right = {m.group(1): m.group(2).strip().lower() for m in re.finditer(r"^\[(.+?) \(right\)\]: (.*)$", ctx, re.M)}
        same = all(left.get(k) == right.get(k) for k in left) and bool(left)
        return "True" if same else "False"
    return "False"


def _extract(system: str, user: str) -> str:
    ctx = user.lower()
    out = {}
    for m in re.finditer(r"^- (\w+): (.*)$", system, re.M):
        name, rest = m.group(1), m.group(2)
        allowed = re.search(r"Allowed values: (\[.*?\])", rest)
        if allowed:
            labels = json.loads(allowed.group(1))
            if set(labels) == {"yes", "no"}:
                out[name] = "yes" if re.search(r"injur|death|died|burn|bruis", ctx) else "no"
                continue
            pick = "other"
            for lab in labels:
                key = re.split(r"[\s/(]", lab)[0]
                if lab != "other" and len(key) > 2 and key[:5] in ctx:
                    pick = lab
                    break
            out[name] = pick
        else:
            name_line = _field(user, "Name of product") or ctx
            words = re.findall(r"[a-z]+", name_line)
            out[name] = " ".join(words[-2:]) if words else "unknown"
    return json.dumps(out)


def keyword_responder(messages: list[dict]) -> str:
    system = messages[0]["content"] if messages[0]["role"] == "system" else ""
    user = _context(messages)
    if system.startswith("The user will provide a claim"):
        return _filter(system, user)
    return _extract(system, user)
