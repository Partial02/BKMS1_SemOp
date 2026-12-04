"""Read API keys and connection strings from a ``.env`` file at the repository root.

Copy ``.env.example`` to ``.env`` and fill in the values. ``.env`` is in ``.gitignore``.
Variables already set in the shell win over the file, so ``$env:ANTHROPIC_API_KEY = ...``
still works. No third-party package is needed (python-dotenv is not used).
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENV_FILE = ROOT / ".env"

#: Which variable each provider reads its key from (the SDKs and litellm use the same names).
KEY_VARS = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY"}


def parse_env(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export "):].strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        elif " #" in value:  # inline comment after an unquoted value
            value = value.split(" #", 1)[0].rstrip()
        if key and value:  # empty values are skipped so a blank template line never masks a shell variable
            out[key] = value
    return out


def load_env(path: str | Path | None = None, override: bool = False) -> dict[str, str]:
    """Load ``path`` (default: ``<repo>/.env``) into ``os.environ``; returns the variables it set."""
    p = Path(path) if path else DEFAULT_ENV_FILE
    if not p.is_file():
        return {}
    loaded = {}
    for key, value in parse_env(p.read_text(encoding="utf-8-sig")).items():
        if override or not os.environ.get(key):
            os.environ[key] = value
            loaded[key] = value
    return loaded


def require_key(provider: str) -> str:
    var = KEY_VARS[provider]
    value = os.environ.get(var, "")
    if not value:
        raise SystemExit(f"{var} is not set. Put it in {DEFAULT_ENV_FILE} (copy .env.example) "
                         f"or set it in the shell before running with --provider {provider}.")
    return value
