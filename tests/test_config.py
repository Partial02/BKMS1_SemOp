"""Offline tests for key loading, client construction and the B2 SQL splitter (no API or DB calls)."""

from __future__ import annotations

import os

import pytest

from baselines.run_b2 import SQL_FILE, redact, split_sections
from semop.env import load_env, parse_env
from semop.llm import GEMINI_OPENAI_BASE_URL, AnthropicClient, OpenAIClient, make_client
from semop.pricing import is_priced


def test_parse_env():
    text = """
# comment
ANTHROPIC_API_KEY=sk-ant-123
export OPENAI_API_KEY="sk-quoted"
GEMINI_API_KEY=
B2_PG_DSN=postgresql://u:p@h:5432/db  # trailing comment
"""
    assert parse_env(text) == {"ANTHROPIC_API_KEY": "sk-ant-123", "OPENAI_API_KEY": "sk-quoted",
                               "B2_PG_DSN": "postgresql://u:p@h:5432/db"}


def test_load_env_shell_wins(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text("SEMOP_TEST_A=file\nSEMOP_TEST_B=file\n", encoding="utf-8")
    monkeypatch.setenv("SEMOP_TEST_A", "shell")
    monkeypatch.delenv("SEMOP_TEST_B", raising=False)
    load_env(f)
    assert os.environ["SEMOP_TEST_A"] == "shell"
    assert os.environ["SEMOP_TEST_B"] == "file"
    monkeypatch.delenv("SEMOP_TEST_B")


def test_make_client_providers(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    a = make_client("anthropic", effort="low", thinking="off")
    assert isinstance(a, AnthropicClient) and a.model == "claude-haiku-5-5" and a.thinking == "off"
    o = make_client("openai")
    assert isinstance(o, OpenAIClient) and o.model == "gpt-6-luna"
    g = make_client("gemini", effort="none")
    assert g.model == "gemini-2.5-flash-lite" and g.base_url == GEMINI_OPENAI_BASE_URL and g.reasoning_effort is None
    for c in (a, o, g):
        assert is_priced(c.price_model)


def test_missing_key_is_reported(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="GEMINI_API_KEY"):
        make_client("gemini")


def test_anthropic_request_shape():
    sent = {}

    class Fake:
        class messages:  # noqa: N801
            @staticmethod
            def create(**kw):
                sent.update(kw)

                class R:
                    content = []
                    stop_reason = "end_turn"

                    class usage:  # noqa: N801
                        input_tokens = 1
                        output_tokens = 1
                return R

    c = AnthropicClient.__new__(AnthropicClient)
    c.client, c.model, c.price_model, c.effort, c.thinking = Fake, "claude-haiku-5-5", "claude-haiku-5-5", "low", "off"
    c.complete([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}], 64)
    assert sent["output_config"] == {"effort": "low"} and sent["thinking"] == {"type": "disabled"}
    assert sent["system"] == "s" and "temperature" not in sent


def test_b2_sections():
    s = split_sections(SQL_FILE.read_text(encoding="utf-8"), 0.25)
    assert {"setup", "prepare", "q1", "q2"} <= set(s)
    for body in s.values():
        assert not any(line.lstrip().startswith(("\\", ":")) for line in body.splitlines())
    assert "'0.25'" in s["q2"] and ":'theta'" not in s["q2"]
    assert redact("postgresql://postgres:pw@localhost/db") == "postgresql://postgres:***@localhost/db"
