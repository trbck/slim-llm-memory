"""Fixtures for the wiki tests: a temporary vault and a scripted LLM backend. Everything is offline."""
from __future__ import annotations

from pathlib import Path

import pytest

VAULT_TOML = '''
[models]
file = "fake"
summarize = "fake"
act = "fake"

[index]
embedder = "noop:64"
min_score = -1.0

[topics]
"features/checkout" = "Checkout flow"

[[sources]]
path = "."
include = ["**/*.md"]

[actions.next-steps-bpm]
role = "Business process manager"
goal = "Show next steps for features"
scope = ["features/*"]
k = 12

[actions.meeting-prep]
goal = "Prepare {feature} to be presented at the next meeting"
'''


class FakeLLM:
    def __init__(self) -> None:
        self.replies: list = []
        self.calls: list[tuple[str, "str | None"]] = []
        self.default = "ok [1]"

    def __call__(self, prompt: str, system: "str | None", timeout: float) -> str:
        self.calls.append((prompt, system))
        reply = self.replies.pop(0) if self.replies else self.default
        if isinstance(reply, Exception):
            raise reply
        return reply(prompt) if callable(reply) else reply


@pytest.fixture
def fake_llm():
    from slim_llm_memory.wiki import llms
    fake = FakeLLM()
    llms.register("fake", fake)
    yield fake
    llms.unregister("fake")


@pytest.fixture
def vault(tmp_path: Path, fake_llm) -> Path:
    (tmp_path / "wiki.toml").write_text(VAULT_TOML, encoding="utf-8")
    return tmp_path
