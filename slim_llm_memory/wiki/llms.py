"""One way to ask a model for text, whatever the model is.

A spec names the backend: ``claude`` / ``claude:<model>`` (the ``claude -p`` CLI),
``ollama:<model>``, the name of a ``[backends.<name>]`` command from ``wiki.toml`` (prompt on
stdin, answer on stdout), or a name passed to :func:`register`.
"""
from __future__ import annotations

import subprocess
from typing import Callable

from . import WikiError

# The claude CLI as a plain text-in, text-out model: no tools, no MCP servers, none of the user's hooks
# or settings (they would be mixed into every summary), and no session file per call.
CLAUDE_PLAIN = ["--tools", "", "--strict-mcp-config", "--no-session-persistence", "--setting-sources", ""]

Backend = Callable[[str, "str | None", float], str]
_registered: dict[str, Backend] = {}


class LLMError(WikiError):
    """The backend could not produce an answer. The message starts with the backend's name."""


def register(name: str, fn: Backend) -> None:
    _registered[name] = fn


def unregister(name: str) -> None:
    _registered.pop(name, None)


def known(spec: str, backends: "dict[str, list[str]] | None" = None) -> bool:
    if not isinstance(spec, str) or not spec:
        return False
    if spec in _registered or spec in (backends or {}) or spec == "claude":
        return True
    head, _, model = spec.partition(":")
    return head in ("claude", "ollama") and bool(model)


def _command(name: str, argv: list[str], prompt: str, timeout: float) -> str:
    try:
        done = subprocess.run(argv, input=prompt, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError:
        raise LLMError(f"{name}: command not found: {argv[0]}") from None
    except subprocess.TimeoutExpired:
        raise LLMError(f"{name}: no answer after {timeout:g} s") from None
    if done.returncode != 0:
        raise LLMError(f"{name}: exit code {done.returncode}: {(done.stderr or '').strip()[:200]}")
    return done.stdout


def complete(spec: str, prompt: str, *, system: "str | None" = None, timeout: float = 600.0,
             backends: "dict[str, list[str]] | None" = None) -> str:
    """Send ``prompt`` to the backend named by ``spec`` and return its answer, stripped."""
    backends = backends or {}
    head, _, model = spec.partition(":")
    if spec in _registered:
        text = _registered[spec](prompt, system, timeout)
    elif spec in backends:
        text = _command(spec, list(backends[spec]), f"{system}\n\n{prompt}" if system else prompt, timeout)
    elif head == "claude":
        argv = ["claude", "-p"] + (["--model", model] if model else []) + CLAUDE_PLAIN
        if system:
            argv += ["--append-system-prompt", system]
        text = _command(spec, argv, prompt, timeout)
    elif head == "ollama" and model:
        import httpx

        from .. import llm
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        try:
            text = llm.chat(model, messages, timeout=timeout)
        except httpx.HTTPError as exc:
            raise LLMError(f"{spec}: {exc}") from None
    else:
        raise LLMError(f"{spec}: unknown backend (use claude, ollama:<model>, or a [backends] name)")
    text = (text or "").strip()
    if not text:
        raise LLMError(f"{spec}: empty answer")
    return text
