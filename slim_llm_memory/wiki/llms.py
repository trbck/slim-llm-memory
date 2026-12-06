"""One way to ask a model for text, whatever the model is.

A spec names the backend: ``claude`` / ``claude:<model>`` (the ``claude -p`` CLI),
``ollama:<model>``, the name of a ``[backends.<name>]`` connector from ``wiki.toml``, or a name
passed to :func:`register`.

A connector is one of two kinds. A command (``cmd = [...]``): the prompt arrives on stdin, or in
place of ``{prompt}`` when an argument holds that word, and the answer is read from stdout. A web
endpoint (``url = ...``, ``model = ...``): any service that speaks the OpenAI chat format, which
covers Azure OpenAI, OpenRouter, vLLM, LM Studio and Ollama's ``/v1``. Its key is read from the
environment variable named by ``key_env`` and never from the file.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from typing import Any, Callable, Iterable, Iterator

from . import WikiError

# The claude CLI as a plain text-in, text-out model: no tools, no MCP servers, none of the user's hooks
# or settings (they would be mixed into every summary), and no session file per call.
CLAUDE_PLAIN = ["--tools", "", "--strict-mcp-config", "--no-session-persistence", "--setting-sources", ""]

WINDOWS = os.name == "nt"

Backend = Callable[[str, "str | None", float], str]
Pieces = Callable[[str, "str | None", float], Iterable[str]]
_registered: dict[str, Backend] = {}
_streams: dict[str, Pieces] = {}


class LLMError(WikiError):
    """The backend could not produce an answer. The message starts with the backend's name."""


def register(name: str, fn: Backend, stream: "Pieces | None" = None) -> None:
    """``stream`` is the same backend giving its answer in pieces; without it :func:`stream` gives one piece."""
    _registered[name] = fn
    if stream is None:
        _streams.pop(name, None)
    else:
        _streams[name] = stream


def unregister(name: str) -> None:
    _registered.pop(name, None)
    _streams.pop(name, None)


def known(spec: str, backends: "dict[str, Any] | None" = None) -> bool:
    if not isinstance(spec, str) or not spec:
        return False
    if spec in _registered or spec in (backends or {}) or spec == "claude":
        return True
    head, _, model = spec.partition(":")
    return head in ("claude", "ollama") and bool(model)


def _command(name: str, argv: list[str], prompt: str, timeout: float) -> str:
    if WINDOWS:                                            # claude.cmd starts only by its full path there
        argv = [shutil.which(argv[0]) or argv[0], *argv[1:]]
    try:
        done = subprocess.run(argv, input=prompt, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=timeout)
    except FileNotFoundError:
        raise LLMError(f"{name}: command not found: {argv[0]}") from None
    except subprocess.TimeoutExpired:
        raise LLMError(f"{name}: no answer after {timeout:g} s") from None
    if done.returncode != 0:
        raise LLMError(f"{name}: exit code {done.returncode}: {(done.stderr or '').strip()[:200]}")
    return done.stdout


def _endpoint(name: str, entry: dict, prompt: str, system: "str | None", timeout: float) -> str:
    import httpx

    headers = {str(k): str(v) for k, v in (entry.get("headers") or {}).items()}
    key_env = entry.get("key_env")
    if key_env:
        key = os.environ.get(key_env)
        if not key:
            raise LLMError(f"{name}: the environment variable {key_env} is not set")
        header = entry.get("key_header") or "Authorization"
        headers[header] = f"Bearer {key}" if header.lower() == "authorization" else key
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    try:
        reply = httpx.post(entry["url"], json={"model": entry["model"], "messages": messages}, headers=headers,
                           timeout=float(entry.get("timeout") or timeout))
        reply.raise_for_status()
        return reply.json()["choices"][0]["message"]["content"] or ""
    except httpx.HTTPStatusError as exc:
        raise LLMError(f"{name}: the endpoint answered {exc.response.status_code}: "
                       f"{exc.response.text.strip()[:200]}") from None
    except httpx.HTTPError as exc:
        raise LLMError(f"{name}: {type(exc).__name__}: {exc}") from None
    except (KeyError, IndexError, TypeError, ValueError):
        raise LLMError(f"{name}: the endpoint's answer is not in the OpenAI chat format") from None


def complete(spec: str, prompt: str, *, system: "str | None" = None, timeout: float = 600.0,
             backends: "dict[str, Any] | None" = None) -> str:
    """Send ``prompt`` to the backend named by ``spec`` and return its answer, stripped."""
    backends = backends or {}
    head, _, model = spec.partition(":")
    if spec in _registered:
        text = _registered[spec](prompt, system, timeout)
    elif spec in backends and isinstance(backends[spec], dict):
        text = _endpoint(spec, backends[spec], prompt, system, timeout)
    elif spec in backends:
        whole = f"{system}\n\n{prompt}" if system else prompt
        argv = list(backends[spec])
        if any("{prompt}" in arg for arg in argv):         # a CLI that wants the prompt as an argument
            text = _command(spec, [arg.replace("{prompt}", whole) for arg in argv], "", timeout)
        else:
            text = _command(spec, argv, whole, timeout)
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
        raise LLMError(f"{spec}: unknown backend (use claude, ollama:<model>, or a [backends] name)")  # noqa: E501
    text = (text or "").strip()
    if not text:
        raise LLMError(f"{spec}: empty answer")
    return text


def stream(spec: str, prompt: str, *, system: "str | None" = None, timeout: float = 600.0,
           backends: "dict[str, Any] | None" = None) -> Iterator[str]:
    """The answer of :func:`complete` in pieces, as the model writes it. An ``ollama:`` model writes in
    pieces; every other backend gives its whole answer as one piece."""
    head, _, model = spec.partition(":")
    if spec in _streams:
        pieces: Iterable[str] = _streams[spec](prompt, system, timeout)
    elif spec not in _registered and spec not in (backends or {}) and head == "ollama" and model:
        from .. import llm
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        pieces = llm.chat(model, messages, stream=True, timeout=timeout)
    else:
        yield complete(spec, prompt, system=system, timeout=timeout, backends=backends)
        return
    import httpx

    wrote = False
    try:
        for piece in pieces:
            if piece:
                wrote = wrote or bool(piece.strip())
                yield piece
    except httpx.HTTPError as exc:
        raise LLMError(f"{spec}: {exc}") from None
    if not wrote:
        raise LLMError(f"{spec}: empty answer")
