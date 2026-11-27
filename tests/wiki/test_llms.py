import subprocess
import sys

import pytest

from slim_llm_memory.wiki import WikiError, config, llms


def test_registered_backend(fake_llm):
    fake_llm.replies = ["hello "]
    assert llms.complete("fake", "p", system="s") == "hello" and fake_llm.calls == [("p", "s")]


def test_command_backend_reads_stdin():
    b = {"upper": [sys.executable, "-c", "import sys; print(sys.stdin.read().upper())"]}
    assert llms.complete("upper", "abc", backends=b) == "ABC"


def test_command_backend_gets_system_prepended():
    b = {"cat": [sys.executable, "-c", "import sys; print(sys.stdin.read())"]}
    assert llms.complete("cat", "Q", system="SYS", backends=b) == "SYS\n\nQ"


def test_missing_binary():
    with pytest.raises(llms.LLMError, match="^nope"):
        llms.complete("nope", "x", backends={"nope": ["/no/such/binary"]})


def test_nonzero_exit_carries_stderr():
    b = {"bad": [sys.executable, "-c", "import sys; sys.stderr.write('boom'); sys.exit(3)"]}
    with pytest.raises(llms.LLMError, match="boom"):
        llms.complete("bad", "x", backends=b)


def test_timeout():
    b = {"slow": [sys.executable, "-c", "import time; time.sleep(5)"]}
    with pytest.raises(llms.LLMError, match="slow"):
        llms.complete("slow", "x", backends=b, timeout=0.2)


def test_empty_answer_is_error(fake_llm):
    fake_llm.replies = ["   "]
    with pytest.raises(llms.LLMError):
        llms.complete("fake", "x")


def test_unknown_backend():
    with pytest.raises(llms.LLMError, match="unknown backend"):
        llms.complete("mystery", "x")


def test_claude_argv(monkeypatch):
    seen = {}

    def run(argv, **kw):
        seen.update(argv=argv, input=kw["input"])
        return subprocess.CompletedProcess(argv, 0, "out", "")

    monkeypatch.setattr(llms.subprocess, "run", run)
    assert llms.complete("claude:sonnet", "hi", system="be brief") == "out"
    assert seen["argv"][:4] == ["claude", "-p", "--model", "sonnet"] and seen["input"] == "hi"
    assert seen["argv"][-2:] == ["--append-system-prompt", "be brief"]
    # plain text in, text out: no tools, no MCP servers, none of the user's hooks or settings, no session file
    for flag in ("--strict-mcp-config", "--no-session-persistence"):
        assert flag in seen["argv"]
    assert seen["argv"][seen["argv"].index("--tools") + 1] == ""
    assert seen["argv"][seen["argv"].index("--setting-sources") + 1] == ""


def test_ollama_routes_to_chat(monkeypatch):
    monkeypatch.setattr("slim_llm_memory.llm.chat",
                        lambda model, messages, **kw: f"{model}:{messages[-1]['content']}")
    assert llms.complete("ollama:qwen2.5:7b-instruct", "hi") == "qwen2.5:7b-instruct:hi"


def test_llm_error_is_a_wiki_error():
    assert issubclass(llms.LLMError, WikiError)


def test_config_rejects_unknown_model(tmp_path):
    (tmp_path / "wiki.toml").write_text("[models]\nfile='droid'\nsummarize='claude'\nact='claude'\n")
    with pytest.raises(WikiError, match="droid"):
        config.load(tmp_path)


def test_config_accepts_command_backend(tmp_path):
    (tmp_path / "wiki.toml").write_text(
        "[models]\nfile='droid'\nsummarize='claude'\nact='ollama:x'\n[backends.droid]\ncmd=['droid','exec','-']\n")
    assert config.load(tmp_path).backends == {"droid": ["droid", "exec", "-"]}


def test_command_is_found_by_name_and_speaks_utf8(monkeypatch):
    """Windows: `claude` is claude.cmd and is found only by its full path; text is cp1252 unless told."""
    import shutil
    import subprocess
    import types

    from slim_llm_memory.wiki import llms
    seen = {}

    def run(argv, **kw):
        seen.update(argv=argv, **kw)
        return types.SimpleNamespace(returncode=0, stdout="Übersicht", stderr="")
    monkeypatch.setattr(shutil, "which", lambda name: r"C:\npm\tool.cmd" if name == "tool" else None)
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(llms, "WINDOWS", True)
    assert llms.complete("t", "hi", backends={"t": ["tool", "-x"]}) == "Übersicht"
    assert seen["argv"] == [r"C:\npm\tool.cmd", "-x"] and seen["encoding"] == "utf-8"
    llms.complete("n", "hi", backends={"n": ["nope", "-y"]})
    assert seen["argv"] == ["nope", "-y"]                  # not installed: left as it is, the run reports it
