from pathlib import Path

import pytest

from slim_llm_memory.wiki import WikiError, config, sync
from slim_llm_memory.wiki import cli as wiki_cli
from slim_llm_memory.wiki import mcp as mcp_mod
from slim_llm_memory.wiki.mcp import WikiTools
from slim_llm_memory.wiki.state import WikiLock

BOTH = '{"topic": "features/checkout", "reason": "r"}\nLINE: Checkout line.\n## Summary\nCheckout summary text.'
MEET = '{"topic": "meetings", "reason": "r"}\nLINE: L.\n## Summary\ns'


@pytest.fixture
def cfg(vault, fake_llm):
    (vault / "a.md").write_text("The card payment form needs a refund button.")
    (vault / "b.md").write_text("---\ntopic: meetings\n---\nStandup: discussed the roadmap.")
    fake_llm.default = BOTH
    cfg = config.load(vault)
    sync.sync(cfg)
    fake_llm.calls.clear()
    fake_llm.default = "ok [1]"
    return cfg


def test_search_returns_hits_with_wiki_topic(cfg):
    r = WikiTools(cfg).search("card payment", k=3)
    assert r["hits"] and {h["topic"] for h in r["hits"]} <= {"features/checkout", "meetings"} and r["context"]
    assert {"doc", "topic", "score", "text"} <= set(r["hits"][0])


def test_search_scoped_to_topic(cfg):
    r = WikiTools(cfg).search("anything", topics=["meetings"])
    assert r["hits"] and {h["topic"] for h in r["hits"]} == {"meetings"}


def test_search_unknown_topic(cfg):
    with pytest.raises(KeyError, match="features/checkout"):
        WikiTools(cfg).search("x", topics=["nope"])


def test_search_on_empty_wiki(vault, fake_llm):
    assert WikiTools(config.load(vault)).search("x") == {"hits": [], "context": ""}


def test_topics_and_topic(cfg):
    t = WikiTools(cfg)
    assert "features/checkout" in [row["name"] for row in t.topics()["topics"]]
    assert "## Summary" in t.topic("features/checkout")["text"]
    with pytest.raises(KeyError, match="features/checkout"):
        t.topic("nope")


def test_actions_lists_params(cfg):
    assert {a["name"]: a["params"] for a in WikiTools(cfg).actions()["actions"]}["meeting-prep"] == ["feature"]


def test_paste_files_and_reports_topic(cfg, fake_llm):
    fake_llm.default = MEET
    r = WikiTools(cfg).paste("standup notes", title="S")
    assert r["topic"] == "meetings" and r["doc"].startswith("inbox/")


def test_run_returns_path_and_text(cfg, fake_llm):
    fake_llm.replies = ["Do X [1]."]
    r = WikiTools(cfg).run("next-steps-bpm")
    assert "Do X [1]." in r["text"] and Path(r["path"]).exists()
    fake_llm.replies = ["Adhoc [1]."]
    assert "Adhoc [1]." in WikiTools(cfg).run(goal="What happened?", role="PO")["text"]


def test_sync_dry_run(cfg, vault, fake_llm):
    (vault / "new.md").write_text("fresh note")
    r = WikiTools(cfg).sync(dry_run=True)
    assert r["pending"] == 1 and fake_llm.calls == []
    assert WikiTools(cfg).sync()["filed"] == 1


def test_read_only_blocks_writes(cfg):
    t = WikiTools(cfg, read_only=True)
    for call in (lambda: t.paste("x"), lambda: t.sync(), lambda: t.run("next-steps-bpm")):
        with pytest.raises(PermissionError):
            call()
    assert t.search("card")["hits"]


def test_nothing_left_locked_between_calls(cfg):
    t = WikiTools(cfg)
    t.search("x")
    t.topics()
    with WikiLock(cfg.index_dir, "other", wait=0.2):
        pass


async def test_server_registers_tools(cfg):
    pytest.importorskip("mcp")
    names = {t.name for t in await mcp_mod.build_server(cfg).list_tools()}
    assert names == {"wiki_search", "wiki_topics", "wiki_topic", "wiki_actions", "wiki_paste", "wiki_sync", "wiki_run",
                     "wiki_ledger", "wiki_done", "wiki_changes", "wiki_themes", "wiki_theme"}
    names = {t.name for t in await mcp_mod.build_server(cfg, read_only=True).list_tools()}
    assert names == {"wiki_search", "wiki_topics", "wiki_topic", "wiki_actions", "wiki_ledger", "wiki_changes", "wiki_themes"}


async def test_server_tool_call_and_readable_error(cfg):
    pytest.importorskip("mcp")
    from mcp.server.mcpserver.exceptions import ToolError
    server = mcp_mod.build_server(cfg)
    result = await server.call_tool("wiki_topics", {})
    assert "features/checkout" in str(result)
    with pytest.raises(ToolError, match="no such topic"):
        await server.call_tool("wiki_topic", {"name": "nope"})


def test_cli_mcp_without_package_exits_2(cfg, vault, monkeypatch, capsys):
    def boom(*a, **k):
        raise WikiError('the MCP server needs: pip install "slim-llm-memory[mcp]"')
    monkeypatch.setattr(mcp_mod, "build_server", boom)
    assert wiki_cli.main(["mcp", "--vault", str(vault)]) == 2
    assert "slim-llm-memory[mcp]" in capsys.readouterr().err
