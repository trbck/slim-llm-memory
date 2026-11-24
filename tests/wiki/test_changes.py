"""Time windows: what is new, and actions that work only from the last days."""
import json
from datetime import datetime, timedelta

import httpx
import pytest
import threading

from slim_llm_memory.wiki import WikiError, actions, cli, config, pages, sync
from slim_llm_memory.wiki.mcp import WikiTools
from slim_llm_memory.wiki.state import State
from slim_llm_memory.wiki.web import make_server


def model(prompt: str) -> str:
    if prompt.startswith("You are filing"):
        return json.dumps({"topic": "hiring" if "candidate" in prompt else "meetings", "reason": "r"})
    if prompt.startswith("Summarise this note"):
        return "Summary of it. More.\nACTION | Send the offer | Lena | Friday"
    if prompt.startswith("Goal:"):
        return "Done [1]."
    return "LINE: L.\n## Summary\ns"


@pytest.fixture
def cfg(vault, fake_llm):
    """Two notes: one filed just now, one made to look ten days old."""
    fake_llm.default = model
    cfg = config.load(vault)
    (vault / "old.md").write_text("Standup notes from long ago.")
    (vault / "fresh.md").write_text("The candidate passed the pairing session.")
    sync.sync(cfg)
    state = State.load(cfg.index_dir)
    state.items["vault/old.md"]["filed"] = (datetime.now() - timedelta(days=10)).isoformat(timespec="seconds")
    state.save()
    return cfg


def test_changes_lists_only_what_is_new(cfg):
    text = pages.changes_text(cfg, State.load(cfg.index_dir), 1440)
    assert "# New in the last 24 hours" in text and "1 items filed" in text
    assert "## Filed in hiring" in text and "[[fresh]]" in text and "old" not in text
    assert "## Action items" in text and "Send the offer (Lena, Friday) — hiring" in text
    assert "[[old]]" in pages.changes_text(cfg, State.load(cfg.index_dir), 20 * 1440)
    state = State.load(cfg.index_dir)
    state.items["vault/fresh.md"]["filed"] = state.items["vault/old.md"]["filed"]
    assert "Nothing was filed" in pages.changes_text(cfg, state, 60)


def test_action_with_days_reads_only_recent_notes(cfg, fake_llm):
    path = actions.run(cfg, goal="What came in", days=1)
    prompt = fake_llm.calls[-1][0]
    assert "vault/fresh.md (topic hiring" in prompt and "ACTION: Send the offer (owner: Lena, due: Friday)" in prompt
    assert "vault/old.md" not in prompt and "topic summary" not in prompt
    assert "[[fresh]]" in path.read_text()
    assert "vault/old.md" in (actions.run(cfg, goal="Everything", days=30), fake_llm.calls[-1][0])[1]
    with pytest.raises(WikiError, match="nothing was filed in the last 1 days"):
        actions.run(cfg, goal="Meetings only", scope=("meetings",), days=1)
    with pytest.raises(WikiError, match="at least 1"):
        actions.run(cfg, goal="x", days=0)


def test_days_in_config_cli_and_mcp(cfg, vault, capsys, fake_llm):
    with (vault / "wiki.toml").open("a") as f:
        f.write('\n[actions.daily]\ngoal = "What came in"\ndays = 1\n')
    cfg2 = config.load(vault)
    assert cfg2.actions["daily"].days == 1 and actions.list_actions(cfg2)[-1]["days"] == 1
    actions.run(cfg2, "daily")
    assert "vault/old.md" not in fake_llm.calls[-1][0]
    assert cli.main(["new", "--vault", str(vault), "--days", "1"]) == 0
    assert "[[fresh]]" in capsys.readouterr().out
    assert cli.main(["run", "--vault", str(vault), "--goal", "x", "--days", "1"]) == 0
    assert "[[fresh]]" in WikiTools(cfg2, read_only=True).changes(1)["text"]
    with (vault / "wiki.toml").open("a") as f:
        f.write('\n[actions.bad]\ngoal = "x"\ndays = 0\n')
    with pytest.raises(WikiError, match="days must be at least 1"):
        config.load(vault)


def test_web_changes_and_ad_hoc_days(cfg):
    server = make_server(cfg, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = "http://%s:%d" % server.server_address[:2]
    try:
        assert "[[fresh]]" in httpx.get(f"{url}/api/changes", params={"minutes": 60}).json()["text"]
        assert httpx.get(f"{url}/api/changes", params={"minutes": "x"}).status_code == 400
        assert httpx.post(f"{url}/api/run", json={"goal": "g", "days": "0"}).status_code == 400
        assert httpx.post(f"{url}/api/run", json={"goal": "g", "days": "abc"}).status_code == 400
        assert "key" in httpx.post(f"{url}/api/run", json={"goal": "g", "days": "2"}).json()
        page = httpx.get(url).text
        assert "new:visit" in page and 'id: "go-new"' in page
    finally:
        server.shutdown()
        server.stop_worker()
        server.server_close()
