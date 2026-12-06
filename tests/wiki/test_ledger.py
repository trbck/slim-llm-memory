"""Long notes filed in parts, and the ledger of decisions, action items, open questions and risks."""
import json
import threading

import httpx
import pytest

from slim_llm_memory.wiki import cli, config, ingest, notes, pages, sync
from slim_llm_memory.wiki.mcp import WikiTools
from slim_llm_memory.wiki.state import State
from slim_llm_memory.wiki.web import make_server

HIRING = "\n\n".join(f"The candidate for the backend role did well in step {n}. " + "hiring words " * 60 for n in range(4))
STANDUP = "\n\n".join(f"Standup point {n}: the release moves. " + "meeting words " * 60 for n in range(4))
LONG = f"# Hiring\n\n{HIRING}\n\n# Standup\n\n{STANDUP}"
SUMMARY = ("A short summary.\nACTION | Send the spec | Priya | Wednesday\n"
           "DECISION | Ship Apple Pay first | Priya | 5 Nov\nQUESTION | Who owns the domain file? | - | -\n"
           "ACTION | - | - | -\nnot a record | x")


def model(prompt: str) -> str:
    if prompt.startswith("You are filing"):
        text = prompt.split("Note text (opening):")[1]
        return json.dumps({"topic": "hiring" if "candidate" in text else "meetings", "reason": "r"})
    if prompt.startswith("Summarise this note"):
        return SUMMARY
    return "LINE: L.\n## Summary\ns"


CALLS = {}


def cfg_calls(cfg):
    return CALLS[cfg.vault]


@pytest.fixture
def cfg(vault, fake_llm):
    fake_llm.default = model
    cfg = config.load(vault)
    CALLS[cfg.vault] = fake_llm.calls
    return cfg


def test_short_text_stays_whole_and_long_text_is_cut_at_headings():
    assert notes.split_parts("a few words", 600, 350) == ["a few words"]
    parts = notes.split_parts(LONG, 600, 350)
    assert len(parts) >= 3 and all(len(p.split()) <= 400 for p in parts)
    assert " ".join(" ".join(parts).split()) == " ".join(LONG.split())
    assert any(p.startswith("# Standup") for p in parts)
    assert notes.split_parts(LONG, 0, 350) == [LONG]
    assert len(notes.split_parts("word " * 2000, 600, 350)) == 6     # no blank lines at all


def test_long_note_is_filed_in_parts_into_different_topics(cfg, vault):
    (vault / "long.md").write_text(LONG)
    report = sync.sync(cfg)
    state = State.load(cfg.index_dir)
    docs = sync.docs_of(state, "vault/long.md")
    assert report.filed == len(docs) >= 3 and docs[0] == "vault/long.md#1"
    assert {state.items[d]["topic"] for d in docs} == {"hiring", "meetings"}
    assert sync.sync(cfg).filed == 0                                 # nothing new the second time
    filing = [p for p, _ in cfg_calls(cfg) if p.startswith("You are filing")]
    assert filing and all("not by the kind of document" in p for p in filing)
    assert "Standup point" in ingest.body_of(cfg, state.items[docs[-1]])


def test_editing_one_part_refiles_only_that_part(cfg, vault):
    (vault / "long.md").write_text(LONG)
    sync.sync(cfg)
    (vault / "long.md").write_text(LONG.replace("Standup point 3", "Standup point three"))
    scan = ingest.scan(cfg, State.load(cfg.index_dir))
    assert len(scan.changed) == 1 and not scan.new and not scan.removed


def test_records_are_taken_out_of_the_summary(cfg, vault):
    summary, records, _ = pages.parse_item(SUMMARY)
    assert summary == "A short summary. ACTION | - | - | - not a record | x"
    assert [r["kind"] for r in records] == ["ACTION", "DECISION", "QUESTION"]
    assert records[0] == {"kind": "ACTION", "text": "Send the spec", "owner": "Priya", "due": "Wednesday"}
    assert records[2]["owner"] == "" and records[2]["due"] == ""


def test_ledger_lists_entries_and_ticks_them_off(cfg, vault):
    (vault / "a.md").write_text("Priya sends the spec by Wednesday.")
    sync.sync(cfg)
    rows = pages.ledger_rows(cfg, State.load(cfg.index_dir))
    assert [r["kind"] for r in rows] == ["ACTION", "DECISION", "QUESTION"]
    assert rows[0]["owner"] == "Priya" and rows[0]["link"] == "a.md" and not rows[0]["done"]
    text = (cfg.wiki_dir / "ledger.md").read_text()
    assert "## Action items" in text and "Send the spec" in text and "[[a]]" in text and "Open: 3." in text

    row = sync.set_done(cfg, rows[0]["id"])
    assert row["done"] and "Open: 2." in (cfg.wiki_dir / "ledger.md").read_text()
    sync.sync(cfg)                                                   # a later sync keeps the tick
    assert pages.ledger_rows(cfg, State.load(cfg.index_dir))[-1]["id"] == rows[0]["id"]
    assert not sync.set_done(cfg, rows[0]["id"], False)["done"]
    with pytest.raises(Exception, match="no such ledger entry"):
        sync.set_done(cfg, "nope")


def test_items_filed_before_the_ledger_existed_are_read_again(cfg, vault, fake_llm):
    (vault / "a.md").write_text("Priya sends the spec by Wednesday.")
    sync.sync(cfg)
    state = State.load(cfg.index_dir)
    del state.items["vault/a.md"]["records"]
    state.save()
    assert sync.sync(cfg).summarized == 1
    assert State.load(cfg.index_dir).items["vault/a.md"]["records"]


def test_cli_and_mcp_reach_the_ledger(cfg, vault, capsys):
    (vault / "a.md").write_text("Priya sends the spec by Wednesday.")
    sync.sync(cfg)
    assert cli.main(["ledger", "--vault", str(vault)]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 3
    assert cli.main(["done", rows[0]["id"], "--vault", str(vault)]) == 0
    capsys.readouterr()
    tools = WikiTools(cfg)
    assert len(tools.ledger()["entries"]) == 2
    assert [e["text"] for e in tools.ledger(owner="priya")["entries"]] == ["Ship Apple Pay first"]
    assert len(tools.ledger(include_done=True)["entries"]) == 3
    with pytest.raises(PermissionError):
        WikiTools(cfg, read_only=True).done(rows[1]["id"])


def test_web_ledger_done_and_a_long_paste(cfg, vault):
    server = make_server(cfg, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = "http://%s:%d" % server.server_address[:2]
    try:
        key = httpx.post(f"{url}/api/paste", json={"text": LONG, "title": "Weekly"}).json()["doc"]
        import time
        for _ in range(400):
            row = next(r for r in httpx.get(f"{url}/api/recent").json() if r["key"] == key)
            if row["status"] != "saved":
                break
            time.sleep(0.05)
        assert row["status"] == "filed" and row["detail"] == "hiring, meetings"
        rows = httpx.get(f"{url}/api/ledger").json()
        assert rows and not rows[0]["done"]
        assert httpx.post(f"{url}/api/done", json={"id": rows[0]["id"]}).json()["done"]
        assert httpx.post(f"{url}/api/done", json={"id": "nope"}).status_code == 400
        assert "_wiki/ledger.md" in [p["path"] for p in httpx.get(f"{url}/api/pages").json()]
        page = httpx.get(url).text
        assert 'id: "toggle-done"' in page and 'id: "go-ledger"' in page
    finally:
        server.shutdown()
        server.stop_worker()
        server.server_close()


def test_a_line_copied_from_the_form_is_no_entry():
    summary, records, _ = pages.parse_item(
        "Hiring sync.\nACTION | <what has to be done> | <owner> | <due date>\n"
        "ACTION | Send the salary band | <owner> | YYYY-MM-DD\nACTION | Book <the> room | Omar | 2026-12-09")
    assert summary == "Hiring sync."
    assert records == [{"kind": "ACTION", "text": "Send the salary band", "owner": "", "due": ""},
                       {"kind": "ACTION", "text": "Book <the> room", "owner": "Omar", "due": "2026-12-09"}]
