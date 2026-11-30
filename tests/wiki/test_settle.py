"""A later note settles an open ledger entry; due dates that have passed are flagged."""
import json
import re
from datetime import date, timedelta

import pytest

from slim_llm_memory.wiki import config, organize, pages, sync
from slim_llm_memory.wiki.state import State

YESTERDAY = (date.today() - timedelta(days=1)).isoformat()


def model(prompt: str) -> str:
    if prompt.startswith("You are filing"):
        return json.dumps({"topic": "hr" if "badge" in prompt.split("Note text (opening):")[1] else "finance", "reason": "r"})
    if not prompt.startswith("Summarise this note"):
        return "LINE: L.\n## Summary\ns"
    text = prompt.split("\nNote: ", 1)[1]
    if "who approves" in text:
        return f"Asked.\nQUESTION | Who approves invoices above 10k? | - | -\nACTION | Map the steps | Marta | {YESTERDAY}"
    if "badge" in text:
        return "Badges.\nQUESTION | Who orders badges? | - | -"
    offered = dict(re.findall(r"^([0-9a-f]{10}) \| (\w+) \|", prompt, re.M))
    answered = [i for i, kind in offered.items() if kind == "QUESTION"]
    return "The CFO approves.\nDECISION | The CFO approves above 10k | - | -\n" + "".join(
        f"RESOLVED | {i} | the CFO approves them\n" for i in answered) + "RESOLVED | 0123456789 | no such entry"


@pytest.fixture
def cfg(vault, fake_llm):
    fake_llm.default = model
    return config.load(vault)


def rows(cfg):
    return {r["text"]: r for r in pages.ledger_rows(cfg, State.load(cfg.index_dir))}


def filed(cfg, vault):
    (vault / "2026-11-02 a.md").write_text("who approves invoices?")
    (vault / "b.md").write_text("no badge on day one")
    sync.sync(cfg)
    (vault / "2026-11-09 c.md").write_text("decided: the CFO")
    sync.sync(cfg)
    return rows(cfg)


def test_a_later_note_settles_an_open_question_of_its_topic(cfg, vault, fake_llm):
    got = filed(cfg, vault)
    question = got["Who approves invoices above 10k?"]
    assert question["done"] and question["done_by"] == "vault/2026-11-09 c.md"
    assert question["done_how"] == "the CFO approves them" and question["done_on"] == "2026-11-09"
    assert not got["Map the steps"]["done"] and not got["Who orders badges?"]["done"]
    prompt = [p for p, _ in fake_llm.calls if p.startswith("Summarise") and "decided: the CFO" in p][0]
    assert "Who approves invoices above 10k?" in prompt and "Map the steps" in prompt
    assert "Who orders badges?" not in prompt                # another topic's entries are not offered
    assert "The note is from 2026-11-09." in prompt
    ledger = (cfg.wiki_dir / "ledger.md").read_text()
    assert "settled by vault/2026-11-09 c.md: the CFO approves them" in ledger


def test_the_first_note_of_a_topic_is_asked_without_a_list_of_open_entries(cfg, vault, fake_llm):
    (vault / "a.md").write_text("who approves invoices?")
    sync.sync(cfg)
    assert "from earlier notes" not in [p for p, _ in fake_llm.calls if p.startswith("Summarise")][0]


def test_reopening_a_settled_entry_holds_and_ticking_it_again_works(cfg, vault):
    entry = filed(cfg, vault)["Who approves invoices above 10k?"]["id"]
    assert not sync.set_done(cfg, entry, False)["done"]
    sync.sync(cfg)                                           # nothing changed: the user's word still holds
    assert not rows(cfg)["Who approves invoices above 10k?"]["done"]
    again = sync.set_done(cfg, entry, True)
    assert again["done"] and again["done_by"] == "vault/2026-11-09 c.md"


def test_removing_the_note_that_settled_an_entry_opens_it_again(cfg, vault):
    filed(cfg, vault)
    (vault / "2026-11-09 c.md").unlink()
    sync.sync(cfg)
    assert not rows(cfg)["Who approves invoices above 10k?"]["done"]


def test_a_note_cannot_settle_a_decision_or_its_own_entries(cfg, vault):
    filed(cfg, vault)
    state = State.load(cfg.index_dir)
    decision = next(r for r in pages.ledger_rows(cfg, state) if r["kind"] == "DECISION")
    state.items["vault/2026-11-02 a.md"]["resolves"] = [{"id": decision["id"], "how": "x"}]
    own = next(r for r in pages.ledger_rows(cfg, state) if r["text"] == "Map the steps")
    state.items["vault/2026-11-02 a.md"]["resolves"].append({"id": own["id"], "how": "x"})
    assert not any(r["done"] for r in pages.ledger_rows(cfg, state) if r["id"] in (decision["id"], own["id"]))


def test_an_action_past_its_due_date_is_overdue_and_listed_first(cfg, vault):
    got = filed(cfg, vault)
    assert got["Map the steps"]["overdue"] and not got["Who approves invoices above 10k?"]["overdue"]
    assert "(overdue)" in (cfg.wiki_dir / "ledger.md").read_text()
    state = State.load(cfg.index_dir)
    state.items["vault/b.md"]["records"].append({"kind": "ACTION", "text": "Later", "owner": "", "due": "next week"})
    actions = [r["text"] for r in pages.ledger_rows(cfg, state) if r["kind"] == "ACTION"]
    assert actions[0] == "Map the steps"


def test_the_day_of_a_note_comes_from_frontmatter_then_its_name_then_the_file(cfg, vault):
    (vault / "2026-11-02 a.md").write_text("---\ndate: 2026-10-30\n---\nwho approves invoices?")
    (vault / "2026-13-45 b.md").write_text("no badge on day one")
    sync.sync(cfg)
    state = State.load(cfg.index_dir)
    assert state.items["vault/2026-11-02 a.md"]["date"] == "2026-10-30"
    assert state.items["vault/2026-13-45 b.md"]["date"] == date.today().isoformat()


def test_parse_takes_settle_lines_out_of_the_summary():
    summary, records, resolves = pages.parse_item(
        "Short.\n- **RESOLVED** | `0a1b2c3d4e` | sent on Monday\nRESOLVED | 1111111111\nRESOLVED | nothex | x")
    assert resolves == [{"id": "0a1b2c3d4e", "how": "sent on Monday"}, {"id": "1111111111", "how": ""}]
    assert records == [] and summary == "Short. RESOLVED | nothex | x"
    assert organize.DATED.search("notes 2026-11-02.md").group(1) == "2026-11-02"


def test_a_topic_page_shows_its_ledger_and_follows_it_without_a_model(cfg, vault, fake_llm):
    got = filed(cfg, vault)
    page = cfg.topics_dir / "finance.md"
    text = page.read_text()
    assert f"- Action: Map the steps (Marta, due {YESTERDAY}, overdue) `{got['Map the steps']['id']}`" in text
    assert "## Decisions\n\n- The CFO approves above 10k" in text
    assert "## Settled\n\n- Who approves invoices above 10k?: the CFO approves them (2026-11-09)" in text
    assert text.index("## Summary") < text.index("## Open") < text.index("## Sources")
    page.write_text("my own line\n" + text.split("---\n", 2)[2] + "\nmy footer\n")
    calls = len(fake_llm.calls)
    sync.set_done(cfg, got["Map the steps"]["id"])
    text = page.read_text()
    assert len(fake_llm.calls) == calls and "## Open" not in text and "- Map the steps (" in text
    assert "my own line" in text and "my footer" in text
    sync.set_done(cfg, got["Map the steps"]["id"], False)
    assert "- Action: Map the steps" in page.read_text() and len(fake_llm.calls) == calls


def test_what_is_new_lists_what_the_notes_settled(cfg, vault):
    filed(cfg, vault)
    text = pages.changes_text(cfg, State.load(cfg.index_dir), 60)
    assert "## Settled by these notes" in text and "- Who approves invoices above 10k?: the CFO approves them — finance" in text


def test_ledger_command_narrows_by_owner_topic_and_overdue(cfg, vault, capsys):
    from slim_llm_memory.wiki import cli
    filed(cfg, vault)

    def texts(*args):
        assert cli.main(["ledger", "--vault", str(vault), *args]) == 0
        return [r["text"] for r in json.loads(capsys.readouterr().out)]
    assert texts("--owner", "marta") == ["Map the steps"] == texts("--overdue")
    assert texts("--topic", "hr") == ["Who orders badges?"]
    assert "Who approves invoices above 10k?" in texts("--all") and "Who approves invoices above 10k?" not in texts()


def test_notes_are_filed_oldest_first_whatever_their_names(cfg, vault, fake_llm):
    (vault / "a.md").write_text("---\ndate: 2026-11-09\n---\ndecided: the CFO")
    (vault / "z.md").write_text("---\ndate: 2026-11-02\n---\nwho approves invoices?")
    sync.sync(cfg)
    filing = [p.split("Note name: ")[1].split("\n")[0] for p, _ in fake_llm.calls if p.startswith("You are filing")]
    assert filing == ["vault/z.md", "vault/a.md"]
    assert rows(cfg)["Who approves invoices above 10k?"]["done_by"] == "vault/a.md"


def test_the_topic_page_call_settles_entries_from_all_notes_of_the_topic(cfg, vault, fake_llm):
    (vault / "a.md").write_text("who approves invoices?")
    sync.sync(cfg)
    entry = rows(cfg)["Who approves invoices above 10k?"]["id"]

    def page(prompt):
        if prompt.startswith("Write the page"):
            assert f"{entry} | QUESTION | Who approves invoices above 10k? | " in prompt
            return f"LINE: L.\n## Summary\ns\nRESOLVED | {entry} | answered in the weekly\nRESOLVED | {entry[::-1]} | x"
        return model(prompt)
    fake_llm.default = page
    (vault / "a2.md").write_text("more on who approves invoices? second note")
    sync.sync(cfg)
    row = next(r for r in pages.ledger_rows(cfg, State.load(cfg.index_dir)) if r["id"] == entry)
    assert row["done"] and row["done_by"] == "the notes on finance" and row["done_how"] == "answered in the weekly"
    text = (cfg.topics_dir / "finance.md").read_text()
    assert "RESOLVED" not in text and "answered in the weekly" in text
    assert not sync.set_done(cfg, entry, False)["done"]      # reopening holds here too
    fake_llm.default = model                                 # the next rewrite no longer settles it
    (vault / "a3.md").write_text("third: who approves invoices? still")
    sync.sync(cfg)
    assert State.load(cfg.index_dir).topics["finance"]["resolves"] == []
