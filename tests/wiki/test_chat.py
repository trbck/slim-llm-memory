"""Asking the wiki: roles taken from the ledger and from wiki.toml, next steps without a model, cited answers."""
import json
import threading
from datetime import date, timedelta

import httpx
import pytest

from slim_llm_memory.wiki import chat, config, llms, sync
from slim_llm_memory.wiki.state import State
from slim_llm_memory.wiki.web import make_server

LATE = (date.today() - timedelta(days=3)).isoformat()
SOON = (date.today() + timedelta(days=3)).isoformat()


def model(prompt: str) -> str:
    if prompt.startswith("You are filing"):
        text = prompt.split("Note text (opening):")[1]
        return json.dumps({"topic": "features/checkout" if "refund" in text else "meetings", "reason": "r"})
    if prompt.startswith("Summarise this note"):
        if "refund" in prompt.split("Note:")[1]:
            return (f"Checkout summary.\nACTION | Send the refund spec | Priya | {LATE}\n"
                    f"ACTION | Book the load test | Jonas | {SOON}\nDECISION | Ship Apple Pay first | Priya | -")
        return "Standup summary.\nQUESTION | Who owns the domain file? | priya | -\nRISK | The vendor may slip | - | -"
    return "LINE: L.\n## Summary\ns"


@pytest.fixture
def cfg(vault, fake_llm):
    (vault / "a.md").write_text("The checkout form needs a refund button.")
    (vault / "b.md").write_text("Standup: the roadmap and the vendor.")
    fake_llm.default = model
    cfg = config.load(vault)
    sync.sync(cfg)
    fake_llm.calls.clear()
    return cfg


@pytest.fixture
def srv(cfg):
    server = make_server(cfg, 0, start_worker=False)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    host, port = server.server_address[:2]
    yield f"http://{host}:{port}"
    server.shutdown()
    server.server_close()


def test_roles_come_from_the_ledger_and_from_the_config(cfg):
    rows = chat.roles(cfg, State.load(cfg.index_dir))
    assert [(r["label"], r["kind"], r["open"], r["overdue"]) for r in rows] == [
        ("Everyone", "everyone", 4, 1), ("Priya", "owner", 2, 1), ("Jonas", "owner", 1, 0),
        ("Business process manager", "role", 2, 1)]


def test_next_steps_of_an_owner_put_overdue_first_and_leave_decisions_out(cfg):
    mine = chat.next_steps(cfg, State.load(cfg.index_dir), "PRIYA")
    assert mine["kind"] == "owner" and mine["label"] == "Priya"
    assert [s["text"] for s in mine["steps"]] == ["Send the refund spec", "Who owns the domain file?"]
    assert mine["steps"][0]["overdue"] and mine["overdue"] == 1
    everyone = chat.next_steps(cfg, State.load(cfg.index_dir))
    assert [s["text"] for s in everyone["steps"]][:2] == ["Send the refund spec", "Book the load test"]
    assert all(s["kind"] != "DECISION" for s in everyone["steps"])


def test_a_configured_role_gets_the_steps_of_the_topics_it_covers(cfg):
    bpm = chat.next_steps(cfg, State.load(cfg.index_dir), "business process manager")
    assert bpm["kind"] == "role" and {s["topic"] for s in bpm["steps"]} == {"features/checkout"}
    assert {s["topic"] for s in chat.next_steps(cfg, State.load(cfg.index_dir))["steps"]} == {
        "features/checkout", "meetings"}


def test_a_done_step_is_no_longer_a_next_step(cfg):
    first = chat.next_steps(cfg, State.load(cfg.index_dir), "Priya")["steps"][0]
    sync.set_done(cfg, first["id"])
    assert [s["text"] for s in chat.next_steps(cfg, State.load(cfg.index_dir), "Priya")["steps"]] == [
        "Who owns the domain file?"]


def test_answer_cites_the_ledger_and_the_notes(cfg, fake_llm):
    fake_llm.default = "Send the refund spec first [1]. It was due [1][99]."
    out = chat.answer(cfg, "What are my next steps?", "Priya",
                      [{"role": "user", "text": "hello"}, {"role": "assistant", "text": "hi"}, "junk"])
    assert out["answer"] == "Send the refund spec first [1]. It was due [1]." and out["cited"] == [1]
    assert out["sources"][0]["n"] == 1 and "overdue action" in out["sources"][0]["label"]
    assert out["sources"][0]["link"] == "a.md" and any(s["doc"] == "vault/b.md" for s in out["sources"])
    prompt, system = fake_llm.calls[-1]
    assert system.startswith("You are helping Priya.") and "Question: What are my next steps?" in prompt
    assert "Conversation so far:\nUser: hello\nAssistant: hi\n" in prompt
    assert "Book the load test" not in prompt.split("Sources:")[1].split("a.md (topic")[0]   # Jonas's, not Priya's


def test_a_role_from_the_config_is_the_system_prompt(cfg, fake_llm):
    fake_llm.default = "ok [1]"
    out = chat.answer(cfg, "next steps", "Business process manager")
    assert fake_llm.calls[-1][1] == "You are acting as Business process manager." and out["role"]["kind"] == "role"
    assert chat.answer(cfg, "next steps")["role"]["kind"] == "everyone" and fake_llm.calls[-1][1] is None


def test_a_failing_model_still_gives_the_sources(cfg, fake_llm):
    fake_llm.default = llms.LLMError("fake: no answer after 300 s")
    out = chat.answer(cfg, "What is overdue?")
    assert out["answer"] == "" and out["error"] == "fake: no answer after 300 s" and len(out["sources"]) >= 4


def test_an_empty_wiki_says_so_without_a_model(vault, fake_llm):
    out = chat.answer(config.load(vault), "anything?")
    assert "Nothing in the wiki" in out["answer"] and out["sources"] == [] and fake_llm.calls == []


def test_routes(srv, fake_llm):
    assert [r["label"] for r in httpx.get(f"{srv}/api/roles").json()][:2] == ["Everyone", "Priya"]
    steps = httpx.get(f"{srv}/api/next", params={"role": "Jonas"}).json()
    assert [s["text"] for s in steps["steps"]] == ["Book the load test"]
    fake_llm.default = "Book it [1]."
    r = httpx.post(f"{srv}/api/chat", json={"question": "What next?", "role": "Jonas"})
    assert r.status_code == 200 and r.json()["answer"] == "Book it [1]." and r.json()["cited"] == [1]
    assert httpx.post(f"{srv}/api/chat", json={"question": "  "}).status_code == 400
    assert httpx.post(f"{srv}/api/chat", json={"question": "x" * 5000}).status_code == 400


def test_page_has_the_chat_view(srv):
    page = httpx.get(srv).text
    for marker in ('id="view-chat"', 'id: "go-chat"', 'id: "ask-step"', 'id: "filter-list"', "/api/chat", "/api/next",
                   "/api/roles", "Alt+7"):
        assert marker in page
    assert "innerHTML" not in page


def _pieces(*parts, fail=None):
    def stream(prompt, system, timeout):
        yield from parts
        if fail:
            raise fail
    return stream


def test_a_streamed_answer_comes_in_pieces_and_ends_checked(cfg, fake_llm):
    llms.register("fake", fake_llm, stream=_pieces("Send the refund ", "spec [1]", "[99]. "))
    events = list(chat.answer_stream(cfg, "What are my next steps?", "Priya"))
    assert events[0]["type"] == "sources" and events[0]["role"]["label"] == "Priya"
    assert events[0]["sources"][0]["n"] == 1
    assert [e["text"] for e in events[1:-1]] == ["Send the refund ", "spec [1]", "[99]. "]
    assert events[-1] == {"type": "done", "answer": "Send the refund spec [1].", "cited": [1], "error": ""}


def test_a_backend_without_pieces_streams_its_whole_answer(cfg, fake_llm):
    fake_llm.default = "Book it [1]."
    events = list(chat.answer_stream(cfg, "What next?", "Jonas"))
    assert [e["type"] for e in events] == ["sources", "text", "done"] and events[-1]["answer"] == "Book it [1]."


def test_a_stream_that_breaks_ends_with_the_error_and_keeps_the_sources(cfg, fake_llm):
    llms.register("fake", fake_llm, stream=_pieces("Half an ", fail=llms.LLMError("fake: the model stopped")))
    events = list(chat.answer_stream(cfg, "What is overdue?"))
    assert len(events[0]["sources"]) >= 4
    assert events[-1] == {"type": "done", "answer": "", "cited": [], "error": "fake: the model stopped"}
    llms.register("fake", fake_llm, stream=_pieces(" ", ""))
    assert list(chat.answer_stream(cfg, "What is overdue?"))[-1]["error"] == "fake: empty answer"


def test_a_streamed_question_is_refused_before_the_first_event(cfg, vault, fake_llm):
    with pytest.raises(chat.WikiError):
        chat.answer_stream(cfg, "   ")
    (vault / "a.md").unlink(), (vault / "b.md").unlink()
    sync.sync(cfg)
    events = list(chat.answer_stream(cfg, "anything?"))
    assert [e["type"] for e in events] == ["sources", "done"] and "Nothing in the wiki" in events[-1]["answer"]


def test_stream_route_sends_one_json_line_per_event(srv, fake_llm):
    llms.register("fake", fake_llm, stream=_pieces("Book ", "it [1]."))
    with httpx.stream("POST", f"{srv}/api/chat/stream", json={"question": "What next?", "role": "Jonas"}) as r:
        assert r.status_code == 200 and r.headers["content-type"] == "application/x-ndjson"
        events = [json.loads(line) for line in r.iter_lines() if line]
    assert [e["type"] for e in events] == ["sources", "text", "text", "done"]
    assert events[-1]["answer"] == "Book it [1]." and events[-1]["cited"] == [1]
    assert httpx.post(f"{srv}/api/chat/stream", json={"question": " "}).status_code == 400
    assert httpx.post(f"{srv}/api/chat/stream", json={"question": "x" * 5000}).status_code == 400
    assert httpx.get(f"{srv}/api/roles").status_code == 200       # the server still answers after a stream
    assert "/api/chat/stream" in httpx.get(srv).text
