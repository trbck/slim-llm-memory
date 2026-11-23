import json

import pytest

from slim_llm_memory.wiki import WikiError, config, ingest, notes, organize
from slim_llm_memory.wiki.state import State


@pytest.fixture
def env(vault):
    cfg = config.load(vault)
    cfg.ensure_dirs()
    st = State.load(cfg.index_dir)
    lib = organize.open_library(cfg)
    yield cfg, st, lib
    lib.close()


def mk(cfg, st, name, text):
    (cfg.vault / name).write_text(text)
    scan = ingest.scan(cfg, st)
    return next(i for i in scan.new + scan.changed if i.doc == f"vault/{name}")


def test_frontmatter_topic_wins_without_llm(env, fake_llm):
    cfg, st, lib = env
    it = mk(cfg, st, "n.md", "---\ntopic: Meetings\n---\nbody")
    assert organize.file_item(cfg, st, lib, it) == "meetings" and fake_llm.calls == []
    assert st.items["vault/n.md"]["pinned"] is True
    assert st.items["vault/n.md"]["reason"] == "set in the note"


def test_model_choice_is_recorded(env, fake_llm):
    cfg, st, lib = env
    fake_llm.replies = ['Sure: {"topic": "features/checkout", "reason": "about paying"}']
    assert organize.file_item(cfg, st, lib, mk(cfg, st, "p.md", "card payment flow")) == "features/checkout"
    rec = st.items["vault/p.md"]
    assert rec["reason"] == "about paying" and rec["pinned"] is False and rec["hash"] and rec["summary"] == ""
    assert "vault/p.md" in lib.topic("features--checkout").docs()
    assert "features/checkout — Checkout flow" in fake_llm.calls[0][0]
    assert "features/checkout" in st.topics


def test_existing_topics_are_offered_to_the_model(env, fake_llm):
    cfg, st, lib = env
    fake_llm.replies = ['{"topic": "meetings", "reason": "r"}', '{"topic": "meetings", "reason": "r"}']
    organize.file_item(cfg, st, lib, mk(cfg, st, "1.md", "standup monday"))
    st.topics["meetings"]["line"] = "Team meetings."
    organize.file_item(cfg, st, lib, mk(cfg, st, "2.md", "standup tuesday"))
    assert "meetings — Team meetings." in fake_llm.calls[1][0]


def test_bad_json_retries_once_then_unsorted(env, fake_llm):
    cfg, st, lib = env
    fake_llm.replies = ["no json", "still none"]
    assert organize.file_item(cfg, st, lib, mk(cfg, st, "x.md", "text")) == "unsorted" and len(fake_llm.calls) == 2


def test_bad_json_then_good(env, fake_llm):
    cfg, st, lib = env
    fake_llm.replies = ["nope", '{"topic": "meetings", "reason": "r"}']
    assert organize.file_item(cfg, st, lib, mk(cfg, st, "x.md", "text")) == "meetings"


@pytest.mark.parametrize("evil", ["../../etc/passwd", "/abs/x", "x" * 300])
def test_hostile_topic_name_stays_inside_wiki(env, fake_llm, evil):
    cfg, st, lib = env
    fake_llm.replies = [json.dumps({"topic": evil, "reason": "r"})]
    t = organize.file_item(cfg, st, lib, mk(cfg, st, "x.md", "text"))
    assert ".." not in t and not t.startswith("/") and len(t) <= 81
    assert all(p.resolve().is_relative_to(cfg.index_dir.resolve()) for p in (cfg.index_dir / "topics").iterdir())


def test_empty_topic_from_model_becomes_unsorted(env, fake_llm):
    cfg, st, lib = env
    fake_llm.replies = ['{"topic": "", "reason": "r"}', '{"topic": "///", "reason": "r"}']
    assert organize.file_item(cfg, st, lib, mk(cfg, st, "x.md", "text")) == "unsorted"


def test_changed_item_keeps_topic_without_llm(env, fake_llm):
    cfg, st, lib = env
    fake_llm.replies = ['{"topic": "meetings", "reason": "r"}']
    organize.file_item(cfg, st, lib, mk(cfg, st, "x.md", "v1"))
    st.items["vault/x.md"]["summary"] = "old"
    n = len(fake_llm.calls)
    assert organize.refresh_item(cfg, st, lib, mk(cfg, st, "x.md", "v2 text")) == "meetings"
    rec = st.items["vault/x.md"]
    assert len(fake_llm.calls) == n and rec["summary"] == "" and rec["hash"] == notes.text_hash("v2 text")
    assert lib.topic("meetings").docs() == ["vault/x.md"]


def test_changed_frontmatter_topic_moves_and_pins(env, fake_llm):
    cfg, st, lib = env
    fake_llm.replies = ['{"topic": "a", "reason": "r"}']
    organize.file_item(cfg, st, lib, mk(cfg, st, "x.md", "text"))
    n = len(fake_llm.calls)
    assert organize.refresh_item(cfg, st, lib, mk(cfg, st, "x.md", "---\ntopic: b\n---\ntext")) == "b"
    rec = st.items["vault/x.md"]
    assert rec["pinned"] is True and rec["reason"] == "set in the note" and len(fake_llm.calls) == n
    assert lib.topic("a").docs() == [] and lib.topic("b").docs() == ["vault/x.md"]


def test_move_pins_and_rename_merges(env, fake_llm):
    cfg, st, lib = env
    fake_llm.replies = ['{"topic": "a", "reason": "r"}', '{"topic": "b", "reason": "r"}']
    organize.file_item(cfg, st, lib, mk(cfg, st, "1.md", "one"))
    organize.file_item(cfg, st, lib, mk(cfg, st, "2.md", "two"))
    organize.move(cfg, st, lib, "vault/1.md", "c")
    assert st.items["vault/1.md"]["topic"] == "c" and st.items["vault/1.md"]["pinned"] is True
    assert lib.topic("a").docs() == []
    (cfg.topics_dir / "b.md").write_text("old page")
    assert organize.rename(cfg, st, lib, "b", "c") == 1
    assert st.docs_in("c") == ["vault/1.md", "vault/2.md"] and "b" not in st.topics
    assert not (cfg.topics_dir / "b.md").exists() and (cfg.topics_dir / "c.md").read_text() == "old page"
    assert "b" not in [t.name for t in lib.topics()]


def test_remove_item(env, fake_llm):
    cfg, st, lib = env
    fake_llm.replies = ['{"topic": "a", "reason": "r"}']
    organize.file_item(cfg, st, lib, mk(cfg, st, "1.md", "one"))
    organize.remove_item(cfg, st, lib, "vault/1.md")
    assert "vault/1.md" not in st.items and lib.topic("a").docs() == []


def test_move_unknown_doc_is_error(env):
    cfg, st, lib = env
    with pytest.raises(WikiError, match="vault/nope.md"):
        organize.move(cfg, st, lib, "vault/nope.md", "c")


def test_move_to_unusable_topic_is_error(env, fake_llm):
    cfg, st, lib = env
    fake_llm.replies = ['{"topic": "a", "reason": "r"}']
    organize.file_item(cfg, st, lib, mk(cfg, st, "1.md", "one"))
    with pytest.raises(WikiError, match="topic"):
        organize.move(cfg, st, lib, "vault/1.md", "///")


def test_known_topics_has_seeds_and_state(env):
    cfg, st, lib = env
    st.topics["meetings"] = {"line": "M."}
    assert organize.known_topics(cfg, st) == {"features/checkout": "Checkout flow", "meetings": "M."}


def test_rename_into_existing_page_leaves_old_page_for_the_user(env, fake_llm):
    cfg, st, lib = env
    fake_llm.replies = ['{"topic": "b", "reason": "r"}']
    organize.file_item(cfg, st, lib, mk(cfg, st, "2.md", "two"))
    st.topics["c"] = {"line": ""}
    (cfg.topics_dir / "b.md").write_text("old page with my notes")
    (cfg.topics_dir / "c.md").write_text("c page")
    organize.rename(cfg, st, lib, "b", "c")
    assert (cfg.topics_dir / "b.md").read_text() == "old page with my notes"
    assert (cfg.topics_dir / "c.md").read_text() == "c page"


def test_rename_unknown_topic_is_error(env):
    cfg, st, lib = env
    with pytest.raises(WikiError, match="no such topic"):
        organize.rename(cfg, st, lib, "ghost", "c")
