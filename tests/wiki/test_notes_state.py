import pytest

from slim_llm_memory.wiki import WikiError, config, notes
from slim_llm_memory.wiki.state import State, WikiLock


def test_frontmatter_roundtrip():
    f, b = notes.split("---\ntitle: A b\ntopic: features/checkout\n---\nBody\n")
    assert f == {"title": "A b", "topic": "features/checkout"} and b == "Body\n"
    assert notes.split(notes.join(f, b)) == (f, b)


def test_no_frontmatter():
    assert notes.split("# H\n---\nx") == ({}, "# H\n---\nx")


def test_unclosed_frontmatter_is_body():
    assert notes.split("---\ntitle: x\nno end") == ({}, "---\ntitle: x\nno end")


def test_join_flattens_newlines_in_values():
    f, _ = notes.split(notes.join({"title": "a\nb: c"}, "x"))
    assert f == {"title": "a b: c"}


@pytest.mark.parametrize("raw,want", [
    ("Features / Checkout Flow", "features/checkout-flow"), ("../../etc/passwd", "etc/passwd"),
    ("/abs/path/deep/er", "abs/path"), ("", ""), ("///", ""), ("x" * 300, "x" * 40), ("Ünïcode!", "ncode"),
    ("a--b/c---d", "a-b/c-d")])
def test_clean_topic(raw, want):
    assert notes.clean_topic(raw) == want


def test_topic_file():
    assert notes.topic_file("features/checkout") == "features--checkout"


def test_slug_never_empty():
    assert notes.slug("!!!") == "untitled" and notes.slug("Hello, World") == "hello-world"


def test_write_refuses_outside_wiki(vault):
    cfg = config.load(vault)
    with pytest.raises(WikiError):
        notes.write(cfg, vault / "mine.md", "x")
    with pytest.raises(WikiError):
        notes.write(cfg, cfg.topics_dir / ".." / ".." / "mine.md", "x")
    notes.write(cfg, cfg.topics_dir / "a.md", "x")
    assert (cfg.topics_dir / "a.md").read_text() == "x"


def test_write_refuses_symlink_out_of_wiki(vault):
    cfg = config.load(vault)
    cfg.ensure_dirs()
    (vault / "outside").mkdir()
    (cfg.topics_dir / "link").symlink_to(vault / "outside")
    with pytest.raises(WikiError):
        notes.write(cfg, cfg.topics_dir / "link" / "a.md", "x")


def test_state_roundtrip_and_corrupt(tmp_path):
    s = State.load(tmp_path)
    s.items["a"] = {"hash": "h", "topic": "t", "pinned": False}
    s.save()
    assert State.load(tmp_path).docs_in("t") == ["a"]
    (tmp_path / "state.json").write_text("{not json")
    assert State.load(tmp_path).items == {}


def test_lock_names_holder(tmp_path):
    with WikiLock(tmp_path, "sync"):
        with pytest.raises(WikiError, match=r"\d+ sync"):
            with WikiLock(tmp_path, "run", wait=0.6):
                pass
    with WikiLock(tmp_path, "run", wait=0.1):
        pass


def test_a_topic_named_like_a_windows_device_gets_a_usable_file_name():
    from slim_llm_memory.wiki import notes
    assert notes.clean_topic("CON") == "con-topic" and notes.clean_topic("meetings/nul") == "meetings/nul-topic"
    assert notes.clean_topic("console") == "console"


def test_state_that_cannot_be_read_for_a_moment_is_read_again_and_never_taken_as_empty(tmp_path, monkeypatch):
    import pytest
    from pathlib import Path
    from slim_llm_memory.wiki import WikiError
    from slim_llm_memory.wiki.state import State
    state = State(tmp_path)
    state.items = {"a": {"hash": "h"}}
    state.save()
    real, fails = Path.read_text, [2]

    def read_text(self, *args, **kwargs):
        if self.name == "state.json" and fails[0]:
            fails[0] -= 1
            raise PermissionError("in use")
        return real(self, *args, **kwargs)
    monkeypatch.setattr(Path, "read_text", read_text)
    assert State.load(tmp_path).items == {"a": {"hash": "h"}}
    fails[0] = 99
    with pytest.raises(WikiError, match="cannot read"):
        State.load(tmp_path)
    fails[0] = 0
    assert State.load(tmp_path / "nothing-here").items == {}
