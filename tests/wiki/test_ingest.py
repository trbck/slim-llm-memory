from datetime import date

import pytest

from slim_llm_memory.wiki import WikiError, config, ingest
from slim_llm_memory.wiki.state import State


def _state(cfg):
    return State.load(cfg.index_dir)


def test_scan_finds_notes_and_inbox_not_generated(vault):
    (vault / "a.md").write_text("alpha")
    (vault / "sub").mkdir()
    (vault / "sub" / "b.md").write_text("beta")
    cfg = config.load(vault)
    ingest.save_paste(cfg, "pasted text here", title="Paste")
    (cfg.topics_dir).mkdir(parents=True, exist_ok=True)
    (cfg.topics_dir / "t.md").write_text("generated")
    (vault / ".obsidian").mkdir()
    (vault / ".obsidian" / "x.md").write_text("cfg")
    s = ingest.scan(cfg, _state(cfg))
    assert [i.doc for i in s.new] == [f"inbox/{date.today()}-paste.md", "vault/a.md", "vault/sub/b.md"]
    assert s.changed == [] and s.removed == []


def test_item_fields(vault):
    (vault / "a.md").write_text("---\ntitle: T\n---\nalpha body")
    cfg = config.load(vault)
    it = ingest.scan(cfg, _state(cfg)).new[0]
    assert it.text == "alpha body" and it.front == {"title": "T"} and it.source == str(vault / "a.md")
    assert it.path == vault / "a.md" and len(it.hash) == 16


def test_changed_and_removed(vault):
    cfg = config.load(vault)
    st = _state(cfg)
    (vault / "a.md").write_text("v2")
    st.items = {"vault/a.md": {"hash": "old", "topic": "t"}, "vault/gone.md": {"hash": "h", "topic": "t"}}
    s = ingest.scan(cfg, st)
    assert [i.doc for i in s.changed] == ["vault/a.md"] and s.removed == ["vault/gone.md"] and s.new == []


def test_scan_does_not_change_state(vault):
    (vault / "a.md").write_text("x")
    cfg = config.load(vault)
    st = _state(cfg)
    ingest.scan(cfg, st)
    assert st.items == {} and not (cfg.index_dir / "state.json").exists()


def test_binary_and_empty_are_skipped_not_fatal(vault):
    (vault / "bin.md").write_bytes(b"\xff\xfe\x00\x81")
    (vault / "empty.md").write_text("  \n")
    (vault / "ok.md").write_text("fine")
    cfg = config.load(vault)
    s = ingest.scan(cfg, _state(cfg))
    assert [i.doc for i in s.new] == ["vault/ok.md"]
    assert sorted(r for _, r in s.skipped) == ["empty", "not text"]


def test_unreadable_file_keeps_its_filed_copy(vault):
    """A note that turns unreadable must not be treated as deleted."""
    (vault / "a.md").write_bytes(b"\xff\xfe")
    cfg = config.load(vault)
    st = _state(cfg)
    st.items = {"vault/a.md": {"hash": "h", "topic": "t"}}
    assert ingest.scan(cfg, st).removed == []


def test_missing_source_is_reported(vault):
    (vault / "wiki.toml").write_text((vault / "wiki.toml").read_text()
                                     + '\n[[sources]]\npath = "/no/such/place"\ninclude = ["*.md"]\n')
    cfg = config.load(vault)
    st = _state(cfg)
    st.items = {"place/x.md": {"hash": "h", "topic": "t"}}
    s = ingest.scan(cfg, st)
    assert ("/no/such/place", "missing source") in s.skipped and s.removed == []


def test_frontmatter_topic_is_carried(vault):
    (vault / "n.md").write_text("---\ntopic: meetings\n---\nbody")
    cfg = config.load(vault)
    assert ingest.scan(cfg, _state(cfg)).new[0].front == {"topic": "meetings"}


def test_custom_folder_is_skipped_too(vault):
    (vault / "wiki.toml").write_text((vault / "wiki.toml").read_text() + '\n[vault]\nfolder = "kb"\n')
    cfg = config.load(vault)
    cfg.ensure_dirs()
    (cfg.topics_dir / "t.md").write_text("generated")
    ingest.save_paste(cfg, "hello there", title="P")
    assert [i.doc for i in ingest.scan(cfg, _state(cfg)).new] == [f"inbox/{date.today()}-p.md"]


def test_same_title_same_day_gets_distinct_files(vault):
    cfg = config.load(vault)
    a = ingest.save_paste(cfg, "one", title="Notes")
    b = ingest.save_paste(cfg, "two", title="Notes")
    c = ingest.save_paste(cfg, "three words only")
    assert len({a, b, c}) == 3 and a.read_text().endswith("one") and b.name.endswith("-2.md")
    assert "three-words-only" in c.name


def test_paste_frontmatter(vault):
    cfg = config.load(vault)
    p = ingest.save_paste(cfg, "body", title="T", source="https://x.example/a", topic="meetings")
    from slim_llm_memory.wiki import notes
    front, body = notes.split(p.read_text())
    assert front["title"] == "T" and front["source"] == "https://x.example/a" and front["topic"] == "meetings"
    assert "added" in front and body == "body"
    assert "topic" not in notes.split(ingest.save_paste(cfg, "b2").read_text())[0]


def test_blank_paste_rejected(vault):
    with pytest.raises(WikiError, match="nothing to save"):
        ingest.save_paste(config.load(vault), " \n ")


def test_concurrent_pastes_with_one_title_all_survive(vault):
    import threading
    cfg = config.load(vault)
    paths, errors = [], []

    def paste(n):
        try:
            paths.append(ingest.save_paste(cfg, f"text number {n}", title="Notes"))
        except Exception as exc:                      # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=paste, args=(n,)) for n in range(40)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors and len(set(paths)) == 40
    bodies = {p.read_text().rsplit("\n", 1)[-1] for p in cfg.inbox_dir.iterdir()}
    assert bodies == {f"text number {n}" for n in range(40)}
