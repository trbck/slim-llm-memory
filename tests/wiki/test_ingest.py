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
    assert (str(cfg.sources[-1].path), "missing source") in s.skipped and s.removed == []
    assert cfg.sources[-1].path.name == "place"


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


def _count_reads(monkeypatch):
    from slim_llm_memory.wiki import readers
    calls, real = [], readers.read

    def read(path):
        calls.append(str(path))
        return real(path)
    monkeypatch.setattr(readers, "read", read)
    return calls


def _age(path, seconds=60):
    import os
    import time
    then = time.time() - seconds
    os.utime(path, (then, then))


def _filed(cfg):
    """A state that knows every item the scan finds, as after a sync."""
    st = _state(cfg)
    for it in ingest.scan(cfg, st).new:
        st.items[it.doc] = {"hash": it.hash, "topic": "t", "source": it.source}
    return st


def test_scan_reads_an_unchanged_file_once(vault, monkeypatch):
    (vault / "a.md").write_text("alpha")
    (vault / "long.md").write_text("\n\n".join(f"## Part {n}\n" + "word " * 400 for n in range(8)))
    (vault / "copy.md").write_text("alpha")
    for name in ("a.md", "long.md", "copy.md"):
        _age(vault / name)
    cfg = config.load(vault)
    st = _filed(cfg)
    assert len(st.items) > 2                               # the long note is filed in parts
    first = ingest.scan(cfg, st)
    calls = _count_reads(monkeypatch)
    again = ingest.scan(cfg, st)
    assert calls == []
    assert (again.new, again.changed, again.removed) == ([], [], []) == (first.new, first.changed, first.removed)
    assert again.skipped == first.skipped == [(str(vault / "copy.md"), "same text as vault/a.md")]


def test_scan_sees_an_edit_after_an_unchanged_scan(vault, monkeypatch):
    (vault / "a.md").write_text("alpha")
    (vault / "b.md").write_text("beta")
    _age(vault / "a.md")
    _age(vault / "b.md")
    cfg = config.load(vault)
    st = _filed(cfg)
    ingest.scan(cfg, st)
    (vault / "a.md").write_text("gamma")                   # same length, written a moment later
    _age(vault / "a.md", 30)
    calls = _count_reads(monkeypatch)
    s = ingest.scan(cfg, st)
    assert [(i.doc, i.text) for i in s.changed] == [("vault/a.md", "gamma")]
    assert calls == [str(vault / "a.md")]


def test_scan_reads_a_file_that_was_just_written_every_time(vault, monkeypatch):
    """Two writes in the same clock tick can leave the same time and size: a fresh file is not trusted."""
    (vault / "a.md").write_text("alpha")
    cfg = config.load(vault)
    st = _filed(cfg)
    ingest.scan(cfg, st)
    calls = _count_reads(monkeypatch)
    ingest.scan(cfg, st)
    assert calls == [str(vault / "a.md")]


def test_scan_gives_new_items_their_text_when_the_file_was_seen_before(vault):
    (vault / "a.md").write_text("alpha")
    _age(vault / "a.md")
    cfg = config.load(vault)
    ingest.scan(cfg, _state(cfg))                          # seen, but never filed (as `status` does)
    s = ingest.scan(cfg, _state(cfg))
    assert [(i.doc, i.text, len(i.hash)) for i in s.new] == [("vault/a.md", "alpha", 16)]


@pytest.mark.skipif(__import__("os").name == "nt", reason="making links needs admin rights on Windows")
def test_scan_leaves_out_wiki_pages_reached_through_links(vault):
    cfg = config.load(vault)
    cfg.topics_dir.mkdir(parents=True)
    (cfg.topics_dir / "t.md").write_text("generated")
    (vault / "real").mkdir()
    (vault / "real" / "n.md").write_text("a note")
    (vault / "sub").mkdir()
    (vault / "sub" / "page.md").symlink_to(cfg.topics_dir / "t.md")     # a link to one page
    (vault / "sub" / "note.md").symlink_to(vault / "real" / "n.md")     # a link to a note is a note
    (vault / "pages").symlink_to(cfg.topics_dir, target_is_directory=True)
    s = ingest.scan(cfg, _state(cfg))
    assert [i.doc for i in s.new] == ["vault/real/n.md"]
    assert s.skipped == [(str(vault / "sub" / "note.md"), "same text as vault/real/n.md")]


def test_status_counts_waiting_notes_without_reading_them_again(vault, monkeypatch):
    from slim_llm_memory.wiki import sync
    for n in range(3):
        (vault / f"n{n}.md").write_text(f"note {n}")
        _age(vault / f"n{n}.md")
    (vault / "long.md").write_text("\n\n".join(f"## Part {n}\n" + "word " * 400 for n in range(8)))
    _age(vault / "long.md")
    cfg = config.load(vault)
    waiting = len(ingest.scan(cfg, _state(cfg)).new)
    assert waiting > 4                                     # three notes and the parts of the long one
    calls = _count_reads(monkeypatch)
    assert sync.status(cfg)["pending"] == waiting
    assert calls == []
    assert [i.text for i in ingest.scan(cfg, _state(cfg)).new if not i.part] == ["note 0", "note 1", "note 2"]


def test_sync_of_one_paste_does_not_read_the_others_that_wait(vault, fake_llm, monkeypatch):
    from slim_llm_memory.wiki import sync
    fake_llm.default = '{"topic": "team/a", "reason": "r"}\nLINE: L.\n## Summary\ns'
    cfg = config.load(vault)
    paths = [ingest.save_paste(cfg, f"paste number {n} with its own words", title=f"P{n}") for n in range(4)]
    (vault / "long.md").write_text("\n\n".join(f"## Part {n}\n" + "word " * 400 for n in range(8)))
    for path in [*paths, vault / "long.md"]:
        _age(path)
    ingest.scan(cfg, _state(cfg), text=False)              # seen once, as the status poll does
    calls = _count_reads(monkeypatch)
    report = sync.sync(cfg, only=[f"inbox/{paths[2].name}"])
    assert report.filed == 1 and set(_state(cfg).items) == {f"inbox/{paths[2].name}"}
    assert set(calls) == {str(paths[2])}
    calls.clear()
    assert sync.sync(cfg, only=["vault/long.md"]).filed > 4            # a long note is named by its file
    assert set(calls) == {str(vault / "long.md")}
    assert sync.status(cfg)["pending"] == 3
