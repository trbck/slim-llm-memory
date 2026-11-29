import pytest

from slim_llm_memory.wiki import config, notes, pages
from slim_llm_memory.wiki.state import State

PAGE = "LINE: Checkout rules.\n## Summary\nS\n## Key points\n- k\n## Open questions\n- q"


@pytest.fixture
def env(vault):
    cfg = config.load(vault)
    cfg.ensure_dirs()
    return cfg, State.load(cfg.index_dir)


def filed(cfg, st, items):
    """items: {doc: (topic, hash)} put straight into state, each with a ready summary."""
    for doc, (topic, h) in items.items():
        label, _, rel = doc.partition("/")
        source = str(cfg.vault / rel) if label == "vault" else f"/x/{doc}"
        st.items[doc] = {"hash": h, "topic": topic, "pinned": False, "reason": f"why {doc}", "source": source,
                         "filed": "2026-11-20T10:00:00", "summary": f"Summary of {doc}. More.", "summary_hash": h}
        st.topics.setdefault(topic, {"line": "", "page_hash": "", "updated": "2026-11-20T10:00:00"})


TWO = {"vault/a.md": ("features/checkout", "h1"), "vault/b.md": ("features/checkout", "h2")}


def test_item_summary_cached_by_hash(env, fake_llm):
    cfg, st = env
    st.items["vault/a.md"] = {"hash": "h1", "topic": "t", "summary": "", "summary_hash": ""}
    fake_llm.replies = ["short summary."]
    assert pages.summarize_item(cfg, st, "vault/a.md", "text") is True
    assert st.items["vault/a.md"]["summary"] == "short summary."
    assert pages.summarize_item(cfg, st, "vault/a.md", "text") is False and len(fake_llm.calls) == 1
    st.items["vault/a.md"]["hash"] = "h2"
    assert pages.summarize_item(cfg, st, "vault/a.md", "new text") is True


def test_topic_page_shape_and_sources(env, fake_llm):
    cfg, st = env
    filed(cfg, st, TWO)
    fake_llm.replies = [PAGE]
    assert pages.write_topic(cfg, st, "features/checkout") is True
    front, body = notes.split((cfg.topics_dir / "features--checkout.md").read_text())
    assert front["generated"] == "true" and front["items"] == "2" and front["topic"] == "features/checkout"
    assert "# features/checkout" in body and "## Key points" in body and "LINE:" not in body
    assert "- [[a]] — Summary of vault/a.md." in body and "- [[b]] — " in body
    assert body.index(pages.BEGIN) < body.index("# features/checkout") < body.index("## Sources") < body.index(pages.END)
    assert st.topics["features/checkout"]["line"] == "Checkout rules."
    assert "Summary of vault/a.md. More." in fake_llm.calls[0][0]


def test_answer_without_headings_still_makes_a_page(env, fake_llm):
    cfg, st = env
    filed(cfg, st, TWO)
    fake_llm.replies = ["Just prose about checkout. Second sentence."]
    pages.write_topic(cfg, st, "features/checkout")
    body = (cfg.topics_dir / "features--checkout.md").read_text()
    assert "## Summary\nJust prose about checkout." in body
    assert st.topics["features/checkout"]["line"] == "Just prose about checkout."


def test_unchanged_topic_makes_no_call(env, fake_llm):
    cfg, st = env
    filed(cfg, st, TWO)
    pages.write_topic(cfg, st, "features/checkout")
    assert pages.topic_stale(cfg, st, "features/checkout") is False
    assert pages.write_topic(cfg, st, "features/checkout") is False and len(fake_llm.calls) == 1


def test_changed_item_hash_regenerates(env, fake_llm):
    cfg, st = env
    filed(cfg, st, TWO)
    pages.write_topic(cfg, st, "features/checkout")
    st.items["vault/a.md"]["hash"] = "h9"
    assert pages.write_topic(cfg, st, "features/checkout") is True


def test_deleted_page_is_written_again(env, fake_llm):
    cfg, st = env
    filed(cfg, st, TWO)
    pages.write_topic(cfg, st, "features/checkout")
    (cfg.topics_dir / "features--checkout.md").unlink()
    assert pages.write_topic(cfg, st, "features/checkout") is True


def test_user_text_outside_markers_survives_regeneration(env, fake_llm):
    cfg, st = env
    filed(cfg, st, TWO)
    pages.write_topic(cfg, st, "features/checkout")
    p = cfg.topics_dir / "features--checkout.md"
    p.write_text(p.read_text().replace(pages.BEGIN, "My own intro.\n\n" + pages.BEGIN) + "\n## My notes\nkeep me\n")
    st.items["vault/a.md"]["hash"] = "h9"
    fake_llm.replies = ["LINE: New.\n## Summary\nNEW"]
    pages.write_topic(cfg, st, "features/checkout")
    t = p.read_text()
    assert t.count(pages.BEGIN) == 1 and t.count(pages.END) == 1
    assert t.index("My own intro.") < t.index(pages.BEGIN) < t.index("NEW") < t.index(pages.END) < t.index("keep me")


def test_merge_generated_without_markers_keeps_old_body():
    out = pages.merge_generated("---\ngenerated: true\n---\nhand written", {"generated": "true"}, "G")
    assert "## Earlier text" in out and out.index("G") < out.index("hand written")


def test_merge_generated_new_file():
    out = pages.merge_generated(None, {"a": "b"}, "G")
    assert notes.split(out) == ({"a": "b"}, f"{pages.BEGIN}\nG\n{pages.END}\n")


def test_outside_source_is_path_not_wikilink(env):
    cfg, _ = env
    assert pages.link(cfg, "repo/README.md", "/x/repo/README.md") == "`/x/repo/README.md`"
    assert pages.link(cfg, "vault/sub/a.md", str(cfg.vault / "sub" / "a.md")) == "[[sub/a]]"
    assert pages.link(cfg, "inbox/p.md", str(cfg.inbox_dir / "p.md")) == "[[_wiki/inbox/p]]"


def test_empty_topic_page_removed_but_seed_kept(env, fake_llm):
    cfg, st = env
    filed(cfg, st, {"vault/a.md": ("old", "h1")})
    pages.write_topic(cfg, st, "old")
    del st.items["vault/a.md"]
    st.topics["features/checkout"] = {"line": "", "page_hash": "", "updated": ""}
    assert pages.write_topic(cfg, st, "old") is False and pages.write_topic(cfg, st, "features/checkout") is False
    assert not (cfg.topics_dir / "old.md").exists() and "old" not in st.topics and "features/checkout" in st.topics


def test_empty_topic_page_with_user_text_is_kept(env, fake_llm):
    cfg, st = env
    filed(cfg, st, {"vault/a.md": ("old", "h1")})
    pages.write_topic(cfg, st, "old")
    p = cfg.topics_dir / "old.md"
    p.write_text(p.read_text() + "\nmy own words\n")
    del st.items["vault/a.md"]
    pages.write_topic(cfg, st, "old")
    assert "my own words" in p.read_text() and "old" not in st.topics


def test_many_items_are_grouped(env, fake_llm):
    cfg, st = env
    filed(cfg, st, {f"vault/n{i:02}.md": ("big", f"h{i}") for i in range(50)})
    for rec in st.items.values():
        rec["summary"] = "word " * 100
    pages.write_topic(cfg, st, "big")
    assert len(fake_llm.calls) == 4


def test_index_order(env):
    cfg, st = env
    st.topics = {"features/a": {"line": "A.", "updated": "2026-11-01T00:00:00"},
                 "meetings": {"line": "M.", "updated": "2026-11-20T00:00:00"},
                 "features/b": {"line": "B.", "updated": "2026-11-10T00:00:00"}}
    st.items = {"vault/x.md": {"topic": "meetings"}}
    text = pages.write_index(cfg, st).read_text()
    lines = [ln for ln in text.splitlines() if ln.startswith("- ")]
    assert [ln.split("|")[1].split("]]")[0] for ln in lines] == ["meetings", "features/b", "features/a",
                                                                 "features/checkout"]   # the empty seed topic, last
    assert lines[0] == "- [[_wiki/topics/meetings|meetings]] — M. (1 items)"
    assert "## features" in text


def test_filing_log_lists_reason(env):
    cfg, st = env
    filed(cfg, st, TWO)
    text = pages.write_filing(cfg, st).read_text()
    assert "vault/a.md" in text and "features/checkout" in text and "why vault/a.md" in text


def test_listing_helpers(env, fake_llm):
    cfg, st = env
    filed(cfg, st, TWO)
    fake_llm.replies = [PAGE]
    pages.write_topic(cfg, st, "features/checkout")
    rows = pages.list_topics(cfg, st)
    assert rows[0]["name"] == "features/checkout" and rows[0]["items"] == 2 and rows[0]["line"] == "Checkout rules."
    t = pages.read_topic(cfg, st, "features/checkout")
    assert "## Summary" in t["text"] and t["docs"][0]["doc"] == "vault/a.md"
    assert t["docs"][0]["summary"] == "Summary of vault/a.md. More." and "link" in t["docs"][0]
    assert t["path"] == str(cfg.topics_dir / "features--checkout.md")
    with pytest.raises(KeyError, match="features/checkout"):
        pages.read_topic(cfg, st, "nope")


def test_user_frontmatter_on_a_generated_page_survives(env, fake_llm):
    cfg, st = env
    filed(cfg, st, TWO)
    pages.write_topic(cfg, st, "features/checkout")
    p = cfg.topics_dir / "features--checkout.md"
    front, body = notes.split(p.read_text())
    p.write_text(notes.join({**front, "tags": "project, checkout", "aliases": "Kasse"}, body))
    st.items["vault/a.md"]["hash"] = "h9"
    pages.write_topic(cfg, st, "features/checkout")
    front = notes.split(p.read_text())[0]
    assert front["tags"] == "project, checkout" and front["aliases"] == "Kasse" and front["items"] == "2"


def test_page_with_only_user_frontmatter_is_not_deleted(env, fake_llm):
    cfg, st = env
    filed(cfg, st, {"vault/a.md": ("old", "h1")})
    pages.write_topic(cfg, st, "old")
    p = cfg.topics_dir / "old.md"
    front, body = notes.split(p.read_text())
    p.write_text(notes.join({**front, "tags": "keep"}, body))
    del st.items["vault/a.md"]
    pages.write_topic(cfg, st, "old")
    assert p.exists()


def test_end_marker_quoted_in_user_text_does_not_eat_it(env, fake_llm):
    cfg, st = env
    filed(cfg, st, TWO)
    pages.write_topic(cfg, st, "features/checkout")
    p = cfg.topics_dir / "features--checkout.md"
    p.write_text(p.read_text() + f"\nMy note: the block ends at `{pages.END}` as you can see.\nSecond line.\n")
    st.items["vault/a.md"]["hash"] = "h9"
    pages.write_topic(cfg, st, "features/checkout")
    text = p.read_text()
    assert "My note: the block ends at" in text and "Second line." in text


def test_markers_in_model_output_are_removed(env, fake_llm):
    cfg, st = env
    filed(cfg, st, TWO)
    fake_llm.replies = [f"LINE: L.\n## Summary\nbefore {pages.END} after {pages.BEGIN}"]
    pages.write_topic(cfg, st, "features/checkout")
    text = (cfg.topics_dir / "features--checkout.md").read_text()
    assert text.count(pages.BEGIN) == 1 and text.count(pages.END) == 1 and "before" in text and "after" in text
