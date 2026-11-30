import json

import pytest

from slim_llm_memory.wiki import WikiError, config, llms, sync
from slim_llm_memory.wiki import cli as wiki_cli
from slim_llm_memory.wiki.state import State, WikiLock

BOTH = '{"topic": "features/checkout", "reason": "r"}\nLINE: L.\n## Summary\ns'


@pytest.fixture
def cfg(vault):
    return config.load(vault)


def two_notes(vault):
    (vault / "a.md").write_text("card payment")
    (vault / "b.md").write_text("---\ntopic: meetings\n---\nstandup notes")


def test_first_sync_builds_everything(vault, cfg, fake_llm):
    two_notes(vault)
    fake_llm.default = BOTH
    r = sync.sync(cfg)
    assert (r.filed, r.pending, r.summarized, r.topics_written) == (2, 0, 2, 2)
    for f in ("topics/features--checkout.md", "topics/meetings.md", "index.md", "filing.md"):
        assert (cfg.wiki_dir / f).exists()
    assert State.load(cfg.index_dir).last_sync


def test_unchanged_rerun_makes_zero_llm_calls(vault, cfg, fake_llm):
    two_notes(vault)
    fake_llm.default = BOTH
    sync.sync(cfg)
    n = len(fake_llm.calls)
    r = sync.sync(cfg)
    assert len(fake_llm.calls) == n and (r.filed, r.refreshed, r.summarized, r.topics_written) == (0, 0, 0, 0)


def test_dry_run_counts_and_writes_nothing(vault, cfg, fake_llm):
    two_notes(vault)
    r = sync.plan(cfg)
    assert r.pending == 2 and r.llm_calls == 1 + 2 + 2 and fake_llm.calls == []
    assert not (cfg.wiki_dir / "index.md").exists() and not (cfg.index_dir / "state.json").exists()


def test_limit_leaves_rest_pending(vault, cfg, fake_llm):
    for n in "abc":
        (vault / f"{n}.md").write_text(f"---\ntopic: t\n---\n{n}")
    r = sync.sync(cfg, limit=2)
    assert (r.filed, r.pending) == (2, 1)
    r = sync.sync(cfg)
    assert (r.filed, r.pending) == (1, 0)


def test_llm_failure_mid_sync_resumes(vault, cfg, fake_llm):
    for n in "abc":
        (vault / f"{n}.md").write_text(f"---\ntopic: t\n---\n{n}")
    fake_llm.replies = ["sum a.", llms.LLMError("fake: down")]
    with pytest.raises(llms.LLMError):
        sync.sync(cfg)
    assert State.load(cfg.index_dir).items["vault/a.md"]["summary"] == "sum a."
    fake_llm.replies = []
    fake_llm.default = "LINE: L.\n## Summary\ns"
    assert sync.sync(cfg).pending == 0
    items = State.load(cfg.index_dir).items
    assert len(items) == 3 and all(rec["summary"] for rec in items.values())
    assert (cfg.topics_dir / "t.md").exists()


def test_cli_exit_1_on_llm_error(vault, fake_llm, capsys):
    (vault / "a.md").write_text("text")
    fake_llm.replies = [llms.LLMError("fake: down")]
    assert wiki_cli.main(["sync", "--vault", str(vault)]) == 1
    err = capsys.readouterr().err
    assert err.startswith("fake") and "Traceback" not in err


def test_cli_sync_prints_json_report(vault, fake_llm, capsys):
    two_notes(vault)
    fake_llm.default = BOTH
    assert wiki_cli.main(["sync", "--vault", str(vault)]) == 0
    assert json.loads(capsys.readouterr().out)["filed"] == 2
    assert wiki_cli.main(["sync", "--dry-run", "--vault", str(vault)]) == 0
    assert json.loads(capsys.readouterr().out)["pending"] == 0


def test_deleted_note_is_removed(vault, cfg, fake_llm):
    two_notes(vault)
    (vault / "c.md").write_text("card refund")
    fake_llm.default = BOTH
    sync.sync(cfg)
    (vault / "a.md").unlink()
    r = sync.sync(cfg)
    assert r.removed == 1 and "[[a]]" not in (cfg.topics_dir / "features--checkout.md").read_text()


def test_edit_refreshes_without_refiling(vault, cfg, fake_llm):
    two_notes(vault)
    fake_llm.default = BOTH
    sync.sync(cfg)
    (vault / "a.md").write_text("card payment, now with refunds")
    r = sync.sync(cfg)
    assert (r.filed, r.refreshed, r.summarized, r.topics_written) == (0, 1, 1, 1)


def test_move_survives_later_sync(vault, cfg, fake_llm):
    two_notes(vault)
    fake_llm.default = BOTH
    sync.sync(cfg)
    assert wiki_cli.main(["move", "vault/a.md", "meetings", "--vault", str(vault)]) == 0
    assert "[[a]]" in (cfg.topics_dir / "meetings.md").read_text()
    (vault / "a.md").write_text("edited text")
    sync.sync(cfg)
    rec = State.load(cfg.index_dir).items["vault/a.md"]
    assert rec["topic"] == "meetings" and rec["pinned"] is True


def test_cli_rename(vault, cfg, fake_llm, capsys):
    two_notes(vault)
    fake_llm.default = BOTH
    sync.sync(cfg)
    assert wiki_cli.main(["rename", "meetings", "team/meetings", "--vault", str(vault)]) == 0
    st = State.load(cfg.index_dir)
    assert st.items["vault/b.md"]["topic"] == "team/meetings" and "meetings" not in st.topics
    assert (cfg.topics_dir / "team--meetings.md").exists() and not (cfg.topics_dir / "meetings.md").exists()
    assert "team/meetings" in (cfg.wiki_dir / "index.md").read_text()


def test_nothing_written_outside_wiki(vault, cfg, fake_llm):
    two_notes(vault)
    fake_llm.default = BOTH

    def snapshot():
        return {p: p.read_bytes() for p in vault.rglob("*") if p.is_file() and "_wiki" not in p.parts}

    before = snapshot()
    sync.sync(cfg)
    assert snapshot() == before


def test_only_restricts_to_named_docs(vault, cfg, fake_llm):
    two_notes(vault)
    fake_llm.default = BOTH
    r = sync.sync(cfg, only=["vault/b.md"])
    assert r.filed == 1 and list(State.load(cfg.index_dir).items) == ["vault/b.md"]
    assert not (cfg.topics_dir / "features--checkout.md").exists()


def test_skipped_files_are_reported(vault, cfg, fake_llm):
    (vault / "bin.md").write_bytes(b"\xff\xfe")
    (vault / "ok.md").write_text("---\ntopic: t\n---\nfine")
    r = sync.sync(cfg)
    assert r.filed == 1 and [reason for _, reason in r.skipped] == ["not text"]


def test_status(vault, cfg, fake_llm):
    two_notes(vault)
    fake_llm.default = BOTH
    assert sync.status(cfg)["pending"] == 2
    sync.sync(cfg)
    s = sync.status(cfg)
    assert (s["topics"], s["items"], s["pending"]) == (2, 2, 0) and s["last_sync"]


def test_sync_while_locked_reports_holder(vault, cfg, monkeypatch):
    monkeypatch.setattr(sync, "LOCK_WAIT", 0.2)
    cfg.ensure_dirs()
    with WikiLock(cfg.index_dir, "serve"):
        with pytest.raises(WikiError, match="serve"):
            sync.sync(cfg)


def test_mistyped_flag_runs_nothing(vault, fake_llm, capsys):
    (vault / "a.md").write_text("text")
    assert wiki_cli.main(["sync", "--dryrun", "--vault", str(vault)]) == 2
    assert "--dryrun" in capsys.readouterr().err and fake_llm.calls == []
    assert not (vault / "_wiki" / ".index" / "state.json").exists()


def test_embedder_down_is_one_line_not_a_traceback(vault, fake_llm, capsys, monkeypatch):
    from slim_llm_memory.embed import EmbedderError
    from slim_llm_memory.wiki import organize

    def down(cfg, state=None):
        raise EmbedderError("cannot reach Ollama at http://localhost:11434")
    monkeypatch.setattr(organize, "open_library", down)
    (vault / "a.md").write_text("text")
    assert wiki_cli.main(["sync", "--vault", str(vault)]) == 2
    err = capsys.readouterr().err
    assert "Ollama" in err and "Traceback" not in err
