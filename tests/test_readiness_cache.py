"""The readiness file is parsed once and read again only when it was replaced."""
import json

import pytest

from slim_llm_memory import readiness
from slim_llm_memory.libraries import Library


def test_state_follows_every_change_of_the_file(tmp_path):
    assert readiness.state(tmp_path) == {"epoch": None, "pending": {}}
    readiness.begin(tmp_path, {"a.md": "h1"})
    first = readiness.state(tmp_path)
    assert first["pending"] == {"a.md": "h1"}
    with pytest.raises(readiness.PendingIndexError):
        readiness.require_ready(tmp_path)
    readiness.finish(tmp_path, ["a.md"])
    epoch = readiness.require_ready(tmp_path)
    assert epoch != first["epoch"]
    assert readiness.require_ready(tmp_path, epoch) == epoch
    (tmp_path / readiness.STATE_FILE).unlink()
    assert readiness.state(tmp_path) == {"epoch": None, "pending": {}}


def test_a_caller_cannot_change_the_kept_state(tmp_path):
    readiness.begin(tmp_path, {"a.md": "h1"})
    readiness.state(tmp_path)["pending"].clear()
    readiness.state(tmp_path)["pending"]["b.md"] = "h2"
    assert readiness.state(tmp_path)["pending"] == {"a.md": "h1"}


def test_a_file_written_by_another_process_is_read_again(tmp_path):
    readiness.begin(tmp_path, {"a.md": "h1"})
    readiness.state(tmp_path)
    other = tmp_path / "other.tmp"
    other.write_text(json.dumps({"epoch": "e2", "pending": {}}), encoding="utf-8")
    other.replace(tmp_path / readiness.STATE_FILE)
    assert readiness.require_ready(tmp_path) == "e2"
    (tmp_path / readiness.STATE_FILE).write_text("not json", encoding="utf-8")
    with pytest.raises(readiness.PendingIndexError):
        readiness.state(tmp_path)


def test_route_sees_a_topic_added_after_the_first_query(tmp_path):
    lib = Library(tmp_path / "lib", embedder="noop:16")
    try:
        lib.topic("one").add({"a.md": "alpha beta gamma"})
        assert [name for name, _ in lib.route("alpha").ranked] == ["one"]
        lib.topic("two").add({"b.md": "delta epsilon"})
        assert sorted(name for name, _ in lib.route("alpha").ranked) == ["one", "two"]
    finally:
        lib.close()
