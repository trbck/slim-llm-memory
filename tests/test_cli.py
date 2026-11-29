"""CLI contracts exercised through JSON output and a real offline library."""
import json
from slim_llm_memory import library


def run_cli(capsys, lib, *args):
    from slim_llm_memory.cli import main
    main([args[0], "--path", str(lib), "--topic", "t", "--embedder", "noop:64", *map(str, args[1:])])
    return json.loads(capsys.readouterr().out)


def test_cli_index_reports_changed_then_zero(tmp_path, capsys):
    src = tmp_path / "src"
    src.mkdir()
    a, b = src / "a.md", src / "b.txt"
    a.write_text("zebra stripes")
    b.write_text("walrus tusks")
    lib = tmp_path / "lib"
    first = run_cli(capsys, lib, "index", src)
    assert first.keys() == {"topic", "docs", "changed", "removed", "ms"}
    assert (first["topic"], first["docs"], first["changed"], first["removed"]) == ("t", 2, 2, 0)
    assert run_cli(capsys, lib, "index", src)["changed"] == 0
    a.write_text("zebra black and white stripes")
    assert run_cli(capsys, lib, "index", src)["changed"] == 1
    with library(lib, embedder="noop:64") as db:
        assert len(db.topic("t").docs()) == 2


def test_cli_index_removes_deleted_source(tmp_path, capsys):
    src = tmp_path / "src"
    src.mkdir()
    a = src / "a.md"
    a.write_text("zebra stripes")
    lib = tmp_path / "lib"
    run_cli(capsys, lib, "index", src)
    a.unlink()
    out = run_cli(capsys, lib, "index", src)
    assert (out["docs"], out["changed"], out["removed"]) == (0, 0, 1)
    assert run_cli(capsys, lib, "index", src)["removed"] == 0


def test_cli_index_handles_duplicate_names_and_deleted_explicit_file(tmp_path, capsys):
    a, b = tmp_path / "one" / "note.md", tmp_path / "two" / "note.md"
    a.parent.mkdir()
    b.parent.mkdir()
    a.write_text("alpha aardvark")
    b.write_text("beta badger")
    lib = tmp_path / "lib"
    assert run_cli(capsys, lib, "index", a, b)["docs"] == 2
    a.unlink()
    out = run_cli(capsys, lib, "index", a, b)
    assert (out["docs"], out["removed"]) == (1, 1)


def test_cli_eval_prints_mrr(tmp_path, capsys):
    src = tmp_path / "zebra.md"
    src.write_text("zebra stripes")
    lib = tmp_path / "lib"
    run_cli(capsys, lib, "index", src)
    cases = tmp_path / "cases.jsonl"
    cases.write_text(json.dumps({"question": "zebra", "doc": str(src.resolve()), "ts": "today"}) + "\n")
    out = run_cli(capsys, lib, "eval", cases, "--mode", "keyword", "-k", 10)
    assert out == {"mode": "keyword", "n": 1, "mrr": 1.0, "hit1": 1.0, "hitk": 1.0}


def test_cli_index_does_not_remove_other_live_sources(tmp_path, capsys):
    a, b = tmp_path / "a.md", tmp_path / "b.md"
    a.write_text("alpha aardvark")
    b.write_text("beta badger")
    lib = tmp_path / "lib"
    run_cli(capsys, lib, "index", a)
    out = run_cli(capsys, lib, "index", b)
    assert (out["docs"], out["changed"], out["removed"]) == (2, 1, 0)


def test_cli_index_removes_deleted_folder(tmp_path, capsys):
    src = tmp_path / "src"
    src.mkdir()
    source = src / "a.md"
    source.write_text("alpha aardvark")
    lib = tmp_path / "lib"
    run_cli(capsys, lib, "index", src)
    source.unlink()
    src.rmdir()
    out = run_cli(capsys, lib, "index", src)
    assert (out["docs"], out["removed"]) == (0, 1)
