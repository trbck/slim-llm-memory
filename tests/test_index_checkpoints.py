"""Interrupted large documents resume from durable real embedding batches."""
import pytest
import fcntl
import subprocess
import sys
import time

from slim_llm_memory import library
from slim_llm_memory.embed import Embedder


class InterruptibleEmbedder(Embedder):
    name = "noop:64"
    dim = 64

    def __init__(self, fail_after=None):
        self.fail_after = fail_after
        self.calls = []
        self.real = Embedder.noop(dim=64)

    def embed(self, texts):
        if self.fail_after is not None and len(self.calls) >= self.fail_after:
            raise RuntimeError("interrupted embedding")
        self.calls.append(list(texts))
        return self.real.embed(texts)


def test_interrupted_document_keeps_batches_and_restart_skips_them(tmp_path):
    text = "\n\n".join(" ".join(f"word{part}-{i}" for i in range(70)) for part in range(10))
    first = InterruptibleEmbedder(fail_after=1)
    with library(tmp_path / "lib", embedder=first) as lib:
        with pytest.raises(RuntimeError, match="interrupted embedding"):
            lib.topic("test").add({"long.md": text}, checkpoint_chunks=2)

    next_embedder = InterruptibleEmbedder()
    with library(tmp_path / "lib", embedder=next_embedder) as lib:
        topic = lib.topic("test")
        assert len([item for item in topic.memory.store.items if not item.deleted]) == 2
        result = topic.add({"long.md": text}, checkpoint_chunks=2)
        assert result.skipped == 2
        assert result.embedded == result.chunks - 2
        assert all(len(batch) <= 2 for batch in next_embedder.calls)
        assert topic.docs() == ["long.md"]
        before = len(next_embedder.calls)
        unchanged = topic.add({"long.md": text}, checkpoint_chunks=2)
        assert unchanged.embedded == 0
        assert len(next_embedder.calls) == before


def test_complete_checkpointed_replacement_removes_old_tail(tmp_path):
    with library(tmp_path / "lib", embedder="noop:64") as lib:
        topic = lib.topic("test")
        text = "\n\n".join(" ".join(f"word{part}-{i}" for i in range(70)) for part in range(10))
        topic.add({"long.md": text}, checkpoint_chunks=2)
        replacement = topic.add({"long.md": "one new sentence"}, checkpoint_chunks=2)
        assert replacement.removed > 0
        assert len([item for item in topic.memory.store.items if not item.deleted]) == 1


def test_invalid_checkpoint_size_cannot_partially_write(tmp_path):
    with library(tmp_path / "lib", embedder="noop:64") as lib:
        topic = lib.topic("test")
        for value in (-1, True, 1.5):
            with pytest.raises(ValueError, match="checkpoint_chunks"):
                topic.add({"a.md": "text"}, checkpoint_chunks=value)
        assert topic.docs() == []


def test_cli_waits_for_writer_before_loading_topic_snapshot(tmp_path):
    root = tmp_path / "lib"
    root.mkdir()
    source = tmp_path / "second.md"
    source.write_text("second document")
    ready = tmp_path / "ready"
    program = '''import sys
from pathlib import Path
from slim_llm_memory import library
from slim_llm_memory.cli import index
with library(sys.argv[1], embedder="noop:64") as lib:
    Path(sys.argv[3]).write_text("ready")
    index(lib, "test", [sys.argv[2]])
'''
    with (root / ".source-index.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        child = subprocess.Popen([sys.executable, "-c", program, str(root), str(source), str(ready)],
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            until = time.monotonic() + 10
            while not ready.exists() and time.monotonic() < until:
                time.sleep(.01)
            assert ready.exists()
            with pytest.raises(subprocess.TimeoutExpired):
                child.wait(timeout=.3)
            with library(root, embedder="noop:64") as lib:
                lib.topic("test").add({"first.md": "first document"})
            fcntl.flock(lock, fcntl.LOCK_UN)
            out, err = child.communicate(timeout=10)
            assert child.returncode == 0, out + err
        finally:
            if child.poll() is None:
                child.kill()
            child.communicate()
    with library(root, embedder="noop:64") as lib:
        assert set(lib.topic("test").docs()) == {"first.md", str(source.resolve())}
