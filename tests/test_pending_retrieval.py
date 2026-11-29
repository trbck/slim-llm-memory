"""Interrupted checkpoint replacements never masquerade as complete cited memory."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from slim_llm_memory import library
from slim_llm_memory.cli import index
from slim_llm_memory.embed import Embedder
from slim_llm_memory.tools import MemoryTools


class FailingEmbedder(Embedder):
    name = "noop:64"
    dim = 64

    def __init__(self, fail_after=None):
        self.calls = []
        self.fail_after = fail_after
        self.real = Embedder.noop(64)

    def embed(self, texts):
        if self.fail_after is not None and len(self.calls) >= self.fail_after:
            raise RuntimeError("fixture interrupted")
        self.calls.append(list(texts))
        return self.real.embed(texts)


def document(revision, parts):
    return "\n\n".join(" ".join([revision, "zebra", str(part)] + [f"word{i}" for i in range(32)]) for part in range(parts))


def interrupted(root):
    embedder = FailingEmbedder()
    with library(root, embedder=embedder, chunk_words=40, overlap=0) as lib:
        topic = lib.topic("managed")
        topic.add({"long.md": document("old", 10)})
        embedder.fail_after = len(embedder.calls) + 1
        with pytest.raises(RuntimeError, match="fixture interrupted"):
            topic.add({"long.md": document("new", 6)}, checkpoint_chunks=2)
        raw = [item.text for item in topic.memory.store.items if not item.deleted]
        assert any(text.startswith("old") for text in raw)
        assert any(text.startswith("new") for text in raw), "keep real checkpoints for resume"


@pytest.mark.parametrize("mode", ["keyword", "hybrid", "dense"])
def test_interrupted_replacement_refuses_topic_retrieval_after_reopen(tmp_path, mode):
    root = tmp_path / "lib"
    interrupted(root)
    with library(root, embedder="noop:64", chunk_words=40, overlap=0) as lib:
        with pytest.raises(ValueError, match="unavailable.*pending.*Grep"):
            lib.topic("managed").ask("zebra", mode=mode, min_score=-1, k=20)


@pytest.mark.parametrize("mode,route", [("keyword", False), ("hybrid", False), ("dense", False), ("hybrid", True), ("dense", True)])
def test_library_fanout_cannot_bypass_pending_topic(tmp_path, mode, route):
    root = tmp_path / "lib"
    interrupted(root)
    with library(root, embedder="noop:64") as lib:
        lib.topic("safe").add({"safe.md": "zebra safe source"})
        with pytest.raises(ValueError, match="unavailable.*pending.*Grep"):
            lib.ask("zebra", mode=mode, route=route, min_score=-1)
        assert lib.ask("zebra", topics=["safe"], mode=mode, route=route, min_score=-1).hits


def test_successful_retry_converges_and_unchanged_add_does_not_reembed(tmp_path):
    root = tmp_path / "lib"
    interrupted(root)
    embedder = FailingEmbedder()
    with library(root, embedder=embedder, chunk_words=40, overlap=0) as lib:
        topic = lib.topic("managed")
        result = topic.add({"long.md": document("new", 6)}, checkpoint_chunks=2)
        assert result.skipped == 2
        assert result.embedded == 4
        assert sum(len(batch) for batch in embedder.calls) == 4
        hits = topic.ask("zebra", mode="keyword", k=20).hits
        assert len(hits) == 6 and all(hit.text.startswith("new") for hit in hits)
        calls = len(embedder.calls)
        metadata = (topic.path / ".checkpoint-state.json").read_bytes()
        topic.add({"long.md": document("new", 6)}, checkpoint_chunks=2)
        assert len(embedder.calls) == calls
        assert (topic.path / ".checkpoint-state.json").read_bytes() == metadata


@pytest.mark.parametrize("mode", ["keyword", "hybrid"])
def test_cli_eval_reports_unavailable_not_a_successful_zero_hit_report(tmp_path, mode):
    root = tmp_path / "lib"
    source = tmp_path / "source.md"
    source.write_text(document("old", 30))
    embedder = FailingEmbedder()
    with library(root, embedder=embedder) as lib:
        index(lib, "managed", [str(source)])
        source.write_text(document("new", 20))
        embedder.fail_after = len(embedder.calls) + 1
        with pytest.raises(RuntimeError, match="fixture interrupted"):
            index(lib, "managed", [str(source)])  # actual CLI default checkpoint size4
    cases = tmp_path / "cases.jsonl"
    cases.write_text(json.dumps({"question": "zebra", "doc": str(source.resolve())}) + "\n")
    result = subprocess.run([sys.executable, "-m", "slim_llm_memory.cli", "eval", "--path", str(root),
                             "--topic", "managed", "--embedder", "noop:64", "--mode", mode, str(cases)],
                            capture_output=True, text=True)
    assert result.returncode == 2
    state = json.loads(result.stdout)
    assert state["state"] == "unavailable" and "Grep" in state["error"]
    assert not ({"hits", "mrr", "hit1", "hitk"} & set(state))


@pytest.mark.parametrize("mode", ["keyword", "hybrid"])
@pytest.mark.parametrize("scope", [None, "managed"])
def test_memory_tools_refuse_pending_for_named_and_all_topics(tmp_path, mode, scope):
    root = tmp_path / "lib"
    interrupted(root)
    with MemoryTools(root, embedder="noop:64", mode=mode, read_only=True) as tools:
        with pytest.raises(ValueError, match="unavailable.*pending.*Grep"):
            tools.recall("zebra", topic=scope)
        with pytest.raises(ValueError, match="unavailable.*pending.*Grep"):
            tools.answer("zebra", topic=scope)


@pytest.mark.skipif(importlib.util.find_spec("mcp") is None, reason="requires mcp extra")
@pytest.mark.parametrize("mode", ["keyword", "hybrid"])
async def test_persistent_readonly_mcp_sees_pending_then_completed_retry(tmp_path, mode):
    from slim_llm_memory.mcp_server import build_server
    from mcp.server.mcpserver.exceptions import ToolError
    root = tmp_path / "lib"
    with library(root, embedder="noop:64", chunk_words=40, overlap=0) as lib:
        lib.topic("managed").add({"long.md": document("old", 10)})
    server = build_server(root, embedder="noop:64", read_only=True, mode=mode)
    try:
        first = await server.call_tool("recall", {"question": "zebra", "topic": "managed"})
        assert first.structured_content["hits"]
        embedder = FailingEmbedder(fail_after=1)
        with library(root, embedder=embedder, chunk_words=40, overlap=0) as lib:
            with pytest.raises(RuntimeError):
                lib.topic("managed").add({"long.md": document("new", 6)}, checkpoint_chunks=2)
            # The writer still holds its lock: pending must be visible before opening it.
            with pytest.raises(ToolError, match="unavailable.*pending.*Grep"):
                await server.call_tool("recall", {"question": "zebra", "topic": "managed"})
        with pytest.raises(ToolError, match="unavailable.*pending.*Grep"):
            await server.call_tool("recall", {"question": "zebra"})
        listing = await server.call_tool("topics", {})
        assert listing.structured_content["topics"][0]["state"] == "pending"
        with library(root, embedder="noop:64", chunk_words=40, overlap=0) as lib:
            lib.topic("managed").add({"long.md": document("new", 6)}, checkpoint_chunks=2)
        last = await server.call_tool("recall", {"question": "zebra", "topic": "managed", "k": 20})
        assert all(hit["text"].startswith("new") for hit in last.structured_content["hits"])
        assert sorted(tool.name for tool in await server.list_tools()) == ["answer", "recall", "topics"]
    finally:
        server._slim_memory.close()


def test_pending_clears_only_after_graph_completion_and_only_for_completed_docs(tmp_path, monkeypatch):
    root = tmp_path / "lib"
    interrupted(root)
    with library(root, embedder="noop:64", chunk_words=40, overlap=0) as lib:
        topic = lib.topic("managed")
        topic.add({"other.md": "zebra other"}, checkpoint_chunks=2)
        with pytest.raises(ValueError, match="pending"):
            topic.ask("zebra", mode="keyword")
        original = topic._auto_links
        monkeypatch.setattr(topic, "_auto_links", lambda docs: (_ for _ in ()).throw(RuntimeError("graph interrupted")))
        with pytest.raises(RuntimeError, match="graph interrupted"):
            topic.add({"long.md": document("new", 6)}, checkpoint_chunks=2)
        with pytest.raises(ValueError, match="pending"):
            topic.ask("zebra", mode="keyword")
        monkeypatch.setattr(topic, "_auto_links", original)
        topic.add({"long.md": document("new", 6)}, checkpoint_chunks=2)
        assert topic.ask("zebra", mode="keyword").hits


def test_begin_and_clear_during_query_is_detected(tmp_path, monkeypatch):
    with library(tmp_path / "lib", embedder="noop:64", chunk_words=40, overlap=0) as lib:
        topic = lib.topic("managed")
        topic.add({"long.md": document("old", 10)})
        original = topic._candidates
        def replace_during_query(*args, **kwargs):
            candidates = original(*args, **kwargs)
            topic.add({"long.md": document("new", 6)}, checkpoint_chunks=2)
            return candidates
        monkeypatch.setattr(topic, "_candidates", replace_during_query)
        with pytest.raises(ValueError, match="unavailable.*changed.*Grep"):
            topic.ask("zebra", mode="keyword")


def test_default_zero_checkpoint_does_not_publish_failed_replacement(tmp_path):
    root = tmp_path / "lib"
    embedder = FailingEmbedder()
    with library(root, embedder=embedder, chunk_words=40, overlap=0) as lib:
        topic = lib.topic("managed")
        topic.add({"long.md": document("old", 10)})
        embedder.fail_after = len(embedder.calls)
        with pytest.raises(RuntimeError):
            topic.add({"long.md": document("new", 6)})
        assert all(hit.text.startswith("old") for hit in topic.ask("zebra", mode="keyword", k=20).hits)


def test_cli_retry_of_reverted_source_repairs_partial_store_even_if_manifest_hash_matches(tmp_path):
    root = tmp_path / "lib"
    source = tmp_path / "source.md"
    old = document("old", 30)
    source.write_text(old)
    embedder = FailingEmbedder()
    with library(root, embedder=embedder) as lib:
        index(lib, "managed", [str(source)])
        source.write_text(document("new", 20))
        embedder.fail_after = len(embedder.calls) + 1
        with pytest.raises(RuntimeError):
            index(lib, "managed", [str(source)])
    source.write_text(old)
    with library(root, embedder="noop:64") as lib:
        index(lib, "managed", [str(source)])
        hits = lib.topic("managed").ask("zebra", mode="keyword", k=100).hits
        assert hits and all("new" not in hit.text.split() for hit in hits)


def test_actual_process_crash_keeps_pending_then_resume_matches_uninterrupted(tmp_path):
    import numpy as np
    root = tmp_path / "lib"
    source = tmp_path / "source.md"
    source.write_text(document("old", 30))
    with library(root, embedder="noop:64") as lib:
        index(lib, "managed", [str(source)])
    source.write_text(document("new", 20))
    program = r"""
import os, sys
from slim_llm_memory import library
from slim_llm_memory.cli import index
from slim_llm_memory.embed import Embedder
class Crash(Embedder):
    name='noop:64';dim=64
    def __init__(self):self.calls=0;self.real=Embedder.noop(64)
    def embed(self,texts):
        self.calls+=1
        if self.calls>1:os._exit(23)
        return self.real.embed(texts)
with library(sys.argv[1],embedder=Crash()) as lib:
    index(lib,'managed',[sys.argv[2]])
"""
    crashed = subprocess.run([sys.executable, "-c", program, str(root), str(source)])
    assert crashed.returncode == 23
    embedder = FailingEmbedder()
    with library(root, embedder=embedder) as lib:
        topic = lib.topic("managed")
        with pytest.raises(ValueError, match="pending"):
            topic.ask("zebra", mode="keyword")
        index(lib, "managed", [str(source)])
        actual = {item.id: (item.hash, topic.memory.store.vectors[i].copy()) for i, item in enumerate(topic.memory.store.items) if not item.deleted}
        assert all("old" not in hit.text.split() for hit in topic.ask("zebra", mode="keyword", k=100).hits)
    with library(tmp_path / "expected", embedder="noop:64") as lib:
        index(lib, "managed", [str(source)])
        topic = lib.topic("managed")
        expected = {item.id: (item.hash, topic.memory.store.vectors[i].copy()) for i, item in enumerate(topic.memory.store.items) if not item.deleted}
    assert actual.keys() == expected.keys()
    for key in actual:
        assert actual[key][0] == expected[key][0]
        np.testing.assert_array_equal(actual[key][1], expected[key][1])
    assert sum(map(len, embedder.calls)) == len(actual) - 4


@pytest.mark.parametrize("mode", ["keyword", "dense"])
def test_library_detects_begin_and_clear_while_query_is_in_flight(tmp_path, monkeypatch, mode):
    with library(tmp_path / "lib", embedder="noop:64", chunk_words=40, overlap=0) as lib:
        topic = lib.topic("managed")
        topic.add({"long.md": document("old", 10)})
        method = "_merge" if mode == "keyword" else "_scan_flat"
        original = getattr(lib, method)
        def replace_during_query(*args, **kwargs):
            result = original(*args, **kwargs)
            topic.add({"long.md": document("new", 6)}, checkpoint_chunks=2)
            return result
        monkeypatch.setattr(lib, method, replace_during_query)
        with pytest.raises(ValueError, match="unavailable.*changed.*Grep"):
            lib.ask("zebra", mode=mode, route=False, min_score=-1)
