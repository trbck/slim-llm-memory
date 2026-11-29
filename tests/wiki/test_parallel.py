"""`[sync] parallel = N`: summaries and topic pages are asked for N at a time; the result is the same."""
import threading
import time

import pytest

from slim_llm_memory.wiki import config, llms, sync
from slim_llm_memory.wiki.state import State

FILE = '{"topic": "team/%s", "reason": "r"}'
ITEM = "A summary of %s.\nACTION | Do %s | Ana | Friday"
TOPIC = "LINE: About it.\n## Summary\nText."


class SlowLLM:
    """Answers by what is asked, not by turn, so the order of calls does not matter. Counts overlap."""

    def __init__(self, pause: float = 0.05) -> None:
        self.pause, self.lock = pause, threading.Lock()
        self.now = self.most = 0
        self.calls: list[str] = []
        self.fail_on = ""

    def __call__(self, prompt: str, system, timeout: float) -> str:
        kind = ("file" if prompt.startswith("You are filing") else
                "topic" if prompt.startswith("Write the page") else "item")
        with self.lock:
            self.now += 1
            self.most = max(self.most, self.now)
            self.calls.append(kind)
        try:
            time.sleep(self.pause)
            if kind == "item" and self.fail_on and self.fail_on in prompt:
                raise llms.LLMError("slow: no answer")
            name = next((w for w in ("n0", "n1", "n2", "n3", "n4", "n5") if f"{w}.md" in prompt), "x")
            return FILE % ("a" if name in ("n0", "n1", "n2") else "b") if kind == "file" else \
                TOPIC if kind == "topic" else ITEM % (name, name)
        finally:
            with self.lock:
                self.now -= 1


@pytest.fixture
def slow():
    model = SlowLLM()
    llms.register("fake", model)
    yield model
    llms.unregister("fake")


def _vault(tmp_path, parallel: "int | None"):
    from .conftest import VAULT_TOML
    extra = "" if parallel is None else f"\n[sync]\nparallel = {parallel}\n"
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "wiki.toml").write_text(VAULT_TOML + extra, encoding="utf-8")
    for n in range(6):
        (tmp_path / f"n{n}.md").write_text(f"Note n{n}.md: text number {n} about its own subject.")
    return config.load(tmp_path)


def _outcome(cfg):
    state = State.load(cfg.index_dir)
    items = {d: (r["topic"], r["summary"], r["records"]) for d, r in state.items.items()}
    pages = sorted(p.name for p in cfg.topics_dir.glob("*.md"))
    return items, pages, sorted(state.topics)


def test_parallel_is_one_by_default(tmp_path, slow):
    cfg = _vault(tmp_path, None)
    assert cfg.parallel == 1
    report = sync.sync(cfg)
    assert slow.most == 1 and report.filed == 6 and report.summarized == 6
    assert slow.calls[:4] == ["file", "item", "file", "item"]          # the order it always had


def test_parallel_gives_the_same_wiki_in_less_time(tmp_path, slow):
    slow.pause = 0.1
    one, four = _vault(tmp_path / "one", 1), _vault(tmp_path / "four", 4)
    start = time.monotonic()
    first = sync.sync(one)
    serial = time.monotonic() - start
    assert slow.most == 1
    start = time.monotonic()
    second = sync.sync(four)
    fast = time.monotonic() - start
    assert 1 < slow.most <= 4
    assert second.to_dict() == first.to_dict() and _outcome(four) == _outcome(one)
    assert first.summarized == 6 and first.topics_written == 2 and len(_outcome(one)[0]) == 6
    assert fast < serial * 0.75, (serial, fast)
    again = sync.sync(four)
    assert (again.filed, again.summarized, again.topics_written) == (0, 0, 0)


def test_parallel_keeps_what_was_answered_when_one_call_fails(tmp_path, slow):
    cfg = _vault(tmp_path, 4)
    slow.fail_on = "text number 3"
    with pytest.raises(llms.LLMError):
        sync.sync(cfg)
    state = State.load(cfg.index_dir)
    filed = len(state.items)
    assert filed >= 4                                                  # filing stops once the failure shows
    missing = [d for d, r in state.items.items() if not r["summary"]]
    assert missing == ["vault/n3.md"]                                  # every other answer was kept
    slow.fail_on, slow.calls = "", []
    report = sync.sync(cfg)
    assert report.filed == 6 - filed and report.summarized == 1 + report.filed
    assert slow.calls.count("item") == report.summarized and slow.calls.count("file") == report.filed
    assert all(r["summary"] for r in State.load(cfg.index_dir).items.values())


def test_parallel_must_be_a_sensible_number(tmp_path, slow):
    from slim_llm_memory.wiki import WikiError
    with pytest.raises(WikiError, match=r"\[sync\] parallel"):
        _vault(tmp_path, 0)
