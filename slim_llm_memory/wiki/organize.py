"""Decide which topic an item belongs to and keep the stores in step with that decision."""
from __future__ import annotations

import json
import re
from datetime import datetime

from .. import library
from ..libraries import Library
from . import WikiError, llms, notes
from .config import Config
from . import ingest
from .ingest import Item
from .state import State

UNSORTED = "unsorted"
PART_HINT = """
This is one part of a longer note, such as a meeting transcript or a mail thread. File it by what this part
is about (the project, feature, person or problem discussed), not by the kind of document it comes from.
"""
FILING_WORDS = 400
CANDIDATES = 5

FILE_PROMPT = """You are filing one note into a topic of a knowledge base.

Existing topics (name — what it holds):
{topics}

Note name: {doc}
Note text (opening):
{text}
{hint}
Pick the existing topic that fits. Create a new topic only when none fits; a new name is short,
lowercase, and may have one group in front, like "features/checkout".
Answer with JSON only: {{"topic": "<name>", "reason": "<one line>"}}"""


SAMPLE = 40


def embedder_spec(cfg: Config, state: "State | None" = None) -> str:
    """The embedder this wiki's index uses. With ``embedder = "auto"`` that is the one the index was
    built with; a wiki without an index picks one by the language of the notes that wait."""
    if cfg.embedder != "auto":
        return cfg.embedder
    from .. import embed
    found = embed.recorded(cfg.index_dir / "topics")
    if found:
        return found
    sample = [item.text for item in ingest.scan(cfg, state).new[:SAMPLE]] if state is not None else None
    return embed.pick(sample)


def open_library(cfg: Config, state: "State | None" = None) -> Library:
    return library(cfg.index_dir / "topics", embedder=embedder_spec(cfg, state))


def known_topics(cfg: Config, state: State) -> dict[str, str]:
    out = dict(cfg.topics)
    for name, info in state.topics.items():
        out[name] = info.get("line") or out.get(name, "")
    return out


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _parse(answer: str) -> tuple[str, str]:
    for match in re.finditer(r"\{.*?\}", answer, re.S):
        try:
            data = json.loads(match.group(0))
        except ValueError:
            continue
        if isinstance(data, dict) and isinstance(data.get("topic"), str):
            return notes.clean_topic(data["topic"]), " ".join(str(data.get("reason", "")).split())[:200]
    return "", ""


def choose_topic(cfg: Config, state: State, lib: Library, item: Item) -> tuple[str, str]:
    given = notes.clean_topic(item.front.get("topic", ""))
    if given:
        return given, "set in the note"
    topics = known_topics(cfg, state)
    by_store = {notes.topic_file(name): name for name in topics}
    offered = list(cfg.topics)
    try:
        ranked = lib.route(item.text, CANDIDATES).ranked[:CANDIDATES]
    except Exception:                                   # routing is a hint; filing still works without it
        ranked = []
    for store_name, _ in ranked:
        name = by_store.get(store_name)
        if name and name not in offered:
            offered.append(name)
    listing = "\n".join(f"- {name} — {topics.get(name, '')}" for name in offered) or "(none yet)"
    prompt = FILE_PROMPT.format(topics=listing, doc=item.doc, text=" ".join(item.text.split()[:FILING_WORDS]),
                                hint=PART_HINT if item.part else "")
    for _ in range(2):
        topic, reason = _parse(llms.complete(cfg.models["file"], prompt, backends=cfg.backends))
        if topic:
            return topic, reason
    return UNSORTED, "model gave no usable topic"


DATED = re.compile(r"(?<!\d)(\d{4}-\d{2}-\d{2})(?!\d)")


def note_date(item: Item) -> str:
    """The day a note is from: its frontmatter, else a date in its file name, else when the file last changed."""
    for value in (item.front.get("date", ""), item.front.get("added", ""), item.path.name):
        match = DATED.search(str(value))
        if match:
            try:
                return datetime.strptime(match.group(1), "%Y-%m-%d").date().isoformat()
            except ValueError:
                pass
    try:
        return datetime.fromtimestamp(item.path.stat().st_mtime).date().isoformat()
    except OSError:
        return datetime.now().date().isoformat()


def _store(lib: Library, topic: str):
    return lib.topic(notes.topic_file(topic))


def _ensure_topic(state: State, topic: str) -> None:
    state.topics.setdefault(topic, {"line": "", "page_hash": "", "updated": _now()})


def file_item(cfg: Config, state: State, lib: Library, item: Item) -> str:
    topic, reason = choose_topic(cfg, state, lib, item)
    _store(lib, topic).add({item.doc: item.text})
    state.items[item.doc] = {"hash": item.hash, "topic": topic, "pinned": reason == "set in the note",
                             "reason": reason, "source": item.source, "filed": _now(), "date": note_date(item),
                             "summary": "", "summary_hash": "", "part": item.part, "base": item.note}
    _ensure_topic(state, topic)
    return topic


def refresh_item(cfg: Config, state: State, lib: Library, item: Item) -> str:
    record = state.items[item.doc]
    given = notes.clean_topic(item.front.get("topic", ""))
    if given and given != record["topic"]:
        move(cfg, state, lib, item.doc, given, reason="set in the note", text=item.text)
    else:
        store = _store(lib, record["topic"])
        store.forget(item.doc)
        store.add({item.doc: item.text})
    record.update(hash=item.hash, summary="", summary_hash="", date=note_date(item))
    return record["topic"]


def remove_item(cfg: Config, state: State, lib: Library, doc: str) -> None:
    record = state.items.pop(doc, None)
    if record:
        _store(lib, record["topic"]).forget(doc)


def _body(cfg: Config, record: dict, doc: str) -> str:
    try:
        return ingest.body_of(cfg, record)
    except (OSError, UnicodeDecodeError, KeyError):
        raise WikiError(f"cannot read the source of {doc}; run sync first") from None


def move(cfg: Config, state: State, lib: Library, doc: str, topic: str, *, reason: str = "moved by user",
         text: "str | None" = None) -> None:
    """Put ``doc`` into ``topic`` and pin it there, so later runs leave it alone."""
    record = state.items.get(doc)
    if record is None:
        raise WikiError(f"no such item: {doc} (see the filing log for item names)")
    target = notes.clean_topic(topic)
    if not target:
        raise WikiError(f"not a usable topic name: {topic!r}")
    text = _body(cfg, record, doc) if text is None else text
    _store(lib, record["topic"]).forget(doc)
    _store(lib, target).add({doc: text})
    for name in (record["topic"], target):
        if name in state.topics:
            state.topics[name]["updated"] = _now()
    record.update(topic=target, pinned=True, reason=reason)
    _ensure_topic(state, target)


def rename(cfg: Config, state: State, lib: Library, old: str, new: str) -> int:
    """Rename a topic; when ``new`` exists the two are merged. Returns the number of items moved."""
    target = notes.clean_topic(new)
    if not target:
        raise WikiError(f"not a usable topic name: {new!r}")
    if old not in state.topics and not state.docs_in(old):
        raise WikiError(f"no such topic: {old} (known: {', '.join(sorted(state.topics)) or 'none'})")
    if target == old:
        return 0
    docs = state.docs_in(old)
    for doc in docs:
        record = state.items[doc]
        pinned, reason = record.get("pinned", False), record.get("reason", "")
        move(cfg, state, lib, doc, target)
        record.update(pinned=pinned, reason=reason)          # a rename is not a per-item decision
    _ensure_topic(state, target)
    state.topics.pop(old, None)
    store_name = notes.topic_file(old)
    if store_name in [t.name for t in lib.topics()]:
        lib.delete(store_name)
    page = cfg.topics_dir / f"{store_name}.md"
    new_page = cfg.topics_dir / f"{notes.topic_file(target)}.md"
    if page.is_file() and notes.inside(cfg.topics_dir, page) and not new_page.exists():
        page.replace(new_page)                # the page travels with the name, hand-written parts included
    return len(docs)
