"""Ask the wiki: the next steps of a role, read straight from the ledger, and questions answered by
the model from numbered sources.

A role is not typed in: it is taken from what the wiki holds. Every owner the ledger names is a role
(their steps are the open entries they own), and so is every role an action or a theme in
``wiki.toml`` carries (its steps are the open entries of the topics that action or theme covers).
The steps need no model, so they are there at once; only a typed question asks one.
"""
from __future__ import annotations

import fnmatch
from typing import Any, Iterator

from ..llm import validate_citations
from . import WikiError, actions, llms, notes, organize, pages
from .config import Config
from .state import State, WikiLock

EVERYONE = ""
STEP_KINDS = ("ACTION", "QUESTION", "RISK")                # a decision stands; these three ask for something
MAX_STEPS = 50
MAX_SOURCE_STEPS = 20
MAX_HISTORY = 6
MAX_TURN = 1500
MAX_QUESTION = 4000
K = 6
MAX_WORDS = 2500
LOCK_WAIT = 10.0
TIMEOUT = 300.0

CHAT_PROMPT = """{talk}Question: {question}

Answer only from the numbered sources below.
- Cite every claim with its source number in square brackets, like [2].
- When the question is about what to do next, list the steps in order of urgency: overdue first, then
  by due date. Name the owner and the due date of each step when the sources give them.
- When the sources do not cover the question, say so plainly. Do not invent.
- Write short Markdown. Start with the answer, not with an introduction.

Sources:
{sources}"""


def _key(name: str) -> str:
    return " ".join(name.lower().split())


def _configured(cfg: Config) -> dict[str, tuple[str, tuple[str, ...] | None]]:
    """Roles named in ``wiki.toml``: key → (name as written, topic globs; ``None`` means every topic)."""
    out: dict[str, tuple[str, tuple[str, ...] | None]] = {}
    carriers = [(a.role, a.scope) for a in cfg.actions.values()] + [(t.role, t.topics) for t in cfg.themes.values()]
    for role, globs in carriers:
        if not role or not role.strip():
            continue
        name, old = " ".join(role.split()), out.get(_key(role))
        if old is not None and (old[1] is None or not globs):
            out[_key(role)] = (old[0], None)               # one carrier covers every topic: so does the role
        else:
            out[_key(role)] = (name, tuple(old[1] if old else ()) + tuple(globs) if globs else None)
    return out


def _open_steps(cfg: Config, state: State) -> list[dict[str, Any]]:
    rows = [r for r in pages.ledger_rows(cfg, state) if not r["done"] and r["kind"] in STEP_KINDS]
    return sorted(rows, key=lambda r: (not r["overdue"], r["kind"] != "ACTION", pages._due(r["due"]) is None,
                                       str(pages._due(r["due"]) or ""), r["filed"], r["text"]))


def _resolve(cfg: Config, rows: list[dict[str, Any]], role: str) -> dict[str, Any]:
    """Who a role name stands for: everyone, an owner the ledger names, or a role from ``wiki.toml``."""
    key = _key(role or "")
    if not key:
        return {"name": EVERYONE, "kind": "everyone", "label": "Everyone"}
    owner = next((r["owner"] for r in rows if _key(r["owner"]) == key), None)
    if owner is not None:
        return {"name": owner, "kind": "owner", "label": owner}
    configured = _configured(cfg).get(key)
    if configured is not None:
        return {"name": configured[0], "kind": "role", "label": configured[0], "globs": configured[1]}
    return {"name": " ".join(role.split()), "kind": "owner", "label": " ".join(role.split())}   # nothing open


def _mine(who: dict[str, Any], rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if who["kind"] == "owner":
        return [r for r in rows if _key(r["owner"]) == _key(who["name"])]
    globs = who.get("globs")
    if who["kind"] == "role" and globs:
        return [r for r in rows if any(fnmatch.fnmatchcase(r["topic"], g) for g in globs)]
    return rows


def _count(who: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    mine = _mine(who, rows)
    return {"name": who["name"], "kind": who["kind"], "label": who["label"], "open": len(mine),
            "overdue": sum(1 for r in mine if r["overdue"])}


def roles(cfg: Config, state: State) -> list[dict[str, Any]]:
    """Everyone first, then the owners the ledger names (most overdue first), then the roles of ``wiki.toml``."""
    rows = _open_steps(cfg, state)
    owners: dict[str, str] = {}
    for r in rows:
        if r["owner"]:
            owners.setdefault(_key(r["owner"]), r["owner"])
    out = [_count(_resolve(cfg, rows, EVERYONE), rows)]
    named = [_count({"name": name, "kind": "owner", "label": name}, rows) for name in owners.values()]
    out += sorted(named, key=lambda c: (-c["overdue"], -c["open"], c["name"].lower()))
    for key, (name, globs) in sorted(_configured(cfg).items()):
        if key not in owners:
            out.append(_count({"name": name, "kind": "role", "label": name, "globs": globs}, rows))
    return out


def next_steps(cfg: Config, state: State, role: str = EVERYONE) -> dict[str, Any]:
    """The open action items, questions and risks of a role: overdue first, then by due date. No model."""
    rows = _open_steps(cfg, state)
    who = _resolve(cfg, rows, role)
    mine = _mine(who, rows)
    return {**_count(who, rows), "steps": mine[:MAX_STEPS]}


def _system(who: dict[str, Any]) -> "str | None":
    if who["kind"] == "owner":
        return (f"You are helping {who['name']}. Put what {who['name']} owns first, "
                f"then what others are waiting on {who['name']} for.")
    if who["kind"] == "role":
        return f"You are acting as {who['name']}."
    return None


def _talk(history: Any) -> str:
    turns = []
    for turn in (history if isinstance(history, list) else [])[-MAX_HISTORY:]:
        if not isinstance(turn, dict) or not isinstance(turn.get("text"), str) or not turn["text"].strip():
            continue
        speaker = "User" if turn.get("role") == "user" else "Assistant"
        turns.append(f"{speaker}: {' '.join(turn['text'].split())[:MAX_TURN]}")
    return "Conversation so far:\n" + "\n".join(turns) + "\n\n" if turns else ""


def _prepare(cfg: Config, question: str, role: str, history: Any) -> "tuple[dict[str, Any], str, str | None]":
    """The answer still empty with its numbered sources, the prompt for the model (empty when the wiki
    holds nothing to answer from) and the system line of the role."""
    question = " ".join((question or "").split())
    if not question:
        raise WikiError("the question is empty")
    if len(question) > MAX_QUESTION:
        raise WikiError("the question is too long; ask it in fewer words")
    state = State.load(cfg.index_dir)
    rows = _open_steps(cfg, state)
    who = _resolve(cfg, rows, role)
    mine = _mine(who, rows)

    sources: list[dict[str, str]] = []
    for r in mine[:MAX_SOURCE_STEPS]:
        state_word = "overdue" if r["overdue"] else "open"
        sources.append({"label": f"ledger, {state_word} {pages.KIND_NAMES[r['kind']].lower()} in {r['topic']}",
                        "text": f"{r['text']} (owner: {r['owner'] or 'not named'}, due: {r['due'] or 'not given'}, "
                                f"noted {r['date']})", "link": r["link"], "doc": r["doc"]})
    topics = actions.scope_topics(state, tuple(who.get("globs") or ())) or actions.scope_topics(state, ())
    if topics:
        with WikiLock(cfg.index_dir, "ask", wait=LOCK_WAIT):
            lib = organize.open_library(cfg)
            try:
                found = lib.ask(question, K, topics=[notes.topic_file(t) for t in topics], route=False,
                                min_score=cfg.min_score, max_words=MAX_WORDS)
                for hit in found.hits:
                    doc = hit.meta.get("doc", "")
                    rec = state.items.get(doc, {})
                    sources.append({"label": f"{doc} (topic {rec.get('topic', '')})", "text": " ".join(hit.text.split()),
                                    "link": pages._vault_link(cfg, rec.get("source", "")), "doc": doc})
            finally:
                lib.close()
    out: dict[str, Any] = {"role": _count(who, rows), "answer": "", "cited": [], "error": "",
                           "sources": [{"n": n, **s} for n, s in enumerate(sources, 1)]}
    if not sources:
        out["answer"] = "Nothing in the wiki covers this yet. Paste notes in the Inbox and sync first."
        return out, "", None
    listing = "\n\n".join(f"[{n}] {s['label']}\n{s['text']}" for n, s in enumerate(sources, 1))
    return out, CHAT_PROMPT.format(talk=_talk(history), question=question, sources=listing), _system(who)


def answer(cfg: Config, question: str, role: str = EVERYONE, history: Any = None) -> dict[str, Any]:
    """Answer ``question`` for ``role`` from the role's open ledger entries and the passages a search
    finds. The sources come back with the answer, and they come back even when the model fails, so the
    page can still show what the wiki holds."""
    out, prompt, system = _prepare(cfg, question, role, history)
    if not prompt:
        return out
    try:                                                   # the model call runs outside the lock: it can take minutes
        text = llms.complete(cfg.models["act"], prompt, system=system, timeout=TIMEOUT, backends=cfg.backends)
    except WikiError as exc:
        out["error"] = str(exc)
        return out
    out["answer"], out["cited"] = validate_citations(text, len(out["sources"]))
    return out


def answer_stream(cfg: Config, question: str, role: str = EVERYONE, history: Any = None) -> Iterator[dict[str, Any]]:
    """:func:`answer` as events, so a page can show the answer while the model writes it: first
    ``sources`` (the role and the numbered sources), then one ``text`` per piece, last ``done`` with the
    whole answer, its citations checked, or with the error. A refused question raises here, before the
    first event."""
    out, prompt, system = _prepare(cfg, question, role, history)

    def events() -> Iterator[dict[str, Any]]:
        yield {"type": "sources", "role": out["role"], "sources": out["sources"]}
        text = ""
        if prompt:
            try:
                for piece in llms.stream(cfg.models["act"], prompt, system=system, timeout=TIMEOUT,
                                         backends=cfg.backends):
                    text += piece
                    yield {"type": "text", "text": piece}
            except WikiError as exc:
                yield {"type": "done", "answer": "", "cited": [], "error": str(exc)}
                return
            out["answer"], out["cited"] = validate_citations(text.strip(), len(out["sources"]))
        yield {"type": "done", "answer": out["answer"], "cited": out["cited"], "error": ""}

    return events()
