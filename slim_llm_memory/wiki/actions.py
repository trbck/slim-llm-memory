"""Actions: a role and a goal, answered from the wiki, written as a cited page into the vault."""
from __future__ import annotations

import fnmatch
import re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from ..llm import validate_citations
from . import WikiError, llms, notes, organize, pages
from .config import Action, Config
from .state import State, WikiLock

ADHOC = "adhoc"
MAX_WORDS = 4000
MAX_RECENT = 40
LOCK_WAIT = 60.0

ACT_PROMPT = """Goal: {goal}

Work only from the numbered sources below.
- Cite every claim with its source number in square brackets, like [2].
- When the sources do not cover something the goal needs, say so plainly. Do not invent.
{shape}

Sources:
{sources}"""


FREE_SHAPE = "- Write Markdown. Start with the result, not with an introduction."
SECTION_SHAPE = """- Write Markdown under exactly these headings, in this order, with nothing before the first:
{headings}
- Under a heading the sources say nothing about, write "Nothing in the notes." """
MAX_LEDGER = 30


class _Params(dict):
    def __init__(self, values: dict[str, str], action: str) -> None:
        super().__init__(values)
        self.action = action

    def __missing__(self, key: str) -> str:
        raise WikiError(f"action '{self.action}' needs --{key}")


def params_of(goal: str) -> list[str]:
    out: list[str] = []
    for name in re.findall(r"\{([A-Za-z_][A-Za-z0-9_]*)\}", goal):
        if name not in out:
            out.append(name)
    return out


def list_actions(cfg: Config) -> list[dict[str, Any]]:
    return [{"name": a.name, "goal": a.goal, "role": a.role, "params": params_of(a.goal), "days": a.days}
            for a in cfg.actions.values()]


def scope_topics(state: State, scope: tuple[str, ...]) -> list[str]:
    """Topics that hold items and match one of the globs; every such topic when there are no globs."""
    names = sorted({rec["topic"] for rec in state.items.values() if rec.get("topic")})
    if not scope:
        return names
    return [n for n in names if any(fnmatch.fnmatchcase(n, pattern) for pattern in scope)]


def _topic_summary(cfg: Config, topic: str) -> str:
    """The Summary and Key points of a topic page, without headings and without the sources list."""
    try:
        text = pages.page_path(cfg, topic).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ""
    start, end = text.find(pages.BEGIN), text.rfind(pages.END)
    if start < 0 or end < start:
        return ""
    kept, on = [], False
    for line in text[start:end].splitlines():
        if line.startswith("## "):
            on = line.strip() in ("## Summary", "## Key points")
        elif on and line.strip():
            kept.append(line.strip())
    return " ".join(kept)


def run(cfg: Config, name: "str | None" = None, *, params: "dict[str, str] | None" = None,
        goal: "str | None" = None, role: "str | None" = None, scope: tuple[str, ...] = (),
        model: "str | None" = None, days: "int | None" = None, sections: tuple[str, ...] = (),
        ledger: bool = False, label: "str | None" = None, k: "int | None" = None) -> Path:
    """Run a configured action (``name``) or an ad hoc one (``goal``) and return the page it wrote.
    With ``days`` it works only from what was filed in that many days."""
    if days is not None and days < 1:
        raise WikiError("days must be at least 1")
    params = dict(params or {})
    if name is not None:
        action = cfg.actions.get(name)
        if action is None:
            raise WikiError(f"no such action: {name} (known: {', '.join(sorted(cfg.actions)) or 'none'})")
        try:
            filled = action.goal.format_map(_Params(params, name))
        except (ValueError, IndexError):
            raise WikiError(f"action '{name}': the goal has a malformed {{placeholder}}") from None
        action = Action(name, filled, role or action.role, tuple(scope) or action.scope, action.k,
                        model or action.model, days or action.days)
        used = [params[p] for p in params_of(cfg.actions[name].goal)]
    else:
        if not goal or not goal.strip():
            raise WikiError("give an action name or a --goal")
        action = Action(label or ADHOC, goal.strip(), role, tuple(scope), k or 8, model, days)
        used = [" ".join(scope)] if label else [notes.slug(goal, 40)]   # one page per goal, or per theme and topic
    spec = action.model or cfg.models["act"]

    cfg.ensure_dirs()
    with WikiLock(cfg.index_dir, "run", wait=LOCK_WAIT):
        state = State.load(cfg.index_dir)
        topics = scope_topics(state, action.scope)
        if not topics:
            known = ", ".join(scope_topics(state, ())) or "none yet; run `slim-memory wiki sync` first"
            raise WikiError(f"no topic matches {list(action.scope) or 'this wiki'} (topics: {known})")

        sources: list[tuple[str, str, str]] = []            # (label in the prompt, text, link on the page)
        recent: "set[str] | None" = None
        if action.days:                                    # a window: the notes of those days, not the topic pages
            since = (datetime.now() - timedelta(days=action.days)).isoformat(timespec="seconds")
            found = sorted((d for d, rec in state.items.items() if rec.get("filed", "") >= since
                            and rec.get("topic") in topics), key=lambda d: state.items[d]["filed"], reverse=True)
            if not found:
                raise WikiError(f"nothing was filed in the last {action.days} days in: {', '.join(topics)}")
            recent = set(found)
            topics = sorted({state.items[d]["topic"] for d in found})
            for doc in found[:MAX_RECENT]:
                rec = state.items[doc]
                lines = [f"{e['kind']}: {e['text']} (owner: {e.get('owner') or 'not named'}, "
                         f"due: {e.get('due') or 'not given'})" for e in rec.get("records") or []]
                sources.append((f"{doc} (topic {rec['topic']}, filed {rec['filed'][:10]})",
                                " ".join([rec.get("summary") or ""] + lines),
                                pages.link(cfg, doc, rec.get("source", ""))))
        for topic in [] if recent is not None else topics:
            summary = _topic_summary(cfg, topic)
            if summary:
                sources.append((f"topic summary: {topic}", summary,
                                f"[[{cfg.folder}/topics/{notes.topic_file(topic)}]]"))
        if ledger:                                         # what is still open in these topics, as sources too
            rows = [r for r in pages.ledger_rows(cfg, state) if not r["done"] and r["topic"] in topics]
            for r in rows[:MAX_LEDGER]:
                sources.append((f"ledger, open {r['kind'].lower()} in {r['topic']}",
                                f"{r['text']} (owner: {r['owner'] or 'not named'}, due: {r['due'] or 'not given'}, "
                                f"noted {r['filed'][:10]})",
                                pages.link(cfg, r["doc"], state.items.get(r["doc"], {}).get("source", ""))))
        lib = organize.open_library(cfg)
        try:
            result = lib.ask(action.goal, action.k, topics=[notes.topic_file(t) for t in topics], route=False,
                             min_score=cfg.min_score, max_words=MAX_WORDS)
            for hit in result.hits:
                doc = hit.meta.get("doc", "")
                if recent is not None and doc not in recent:
                    continue
                sources.append((doc, " ".join(hit.text.split()),
                                pages.link(cfg, doc, state.items.get(doc, {}).get("source", ""))))
        finally:
            lib.close()
        if not result.hits and not sources:
            raise WikiError(f"nothing found for this goal in: {', '.join(topics)}")

    listing = "\n\n".join(f"[{n}] {label}\n{text}" for n, (label, text, _) in enumerate(sources, 1))
    shape = SECTION_SHAPE.format(headings="\n".join(f"## {s}" for s in sections)) if sections else FREE_SHAPE
    prompt = ACT_PROMPT.format(goal=action.goal, sources=listing, shape=shape)
    system = f"You are acting as {action.role}." if action.role else None
    answer, cited = "", []
    for _ in range(2):                                       # the model call runs outside the lock: it can take minutes
        answer, cited = validate_citations(llms.complete(spec, prompt, system=system, backends=cfg.backends),
                                           len(sources))
        if cited:
            break
    if not cited:
        raise WikiError("the model cited no sources; no page written")

    suffix = f"-{notes.slug('-'.join(used))}" if used else ""
    path = cfg.actions_dir / f"{date.today()}-{notes.slug(action.name)}{suffix}.md"
    front = {"generated": "true", "action": action.name, "role": action.role or "", "goal": action.goal,
             "model": spec, "date": datetime.now().isoformat(timespec="seconds")}
    listed = "\n".join(f"{n}. {link}" for n, (_, _, link) in enumerate(sources, 1))
    old = path.read_text(encoding="utf-8") if path.is_file() else None
    notes.write(cfg, path, pages.merge_generated(old, front, f"# {action.goal}\n\n{answer}\n\n## Sources\n{listed}"))
    return path


def list_themes(cfg: Config) -> list[dict[str, Any]]:
    return [{"name": t.name, "goal": t.goal, "role": t.role, "sections": list(t.sections),
             "topics": list(t.topics), "days": t.days} for t in cfg.themes.values()]


def run_theme(cfg: Config, theme: str, topic: str, *, days: "int | None" = None,
              model: "str | None" = None) -> Path:
    """Turn a theme on one topic: the theme's role and headings, that topic's notes and open ledger entries."""
    t = cfg.themes.get(theme)
    if t is None:
        raise WikiError(f"no such theme: {theme} (known: {', '.join(sorted(cfg.themes)) or 'none; add [themes.<name>] to wiki.toml'})")
    known = scope_topics(State.load(cfg.index_dir), ())
    if topic not in known:
        raise WikiError(f"no such topic: {topic} (topics: {', '.join(known) or 'none yet'})")
    if t.topics and not any(fnmatch.fnmatchcase(topic, pattern) for pattern in t.topics):
        raise WikiError(f"the theme {theme} is meant for {', '.join(t.topics)}, not for {topic}")
    goal = t.goal.replace("{topic}", topic) if "{topic}" in t.goal else f"{t.goal} (topic: {topic})"
    return run(cfg, goal=goal, role=t.role, scope=(topic,), model=model or t.model, days=days or t.days,
               sections=t.sections, ledger=True, label=theme, k=t.k)
