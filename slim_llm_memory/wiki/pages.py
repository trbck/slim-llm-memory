"""The pages the wiki writes: item summaries, one page per topic, the index and the filing log.

Generated text sits between two marker lines. Whatever the user writes above or below them is kept.
"""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any

from . import llms, notes
from .config import Config
from .state import State

BEGIN = "<!-- wiki:begin -->"
END = "<!-- wiki:end -->"
OWN_KEYS = frozenset({"generated", "topic", "updated", "items", "topics", "action", "role", "goal", "model", "date"})
ITEM_WORDS = 1500
TOPIC_WORDS = 3000
GROUP = 20

ITEM_PROMPT = """Summarise this note in at most 80 words. Keep names, numbers, decisions and open points.
Answer with the summary only.

Note: {doc}

{text}"""

GROUP_PROMPT = """These are summaries of notes on the topic "{topic}". Condense them into at most 150 words,
keeping names, numbers, decisions and open points. Answer with the text only.

{summaries}"""

TOPIC_PROMPT = """Write the page for the topic "{topic}" of a knowledge base from the note summaries below.
Use only what the summaries say. Answer in exactly this shape:

LINE: <one sentence, at most 25 words, saying what this topic holds>
## Summary
<one or two short paragraphs>
## Key points
- <point>
## Open questions
- <question, or "None noted.">

Note summaries:
{summaries}"""


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def first_sentence(text: str) -> str:
    return re.split(r"(?<=[.!?])\s", " ".join(text.split()), maxsplit=1)[0]


def user_parts(old: "str | None") -> tuple[str, str]:
    """What the user wrote before and after the generated block of an existing page."""
    if not old:
        return "", ""
    body = notes.split(old)[1]
    start = body.find(BEGIN)
    end = body.find(END, start + len(BEGIN)) if start >= 0 else -1     # the first end marker: the user may quote one
    if end > start >= 0:
        return body[:start], body[end + len(END):]
    return "", (f"\n\n## Earlier text\n{body.strip()}\n" if body.strip() else "")


def user_front(old: "str | None") -> dict[str, str]:
    """Frontmatter keys the user added to a generated page (tags, aliases, ...)."""
    if not old:
        return {}
    return {k: v for k, v in notes.split(old)[0].items() if k not in OWN_KEYS}


def has_user_text(old: "str | None") -> bool:
    return bool(old) and (any(part.strip() for part in user_parts(old)) or bool(user_front(old)))


def merge_generated(old: "str | None", front: dict[str, str], generated: str) -> str:
    before, after = user_parts(old)
    generated = generated.replace(BEGIN, "").replace(END, "").strip()   # a model must not be able to end the block
    return notes.join({**front, **{k: v for k, v in user_front(old).items() if k not in front}},
                      f"{before}{BEGIN}\n{generated}\n{END}{after or chr(10)}")


def _read(path: Path) -> "str | None":
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def link(cfg: Config, doc: str, source: str) -> str:
    """An Obsidian link for notes inside the vault, the plain path for anything else."""
    if source and notes.inside(cfg.vault, Path(source)):
        rel = Path(source).resolve().relative_to(cfg.vault.resolve()).as_posix()
        return f"[[{rel[:-3] if rel.endswith('.md') else rel}]]"
    return f"`{source or doc}`"


def summarize_item(cfg: Config, state: State, doc: str, text: str) -> bool:
    record = state.items[doc]
    if record.get("summary") and record.get("summary_hash") == record.get("hash"):
        return False
    prompt = ITEM_PROMPT.format(doc=doc, text=" ".join(text.split()[:ITEM_WORDS]))
    record["summary"] = " ".join(llms.complete(cfg.models["summarize"], prompt, backends=cfg.backends).split())
    record["summary_hash"] = record.get("hash", "")
    return True


def page_path(cfg: Config, topic: str) -> Path:
    return cfg.topics_dir / f"{notes.topic_file(topic)}.md"


def _fingerprint(state: State, topic: str) -> str:
    return notes.text_hash("\n".join(f"{doc}:{state.items[doc].get('hash', '')}" for doc in state.docs_in(topic)))


def topic_stale(cfg: Config, state: State, topic: str) -> bool:
    if not state.docs_in(topic):
        return False
    known = state.topics.get(topic, {}).get("page_hash")
    return known != _fingerprint(state, topic) or not page_path(cfg, topic).is_file()


def _summaries(cfg: Config, state: State, topic: str) -> str:
    docs = state.docs_in(topic)
    lines = [f"- {doc}: {state.items[doc].get('summary') or '(no summary yet)'}" for doc in docs]
    if sum(len(line.split()) for line in lines) <= TOPIC_WORDS:
        return "\n".join(lines)
    groups = []
    for i in range(0, len(lines), GROUP):
        prompt = GROUP_PROMPT.format(topic=topic, summaries="\n".join(lines[i:i + GROUP]))
        groups.append("- " + " ".join(llms.complete(cfg.models["summarize"], prompt, backends=cfg.backends).split()))
    return "\n".join(groups)


def _shape(answer: str) -> tuple[str, str]:
    """``(one-line summary, page body starting at "## Summary")`` from whatever the model returned."""
    line = ""
    kept = []
    for raw in answer.strip().splitlines():
        if not line and raw.strip().upper().startswith("LINE:"):
            line = raw.split(":", 1)[1].strip()
        else:
            kept.append(raw)
    body = "\n".join(kept).strip()
    if "## Summary" not in body:
        body = f"## Summary\n{body}"
    else:
        body = body[body.index("## Summary"):]
    if not line:
        text = body.split("## Summary", 1)[1].split("\n## ", 1)[0]
        line = first_sentence(text)
    return " ".join(line.split()), body


def write_topic(cfg: Config, state: State, topic: str) -> bool:
    """(Re)write a topic page when its items changed. Returns True when the model was asked."""
    path = page_path(cfg, topic)
    docs = state.docs_in(topic)
    if not docs:
        old = _read(path)
        if old is not None and not has_user_text(old):
            path.unlink()                                  # nothing of the user's in it
        if topic not in cfg.topics:
            state.topics.pop(topic, None)
        return False
    if not topic_stale(cfg, state, topic):
        return False
    prompt = TOPIC_PROMPT.format(topic=topic, summaries=_summaries(cfg, state, topic))
    line, body = _shape(llms.complete(cfg.models["summarize"], prompt, backends=cfg.backends))
    sources = "\n".join(
        f"- {link(cfg, doc, state.items[doc].get('source', ''))} — {first_sentence(state.items[doc].get('summary') or doc)}"
        for doc in docs)
    now = _now()
    front = {"generated": "true", "topic": topic, "updated": now, "items": str(len(docs))}
    generated = f"# {topic}\n\n{body}\n\n## Sources\n{sources}"
    notes.write(cfg, path, merge_generated(_read(path), front, generated))
    state.topics.setdefault(topic, {})
    state.topics[topic].update(line=line, page_hash=_fingerprint(state, topic), updated=now)
    return True


def list_topics(cfg: Config, state: State) -> list[dict[str, Any]]:
    """Every topic, most recently changed first."""
    names = set(state.topics) | set(cfg.topics)
    rows = [{"name": n, "line": state.topics.get(n, {}).get("line") or cfg.topics.get(n, ""),
             "items": len(state.docs_in(n)), "updated": state.topics.get(n, {}).get("updated", "")} for n in names]
    return sorted(rows, key=lambda r: (r["updated"], r["name"]), reverse=True)


def _vault_link(cfg: Config, source: str) -> str:
    """The note's path inside the vault, or nothing for a file kept elsewhere."""
    if source and notes.inside(cfg.vault, Path(source)):
        return Path(source).resolve().relative_to(cfg.vault.resolve()).as_posix()
    return ""


def read_topic(cfg: Config, state: State, name: str) -> dict[str, Any]:
    if name not in state.topics and name not in cfg.topics:
        known = ", ".join(sorted(set(state.topics) | set(cfg.topics))) or "none"
        raise KeyError(f"no such topic: {name} (known: {known})")
    path = page_path(cfg, name)
    return {"name": name, "text": _read(path) or "", "path": str(path),
            "docs": [{"doc": d, "summary": state.items[d].get("summary", ""),
                      "link": _vault_link(cfg, state.items[d].get("source", ""))} for d in state.docs_in(name)]}


def write_index(cfg: Config, state: State) -> Path:
    rows = list_topics(cfg, state)
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:                                        # rows are newest first, so groups come out that way too
        groups.setdefault(row["name"].split("/", 1)[0], []).append(row)
    out = ["# Topics", ""]
    for group, members in groups.items():
        if len(groups) > 1 or "/" in members[0]["name"]:
            out += [f"## {group}", ""]
        for row in members:
            target = f"{cfg.folder}/topics/{notes.topic_file(row['name'])}"
            out.append(f"- [[{target}|{row['name']}]] — {row['line']} ({row['items']} items)")
        out.append("")
    path = cfg.wiki_dir / "index.md"
    front = {"generated": "true", "updated": _now(), "topics": str(len(rows))}
    notes.write(cfg, path, merge_generated(_read(path), front, "\n".join(out)))
    return path


def write_filing(cfg: Config, state: State) -> Path:
    def cell(value: object) -> str:
        return " ".join(str(value).split()).replace("|", "/")

    rows = sorted(state.items.items(), key=lambda kv: (kv[1].get("filed", ""), kv[0]), reverse=True)
    out = ["# Filing log", "", "Where each item went and why. Correct one with `slim-memory wiki move <item> <topic>`,",
           "or put `topic: <name>` into the note's frontmatter.", "",
           "| Item | Topic | Why | Pinned | Filed |", "|---|---|---|---|---|"]
    for doc, rec in rows:
        out.append(f"| {cell(doc)} | {cell(rec.get('topic', ''))} | {cell(rec.get('reason', ''))} | "
                   f"{'yes' if rec.get('pinned') else ''} | {cell(rec.get('filed', ''))} |")
    path = cfg.wiki_dir / "filing.md"
    notes.write(cfg, path, "\n".join(out) + "\n")
    return path
