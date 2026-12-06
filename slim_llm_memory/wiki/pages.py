"""The pages the wiki writes: item summaries, one page per topic, the index and the filing log.

Generated text sits between two marker lines. Whatever the user writes above or below them is kept.
"""
from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from functools import lru_cache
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

KINDS = ("ACTION", "DECISION", "QUESTION", "RISK")
KIND_TITLES = {"ACTION": "Action items", "DECISION": "Decisions", "QUESTION": "Open questions", "RISK": "Risks"}
KIND_NAMES = {"ACTION": "Action", "DECISION": "Decision", "QUESTION": "Question", "RISK": "Risk"}
SHOW_SETTLED = 8
MAX_RECORDS = 12
RECORD = re.compile(r"^\s*(?:[-*]\s*)?\**(ACTION|DECISION|QUESTION|RISK)\**\s*\|(.+)$", re.I)
RESOLVED = re.compile(r"^\s*(?:[-*]\s*)?\**RESOLVED\**\s*\|\s*`?([0-9a-f]{10})`?\s*(?:\|(.*))?$", re.I)
ECHOED = re.compile(r"^<[^<>]*>$")                        # a field of the form itself, like <owner>
SETTLES = ("ACTION", "QUESTION", "RISK")                   # a decision stands; these three can be settled
MAX_OFFERED = 25

ITEM_PROMPT = """Summarise this note in at most 80 words. Keep names, numbers, decisions and open points.

After the summary, list what the note commits people to, one per line, in exactly this form. Use "-" for
a field the note does not give. Leave the list out when the note has none.
ACTION | <what has to be done> | <owner> | <due date>
DECISION | <what was decided> | <who decided> | <when>
QUESTION | <what is still open> | <who has to answer> | -
RISK | <what could go wrong> | <who owns it> | -
Use only what the note says. Do not turn the same point into two lines. Do not list an action the note
reports as done, or a question the note answers itself.
The note is from {date}. Write a due date as YYYY-MM-DD when the note lets you work it out, else as written.
{open}
Note: {doc}

{text}"""

OPEN_PROMPT = """
These entries from earlier notes on the same topic are still open (id | kind | what):
{entries}
When this note shows that one of them is settled (the action was done, the question answered, the risk
gone), add a line in this form: RESOLVED | <id> | <how, in a few words>
A decision that answers one of them is still listed as a DECISION line of its own.
When this note only repeats one of them, do not list it again.
"""

SETTLED_PROMPT = """
These were settled by earlier notes. Do not list them again unless this note opens them again:
{entries}
"""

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
{open}
Note summaries:
{summaries}"""

TOPIC_OPEN_PROMPT = """
After the page, check these open entries of the topic against the note summaries (id | kind | what | noted on):
{entries}
For each one that a note of the same day or later shows to be settled (the action was done, the question
answered, the risk gone), add a line in this form: RESOLVED | <id> | <how, in a few words>
Leave out the ones that are still open. Do not mention these lines or the ids in the page itself.
"""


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


@lru_cache(maxsize=65536)
def _inside_vault(vault: str, source: str) -> str:
    """A source's path inside the vault, or nothing. Asked for every ledger row and every listed source,
    and each answer takes four looks at the disk, so it is kept."""
    if source and notes.inside(Path(vault), Path(source)):
        return Path(source).resolve().relative_to(Path(vault).resolve()).as_posix()
    return ""


def link(cfg: Config, doc: str, source: str) -> str:
    """An Obsidian link for notes inside the vault, the plain path for anything else."""
    rel = _inside_vault(str(cfg.vault), source)
    if rel:
        return f"[[{rel[:-3] if rel.endswith('.md') else rel}]]"
    return f"`{source or doc}`"


def parse_item(answer: str) -> tuple[str, list[dict[str, str]], list[dict[str, str]]]:
    """``(summary, records, resolves)`` from the model's answer: the record lines are taken out of the
    summary. ``resolves`` names earlier ledger entries this note settles."""
    kept, records, resolves = [], [], []
    for line in answer.splitlines():
        settled = RESOLVED.match(line)
        if settled:
            how = " ".join((settled.group(2) or "").split()).strip("*")
            resolves.append({"id": settled.group(1).lower(), "how": "" if how == "-" else how[:200]})
            continue
        match = RECORD.match(line)
        cells = [" ".join(c.split()).strip("*") for c in match.group(2).split("|")] if match else []
        if not match or not cells[0] or cells[0] == "-":
            kept.append(line)
            continue
        if ECHOED.match(cells[0]):                         # a small model copies the form's own line: no entry
            continue
        cells += ["", "", ""]
        blank = lambda value: ("" if value in ("-", "—", "none", "None", "n/a", "YYYY-MM-DD")   # noqa: E731
                               or ECHOED.match(value) else value)
        records.append({"kind": match.group(1).upper(), "text": cells[0], "owner": blank(cells[1]),
                        "due": blank(cells[2])})
    return " ".join(" ".join(kept).split()), records[:MAX_RECORDS], resolves[:MAX_OFFERED]


def needs_summary(record: dict) -> bool:
    return (not record.get("summary") or record.get("summary_hash") != record.get("hash")
            or "records" not in record)


def item_prompt(cfg: Config, state: State, doc: str, text: str) -> str:
    """What to ask the model about one item. Reads the state, so it is built by the thread that owns it."""
    record = state.items.get(doc, {})
    note = record.get("base") or doc
    rows = [r for r in ledger_rows(cfg, state, record.get("topic") or "")
            if r["kind"] in SETTLES and r["note"] != note]
    offered = "\n".join(f"{r['id']} | {r['kind']} | {r['text']}" for r in [r for r in rows if not r["done"]][-MAX_OFFERED:])
    settled = "\n".join(f"- {r['text']}" for r in [r for r in rows if r["done"]][-MAX_OFFERED:])
    return ITEM_PROMPT.format(doc=doc, text=" ".join(text.split()[:ITEM_WORDS]),
                              date=record.get("date") or record.get("filed", "")[:10] or date.today().isoformat(),
                              open=(OPEN_PROMPT.format(entries=offered) if offered else "")
                              + (SETTLED_PROMPT.format(entries=settled) if settled else ""))


def ask_item(cfg: Config, prompt: str) -> str:
    """The model's answer for one item. Touches no state, so several can be asked at a time."""
    return llms.complete(cfg.models["summarize"], prompt, backends=cfg.backends)


def keep_item(state: State, doc: str, answer: str) -> None:
    record = state.items[doc]
    record["summary"], record["records"], record["resolves"] = parse_item(answer)
    record["summary_hash"] = record.get("hash", "")


def summarize_item(cfg: Config, state: State, doc: str, text: str) -> bool:
    if not needs_summary(state.items[doc]):
        return False
    keep_item(state, doc, ask_item(cfg, item_prompt(cfg, state, doc, text)))
    return True


def _due(text: str) -> "date | None":
    try:
        return date.fromisoformat(text.strip()[:10]) if re.match(r"\s*\d{4}-\d{2}-\d{2}\b", text) else None
    except ValueError:
        return None


def ledger_rows(cfg: Config, state: State, topic: "str | None" = None) -> list[dict[str, Any]]:
    """Every decision, action item, open question and risk the notes hold: open ones first, overdue ones
    before the rest, then oldest first. An entry is done when the user ticked it off, or when a later
    note settled it and the user has not reopened it. With ``topic``, only the entries of that topic."""
    rows: dict[str, dict[str, Any]] = {}
    today = date.today()
    for doc, rec in state.items.items():
        if topic is not None and rec.get("topic") != topic:
            continue
        note = rec.get("base") or doc
        for entry in rec.get("records") or []:
            key = notes.text_hash(f"{note}|{entry['kind']}|{' '.join(entry['text'].lower().split())}")[:10]
            filed = rec.get("filed", "")
            try:
                age = (today - date.fromisoformat(filed[:10])).days
            except ValueError:
                age = 0
            rows.setdefault(key, {"id": key, "kind": entry["kind"], "text": entry["text"],
                                  "owner": entry.get("owner", ""), "due": entry.get("due", ""),
                                  "topic": rec.get("topic", ""), "doc": doc, "note": note, "filed": filed,
                                  "date": rec.get("date") or filed[:10],
                                  "age_days": age, "link": _vault_link(cfg, rec.get("source", "")),
                                  "done": key in state.done, "done_on": state.done.get(key, ""),
                                  "done_by": "", "done_how": "", "overdue": False})
    for doc, rec in state.items.items():                   # what a later note settled
        for settled in rec.get("resolves") or []:
            row = rows.get(settled.get("id", ""))
            if (row is None or row["done"] or row["id"] in state.reopened or row["kind"] not in SETTLES
                    or row["note"] == (rec.get("base") or doc)):
                continue
            row.update(done=True, done_on=rec.get("date") or rec.get("filed", "")[:10], done_by=doc,
                       done_how=settled.get("how", ""))
    for topic, info in state.topics.items():               # what the topic's notes settle when read together
        for settled in info.get("resolves") or []:
            row = rows.get(settled.get("id", ""))
            if (row is not None and not row["done"] and row["id"] not in state.reopened and row["kind"] in SETTLES
                    and row["topic"] == topic):
                row.update(done=True, done_on=info.get("updated", "")[:10], done_by=f"the notes on {topic}",
                           done_how=settled.get("how", ""))
    for row in rows.values():
        due = _due(row["due"])
        row["overdue"] = bool(due and due < today and not row["done"] and row["kind"] == "ACTION")
    return sorted(rows.values(), key=lambda r: (r["done"], KINDS.index(r["kind"]), not r["overdue"], r["filed"],
                                                r["text"]))


def changes_text(cfg: Config, state: State, minutes: int) -> str:
    """What was filed in the last ``minutes``, by topic, and the ledger entries that came with it. No model."""
    since = (datetime.now() - timedelta(minutes=max(1, minutes))).isoformat(timespec="seconds")
    docs = sorted((d for d, rec in state.items.items() if rec.get("filed", "") >= since),
                  key=lambda d: state.items[d]["filed"], reverse=True)
    span = (f"{minutes} minutes" if minutes < 120 else f"{round(minutes / 60)} hours" if minutes < 2880
            else f"{round(minutes / 1440)} days")
    out = [f"# New in the last {span}", ""]
    if not docs:
        return "\n".join(out + [f"Nothing was filed since {since.replace('T', ' ')}."])
    filed, rows = set(docs), ledger_rows(cfg, state)       # built once: both are asked for every row below
    entries = [r for r in rows if r["doc"] in filed and not r["done"]]
    out += [f"{len(docs)} items filed since {since.replace('T', ' ')}; {len(entries)} open ledger entries came with them.", ""]
    for kind in KINDS:
        mine = [r for r in entries if r["kind"] == kind]
        if mine:
            out += [f"## {KIND_TITLES[kind]}", ""]
            for r in mine:
                who = ", ".join(x for x in (r["owner"], r["due"]) if x)
                out.append(f"- {r['text']}{f' ({who})' if who else ''} — {r['topic']}")
            out.append("")
    settled = [r for r in rows if r["done_by"] in filed]
    if settled:
        out += ["## Settled by these notes", ""]
        for r in settled:
            out.append(f"- {r['text']}{': ' + r['done_how'] if r['done_how'] else ''} — {r['topic']}")
        out.append("")
    by_topic: dict[str, list[str]] = {}
    for doc in docs:
        by_topic.setdefault(state.items[doc].get("topic", ""), []).append(doc)
    for topic in sorted(by_topic):
        out += [f"## Filed in {topic}", ""]
        for doc in by_topic[topic]:
            rec = state.items[doc]
            out.append(f"- {link(cfg, doc, rec.get('source', ''))} — {first_sentence(rec.get('summary') or doc)}")
        out.append("")
    return "\n".join(out)


def write_ledger(cfg: Config, state: State) -> Path:
    def cell(value: object) -> str:
        return " ".join(str(value).split()).replace("|", "/")

    rows = ledger_rows(cfg, state)
    still = [r for r in rows if not r["done"]]
    out = ["# Ledger", "", "What the notes commit people to, taken from each note when it is filed.",
           "Tick an entry off in the wiki page (Ledger, key x) or with `slim-memory wiki done <id>`.",
           "A later note that settles an entry ticks it off too; `slim-memory wiki done <id> --undo` reopens it.", "",
           f"Open: {len(still)}. Done: {len(rows) - len(still)}.", ""]
    for kind in KINDS:
        mine = [r for r in rows if r["kind"] == kind]
        if not mine:
            continue
        out += [f"## {KIND_TITLES[kind]}", "", "| Done | What | Owner | Due | Topic | Source | Id |",
                "|---|---|---|---|---|---|---|"]
        for r in mine:
            source = f"[[{r['link'][:-3] if r['link'].endswith('.md') else r['link']}]]" if r["link"] else cell(r["doc"])
            what = cell(r["text"])
            if r["done_by"]:                               # settled by a later note: say which, and how
                what += f" — settled by {cell(r['done_by'])}" + (f": {cell(r['done_how'])}" if r["done_how"] else "")
            due = cell(r["due"]) + (" (overdue)" if r["overdue"] else "")
            out.append(f"| {'x' if r['done'] else ''} | {what} | {cell(r['owner'])} | {due} | "
                       f"{cell(r['topic'])} | {source} | {r['id']} |")
        out.append("")
    path = cfg.wiki_dir / "ledger.md"
    notes.write(cfg, path, "\n".join(out))
    return path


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
    lines = [f"- {doc} ({state.items[doc].get('date') or state.items[doc].get('filed', '')[:10]}): "
             f"{state.items[doc].get('summary') or '(no summary yet)'}" for doc in docs]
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
    prompt = topic_prompt(cfg, state, topic)
    if prompt is None:
        return False
    keep_topic(cfg, state, topic, ask_topic(cfg, prompt))
    return True


def topic_prompt(cfg: Config, state: State, topic: str) -> "str | None":
    """What to ask the model for this topic's page, or None when the page needs no rewrite. A topic
    without items loses its page here."""
    path = page_path(cfg, topic)
    if not state.docs_in(topic):
        old = _read(path)
        if old is not None and not has_user_text(old):
            path.unlink()                                  # nothing of the user's in it
        if topic not in cfg.topics:
            state.topics.pop(topic, None)
        return None
    if not topic_stale(cfg, state, topic):
        return None
    # entries this same check settled last time are judged again: its old answer is replaced by the new one
    still = [r for r in ledger_rows(cfg, state) if r["topic"] == topic and r["kind"] in SETTLES
             and (not r["done"] or r["done_by"] == f"the notes on {topic}")]
    entries = "\n".join(f"{r['id']} | {r['kind']} | {r['text']} | {r['date']}" for r in still[-MAX_OFFERED:])
    return TOPIC_PROMPT.format(topic=topic, summaries=_summaries(cfg, state, topic),
                               open=TOPIC_OPEN_PROMPT.format(entries=entries) if entries else "")


def ask_topic(cfg: Config, prompt: str) -> str:
    return llms.complete(cfg.models["summarize"], prompt, backends=cfg.backends)


def ledger_section(cfg: Config, state: State, topic: str, rows: "list[dict[str, Any]] | None" = None) -> str:
    """What the ledger holds for one topic, as the part of its page that needs no model: what is open,
    with owner and due date, and what was decided."""
    rows = [r for r in (ledger_rows(cfg, state) if rows is None else rows) if r["topic"] == topic]
    out: list[str] = []
    still = [r for r in rows if not r["done"] and r["kind"] != "DECISION"]
    if still:
        out += ["## Open", ""]
        for r in still:
            facts = [x for x in (r["owner"], f"due {r['due']}" if r["due"] else "", "overdue" if r["overdue"] else "") if x]
            out.append(f"- {KIND_NAMES[r['kind']]}: {r['text']}{' (' + ', '.join(facts) + ')' if facts else ''} `{r['id']}`")
        out.append("")
    decided = [r for r in rows if r["kind"] == "DECISION" and not r["done"]]
    if decided:
        out += ["## Decisions", ""]
        for r in decided:
            facts = [x for x in (r["owner"], r["due"]) if x]
            out.append(f"- {r['text']}{' (' + ', '.join(facts) + ')' if facts else ''}")
        out.append("")
    settled = [r for r in rows if r["done"] and r["kind"] != "DECISION"]
    if settled:
        out += ["## Settled", ""]
        for r in settled[-SHOW_SETTLED:]:
            how = f": {r['done_how']}" if r["done_how"] else ""
            out.append(f"- {r['text']}{how} ({r['done_on'] or 'done'})")
        out.append("")
    return "\n".join(out).strip()


def render_topic(cfg: Config, state: State, topic: str, *, force: bool = False,
                 rows: "list[dict[str, Any]] | None" = None) -> bool:
    """Write a topic's page from what the model said last time and the ledger as it is now. No model is
    asked. Returns True when the page was written."""
    info = state.topics.get(topic, {})
    docs = state.docs_in(topic)
    if not info.get("body") or not docs:
        return False
    ledger = ledger_section(cfg, state, topic, rows)
    path = page_path(cfg, topic)
    if not force and info.get("ledger_hash") == notes.text_hash(ledger) and path.is_file():
        return False
    sources = "\n".join(
        f"- {link(cfg, doc, state.items[doc].get('source', ''))} — {first_sentence(state.items[doc].get('summary') or doc)}"
        for doc in docs)
    front = {"generated": "true", "topic": topic, "updated": info.get("updated") or _now(), "items": str(len(docs))}
    generated = f"# {topic}\n\n{info['body']}\n\n{ledger}{chr(10) * 2 if ledger else ''}## Sources\n{sources}"
    notes.write(cfg, path, merge_generated(_read(path), front, generated))
    info["ledger_hash"] = notes.text_hash(ledger)
    return True


def keep_topic(cfg: Config, state: State, topic: str, answer: str) -> None:
    page, resolves = [], []
    for raw in answer.splitlines():
        settled = RESOLVED.match(raw)
        if settled:
            resolves.append({"id": settled.group(1).lower(), "how": " ".join((settled.group(2) or "").split())[:200]})
        else:
            page.append(raw)
    line, body = _shape("\n".join(page))
    state.topics.setdefault(topic, {})
    state.topics[topic].update(line=line, body=body, page_hash=_fingerprint(state, topic), updated=_now(),
                               resolves=resolves[:MAX_OFFERED])
    render_topic(cfg, state, topic, force=True)


def list_topics(cfg: Config, state: State) -> list[dict[str, Any]]:
    """Every topic, most recently changed first."""
    names = set(state.topics) | set(cfg.topics)
    rows = [{"name": n, "line": state.topics.get(n, {}).get("line") or cfg.topics.get(n, ""),
             "items": len(state.docs_in(n)), "updated": state.topics.get(n, {}).get("updated", "")} for n in names]
    return sorted(rows, key=lambda r: (r["updated"], r["name"]), reverse=True)


def _vault_link(cfg: Config, source: str) -> str:
    """The note's path inside the vault, or nothing for a file kept elsewhere."""
    return _inside_vault(str(cfg.vault), source)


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
