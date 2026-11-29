"""``slim-memory wiki mcp``: the wiki as tools for any MCP client (Claude Code, Claude Desktop, Cursor, ...).

    pip install "slim-llm-memory[mcp]"
    claude mcp add wiki -- slim-memory wiki mcp --vault /path/to/vault

:class:`WikiTools` is plain Python and needs no extra package; :func:`build_server` wraps it. The
index is opened for the length of one call and closed again, so the CLI and the front end keep working
while a client holds this server open.
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from . import WikiError, actions, ingest, notes, organize, pages, sync
from .config import Config
from .state import State, WikiLock

SEARCH_LOCK_WAIT = 10.0
INSTRUCTIONS = (
    "A Markdown knowledge base kept in order by a model. Call `wiki_topics` to see what it holds, "
    "`wiki_topic` to read one topic's page, and `wiki_search` for passages on a question. "
    "`wiki_paste` adds material and files it; `wiki_run` runs a configured action (see `wiki_actions`) "
    "or an ad hoc goal and returns a cited page. `wiki_paste`, `wiki_sync` and `wiki_run` call a model "
    "and can take a minute or more."
)


class WikiTools:
    def __init__(self, cfg: Config, *, read_only: bool = False) -> None:
        self.cfg = cfg
        self.read_only = read_only

    def _writable(self) -> None:
        if self.read_only:
            raise PermissionError("read-only: this server was started with --read-only")

    def search(self, question: str, k: int = 6, topics: "list[str] | None" = None) -> dict[str, Any]:
        cfg = self.cfg
        state = State.load(cfg.index_dir)
        have = actions.scope_topics(state, ())
        for name in topics or []:
            if name not in have:
                raise KeyError(f"no such topic: {name} (known: {', '.join(have) or 'none'})")
        chosen = list(topics) if topics else have
        if not chosen:
            return {"hits": [], "context": ""}
        with WikiLock(cfg.index_dir, "mcp search", wait=SEARCH_LOCK_WAIT):
            lib = organize.open_library(cfg)
            try:
                result = lib.ask(question, max(1, int(k)), topics=[notes.topic_file(t) for t in chosen],
                                 route=False, min_score=cfg.min_score)
                hits = [{"doc": h.meta.get("doc", ""), "score": round(float(h.score), 4), "text": h.text,
                         "topic": state.items.get(h.meta.get("doc", ""), {}).get("topic", "")}
                        for h in result.hits]
                return {"hits": hits, "context": result.context if hits else ""}
            finally:
                lib.close()

    def topics(self) -> dict[str, Any]:
        return {"topics": pages.list_topics(self.cfg, State.load(self.cfg.index_dir))}

    def topic(self, name: str) -> dict[str, Any]:
        return pages.read_topic(self.cfg, State.load(self.cfg.index_dir), name)

    def actions(self) -> dict[str, Any]:
        return {"actions": actions.list_actions(self.cfg)}

    def paste(self, text: str, title: str = "", source: str = "", topic: str = "") -> dict[str, Any]:
        self._writable()
        path = ingest.save_paste(self.cfg, text, title=title, source=source, topic=topic)
        doc = f"{ingest.INBOX}/{path.name}"
        sync.sync(self.cfg, only=[doc])
        state = State.load(self.cfg.index_dir)
        topics = sorted({state.items[d]["topic"] for d in sync.docs_of(state, doc)})
        if not topics:
            raise WikiError(f"saved as {path}, but not filed; run `slim-memory wiki sync`")
        return {"doc": doc, "topic": ", ".join(topics)}

    def ledger(self, owner: str = "", topic: str = "", include_done: bool = False) -> dict[str, Any]:
        rows = pages.ledger_rows(self.cfg, State.load(self.cfg.index_dir))
        rows = [r for r in rows if (include_done or not r["done"])
                and owner.strip().lower() in r["owner"].lower()
                and (not topic.strip() or r["topic"] == topic.strip())]
        return {"entries": rows}

    def themes(self) -> dict[str, Any]:
        return {"themes": actions.list_themes(self.cfg)}

    def theme(self, theme: str, topic: str, days: "int | None" = None) -> dict[str, Any]:
        self._writable()
        path: Path = actions.run_theme(self.cfg, theme, topic, days=days)
        return {"path": str(path), "text": path.read_text(encoding="utf-8")}

    def changes(self, days: float = 1) -> dict[str, Any]:
        return {"text": pages.changes_text(self.cfg, State.load(self.cfg.index_dir), int(days * 1440))}

    def done(self, entry: str, done: bool = True) -> dict[str, Any]:
        self._writable()
        return sync.set_done(self.cfg, entry, done)

    def sync(self, limit: "int | None" = None, dry_run: bool = False) -> dict[str, Any]:
        if dry_run:
            return sync.plan(self.cfg).to_dict()
        self._writable()
        return sync.sync(self.cfg, limit=limit).to_dict()

    def run(self, action: "str | None" = None, params: "dict[str, str] | None" = None,
            goal: "str | None" = None, role: "str | None" = None, days: "int | None" = None) -> dict[str, Any]:
        self._writable()
        path: Path = actions.run(self.cfg, action, params=params, goal=goal, role=role, days=days)
        return {"path": str(path), "text": path.read_text(encoding="utf-8")}


def build_server(cfg: Config, *, read_only: bool = False) -> Any:
    """An ``MCPServer`` named ``slim-wiki`` with the permitted tools registered."""
    try:
        from mcp.server.mcpserver import MCPServer
        from mcp.server.mcpserver.exceptions import ToolError
    except ImportError:
        raise WikiError('the MCP server needs: pip install "slim-llm-memory[mcp]"') from None

    tools = WikiTools(cfg, read_only=read_only)
    server = MCPServer("slim-wiki", instructions=INSTRUCTIONS, log_level="WARNING")
    one_at_a_time = threading.Lock()

    def call(fn, *args: Any, **kwargs: Any) -> dict[str, Any]:
        with one_at_a_time:
            try:
                return fn(*args, **kwargs)
            except (WikiError, KeyError, ValueError, PermissionError) as exc:
                raise ToolError(str(exc.args[0] if exc.args else exc)) from exc

    @server.tool(structured_output=True,
                 description="Find the passages most relevant to a question across the wiki, or only in the "
                             "given topics. Returns hits (doc, topic, score, text) and a numbered context block.")
    def wiki_search(question: str, k: int = 6, topics: "list[str] | None" = None) -> dict[str, Any]:
        return call(tools.search, question, k, topics)

    @server.tool(structured_output=True,
                 description="List the wiki's topics with a one-line summary and item count, newest first.")
    def wiki_topics() -> dict[str, Any]:
        return call(tools.topics)

    @server.tool(structured_output=True,
                 description="Read one topic: its page (summary, key points, open questions, sources) and its items.")
    def wiki_topic(name: str) -> dict[str, Any]:
        return call(tools.topic, name)

    @server.tool(structured_output=True,
                 description="List the configured actions: name, goal, role and the parameters each goal needs.")
    def wiki_actions() -> dict[str, Any]:
        return call(tools.actions)

    @server.tool(structured_output=True,
                 description="The ledger: action items, decisions, open questions and risks taken from the "
                             "notes, each with owner, due date, topic, source and age in days. Open entries "
                             "only unless `include_done`; narrow it with `owner` (part of a name) or `topic`.")
    def wiki_ledger(owner: str = "", topic: str = "", include_done: bool = False) -> dict[str, Any]:
        return call(tools.ledger, owner, topic, include_done)

    @server.tool(structured_output=True,
                 description="What was filed in the last `days` (fractions allowed), by topic, with the open "
                             "ledger entries that came with it. Markdown; no model is asked.")
    def wiki_changes(days: float = 1) -> dict[str, Any]:
        return call(tools.changes, days)

    @server.tool(structured_output=True,
                 description="List the themes: points of view (role, goal, headings) that can be turned on a topic.")
    def wiki_themes() -> dict[str, Any]:
        return call(tools.themes)

    if not read_only:
        @server.tool(structured_output=True,
                     description="Turn a theme on one topic, for example a meeting preparation for a business "
                                 "process manager. Works from that topic's notes and open ledger entries, writes "
                                 "a cited page under the theme's headings and returns its path and text.")
        def wiki_theme(theme: str, topic: str, days: "int | None" = None) -> dict[str, Any]:
            return call(tools.theme, theme, topic, days)

        @server.tool(structured_output=True,
                     description="Tick a ledger entry off by its id, or reopen it with done=false.")
        def wiki_done(entry: str, done: bool = True) -> dict[str, Any]:
            return call(tools.done, entry, done)

        @server.tool(structured_output=True,
                     description="Add text to the wiki. It is saved to the inbox and filed into a topic by the "
                                 "model (or into `topic` when given). Returns the item name and its topic.")
        def wiki_paste(text: str, title: str = "", source: str = "", topic: str = "") -> dict[str, Any]:
            return call(tools.paste, text, title, source, topic)

        @server.tool(structured_output=True,
                     description="Bring the wiki up to date with its sources. `dry_run` only counts what would "
                                 "be done and how many model calls it would cost.")
        def wiki_sync(limit: "int | None" = None, dry_run: bool = False) -> dict[str, Any]:
            return call(tools.sync, limit, dry_run)

        @server.tool(structured_output=True,
                     description="Run a configured action by name (with `params` for its {placeholders}), or an "
                                 "ad hoc `goal` with an optional `role`. `days` limits it to what was filed in "
                                 "that many days. Writes a cited page into the vault and returns its path and text.")
        def wiki_run(action: "str | None" = None, params: "dict[str, str] | None" = None,
                     goal: "str | None" = None, role: "str | None" = None,
                     days: "int | None" = None) -> dict[str, Any]:
            return call(tools.run, action, params, goal, role, days)

    return server
