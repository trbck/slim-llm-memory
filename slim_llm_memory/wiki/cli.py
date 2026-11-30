"""``slim-memory wiki <command>``. Each command imports what it needs when it runs."""
from __future__ import annotations

import argparse
import json
import sys

from . import WikiError, config


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="slim-memory wiki", description="An LLM-kept Markdown wiki in a vault.")
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name: str, help_: str) -> argparse.ArgumentParser:
        command = commands.add_parser(name, help=help_)
        command.add_argument("--vault", default=".", help="vault folder (default: current directory)")
        return command

    add("init", "write wiki.toml and create the wiki folders")
    add("status", "counts: topics, items, pending, last sync")
    command = add("sync", "file new material, summarise, rewrite the pages that changed")
    command.add_argument("--dry-run", action="store_true", help="only count what would be done and the model calls")
    command.add_argument("--limit", type=int, default=None, help="file at most N new items in this run")
    command = add("run", "run an action and write its page; extra --name value pairs fill {name} in the goal")
    command.add_argument("action", nargs="?", default=None)
    command.add_argument("--goal", default=None, help="an ad hoc goal instead of a configured action")
    command.add_argument("--role", default=None)
    command.add_argument("--scope", action="append", default=[], help="topic glob; repeat for more")
    command.add_argument("--model", default=None)
    command.add_argument("--days", type=int, default=None, help="only what was filed in the last N days")
    command = add("theme", "turn a theme on a topic and write the page; without names, list the themes")
    command.add_argument("theme", nargs="?", default=None)
    command.add_argument("topic", nargs="?", default=None)
    command.add_argument("--days", type=int, default=None, help="only what was filed in the last N days")
    command.add_argument("--model", default=None, help="a connector for this run")
    command = add("new", "what was filed lately, by topic, with the ledger entries that came with it")
    command.add_argument("--days", type=float, default=1.0)
    command = add("serve", "local page for pasting, reading topics and running actions")
    command.add_argument("--port", type=int, default=8765)
    command = add("mcp", "serve the wiki as MCP tools over stdio")
    command.add_argument("--read-only", action="store_true", help="search and read only; no paste, sync or run")
    command = add("move", "put one item into a topic and pin it there")
    command.add_argument("doc")
    command.add_argument("topic")
    command = add("ledger", "action items, decisions, open questions and risks taken from the notes, as JSON")
    command.add_argument("--all", action="store_true", help="include entries that are ticked off")
    command.add_argument("--owner", default="", help="only entries whose owner holds this text")
    command.add_argument("--topic", default="", help="only entries of this topic")
    command.add_argument("--overdue", action="store_true", help="only action items past their due date")
    command = add("done", "tick a ledger entry off by its id")
    command.add_argument("id")
    command.add_argument("--undo", action="store_true", help="reopen the entry")
    command = add("rename", "rename a topic; merges when the new name exists")
    command.add_argument("old")
    command.add_argument("new")
    return parser


def _run(args: argparse.Namespace, extra: list[str]) -> int:
    if args.command == "init":
        print(config.init(args.vault))
        return 0
    cfg = config.load(args.vault)
    from . import sync
    if args.command == "status":
        print(json.dumps(sync.status(cfg)))
        return 0
    if args.command == "sync":
        report = sync.plan(cfg) if args.dry_run else sync.sync(cfg, limit=args.limit)
        print(json.dumps(report.to_dict()))
        return 0
    if args.command == "run":
        from . import actions
        params, rest = {}, list(extra)
        while rest:
            key = rest.pop(0)
            if not key.startswith("--") or not rest:
                raise WikiError(f"cannot read {key!r}; action parameters are given as --name value")
            params[key[2:].replace("-", "_")] = rest.pop(0)
        print(actions.run(cfg, args.action, params=params, goal=args.goal, role=args.role,
                          scope=tuple(args.scope), model=args.model, days=args.days))
        return 0
    if args.command == "serve":
        from . import web
        try:
            web.serve(cfg, args.port)
        except OSError as exc:
            raise WikiError(f"cannot listen on port {args.port}: {exc}") from None
        return 0
    if args.command == "mcp":
        from . import mcp as wiki_mcp
        wiki_mcp.build_server(cfg, read_only=args.read_only).run("stdio")
        return 0
    if args.command == "theme":
        from . import actions
        if not args.theme or not args.topic:
            print(json.dumps(actions.list_themes(cfg), indent=1))
            return 0
        print(actions.run_theme(cfg, args.theme, args.topic, days=args.days, model=args.model))
        return 0
    if args.command == "new":
        from . import pages
        from .state import State
        print(pages.changes_text(cfg, State.load(cfg.index_dir), int(args.days * 1440)))
        return 0
    if args.command == "ledger":
        from . import pages
        from .state import State
        rows = pages.ledger_rows(cfg, State.load(cfg.index_dir))
        print(json.dumps([r for r in rows if (args.all or not r["done"])
                          and args.owner.lower() in r["owner"].lower()
                          and (not args.topic or r["topic"] == args.topic)
                          and (not args.overdue or r["overdue"])], indent=1))
        return 0
    if args.command == "done":
        print(json.dumps(sync.set_done(cfg, args.id, not args.undo)))
        return 0
    if args.command == "move":
        print(json.dumps({"doc": args.doc, "topic": sync.move(cfg, args.doc, args.topic)}))
        return 0
    if args.command == "rename":
        print(json.dumps({"old": args.old, "new": args.new, "moved": sync.rename(cfg, args.old, args.new)}))
        return 0
    raise WikiError(f"unknown command {args.command!r}")


def main(argv: list[str]) -> int:
    args, extra = _parser().parse_known_args(argv)
    from ..embed import EmbedderError
    from ..store import StoreError
    try:
        if extra and args.command != "run":       # before anything runs: a mistyped --dry-run must not sync
            raise WikiError(f"unknown arguments: {' '.join(extra)}")
        return _run(args, extra)
    except (EmbedderError, StoreError, OSError, UnicodeError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    except WikiError as exc:
        print(str(exc), file=sys.stderr)
        from .llms import LLMError
        return 1 if isinstance(exc, LLMError) else 2
