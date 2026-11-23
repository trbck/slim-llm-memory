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
    return parser


def _run(args: argparse.Namespace, extra: list[str]) -> int:
    if args.command == "init":
        print(config.init(args.vault))
        return 0
    cfg = config.load(args.vault)
    if args.command == "status":
        print(json.dumps({"vault": str(cfg.vault)}))
        return 0
    raise WikiError(f"unknown command {args.command!r}")


def main(argv: list[str]) -> int:
    args, extra = _parser().parse_known_args(argv)
    try:
        return _run(args, extra)
    except WikiError as exc:
        print(str(exc), file=sys.stderr)
        return 1 if type(exc).__name__ == "LLMError" else 2
