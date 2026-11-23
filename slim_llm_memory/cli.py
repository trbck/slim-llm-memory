"""Code-driven indexing and retrieval evaluation; stdout is one JSON object."""
from __future__ import annotations

import argparse
import sys
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

from .evals import Case, evaluate
from . import readiness
from .libraries import library
from .topics import DEFAULT_OLLAMA


def index(lib, topic_name: str, sources: list[str], *, checkpoint_chunks: int = 4) -> dict:
    """Serialize CLI writers before any topic snapshot is loaded."""
    with (lib.path / ".source-index.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _index(lib, topic_name, sources, checkpoint_chunks=checkpoint_chunks)


def _index(lib, topic_name: str, sources: list[str], *, checkpoint_chunks: int) -> dict:
    """Index UTF-8 files under their absolute source paths; count changed/deleted docs.

    The per-topic manifest owns only CLI-indexed files. Other documents and omitted,
    still-existing sources survive incremental calls. Write the manifest last so a
    failed embedding is retried next time.
    """
    started = time.perf_counter()
    topic = lib.topic(topic_name)
    manifest = topic.path / ".source-index.json"
    previous = json.loads(manifest.read_text()) if manifest.exists() else {}
    files = set()
    for source in sources:
        path = Path(source).expanduser().resolve()
        if path.is_dir():
            files.update(p.resolve() for p in path.rglob("*")
                         if p.is_file() and p.suffix.lower() in {".md", ".txt", ".rst"}
                         and not any(part.startswith(".") for part in p.relative_to(path).parts))
        elif path.is_file():
            files.add(path)
        elif str(path) not in previous and not any(path in Path(doc).parents for doc in previous):
            raise FileNotFoundError(path)
    current = dict(previous)
    pending_docs = readiness.state(topic.path)["pending"]
    removed = 0
    for doc in previous:
        if not Path(doc).is_file():
            topic.forget(doc)
            del current[doc]
            removed += 1
    changed = 0
    for path in sorted(files):
        text = path.read_text(encoding="utf-8")
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        doc = str(path)
        if previous.get(doc) == digest and doc not in pending_docs:
            continue
        if text.strip():
            topic.add({doc: text}, checkpoint_chunks=checkpoint_chunks)
        else:
            topic.forget(doc)
        current[doc] = digest
        changed += 1
    # Atomic replacement keeps interrupted writes from corrupting future ticks.
    fd, temporary = tempfile.mkstemp(dir=topic.path, prefix=".source-index-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(current, stream, sort_keys=True)
        os.replace(temporary, manifest)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    readiness.require_ready(topic.path)
    return {"topic": topic.name, "docs": len(topic.docs()), "changed": changed,
            "removed": removed, "ms": round((time.perf_counter() - started) * 1000, 1)}


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["wiki"]:                       # the wiki has its own parser and is imported only here
        from .wiki import cli as wiki_cli
        raise SystemExit(wiki_cli.main(argv[1:]))
    parser = argparse.ArgumentParser(prog="slim-memory", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("index", "eval"):
        command = commands.add_parser(name)
        command.add_argument("--path", default=None)
        command.add_argument("--topic", required=True)
        command.add_argument("--embedder", default="ollama:nomic-embed-text")
        command.add_argument("--ollama-url", default=DEFAULT_OLLAMA)
        if name == "index":
            command.add_argument("--checkpoint-chunks", type=int, default=4,
                                 help="Persist embedding progress every N chunks (default 4)")
            command.add_argument("sources", nargs="+")
        else:
            command.add_argument("cases", type=Path)
            command.add_argument("--mode", choices=("dense", "keyword", "hybrid"), required=True)
            command.add_argument("-k", type=int, default=10)
    args = parser.parse_args(argv)
    if args.command == "eval" and args.k < 1:
        parser.error("-k must be positive")
    if args.command == "index" and args.checkpoint_chunks < 1:
        parser.error("--checkpoint-chunks must be positive")
    try:
        with library(args.path, embedder=args.embedder, ollama_url=args.ollama_url) as lib:
            if args.command == "index":
                result = index(lib, args.topic, args.sources, checkpoint_chunks=args.checkpoint_chunks)
            else:
                readiness.require_ready(lib._dir(*lib._find(args.topic)))
                cases = []
                for line in args.cases.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        record = json.loads(line)
                        cases.append(Case(record["question"], record.get("expect", record.get("doc"))))
                        if not isinstance(cases[-1].expect, str) or not cases[-1].expect:
                            parser.error("each case needs a nonempty expect or doc")
                report = evaluate(lib.topic(args.topic), cases, k=args.k, mode=args.mode)
                result = {"mode": args.mode, "n": report.n, "mrr": report.mrr,
                          "hit1": report.hit1, "hitk": report.hitk}
    except readiness.PendingIndexError as exc:
        print(json.dumps({"state": "unavailable", "error": str(exc)}))
        raise SystemExit(2) from None
    print(json.dumps(result))


if __name__ == "__main__":
    main()
