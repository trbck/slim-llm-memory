"""Visibility guard for checkpointed documents; physical batches remain resumable."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import uuid

STATE_FILE = ".checkpoint-state.json"
_UNSET = object()


class PendingIndexError(ValueError):
    """Memory cannot currently supply complete cited passages; not a zero-hit result."""


def state(path: Path) -> dict:
    try:
        value = json.loads((Path(path) / STATE_FILE).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"epoch": None, "pending": {}}
    except (OSError, ValueError) as exc:
        raise PendingIndexError("Memory unavailable: checkpoint readiness unreadable; retry indexing or use Grep on original sources.") from exc
    if (not isinstance(value, dict) or not isinstance(value.get("epoch"), str)
            or not isinstance(value.get("pending"), dict)
            or any(not isinstance(doc, str) or not isinstance(digest, str) for doc, digest in value["pending"].items())):
        raise PendingIndexError("Memory unavailable: checkpoint readiness invalid; retry indexing or use Grep on original sources.")
    return value


def require_ready(path: Path, expected=_UNSET):
    current = state(path)
    if current["pending"]:
        raise PendingIndexError(f"Memory unavailable: pending checkpoint update in topic {Path(path).name!r}; retry the source index to completion or use Grep on original sources.")
    if expected is not _UNSET and current["epoch"] != expected:
        raise PendingIndexError("Memory unavailable: index changed during retrieval; retry the query or use Grep on original sources.")
    return current["epoch"]


def _save(path: Path, pending: dict) -> None:
    path = Path(path)
    fd, temporary = tempfile.mkstemp(dir=path, prefix=".checkpoint-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump({"epoch": uuid.uuid4().hex, "pending": pending}, stream, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path / STATE_FILE)
        directory = os.open(path, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def begin(path: Path, docs: dict[str, str]) -> None:
    if docs:
        _save(path, {**state(path)["pending"], **docs})


def finish(path: Path, docs) -> None:
    pending = state(path)["pending"]
    completed = set(docs) & pending.keys()
    if completed:
        _save(path, {doc: digest for doc, digest in pending.items() if doc not in completed})
