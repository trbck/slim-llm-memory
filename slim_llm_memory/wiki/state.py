"""What the wiki remembers between runs (``state.json``) and the lock that keeps two runs apart."""
from __future__ import annotations

import fcntl
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from . import WikiError

STATE_NAME = "state.json"
LOCK_NAME = "wiki.lock"


class State:
    """``items``: doc → hash, topic, pinned, reason, summary, summary_hash, source, filed.
    ``topics``: name → line (one-sentence summary), page_hash, updated.
    ``done``: ledger entry id → the day it was ticked off."""

    def __init__(self, index_dir: Path) -> None:
        self.index_dir = Path(index_dir)
        self.items: dict[str, dict[str, Any]] = {}
        self.topics: dict[str, dict[str, Any]] = {}
        self.last_sync: "str | None" = None
        self.done: dict[str, str] = {}

    @classmethod
    def load(cls, index_dir: Path) -> "State":
        state = cls(index_dir)
        try:
            raw = json.loads((state.index_dir / STATE_NAME).read_text(encoding="utf-8"))
            state.items = dict(raw.get("items") or {})
            state.topics = dict(raw.get("topics") or {})
            state.last_sync = raw.get("last_sync")
            state.done = dict(raw.get("done") or {})
        except (OSError, ValueError, AttributeError):
            pass                                        # missing or damaged: the index is a cache, start empty
        return state

    def save(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.index_dir, prefix=".state-")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"items": self.items, "topics": self.topics, "last_sync": self.last_sync,
                       "done": self.done}, f, indent=1)
        os.replace(tmp, self.index_dir / STATE_NAME)

    def docs_in(self, topic: str) -> list[str]:
        return sorted(doc for doc, item in self.items.items() if item.get("topic") == topic)


class WikiLock:
    """One writer at a time per vault. The lock file names its holder so a waiting command can say who it is."""

    def __init__(self, index_dir: Path, command: str, wait: float = 60.0) -> None:
        self.path = Path(index_dir) / LOCK_NAME
        self.command = command
        self.wait = wait
        self._fd: "int | None" = None

    def __enter__(self) -> "WikiLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        deadline = time.monotonic() + self.wait
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    holder = os.pread(fd, 200, 0).decode("utf-8", "replace").strip() or "another process"
                    os.close(fd)
                    raise WikiError(f"index is in use by: {holder}") from None
                time.sleep(min(0.5, max(0.05, self.wait / 4)))
        os.ftruncate(fd, 0)
        os.pwrite(fd, f"{os.getpid()} {self.command}".encode(), 0)
        self._fd = fd
        return self

    def __exit__(self, *exc: object) -> None:
        if self._fd is not None:
            os.ftruncate(self._fd, 0)
            fcntl.flock(self._fd, fcntl.LOCK_UN)
            os.close(self._fd)
            self._fd = None
