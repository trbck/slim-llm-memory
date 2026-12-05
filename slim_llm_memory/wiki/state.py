"""What the wiki remembers between runs (``state.json``) and the lock that keeps two runs apart."""
from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from .. import osfile
from . import WikiError

STATE_NAME = "state.json"
LOCK_NAME = "wiki.lock"
HOLDER = 200                                               # bytes kept for the holder's name


class State:
    """``items``: doc → hash, topic, pinned, reason, summary, summary_hash, source, filed.
    ``topics``: name → line (one-sentence summary), page_hash, updated.
    ``done``: ledger entry id → the day it was ticked off.
    ``reopened``: ledger entry id → the day the user reopened an entry a later note had settled."""

    def __init__(self, index_dir: Path) -> None:
        self.index_dir = Path(index_dir)
        self.items: dict[str, dict[str, Any]] = {}
        self.topics: dict[str, dict[str, Any]] = {}
        self.last_sync: "str | None" = None
        self.done: dict[str, str] = {}
        self.reopened: dict[str, str] = {}

    @classmethod
    def load(cls, index_dir: Path) -> "State":
        state = cls(index_dir)
        path = state.index_dir / STATE_NAME
        for pause in (0.02, 0.05, 0.1, 0.2, None):         # Windows refuses a read while the file is replaced
            try:
                text = path.read_text(encoding="utf-8")
                break
            except FileNotFoundError:
                return state
            except OSError as exc:
                if pause is None:                          # starting empty here would file every note again
                    raise WikiError(f"cannot read {path}: {exc}") from None
                time.sleep(pause)
        try:
            raw = json.loads(text)
            state.items = dict(raw.get("items") or {})
            state.topics = dict(raw.get("topics") or {})
            state.last_sync = raw.get("last_sync")
            state.done = dict(raw.get("done") or {})
            state.reopened = dict(raw.get("reopened") or {})
        except (ValueError, AttributeError):
            pass                                        # damaged: the index is a cache, start empty
        return state

    def save(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.index_dir, prefix=".state-")
        with os.fdopen(fd, "w", encoding="utf-8") as f:   # no indent: sync saves after every note, and an
            f.write(json.dumps({"items": self.items, "topics": self.topics,   # indented dump is ten times slower
                                "last_sync": self.last_sync, "done": self.done, "reopened": self.reopened}))
        osfile.replace(tmp, self.index_dir / STATE_NAME)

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
        while not osfile.try_lock(fd):
            if time.monotonic() >= deadline:
                os.lseek(fd, 0, os.SEEK_SET)
                holder = os.read(fd, HOLDER).decode("utf-8", "replace").strip() or "another process"
                os.close(fd)
                raise WikiError(f"index is in use by: {holder}")
            time.sleep(min(0.5, max(0.05, self.wait / 4)))
        self._fd = fd
        self._name(f"{os.getpid()} {self.command}")
        return self

    def _name(self, holder: str) -> None:
        """The holder's name in a field of fixed width, so a new name always covers the old one."""
        assert self._fd is not None
        os.lseek(self._fd, 0, os.SEEK_SET)
        os.write(self._fd, holder.encode("utf-8")[:HOLDER].ljust(HOLDER))

    def __exit__(self, *exc: object) -> None:
        if self._fd is not None:
            self._name("")
            osfile.unlock(self._fd)
            os.close(self._fd)
            self._fd = None
