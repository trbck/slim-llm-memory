"""Small text helpers: flat frontmatter, names that are safe as files, and writes that stay inside the wiki."""
from __future__ import annotations

import hashlib
import os
import re
import tempfile
from pathlib import Path

from . import WikiError

FENCE = "---"
TOPIC_PART_MAX = 40


def split(text: str) -> tuple[dict[str, str], str]:
    """``(frontmatter, body)``. Frontmatter is ``key: value`` lines between two ``---`` lines at the top."""
    lines = text.split("\n")
    if not lines or lines[0].strip() != FENCE:
        return {}, text
    for end in range(1, len(lines)):
        if lines[end].strip() == FENCE:
            front = {}
            for line in lines[1:end]:
                key, sep, value = line.partition(":")
                if sep and key.strip():
                    front[key.strip()] = value.strip()
            return front, "\n".join(lines[end + 1:])
    return {}, text


def join(front: dict[str, str], body: str) -> str:
    if not front:
        return body
    head = "\n".join(f"{k}: {' '.join(str(v).split())}" for k, v in front.items())
    return f"{FENCE}\n{head}\n{FENCE}\n{body}"


def slug(text: str, max_len: int = 60) -> str:
    out = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:max_len].strip("-")
    return out or "untitled"


def clean_topic(name: str) -> str:
    """A model- or user-given topic name made safe: at most ``group/topic``, lowercase, no path tricks."""
    parts = []
    for raw in str(name).strip().split("/"):
        part = re.sub(r"-{2,}", "-", re.sub(r"[^a-z0-9_-]", "", raw.strip().lower().replace(" ", "-")))
        part = part.strip("-_")[:TOPIC_PART_MAX].strip("-_")       # "--" is the group separator in file names
        if part:
            parts.append(part)
    return "/".join(parts[:2])


def topic_file(name: str) -> str:
    """The file stem and the library topic name for a wiki topic."""
    return name.replace("/", "--")


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def inside(root: Path, path: Path) -> bool:
    try:
        return Path(path).resolve().is_relative_to(Path(root).resolve())
    except OSError:
        return False


def write(cfg, path: Path, text: str) -> None:
    """Write ``text`` to ``path`` in one step. Refuses any path that does not end up inside the wiki folder."""
    path = Path(path)
    if not inside(cfg.wiki_dir, path) or Path(path).resolve() == cfg.wiki_dir.resolve():
        raise WikiError(f"refusing to write outside {cfg.wiki_dir}: {path}")
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=path.suffix)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
