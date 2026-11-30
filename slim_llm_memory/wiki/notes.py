"""Small text helpers: flat frontmatter, names that are safe as files, and writes that stay inside the wiki."""
from __future__ import annotations

import hashlib
import os
import re
import tempfile
from pathlib import Path

from .. import osfile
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


RESERVED = frozenset(["con", "prn", "aux", "nul", *(f"com{n}" for n in range(1, 10)), *(f"lpt{n}" for n in range(1, 10))])


def clean_topic(name: str) -> str:
    """A model- or user-given topic name made safe: at most ``group/topic``, lowercase, no path tricks."""
    parts = []
    for raw in str(name).strip().split("/"):
        part = re.sub(r"-{2,}", "-", re.sub(r"[^a-z0-9_-]", "", raw.strip().lower().replace(" ", "-")))
        part = part.strip("-_")[:TOPIC_PART_MAX].strip("-_")       # "--" is the group separator in file names
        if part in RESERVED:                                       # Windows cannot hold a file named con.md
            part += "-topic"
        if part:
            parts.append(part)
    return "/".join(parts[:2])


def topic_file(name: str) -> str:
    """The file stem and the library topic name for a wiki topic."""
    return name.replace("/", "--")


def split_parts(text: str, over: int, size: int) -> list[str]:
    """A text of more than ``over`` words cut into parts of about ``size`` words, at headings and blank
    lines where it has them. A shorter text, or ``over <= 0``, comes back whole."""
    if over <= 0 or size <= 0 or len(text.split()) <= over:
        return [text]
    blocks: list[str] = []
    for block in re.split(r"\n\s*\n", text.strip()):
        if len(block.split()) <= size:
            blocks.append(block)
            continue
        lines = block.split("\n")                           # one huge paragraph: fall back to lines, then to words
        if len(lines) == 1:
            words = block.split()
            lines = [" ".join(words[i:i + size]) for i in range(0, len(words), size)]
        held, count = [], 0
        for line in lines:
            n = len(line.split())
            if held and count + n > size:
                blocks.append("\n".join(held))
                held, count = [], 0
            held.append(line)
            count += n
        if held:
            blocks.append("\n".join(held))
    parts: list[str] = []
    held, count = [], 0
    for block in blocks:
        n = len(block.split())
        heading = block.lstrip().startswith("#")
        if held and (count + n > size or (heading and count >= size // 3)):
            parts.append("\n\n".join(held))
            held, count = [], 0
        held.append(block)
        count += n
    if held:
        parts.append("\n\n".join(held))
    if len(parts) > 1 and len(parts[-1].split()) < size // 4:   # no stub at the end
        parts[-2:] = ["\n\n".join(parts[-2:])]
    return parts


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
        osfile.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
