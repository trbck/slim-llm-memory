"""Find what is new, changed or gone in the sources and the inbox. Reads only; filing happens in organize."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

from . import WikiError, notes, readers
from .config import Config
from .state import State

INBOX = "inbox"


@dataclass(frozen=True)
class Item:
    doc: str                    # stable name: "<label>/<relative path>" or "inbox/<file>"
    path: Path
    text: str                   # the body, without frontmatter
    front: dict[str, str]
    hash: str                   # of the whole file, so a frontmatter edit counts as a change
    source: str                 # absolute path, as text
    part: int = 0               # 1, 2, ... for a part of a long note; 0 for a whole note
    base: str = ""              # the note's name without the part

    @property
    def note(self) -> str:
        return self.base or self.doc


@dataclass
class Scan:
    new: list[Item] = field(default_factory=list)
    changed: list[Item] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)


def _hidden(rel: Path) -> bool:
    return any(part.startswith(".") for part in rel.parts)


def _files(cfg: Config):
    """Yield ``(doc, path)`` for every candidate file, inbox first. Also yields ``(None, source_path)`` for a
    source folder that is missing."""
    wiki = cfg.wiki_dir.resolve()
    if cfg.inbox_dir.is_dir():
        for path in sorted(cfg.inbox_dir.iterdir()):
            if path.is_file() and not path.name.startswith("."):
                yield f"{INBOX}/{path.name}", path
    for src in cfg.sources:
        if not src.path.is_dir():
            yield None, src.path
            continue
        seen: set[Path] = set()
        for pattern in src.include:
            for path in sorted(src.path.glob(pattern)):
                if path in seen or not path.is_file():
                    continue
                seen.add(path)
                rel = path.relative_to(src.path)
                if _hidden(rel) or notes.inside(wiki, path):
                    continue
                yield f"{src.label}/{rel.as_posix()}", path


def scan(cfg: Config, state: State) -> Scan:
    out = Scan()
    present: set[str] = set()
    absent_labels: set[str] = set()
    texts: dict[str, str] = {}                             # what each text was first seen as
    for doc, path in _files(cfg):
        if doc is None:
            out.skipped.append((str(path), "missing source"))
            absent_labels.update(s.label for s in cfg.sources if s.path == path)
            continue
        if doc in present:
            continue
        present.add(doc)                                   # seen on disk, readable or not: never "removed"
        try:
            front, body, mark = readers.read(path)
        except (ValueError, OSError) as exc:
            out.skipped.append((str(path), str(exc) if isinstance(exc, ValueError) else "cannot be read"))
            continue
        if not body.strip():
            out.skipped.append((str(path), "empty"))
            continue
        same = texts.setdefault(notes.text_hash(" ".join(body.split())), doc)
        if same != doc and doc not in state.items:         # the same mail forwarded twice, a note saved twice
            out.skipped.append((str(path), f"same text as {same}"))
            continue
        parts = notes.split_parts(body, cfg.split_over, cfg.split_part)
        if len(parts) == 1:
            items = [Item(doc, path, body, front, mark, str(path))]
        else:                                              # each part has its own hash: editing one refiles one
            present.discard(doc)
            head = notes.join(front, "")
            items = [Item(f"{doc}#{n}", path, part, front, notes.text_hash(head + part), str(path), n, doc)
                     for n, part in enumerate(parts, 1)]
        for item in items:
            present.add(item.doc)
            known = state.items.get(item.doc)
            if known is None:
                out.new.append(item)
            elif known.get("hash") != item.hash:
                out.changed.append(item)
    for doc in state.items:
        if doc not in present and doc.split("/", 1)[0] not in absent_labels:
            out.removed.append(doc)
    out.new.sort(key=lambda i: i.doc)
    out.changed.sort(key=lambda i: i.doc)
    out.removed.sort()
    return out


def body_of(cfg: Config, record: dict) -> str:
    """The text an item was filed with: the note's body, or the one part of it this item stands for."""
    try:
        body = readers.read(Path(record["source"]))[1]
    except ValueError:
        raise KeyError(record["source"]) from None
    part = int(record.get("part") or 0)
    if not part:
        return body
    parts = notes.split_parts(body, cfg.split_over, cfg.split_part)
    if part > len(parts):
        raise KeyError(part)
    return parts[part - 1]


def save_upload(cfg: Config, name: str, data: bytes) -> Path:
    """Put an uploaded file into the inbox under a name of its own. Only the kinds the readers know."""
    suffix = Path(name).suffix.lower()
    if suffix not in readers.UPLOADS:
        raise WikiError(f"cannot read {suffix or 'this kind of'} files; send text as one of: "
                        f"{', '.join(readers.UPLOADS)}")
    if not data:
        raise WikiError("nothing to save: the file is empty")
    stem = f"{date.today()}-{notes.slug(Path(name).stem)}"
    cfg.inbox_dir.mkdir(parents=True, exist_ok=True)
    path, n = cfg.inbox_dir / f"{stem}{suffix}", 1
    while True:
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            break
        except FileExistsError:
            n += 1
            path = cfg.inbox_dir / f"{stem}-{n}{suffix}"
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    return path


def save_paste(cfg: Config, text: str, *, title: str = "", source: str = "", topic: str = "") -> Path:
    """Put pasted text into the inbox as its own file. Never overwrites an earlier paste."""
    if not text or not text.strip():
        raise WikiError("nothing to save: the text is empty")
    title = " ".join(title.split())
    stem = f"{date.today()}-{notes.slug(title or ' '.join(text.split()[:6]))}"
    cfg.inbox_dir.mkdir(parents=True, exist_ok=True)
    path, n = cfg.inbox_dir / f"{stem}.md", 1
    while True:                                   # claim the name in one step: two pastes can arrive together
        try:
            os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644))
            break
        except FileExistsError:
            n += 1
            path = cfg.inbox_dir / f"{stem}-{n}.md"
    front = {"title": title or stem, "source": " ".join(source.split()),
             "added": datetime.now().isoformat(timespec="seconds")}
    if topic.strip():
        front["topic"] = topic.strip()
    notes.write(cfg, path, notes.join(front, text.strip()))
    return path
