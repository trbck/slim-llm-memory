"""Find what is new, changed or gone in the sources and the inbox. Reads only; filing happens in organize."""
from __future__ import annotations

import os
import time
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
    folders: dict[Path, bool] = {}                         # folder → does it really lie inside the wiki

    def generated(path: Path) -> bool:
        """A wiki page, also when reached through a link. Resolved once per folder, not once per file."""
        if path.is_symlink():
            return notes.inside(wiki, path)
        if path.parent not in folders:
            folders[path.parent] = notes.inside(wiki, path.parent)
        return folders[path.parent]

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
                if _hidden(rel) or generated(path):
                    continue
                yield f"{src.label}/{rel.as_posix()}", path


@dataclass(frozen=True)
class _Seen:
    """What the scan needs from a file to tell whether its items are known: no text, only marks."""
    front: dict[str, str]
    empty: bool
    same: str                   # hash of the text without its spacing: two files with one text
    marks: tuple[str, ...]      # one hash for a whole note, or one per part of a long note
    whole: bool


FRESH_NS = 2_000_000_000        # a file written this recently can change again without a new time or size
_seen: dict[str, tuple[tuple, _Seen]] = {}


def _look(cfg: Config, path: Path, *, text: bool = False) -> tuple[_Seen, list[str] | None]:
    """A file's marks, read from disk only when the file changed since the last look or ``text`` is wanted.
    Returns the marks and, when the file was read, the text of each item."""
    st = path.stat()
    stamp = (st.st_mtime_ns, st.st_size, st.st_ino, cfg.split_over, cfg.split_part)
    known = _seen.get(str(path))
    if known is not None and known[0] == stamp and not text:
        return known[1], None
    front, body, mark = readers.read(path)
    if not body.strip():
        seen, texts = _Seen(front, True, "", (), True), []
    else:
        same = notes.text_hash(" ".join(body.split()))
        texts = notes.split_parts(body, cfg.split_over, cfg.split_part)
        if len(texts) == 1:
            seen, texts = _Seen(front, False, same, (mark,), True), [body]
        else:                                              # each part has its own hash: editing one refiles one
            head = notes.join(front, "")
            seen = _Seen(front, False, same, tuple(notes.text_hash(head + part) for part in texts), False)
    if time.time_ns() - st.st_mtime_ns > FRESH_NS:
        _seen[str(path)] = (stamp, seen)
    else:
        _seen.pop(str(path), None)
    return seen, texts


def _names(doc: str, seen: _Seen) -> list[str]:
    return [doc] if seen.whole else [f"{doc}#{n}" for n in range(1, len(seen.marks) + 1)]


def scan(cfg: Config, state: State, *, text: bool | set[str] = True) -> Scan:
    """Unchanged files are told by their time and size and are not read again, so a scan of a vault where
    nothing happened costs one ``stat`` per file. ``text=False`` is for counting: new and changed items
    then come without their text, and a file that waits to be filed is not read again either. A set of
    item or note names gives the text of those only."""
    out = Scan()
    present: set[str] = set()
    absent_labels: set[str] = set()
    first: dict[str, str] = {}                             # what each text was first seen as
    for doc, path in _files(cfg):
        if doc is None:
            out.skipped.append((str(path), "missing source"))
            absent_labels.update(s.label for s in cfg.sources if s.path == path)
            continue
        if doc in present:
            continue
        present.add(doc)                                   # seen on disk, readable or not: never "removed"
        try:
            seen, texts = _look(cfg, path)
            names = _names(doc, seen)
            duplicate = not seen.empty and first.get(seen.same, doc) != doc and doc not in state.items
            wanted = text if isinstance(text, bool) else doc in text or any(name in text for name in names)
            if wanted and texts is None and not seen.empty and not duplicate and any(
                    state.items.get(d, {}).get("hash") != m for d, m in zip(names, seen.marks)):
                seen, texts = _look(cfg, path, text=True)  # something to file: now the text is needed
                names = _names(doc, seen)
        except (ValueError, OSError) as exc:
            out.skipped.append((str(path), str(exc) if isinstance(exc, ValueError) else "cannot be read"))
            continue
        if seen.empty:
            out.skipped.append((str(path), "empty"))
            continue
        same = first.setdefault(seen.same, doc)
        if same != doc and doc not in state.items:         # the same mail forwarded twice, a note saved twice
            out.skipped.append((str(path), f"same text as {same}"))
            continue
        if not seen.whole:
            present.discard(doc)
        for n, (name, mark) in enumerate(zip(names, seen.marks)):
            present.add(name)
            known = state.items.get(name)
            if known is not None and known.get("hash") == mark:
                continue
            body = texts[n] if texts is not None else ""
            item = (Item(name, path, body, seen.front, mark, str(path)) if seen.whole
                    else Item(name, path, body, seen.front, mark, str(path), n + 1, doc))
            (out.new if known is None else out.changed).append(item)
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
