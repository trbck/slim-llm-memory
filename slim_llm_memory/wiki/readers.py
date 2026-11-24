"""Turn the files people actually get into plain text: notes, transcripts, mails. Standard library only.

``read(path)`` returns ``(frontmatter, body, fingerprint)``. A file it cannot make text of raises
``ValueError``, and the scan lists it as skipped.
"""
from __future__ import annotations

import hashlib
import re
import zipfile
from email import policy
from email.parser import BytesParser
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree

from . import notes

UPLOADS = (".md", ".txt", ".vtt", ".eml", ".docx")
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
CUE = re.compile(r"^\d\d:\d\d(:\d\d)?[.,]\d{3}\s+-->")
VOICE = re.compile(r"^<v\s+([^>]+)>(.*?)(</v>)?$", re.S)
REPLY = re.compile(r"^(-{2,}\s*(Original Message|Ursprüngliche Nachricht|Forwarded message).*"
                   r"|On .{5,120} wrote:|Am .{5,120} schrieb .*:|_{10,}"
                   r"|(From|Von|De|Da):\s.+)$", re.I)


def _vtt(text: str) -> str:
    """Speaker turns from a WebVTT transcript: no cue numbers, no timestamps, one paragraph per turn."""
    turns: list[list[str]] = []
    for block in re.split(r"\n\s*\n", text.replace("\r", "")):
        lines = [line.strip() for line in block.split("\n") if line.strip()]
        if not lines or lines[0].startswith(("WEBVTT", "NOTE", "STYLE")):
            continue
        said = " ".join(line for line in lines if not CUE.match(line) and "-->" not in line
                        and not re.fullmatch(r"[\w-]{1,40}(/\d+-\d+)?", line)).strip()
        if not said:
            continue
        match = VOICE.match(said)
        speaker, words = (match.group(1).strip(), match.group(2)) if match else ("", said)
        words = re.sub(r"<[^>]+>", "", words).strip()
        if turns and turns[-1][0] == speaker:
            turns[-1][1] += " " + words
        else:
            turns.append([speaker, words])
    return "\n\n".join(f"{speaker}: {words}" if speaker else words for speaker, words in turns)


def _docx(path: Path) -> str:
    try:
        with zipfile.ZipFile(path) as archive:
            root = ElementTree.fromstring(archive.read("word/document.xml"))
    except (zipfile.BadZipFile, KeyError, ElementTree.ParseError) as exc:
        raise ValueError(f"not a Word document: {exc}") from None
    paragraphs = []
    for paragraph in root.iter(f"{W}p"):
        text = "".join(node.text or "" if node.tag == f"{W}t" else "\n" if node.tag == f"{W}br" else ""
                       for node in paragraph.iter())
        if text.strip():
            paragraphs.append(text.strip())
    return "\n\n".join(paragraphs)


class _Text(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.out: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "head"):
            self.skip += 1
        elif tag in ("br", "p", "div", "tr", "li", "blockquote"):
            self.out.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "head"):
            self.skip = max(0, self.skip - 1)
        elif tag in ("p", "div", "tr"):
            self.out.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.out.append(data)


def clean_mail(text: str) -> str:
    """Only what this mail adds: the quoted earlier mails below it and the signature are cut off."""
    kept = []
    for line in text.replace("\r", "").split("\n"):
        if line.rstrip() == "--" or (kept and REPLY.match(line.strip())):
            break
        if line.lstrip().startswith(">"):
            continue
        kept.append(line.rstrip())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()


def _eml(path: Path) -> tuple[dict[str, str], str]:
    message = BytesParser(policy=policy.default).parsebytes(path.read_bytes())
    part = message.get_body(preferencelist=("plain", "html"))
    text = part.get_content() if part is not None else ""
    if part is not None and part.get_content_type() == "text/html":
        parser = _Text()
        parser.feed(text)
        text = "".join(parser.out)
    head = {key: " ".join(str(message.get(key, "")).split()) for key in ("subject", "from", "to", "date")}
    front = {"title": head["subject"] or path.stem, "kind": "mail"}
    lines = [f"{key.capitalize()}: {value}" for key, value in head.items() if value]
    return front, "\n".join(lines) + "\n\n" + clean_mail(text)


def read(path: Path) -> tuple[dict[str, str], str, str]:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".docx":
        return {"title": path.stem, "kind": "document"}, _docx(path), hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    if suffix == ".eml":
        front, body = _eml(path)
        return front, body, hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    try:
        raw = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise ValueError("not text") from None
    if suffix == ".vtt":
        return {"title": path.stem, "kind": "transcript"}, _vtt(raw), notes.text_hash(raw)
    front, body = notes.split(raw)
    return front, body, notes.text_hash(raw)
