"""Turn a text file into the text that is filed: notes as they are, transcripts without their timing lines.

``read(path)`` returns ``(frontmatter, body, fingerprint)``. A file that is not text raises
``ValueError``, and the scan lists it as skipped. Mails and chats come in as pasted or saved text.
"""
from __future__ import annotations

import re
from pathlib import Path

from . import notes

UPLOADS = (".md", ".txt", ".vtt")
CUE = re.compile(r"^\d\d:\d\d(:\d\d)?[.,]\d{3}\s+-->")
VOICE = re.compile(r"^<v\s+([^>]+)>(.*?)(</v>)?$", re.S)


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


def read(path: Path) -> tuple[dict[str, str], str, str]:
    path = Path(path)
    try:
        raw = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise ValueError("not text") from None
    if path.suffix.lower() == ".vtt":
        return {"title": path.stem, "kind": "transcript"}, _vtt(raw), notes.text_hash(raw)
    front, body = notes.split(raw)
    return front, body, notes.text_hash(raw)
