"""The file operations that differ between POSIX and Windows: an exclusive lock, replacing a file, syncing a folder.

POSIX locks the whole file with ``flock``. Windows locks a byte range, and nobody else may read a locked
byte, so the lock sits on one byte far past anything the file holds and its text stays readable.
"""
from __future__ import annotations

import os
import time

try:
    import fcntl
except ImportError:                                        # Windows
    fcntl = None  # type: ignore[assignment]

FAR = 1 << 30
PAUSES = (0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8)


def try_lock(fd: int) -> bool:
    """Take the exclusive lock on an open file without waiting. False when someone else holds it."""
    try:
        if fcntl is not None:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        else:
            import msvcrt
            os.lseek(fd, FAR, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    except OSError:
        return False
    return True


def lock(fd: int, pause: float = 0.05) -> None:
    """Take the exclusive lock, waiting for as long as it takes."""
    while not try_lock(fd):
        time.sleep(pause)


def unlock(fd: int) -> None:
    try:
        if fcntl is not None:
            fcntl.flock(fd, fcntl.LOCK_UN)
        else:
            import msvcrt
            os.lseek(fd, FAR, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    except OSError:
        pass


def sync_dir(path: str | os.PathLike[str]) -> None:
    """Make a rename inside ``path`` durable. Windows cannot open a folder to sync it; nothing is done there."""
    if os.name == "nt":
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
    """``os.replace`` that waits a moment on Windows, where a file cannot be replaced in the instant
    another thread or process has it open to read."""
    for pause in PAUSES:
        try:
            return os.replace(src, dst)
        except PermissionError:
            time.sleep(pause)
    os.replace(src, dst)
