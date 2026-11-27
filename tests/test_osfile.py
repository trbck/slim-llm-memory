"""The file lock and the patient replace, on this system and through the Windows branch with a stand-in."""
import os
import subprocess
import sys
import types

import pytest

from slim_llm_memory import osfile


def test_package_imports_where_fcntl_does_not_exist():
    code = ("import sys; sys.modules['fcntl'] = None\n"
            "import slim_llm_memory.cli, slim_llm_memory.wiki.state, slim_llm_memory.wiki.cli\n"
            "from slim_llm_memory import osfile; assert osfile.fcntl is None; print('ok')")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.stdout.strip() == "ok", done.stderr[-600:]


def test_lock_is_exclusive_and_comes_free(tmp_path):
    a = os.open(tmp_path / "l", os.O_RDWR | os.O_CREAT)
    b = os.open(tmp_path / "l", os.O_RDWR | os.O_CREAT)
    try:
        assert osfile.try_lock(a) and not osfile.try_lock(b)
        osfile.unlock(a)
        assert osfile.try_lock(b)
    finally:
        os.close(a)
        os.close(b)


@pytest.fixture
def windows(monkeypatch):
    """No fcntl, and an msvcrt that locks byte ranges per file the way Windows does."""
    held: dict[tuple[str, int], int] = {}

    def locking(fd: int, mode: int, nbytes: int) -> None:
        key = (os.readlink(f"/proc/self/fd/{fd}"), os.lseek(fd, 0, os.SEEK_CUR))
        assert nbytes == 1
        if mode == 0:
            if held.get(key) == fd:
                del held[key]
        elif key in held:
            raise OSError(13, "Permission denied")
        else:
            held[key] = fd
    fake = types.SimpleNamespace(locking=locking, LK_NBLCK=2, LK_UNLCK=0)
    monkeypatch.setitem(sys.modules, "msvcrt", fake)
    monkeypatch.setattr(osfile, "fcntl", None)
    return held


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="the stand-in needs /proc")
def test_wiki_lock_through_the_windows_branch(tmp_path, windows):
    from slim_llm_memory.wiki import WikiError
    from slim_llm_memory.wiki.state import WikiLock
    with WikiLock(tmp_path, "sync"):
        assert [offset for _, offset in windows] == [osfile.FAR]      # the text at the start stays readable
        with pytest.raises(WikiError, match=rf"in use by: {os.getpid()} sync$"), WikiLock(tmp_path, "serve", wait=0.1):
            pass
    assert windows == {}
    with WikiLock(tmp_path, "move"):
        pass


def test_wiki_lock_names_its_holder(tmp_path):
    from slim_llm_memory.wiki import WikiError
    from slim_llm_memory.wiki.state import WikiLock
    with WikiLock(tmp_path, "a long command name"), \
            pytest.raises(WikiError, match=rf"in use by: {os.getpid()} a long command name$"), \
            WikiLock(tmp_path, "x", wait=0.1):
        pass
    with WikiLock(tmp_path, "x"), pytest.raises(WikiError, match=rf"in use by: {os.getpid()} x$"), \
            WikiLock(tmp_path, "y", wait=0.1):
        pass


def test_replace_waits_for_a_reader_to_let_go(tmp_path, monkeypatch):
    (tmp_path / "new").write_text("new")
    (tmp_path / "old").write_text("old")
    real, tries = os.replace, []

    def busy(src, dst):
        tries.append(1)
        if len(tries) < 4:
            raise PermissionError(13, "in use")
        return real(src, dst)
    monkeypatch.setattr(os, "replace", busy)
    osfile.replace(tmp_path / "new", tmp_path / "old")
    assert (tmp_path / "old").read_text() == "new" and len(tries) == 4


def test_replace_gives_up_in_the_end(tmp_path, monkeypatch):
    def never(src, dst):
        raise PermissionError(13, "in use")
    monkeypatch.setattr(os, "replace", never)
    monkeypatch.setattr(osfile, "PAUSES", (0.0, 0.0))
    with pytest.raises(PermissionError):
        osfile.replace(tmp_path / "a", tmp_path / "b")
