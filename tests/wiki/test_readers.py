"""Text files of any kind are filed; transcripts lose their timing lines; duplicates are left out."""
from pathlib import Path
import base64
import threading
import time

import httpx

from slim_llm_memory.wiki import config, ingest, readers, sync
from slim_llm_memory.wiki.state import State
from slim_llm_memory.wiki.web import make_server

VTT = """WEBVTT

1
00:00:01.000 --> 00:00:04.000
<v Priya>Okay, let's start.</v>

2
00:00:04.500 --> 00:00:07.000
<v Priya>Jonas goes first.</v>

3
00:00:07.500 --> 00:00:09.000
<v Jonas>The prototype runs.</v>
"""
MAIL = "From: Lena\nSubject: Paywise offer\n\nI want to offer a fixed price for twelve months."
MODEL = '{"topic": "meetings", "reason": "r"}\nLINE: L.\n## Summary\ns'


def test_vtt_becomes_speaker_turns(tmp_path):
    (tmp_path / "call.vtt").write_text(VTT)
    front, body, _ = readers.read(tmp_path / "call.vtt")
    assert body == "Priya: Okay, let's start. Jonas goes first.\n\nJonas: The prototype runs."
    assert front["kind"] == "transcript"


def test_inbox_text_files_are_filed_and_duplicates_skipped(vault, fake_llm):
    cfg = config.load(vault)
    cfg.ensure_dirs()
    fake_llm.default = MODEL
    (cfg.inbox_dir / "call.vtt").write_text(VTT)
    (cfg.inbox_dir / "mail.txt").write_text(MAIL)
    (cfg.inbox_dir / "mail-again.txt").write_text(MAIL + "\n")
    (cfg.inbox_dir / "scan.pdf").write_bytes(b"%PDF-1.4 \xff\xfe")
    report = sync.sync(cfg)
    assert report.filed == 2
    reasons = {Path(p).name: why for p, why in report.skipped}
    assert reasons == {"mail.txt": "same text as inbox/mail-again.txt", "scan.pdf": "not text"}
    assert set(State.load(cfg.index_dir).items) == {"inbox/call.vtt", "inbox/mail-again.txt"}
    assert sync.sync(cfg).filed == 0


def test_upload_route_saves_reads_and_refuses(vault, fake_llm):
    cfg = config.load(vault)
    fake_llm.default = MODEL
    server = make_server(cfg, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = "http://%s:%d" % server.server_address[:2]
    try:
        send = lambda name, data: httpx.post(f"{url}/api/upload",          # noqa: E731
                                             json={"name": name, "data": base64.b64encode(data).decode()})
        key = send("Weekly Call.vtt", VTT.encode()).json()["doc"]
        assert key.startswith("inbox/") and key.endswith("-weekly-call.vtt")
        for _ in range(400):
            row = next(r for r in httpx.get(f"{url}/api/recent").json() if r["key"] == key)
            if row["status"] != "saved":
                break
            time.sleep(0.05)
        assert row["status"] == "filed" and row["title"] == "Weekly Call.vtt"
        page = httpx.get(f"{url}/api/page", params={"path": f"_wiki/{key}"}).json()
        assert page["text"].startswith("Priya: Okay")
        for name in ("virus.exe", "mail.eml", "mail.msg", "notes.docx"):
            refused = send(name, b"x")
            assert refused.status_code == 400 and ".txt" in refused.json()["error"]
        assert send("empty.md", b"").status_code == 400
        assert httpx.post(f"{url}/api/upload", json={"name": "a.md", "data": "@@"}).status_code == 400
        assert send("../../x.md", b"hello").json()["doc"].startswith("inbox/")
        assert not (vault.parent / "x.md").exists()
        assert 'id: "add-files"' in httpx.get(url).text
    finally:
        server.shutdown()
        server.stop_worker()
        server.server_close()
    assert ingest.save_upload(cfg, "a.txt", b"one").name != ingest.save_upload(cfg, "a.txt", b"two").name
