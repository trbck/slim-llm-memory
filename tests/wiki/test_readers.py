"""Transcripts, mails and Word files become text; quoted replies and duplicates are left out."""
import base64
import io
import threading
import time
import zipfile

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
EML = (b"From: Lena <lena@example.com>\r\nTo: team@example.com\r\nSubject: Paywise offer\r\n"
       b"Date: Mon, 23 Nov 2026 09:00:00 +0000\r\nContent-Type: text/plain; charset=utf-8\r\n\r\n"
       b"I want to offer a fixed price for twelve months.\r\n\r\n> earlier line\r\n"
       b"On Fri, 20 Nov 2026 at 10:00, Priya <p@example.com> wrote:\r\n> Can we import their catalogue?\r\n"
       b"-- \r\nLena\r\n")
MODEL = '{"topic": "meetings", "reason": "r"}\nLINE: L.\n## Summary\ns'


def docx(*paragraphs: str) -> bytes:
    body = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    xml = ('<?xml version="1.0"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
           f"<w:body>{body}</w:body></w:document>")
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        archive.writestr("word/document.xml", xml)
    return out.getvalue()


def test_vtt_becomes_speaker_turns(tmp_path):
    (tmp_path / "call.vtt").write_text(VTT)
    front, body, _ = readers.read(tmp_path / "call.vtt")
    assert body == "Priya: Okay, let's start. Jonas goes first.\n\nJonas: The prototype runs."
    assert front["kind"] == "transcript"


def test_mail_keeps_only_what_it_adds(tmp_path):
    (tmp_path / "m.eml").write_bytes(EML)
    front, body, _ = readers.read(tmp_path / "m.eml")
    assert front["title"] == "Paywise offer"
    assert "Subject: Paywise offer" in body and "From: Lena" in body
    assert body.endswith("I want to offer a fixed price for twelve months.")
    assert readers.clean_mail("New text\n\n-----Original Message-----\nFrom: x\nold") == "New text"
    assert readers.clean_mail("Reply\n\nVon: Ana\nGesendet: Montag\nalt") == "Reply"


def test_html_mail_and_docx(tmp_path):
    html = (b"From: a@example.com\r\nSubject: S\r\nContent-Type: text/html; charset=utf-8\r\n\r\n"
            b"<html><head><style>p{}</style></head><body><p>First</p><p>Second</p></body></html>")
    (tmp_path / "h.eml").write_bytes(html)
    assert readers.read(tmp_path / "h.eml")[1].split("\n\n", 1)[1].split() == ["First", "Second"]
    (tmp_path / "t.docx").write_bytes(docx("Priya 0:00", "Let us start."))
    assert readers.read(tmp_path / "t.docx")[1] == "Priya 0:00\n\nLet us start."
    (tmp_path / "bad.docx").write_bytes(b"not a zip")
    try:
        readers.read(tmp_path / "bad.docx")
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_inbox_files_of_every_kind_are_filed_and_duplicates_skipped(vault, fake_llm):
    cfg = config.load(vault)
    cfg.ensure_dirs()
    fake_llm.default = MODEL
    (cfg.inbox_dir / "call.vtt").write_text(VTT)
    (cfg.inbox_dir / "m.eml").write_bytes(EML)
    (cfg.inbox_dir / "m-again.eml").write_bytes(EML)
    (cfg.inbox_dir / "t.docx").write_bytes(docx("A decision was made."))
    (cfg.inbox_dir / "scan.pdf").write_bytes(b"%PDF-1.4 \xff\xfe")
    report = sync.sync(cfg)
    assert report.filed == 3
    reasons = dict((p.rsplit("/", 1)[1], why) for p, why in report.skipped)
    assert reasons == {"m.eml": "same text as inbox/m-again.eml", "scan.pdf": "not text"}
    assert set(State.load(cfg.index_dir).items) == {"inbox/call.vtt", "inbox/m-again.eml", "inbox/t.docx"}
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
        assert send("virus.exe", b"x").status_code == 400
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
