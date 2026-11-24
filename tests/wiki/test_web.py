import threading
import time
from pathlib import Path

import httpx
import pytest

from slim_llm_memory.wiki import config, llms, pages, sync
from slim_llm_memory.wiki.state import State
from slim_llm_memory.wiki.web import make_server

BOTH = '{"topic": "features/checkout", "reason": "r"}\nLINE: Checkout line.\n## Summary\nCheckout summary text.'
MEET = '{"topic": "meetings", "reason": "r"}\nLINE: L.\n## Summary\ns'


@pytest.fixture
def srv(vault, fake_llm):
    cfg = config.load(vault)
    server = make_server(cfg, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    yield f"http://{host}:{port}", cfg
    server.shutdown()
    server.stop_worker()
    server.server_close()


def wait_until(check, seconds=20.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if check():
            return
        time.sleep(0.05)
    raise AssertionError("timed out waiting")


def row(url, key):
    return next((r for r in httpx.get(f"{url}/api/recent").json() if r["key"] == key), {"status": ""})


def synced(vault, cfg, fake_llm):
    (vault / "a.md").write_text("The card payment form needs a refund button.")
    (vault / "b.md").write_text("---\ntopic: meetings\n---\nStandup: discussed the roadmap.")
    fake_llm.default = BOTH
    sync.sync(cfg)
    fake_llm.default = "ok [1]"


def test_paste_saves_and_worker_files_it(srv, fake_llm):
    url, cfg = srv
    fake_llm.default = MEET
    r = httpx.post(f"{url}/api/paste", json={"text": "standup notes from monday", "title": "Standup"})
    assert r.status_code == 200 and r.json()["doc"].startswith("inbox/")
    key = r.json()["doc"]
    wait_until(lambda: row(url, key)["status"] == "filed")
    assert row(url, key)["detail"] == "meetings" and row(url, key)["title"] == "Standup"
    assert (cfg.topics_dir / "meetings.md").exists()


def test_blank_paste_is_400(srv):
    url, _ = srv
    r = httpx.post(f"{url}/api/paste", json={"text": "  "})
    assert r.status_code == 400 and "nothing to save" in r.json()["error"]


def test_too_large_is_413(srv):
    url, _ = srv
    assert httpx.post(f"{url}/api/paste", json={"text": "x" * (6 * 1024 * 1024)}).status_code == 413


def test_bad_json_is_400(srv):
    url, _ = srv
    r = httpx.post(f"{url}/api/paste", content=b"{nope", headers={"Content-Type": "application/json"})
    assert r.status_code == 400


def test_post_must_be_json(srv):
    """A form post is what another web page could send to this port without asking; it is refused."""
    url, cfg = srv
    assert httpx.post(f"{url}/api/paste", data={"text": "sneaky"}).status_code == 415
    assert not cfg.inbox_dir.exists() or list(cfg.inbox_dir.iterdir()) == []


def test_foreign_origin_and_host_are_refused(srv):
    url, _ = srv
    r = httpx.post(f"{url}/api/paste", json={"text": "x y"}, headers={"Origin": "http://evil.example"})
    assert r.status_code == 403
    assert httpx.get(f"{url}/api/topics", headers={"Host": "evil.example"}).status_code == 403


def test_same_title_twice_keeps_both(srv, fake_llm):
    url, cfg = srv
    fake_llm.default = MEET
    a = httpx.post(f"{url}/api/paste", json={"text": "one", "title": "Notes"}).json()["doc"]
    b = httpx.post(f"{url}/api/paste", json={"text": "two", "title": "Notes"}).json()["doc"]
    assert a != b and len(list(cfg.inbox_dir.iterdir())) == 2
    wait_until(lambda: row(url, a)["status"] == "filed" and row(url, b)["status"] == "filed")


def test_llm_failure_shows_failed_and_keeps_file(srv, fake_llm):
    url, cfg = srv
    fake_llm.replies = [llms.LLMError("fake: down")]
    key = httpx.post(f"{url}/api/paste", json={"text": "some text here"}).json()["doc"]
    wait_until(lambda: row(url, key)["status"] == "failed")
    assert "fake" in row(url, key)["detail"] and len(list(cfg.inbox_dir.iterdir())) == 1


def test_topics_and_topic_routes(srv, vault, fake_llm):
    url, cfg = srv
    synced(vault, cfg, fake_llm)
    listed = httpx.get(f"{url}/api/topics").json()
    assert listed == pages.list_topics(cfg, State.load(cfg.index_dir))
    assert "features/checkout" in [t["name"] for t in listed]
    t = httpx.get(f"{url}/api/topic", params={"name": "features/checkout"}).json()
    assert "## Summary" in t["text"] and t["docs"][0]["doc"].startswith("vault/") and Path(t["path"]).is_absolute()
    assert httpx.get(f"{url}/api/topic", params={"name": "nope"}).status_code == 404


def test_actions_route_lists_params(srv):
    url, _ = srv
    acts = {a["name"]: a for a in httpx.get(f"{url}/api/actions").json()}
    assert acts["meeting-prep"]["params"] == ["feature"]
    assert acts["next-steps-bpm"]["role"] == "Business process manager"


def test_run_route_writes_page(srv, vault, fake_llm):
    url, cfg = srv
    synced(vault, cfg, fake_llm)
    fake_llm.replies = ["Do X [1]."]
    key = httpx.post(f"{url}/api/run", json={"name": "next-steps-bpm", "params": {}}).json()["key"]
    wait_until(lambda: row(url, key)["status"] == "done")
    page = httpx.get(f"{url}/api/page", params={"path": row(url, key)["detail"]}).json()
    assert "Do X [1]." in page["text"] and row(url, key)["kind"] == "run"


def test_run_failure_is_reported(srv, vault, fake_llm):
    url, cfg = srv
    synced(vault, cfg, fake_llm)
    key = httpx.post(f"{url}/api/run", json={"name": "meeting-prep", "params": {}}).json()["key"]
    wait_until(lambda: row(url, key)["status"] == "failed")
    assert "--feature" in row(url, key)["detail"]


def test_run_unknown_action_is_400(srv):
    url, _ = srv
    assert httpx.post(f"{url}/api/run", json={"name": "nope"}).status_code == 400


def test_page_route_refuses_files_outside_wiki(srv, vault):
    url, cfg = srv
    (vault / "secret.md").write_text("mine")
    assert httpx.get(f"{url}/api/page", params={"path": str(vault / "secret.md")}).status_code == 403
    assert httpx.get(f"{url}/api/page", params={"path": "/etc/passwd"}).status_code == 403
    cfg.ensure_dirs()
    assert httpx.get(f"{url}/api/page", params={"path": str(cfg.index_dir / "state.json")}).status_code == 403
    assert httpx.get(f"{url}/api/page", params={"path": str(cfg.topics_dir / "none.md")}).status_code == 404


def test_unknown_route_is_404(srv):
    url, _ = srv
    assert httpx.get(f"{url}/api/nope").status_code == 404


def test_binds_loopback(vault):
    server = make_server(config.load(vault), 0, start_worker=False)
    try:
        assert server.server_address[0] == "127.0.0.1"
    finally:
        server.server_close()


def test_page_follows_kit_patterns(srv):
    url, _ = srv
    r = httpx.get(url)
    html = r.text
    assert r.headers["content-type"].startswith("text/html") and "default-src 'none'" in r.headers["content-security-policy"]
    for token in ("--ui-bg: #f4f5f7", "--ui-accent: #00669f", '[data-theme="dark"]', "--ui-bg: #101317",
                  "prefers-color-scheme"):
        assert token in html
    for marker in ("data-ui-region", 'class="ui-skip"', "COMMANDS", "Alt+1", "Alt+2", "Alt+3", "hashchange",
                   "obsidian://open", "textContent", 'role="listbox"', "F6"):
        assert marker in html
    assert "innerHTML" not in html and "transition" not in html and "animation" not in html
    assert "http://" not in html and "https://" not in html          # no external requests


def _raw(url, payload: bytes) -> bytes:
    import socket
    host, port = url.replace("http://", "").split(":")
    with socket.create_connection((host, int(port)), timeout=5) as s:
        s.sendall(payload)
        s.settimeout(2)
        chunks = []
        try:
            while True:
                data = s.recv(65536)
                if not data:
                    break
                chunks.append(data)
        except OSError:
            pass
    return b"".join(chunks)


def _smuggle(url, outer_headers: str) -> bytes:
    """An outer request that must be refused, whose body is a complete, well-formed paste request."""
    hostport = url.replace("http://", "")
    inner_body = b'{"text": "smuggled in", "title": "smuggled"}'
    inner = (f"POST /api/paste HTTP/1.1\r\nHost: {hostport}\r\nContent-Type: application/json\r\n"
             f"Content-Length: {len(inner_body)}\r\n\r\n").encode() + inner_body
    outer = (f"POST /api/paste HTTP/1.1\r\n{outer_headers}Content-Length: {len(inner)}\r\n\r\n").encode()
    return _raw(url, outer + inner)


@pytest.mark.parametrize("headers", [
    "Host: {hp}\r\nOrigin: http://evil.example\r\nContent-Type: text/plain\r\n",     # another site, no preflight
    "Host: evil.example\r\nContent-Type: application/json\r\n",                       # DNS rebinding
    "Host: {hp}\r\nContent-Type: text/plain\r\n",                                     # wrong type
])
def test_refused_request_body_is_never_run_as_a_second_request(srv, headers):
    url, cfg = srv
    answer = _smuggle(url, headers.format(hp=url.replace("http://", "")))
    assert answer.count(b"HTTP/1.") == 1 and b" 200 " not in answer
    time.sleep(0.3)
    assert not cfg.inbox_dir.exists() or list(cfg.inbox_dir.iterdir()) == []


def test_negative_content_length_is_refused(srv):
    url, cfg = srv
    hostport = url.replace("http://", "")
    answer = _raw(url, f"POST /api/paste HTTP/1.1\r\nHost: {hostport}\r\nContent-Type: application/json\r\n"
                       f"Content-Length: -1\r\n\r\n".encode())
    assert b" 400 " in answer.split(b"\r\n")[0]


# ── sync, hand corrections, ad hoc goals and the wiki reader ───────────────
def test_sync_route_files_what_is_waiting(srv, vault, fake_llm):
    url, cfg = srv
    (vault / "a.md").write_text("The card payment form needs a refund button.")
    fake_llm.default = BOTH
    key = httpx.post(f"{url}/api/sync", json={}).json()["key"]
    wait_until(lambda: row(url, key)["status"] == "done")
    assert "filed 1" in row(url, key)["detail"]
    assert State.load(cfg.index_dir).items["vault/a.md"]["topic"] == "features/checkout"


def test_move_route_pins_item_in_topic(srv, vault, fake_llm):
    url, cfg = srv
    synced(vault, cfg, fake_llm)
    fake_llm.default = "LINE: L.\n## Summary\ns"
    key = httpx.post(f"{url}/api/move", json={"doc": "vault/a.md", "topic": "meetings"}).json()["key"]
    wait_until(lambda: row(url, key)["status"] == "done")
    record = State.load(cfg.index_dir).items["vault/a.md"]
    assert record["topic"] == "meetings" and record["pinned"]
    assert httpx.post(f"{url}/api/move", json={"doc": "vault/none.md", "topic": "meetings"}).status_code == 400
    assert httpx.post(f"{url}/api/move", json={"doc": "vault/a.md", "topic": " "}).status_code == 400


def test_rename_route_moves_every_item(srv, vault, fake_llm):
    url, cfg = srv
    synced(vault, cfg, fake_llm)
    fake_llm.default = "LINE: L.\n## Summary\ns"
    key = httpx.post(f"{url}/api/rename", json={"old": "meetings", "new": "standups"}).json()["key"]
    wait_until(lambda: row(url, key)["status"] == "done")
    assert State.load(cfg.index_dir).items["vault/b.md"]["topic"] == "standups"
    assert httpx.post(f"{url}/api/rename", json={"old": "nope", "new": "x"}).status_code == 400


def test_run_route_takes_an_ad_hoc_goal(srv, vault, fake_llm):
    url, cfg = srv
    synced(vault, cfg, fake_llm)
    key = httpx.post(f"{url}/api/run", json={"goal": "List the risks", "role": "Auditor"}).json()["key"]
    wait_until(lambda: row(url, key)["status"] == "done")
    text = Path(row(url, key)["detail"]).read_text()
    assert "# List the risks" in text and "Auditor" in text
    assert fake_llm.calls[-1][1] == "You are acting as Auditor."
    assert httpx.post(f"{url}/api/run", json={"goal": "  "}).status_code == 400


def test_pages_route_lists_wiki_pages(srv, vault, fake_llm):
    url, cfg = srv
    synced(vault, cfg, fake_llm)
    rows = httpx.get(f"{url}/api/pages").json()
    paths = [r["path"] for r in rows]
    assert paths[:2] == ["_wiki/index.md", "_wiki/filing.md"]
    assert "_wiki/topics/features--checkout.md" in paths
    assert {r["kind"] for r in rows} == {"wiki", "topic"}


def test_page_route_follows_wikilinks(srv, vault, fake_llm):
    """A link target is a path inside the vault without ``.md``; filed notes can be read, others cannot."""
    url, cfg = srv
    synced(vault, cfg, fake_llm)
    (vault / "secret.md").write_text("not filed")
    topic = httpx.get(f"{url}/api/page", params={"path": "_wiki/topics/features--checkout"})
    assert topic.status_code == 200 and topic.json()["link"] == "_wiki/topics/features--checkout.md"
    note = httpx.get(f"{url}/api/page", params={"path": "a"})
    assert note.status_code == 200 and "refund button" in note.json()["text"]
    assert httpx.get(f"{url}/api/page", params={"path": "secret"}).status_code == 403
    assert httpx.get(f"{url}/api/page", params={"path": "../../etc/passwd"}).status_code == 403
    assert httpx.get(f"{url}/api/page", params={"path": "wiki.toml"}).status_code == 403


def test_topic_route_names_each_source(srv, vault, fake_llm):
    url, cfg = srv
    synced(vault, cfg, fake_llm)
    docs = httpx.get(f"{url}/api/topic", params={"name": "features/checkout"}).json()["docs"]
    assert docs[0]["link"] == "a.md"


def test_page_has_the_new_commands(srv):
    url, _ = srv
    page = httpx.get(url).text
    for command in ("sync-now", "move-item", "rename-topic", "go-wiki", "toggle-raw"):
        assert f'id: "{command}"' in page
    assert "innerHTML" not in page
