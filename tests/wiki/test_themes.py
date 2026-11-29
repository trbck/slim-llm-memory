"""Themes (a point of view turned on a topic) and connectors (commands and web endpoints)."""
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import httpx
import pytest

from slim_llm_memory.wiki import WikiError, actions, cli, config, llms, sync
from slim_llm_memory.wiki.mcp import WikiTools
from slim_llm_memory.wiki.web import make_server

THEMES = '''
[themes.bpm-meeting-prep]
role = "Business process manager"
goal = "Prepare me for a meeting about {topic}"
sections = ["Where it stands", "Questions I should ask in the meeting"]

[themes.hiring-only]
goal = "Brief the hiring manager"
topics = ["hiring*"]
days = 3
'''


def model(prompt: str) -> str:
    if prompt.startswith("You are filing"):
        return json.dumps({"topic": "hiring" if "candidate" in prompt else "features/search", "reason": "r"})
    if prompt.startswith("Summarise this note"):
        return "Summary of it.\nACTION | Send the offer | Lena | Friday"
    if prompt.startswith("Goal:"):
        return "## Where it stands\nFine [1].\n## Questions I should ask in the meeting\nWho decides? [2]"
    return "LINE: L.\n## Summary\ns"


@pytest.fixture
def cfg(vault, fake_llm):
    fake_llm.default = model
    with (vault / "wiki.toml").open("a") as f:
        f.write(THEMES)
    (vault / "a.md").write_text("The candidate passed the pairing session.")
    (vault / "b.md").write_text("Search latency is too high at the tail.")
    cfg = config.load(vault)
    sync.sync(cfg)
    return cfg


def test_theme_writes_a_page_for_one_topic_under_its_headings(cfg, fake_llm):
    path = actions.run_theme(cfg, "bpm-meeting-prep", "features/search")
    prompt, system = fake_llm.calls[-1]
    assert system == "You are acting as Business process manager."
    assert "Goal: Prepare me for a meeting about features/search" in prompt
    assert "## Where it stands\n## Questions I should ask in the meeting" in prompt
    assert "ledger, open action in features/search" in prompt and "Send the offer (owner: Lena, due: Friday" in prompt
    assert "vault/a.md" not in prompt                                # the other topic stays out
    assert path.name.endswith("-bpm-meeting-prep-features-search.md")
    text = path.read_text()
    assert "## Questions I should ask in the meeting" in text and "## Sources" in text and "[[b]]" in text
    assert actions.run_theme(cfg, "bpm-meeting-prep", "hiring") != path   # one page per theme and topic


def test_theme_errors_name_what_exists(cfg):
    with pytest.raises(WikiError, match="no such theme: nope .known: bpm-meeting-prep, hiring-only"):
        actions.run_theme(cfg, "nope", "hiring")
    with pytest.raises(WikiError, match="no such topic: nope .topics: features/search, hiring"):
        actions.run_theme(cfg, "bpm-meeting-prep", "nope")
    with pytest.raises(WikiError, match="meant for hiring\\*, not for features/search"):
        actions.run_theme(cfg, "hiring-only", "features/search")


def test_theme_without_placeholder_and_with_days(cfg, fake_llm):
    fake_llm.default = lambda p: "Brief [1]." if p.startswith("Goal:") else model(p)
    actions.run_theme(cfg, "hiring-only", "hiring")
    prompt = fake_llm.calls[-1][0]
    assert "Goal: Brief the hiring manager (topic: hiring)" in prompt and "filed 20" in prompt
    assert "Start with the result" in prompt                         # no headings given: free shape


def test_themes_in_cli_mcp_and_web(cfg, vault, capsys):
    assert cli.main(["theme", "--vault", str(vault)]) == 0
    assert [t["name"] for t in json.loads(capsys.readouterr().out)] == ["bpm-meeting-prep", "hiring-only"]
    assert cli.main(["theme", "bpm-meeting-prep", "hiring", "--vault", str(vault)]) == 0
    assert capsys.readouterr().out.strip().endswith("-bpm-meeting-prep-hiring.md")
    tools = WikiTools(cfg)
    assert tools.themes()["themes"][0]["sections"][0] == "Where it stands"
    assert "## Where it stands" in tools.theme("bpm-meeting-prep", "hiring")["text"]
    with pytest.raises(PermissionError):
        WikiTools(cfg, read_only=True).theme("bpm-meeting-prep", "hiring")

    server = make_server(cfg, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = "http://%s:%d" % server.server_address[:2]
    try:
        assert len(httpx.get(f"{url}/api/themes").json()) == 2
        key = httpx.post(f"{url}/api/run", json={"theme": "bpm-meeting-prep", "topic": "hiring"}).json()["key"]
        for _ in range(400):
            row = next(r for r in httpx.get(f"{url}/api/recent").json() if r["key"] == key)
            if row["status"] != "running":
                break
            time.sleep(0.05)
        assert row["status"] == "done" and row["detail"].endswith("-bpm-meeting-prep-hiring.md")
        assert httpx.post(f"{url}/api/run", json={"theme": "nope", "topic": "hiring"}).status_code == 400
        bad = httpx.post(f"{url}/api/run", json={"theme": "bpm-meeting-prep", "topic": "nope"}).json()["key"]
        for _ in range(400):
            row = next(r for r in httpx.get(f"{url}/api/recent").json() if r["key"] == bad)
            if row["status"] != "running":
                break
            time.sleep(0.05)
        assert row["status"] == "failed" and "no such topic" in row["detail"]
        assert 'id: "run-theme"' in httpx.get(url).text
    finally:
        server.shutdown()
        server.stop_worker()
        server.server_close()


# ── connectors ─────────────────────────────────────────────────────────────
def test_command_connector_takes_the_prompt_on_stdin_or_as_an_argument():
    echo = [sys.executable, "-c", "import sys; print('IN:' + sys.stdin.read())"]
    arg = [sys.executable, "-c", "import sys; print('ARG:' + sys.argv[1])", "{prompt}"]
    assert llms.complete("a", "hello", system="Be brief.", backends={"a": echo}) == "IN:Be brief.\n\nhello"
    assert llms.complete("b", "hello", backends={"b": arg}) == "ARG:hello"


class _Chat(BaseHTTPRequestHandler):
    seen: list = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Chat.seen.append((self.path, dict(self.headers), body))
        if self.path == "/broken":
            data, status = b'{"error": "quota"}', 429
        elif self.path == "/odd":
            data, status = b'{"something": "else"}', 200
        else:
            said = body["messages"][-1]["content"]
            data, status = json.dumps({"choices": [{"message": {"content": f"echo {said}"}}]}).encode(), 200
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def endpoint():
    server = HTTPServer(("127.0.0.1", 0), _Chat)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    _Chat.seen.clear()
    yield "http://127.0.0.1:%d" % server.server_address[1]
    server.shutdown()
    server.server_close()


def test_endpoint_connector_speaks_the_chat_format(endpoint, monkeypatch):
    monkeypatch.setenv("TEST_LLM_KEY", "s3cret")
    plain = {"url": f"{endpoint}/v1/chat/completions", "model": "m1", "key_env": "TEST_LLM_KEY"}
    assert llms.complete("co", "hello", system="Be brief.", backends={"co": plain}) == "echo hello"
    _, headers, body = _Chat.seen[-1]
    assert headers["Authorization"] == "Bearer s3cret" and body["model"] == "m1"
    assert body["messages"] == [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hello"}]
    azure = dict(plain, key_header="api-key")
    llms.complete("az", "hi", backends={"az": azure})
    assert _Chat.seen[-1][1]["api-key"] == "s3cret" and "Authorization" not in _Chat.seen[-1][1]


def test_endpoint_connector_errors_are_plain(endpoint, monkeypatch):
    monkeypatch.delenv("NO_SUCH_KEY", raising=False)
    with pytest.raises(llms.LLMError, match="co: the environment variable NO_SUCH_KEY is not set"):
        llms.complete("co", "x", backends={"co": {"url": endpoint, "model": "m", "key_env": "NO_SUCH_KEY"}})
    with pytest.raises(llms.LLMError, match="co: the endpoint answered 429"):
        llms.complete("co", "x", backends={"co": {"url": f"{endpoint}/broken", "model": "m"}})
    with pytest.raises(llms.LLMError, match="not in the OpenAI chat format"):
        llms.complete("co", "x", backends={"co": {"url": f"{endpoint}/odd", "model": "m"}})
    with pytest.raises(llms.LLMError, match="co: ConnectError"):
        llms.complete("co", "x", backends={"co": {"url": "http://127.0.0.1:1/v1", "model": "m"}})


def test_connectors_in_config(vault, endpoint):
    base = (vault / "wiki.toml").read_text()
    (vault / "wiki.toml").write_text(base + f'''
[backends.company]
url = "{endpoint}/v1/chat/completions"
model = "m1"

[themes.t]
goal = "g"
model = "company"
''')
    cfg = config.load(vault)
    assert cfg.backends["company"]["model"] == "m1" and cfg.themes["t"].model == "company"
    assert llms.complete("company", "hello", backends=cfg.backends) == "echo hello"
    for extra, message in [('[backends.x]\nurl = "ftp://x"\nmodel = "m"\n', "must start with http"),
                           ('[backends.x]\nurl = "https://x"\n', "needs model"),
                           ('[backends.x]\nurl = "https://x"\nmodel = "m"\nkey = "sk-123"\n', "must not hold the key"),
                           ('[backends.x]\nnothing = 1\n', "needs cmd"),
                           ('[themes.x]\nrole = "r"\n', "needs a goal"),
                           ('[themes.x]\ngoal = "g"\nmodel = "nope"\n', "unknown model")]:
        (vault / "wiki.toml").write_text(base + "\n" + extra)
        with pytest.raises(WikiError, match=message):
            config.load(vault)
