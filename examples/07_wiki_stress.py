"""Load on the wiki front end: many pastes at once, readers during filing, and a burst of bad requests.

    python examples/07_wiki_stress.py                 # 200 pastes, offline: a canned model, no embeddings
    python examples/07_wiki_stress.py 500
    python examples/07_wiki_stress.py --read URL USER:PASSWORD   # read-only load on a running site

The offline run starts its own server on a temporary vault. The "model" is a one-line command that
answers at once, so the numbers show what the server, the lock and the files cost, not the model.
"""
import concurrent.futures as cf
import json
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path

import httpx


def spread(times: list[float]) -> str:
    times = sorted(times)
    if not times:
        return "no requests"
    at = lambda share: times[min(len(times) - 1, int(len(times) * share))] * 1000   # noqa: E731
    return f"n={len(times)}  median {at(0.5):.0f} ms  p95 {at(0.95):.0f} ms  slowest {times[-1] * 1000:.0f} ms"


def read_load(url: str, auth, seconds: float, readers: int, stop: "threading.Event | None" = None) -> None:
    routes = ["/", "/api/topics", "/api/status", "/api/recent", "/api/pages", "/api/actions"]
    times: dict[str, list[float]] = {r: [] for r in routes}
    errors: list[str] = []
    end = time.monotonic() + seconds

    def reader(n: int) -> None:
        with httpx.Client(auth=auth, timeout=30) as client:
            i = n
            while time.monotonic() < end and not (stop and stop.is_set()):
                route = routes[i % len(routes)]
                i += 1
                start = time.monotonic()
                try:
                    status = client.get(url + route).status_code
                    if status != 200:
                        errors.append(f"{route}: {status}")
                except httpx.HTTPError as exc:
                    errors.append(f"{route}: {type(exc).__name__}")
                times[route].append(time.monotonic() - start)

    with cf.ThreadPoolExecutor(readers) as pool:
        list(pool.map(reader, range(readers)))
    for route in routes:
        print(f"  {route:14} {spread(times[route])}")
    total = sum(len(v) for v in times.values())
    print(f"  {total} reads, {total / seconds:.0f} per second, {len(errors)} errors {sorted(set(errors))[:5]}")


if "--read" in sys.argv:
    at = sys.argv.index("--read")
    user, _, password = sys.argv[at + 2].partition(":")
    print(f"READ LOAD on {sys.argv[at + 1]}: 20 readers for 15 s")
    read_load(sys.argv[at + 1].rstrip("/"), (user, password), 15, 20)
    sys.exit(0)

from slim_llm_memory.wiki import config                    # noqa: E402
from slim_llm_memory.wiki.state import State               # noqa: E402
from slim_llm_memory.wiki.web import make_server           # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
CANNED = ("import sys,hashlib;n=int(hashlib.md5(sys.stdin.read().encode()).hexdigest(),16)%5;"
          "print('{\"topic\": \"stress/t%d\", \"reason\": \"r\"}\\nLINE: A line.\\n## Summary\\nSome text.'%n)")
vault = Path(tempfile.mkdtemp(prefix="wiki-stress-"))
(vault / "wiki.toml").write_text(f'''
[index]
embedder = "noop:64"
min_score = -1.0

[models]
file = "canned"
summarize = "canned"
act = "canned"

[backends.canned]
cmd = [{json.dumps(sys.executable)}, "-c", {json.dumps(CANNED)}]

[[sources]]
path = "."
include = ["*.md"]
''')
cfg = config.load(vault)
server = make_server(cfg, 0)
threading.Thread(target=server.serve_forever, daemon=True).start()
url = "http://127.0.0.1:%d" % server.server_address[1]
print(f"vault {vault}\nserver {url}\n")

print(f"1. {N} PASTES from 20 clients at once (every tenth has the same title)")
times: list[float] = []
bad: list[int] = []


def paste(i: int) -> None:
    title = "Same title" if i % 10 == 0 else f"Note {i}"
    start = time.monotonic()
    r = httpx.post(url + "/api/paste", json={"text": f"Paste number {i}. " + "words " * 150, "title": title}, timeout=60)
    times.append(time.monotonic() - start)
    if r.status_code != 200:
        bad.append(r.status_code)


start = time.monotonic()
with cf.ThreadPoolExecutor(20) as pool:
    list(pool.map(paste, range(N)))
took = time.monotonic() - start
saved = len(list(cfg.inbox_dir.glob("*.md")))
print(f"  {spread(times)}")
print(f"  accepted {N - len(bad)}/{N} in {took:.1f} s; files in the inbox: {saved} (want {N}); refused: {bad[:5]}")

print("\n2. READS while the worker files the pastes (30 readers, until filing ends or 120 s)")
done = threading.Event()


def watch() -> None:
    while len(State.load(cfg.index_dir).items) < N and time.monotonic() - start < 900:
        time.sleep(0.5)
    done.set()


threading.Thread(target=watch, daemon=True).start()
read_load(url, None, 120, 30, done)

print("\n3. FILING")
done.wait(900)
filed = State.load(cfg.index_dir).items
print(f"  filed {len(filed)}/{N} in {time.monotonic() - start:.0f} s after the first paste "
      f"({(time.monotonic() - start) / max(1, len(filed)):.2f} s each)")
topics = sorted({rec["topic"] for rec in filed.values()})
pages = [p.name for p in cfg.topics_dir.glob("*.md")]
print(f"  topics: {topics}; topic pages: {len(pages)}; index: {(cfg.wiki_dir / 'index.md').is_file()}")
failed = [r for r in httpx.get(url + "/api/recent").json() if r["status"] == "failed"]
print(f"  failed among the last 20 jobs: {len(failed)} {[r['detail'] for r in failed][:3]}")

print("\n4. 400 BAD REQUESTS at once (wrong host, foreign site, broken JSON, a body that never arrives)")
port = server.server_address[1]
answers: list[str] = []


def raw(i: int) -> None:
    kind = i % 4
    host = "evil.example" if kind == 0 else f"127.0.0.1:{port}"
    origin = "Origin: https://evil.example\r\n" if kind == 1 else ""
    body = b"{nope" if kind == 2 else b'{"text": "x"}'
    length = 10_000_000 if kind == 3 else len(body)
    head = (f"POST /api/paste HTTP/1.1\r\nHost: {host}\r\n{origin}Content-Type: application/json\r\n"
            f"Content-Length: {length}\r\n\r\n").encode()
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=10) as s:
            s.sendall(head + (b"" if kind == 3 else body))
            answers.append(s.recv(200).split(b"\r\n")[0].decode())
    except OSError as exc:
        answers.append(type(exc).__name__)


before = len(list(cfg.inbox_dir.glob("*.md")))
with cf.ThreadPoolExecutor(40) as pool:
    list(pool.map(raw, range(400)))
counts: dict[str, int] = {}
for a in answers:
    counts[a] = counts.get(a, 0) + 1
print(f"  answers: {counts}")
print(f"  new files in the inbox: {len(list(cfg.inbox_dir.glob('*.md'))) - before} (want 0)")
print(f"  server still answers: {httpx.get(url + '/api/status', timeout=30).status_code}")
server.shutdown()
server.stop_worker()
server.server_close()
