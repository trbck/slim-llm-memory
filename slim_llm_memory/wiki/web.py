"""``slim-memory wiki serve``: a local page for pasting material, reading topics and running actions.

Standard library only. The server listens on 127.0.0.1, answers only requests addressed to that
name, and takes changes only as JSON from its own page, so another site open in the browser cannot
post into the vault. One worker thread files pastes and runs actions; it opens the index for the
length of a job and never holds it in between.
"""
from __future__ import annotations

import itertools
import json
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from . import WikiError, actions, ingest, notes, pages, sync
from .config import Config
from .state import State

MAX_BODY = 5 * 1024 * 1024
KEEP = 20
CSP = ("default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; "
       "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


class Recent:
    """The last few things the user started, newest first, with how each one ended."""

    def __init__(self) -> None:
        self._rows: list[dict[str, str]] = []
        self._lock = threading.Lock()

    def add(self, key: str, title: str, kind: str) -> None:
        with self._lock:
            self._rows.insert(0, {"key": key, "title": title, "kind": kind,
                                  "status": "saved" if kind == "paste" else "running", "detail": ""})
            del self._rows[KEEP:]

    def set(self, key: str, status: str, detail: str = "") -> None:
        with self._lock:
            for row in self._rows:
                if row["key"] == key:
                    row.update(status=status, detail=detail)

    def rows(self) -> list[dict[str, str]]:
        with self._lock:
            return [dict(row) for row in self._rows]


class _Refused(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


class WikiServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, cfg: Config, port: int, start_worker: bool) -> None:
        super().__init__(("127.0.0.1", port), _Handler)
        self.cfg = cfg
        self.recent = Recent()
        self.jobs: "queue.Queue[tuple | None]" = queue.Queue()
        self._run_ids = itertools.count(1)
        self._worker: "threading.Thread | None" = None
        if start_worker:
            self._worker = threading.Thread(target=self._work, name="wiki-worker", daemon=True)
            self._worker.start()

    def stop_worker(self) -> None:
        if self._worker is not None:
            self.jobs.put(None)
            self._worker.join(timeout=30)
            self._worker = None

    def _work(self) -> None:
        while True:
            job = self.jobs.get()
            if job is None:
                return
            key = job[1]
            try:
                if job[0] == "paste":
                    sync.sync(self.cfg, only=[key])
                    record = State.load(self.cfg.index_dir).items.get(key)
                    if record is None:
                        raise WikiError("saved, but not filed; run `slim-memory wiki sync`")
                    self.recent.set(key, "filed", record["topic"])
                else:
                    _, _, name, params = job
                    self.recent.set(key, "done", str(actions.run(self.cfg, name, params=params)))
            except WikiError as exc:
                self.recent.set(key, "failed", str(exc))
            except Exception as exc:                       # the worker must outlive one bad job
                self.recent.set(key, "failed", f"{type(exc).__name__}: {exc}")

    # ── what the routes do ────────────────────────────────────────────────
    def paste(self, body: dict[str, Any]) -> dict[str, Any]:
        def text(name: str) -> str:
            value = body.get(name, "")
            return value if isinstance(value, str) else ""
        try:
            path = ingest.save_paste(self.cfg, text("text"), title=text("title"), source=text("source"),
                                     topic=text("topic"))
        except WikiError as exc:
            raise _Refused(400, str(exc)) from None
        doc = f"{ingest.INBOX}/{path.name}"
        self.recent.add(doc, notes.split(path.read_text(encoding="utf-8"))[0].get("title", path.stem), "paste")
        self.jobs.put(("paste", doc))
        return {"doc": doc}

    def run(self, body: dict[str, Any]) -> dict[str, Any]:
        name, params = body.get("name"), body.get("params") or {}
        if not isinstance(name, str) or name not in self.cfg.actions or not isinstance(params, dict):
            raise _Refused(400, f"no such action: {name}")
        key = f"run-{next(self._run_ids)}"
        self.recent.add(key, name, "run")
        self.jobs.put(("run", key, name, {str(k): str(v) for k, v in params.items() if str(v).strip()}))
        return {"key": key}

    def page(self, raw: str) -> dict[str, Any]:
        path = Path(raw)
        cfg = self.cfg
        if (not raw or path.suffix != ".md" or not notes.inside(cfg.wiki_dir, path)
                or notes.inside(cfg.index_dir, path)):
            raise _Refused(403, "only pages inside the wiki folder can be read here")
        try:
            return {"text": path.read_text(encoding="utf-8"), "path": str(path.resolve())}
        except (OSError, UnicodeDecodeError):
            raise _Refused(404, "no such page") from None


class _Handler(BaseHTTPRequestHandler):
    server: WikiServer
    protocol_version = "HTTP/1.1"

    def log_message(self, *args: Any) -> None:             # quiet: this runs in a terminal the user reads
        pass

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", CSP)
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, data: Any) -> None:
        self._send(status, json.dumps(data).encode("utf-8"), "application/json")

    def _own_names(self) -> set[str]:
        port = self.server.server_address[1]
        return {f"127.0.0.1:{port}", f"localhost:{port}"}

    def _check_host(self) -> None:
        if self.headers.get("Host", "") not in self._own_names():
            raise _Refused(403, "this server only answers on 127.0.0.1")

    def do_GET(self) -> None:
        try:
            self._check_host()
            url = urlsplit(self.path)
            query = {k: v[0] for k, v in parse_qs(url.query).items()}
            cfg = self.server.cfg
            if url.path == "/":
                from .web_page import PAGE
                return self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
            if url.path == "/api/recent":
                return self._json(200, self.server.recent.rows())
            if url.path == "/api/topics":
                return self._json(200, pages.list_topics(cfg, State.load(cfg.index_dir)))
            if url.path == "/api/topic":
                try:
                    return self._json(200, pages.read_topic(cfg, State.load(cfg.index_dir), query.get("name", "")))
                except KeyError as exc:
                    raise _Refused(404, str(exc.args[0])) from None
            if url.path == "/api/actions":
                return self._json(200, actions.list_actions(cfg))
            if url.path == "/api/status":
                return self._json(200, sync.status(cfg))
            if url.path == "/api/page":
                return self._json(200, self.server.page(query.get("path", "")))
            raise _Refused(404, "no such route")
        except _Refused as exc:
            self._refuse(exc)

    def _refuse(self, exc: _Refused) -> None:
        """Answer a refusal and end the connection: whatever the sender put after the headers was never
        read, and on a kept-alive connection it would be parsed as a second request of its own."""
        self.close_connection = True
        self._json(exc.status, {"error": str(exc)})

    def do_POST(self) -> None:
        try:
            self._check_host()
            origin = self.headers.get("Origin")
            if origin is not None and origin not in {f"http://{name}" for name in self._own_names()}:
                raise _Refused(403, "requests from other sites are refused")
            if self.headers.get("Content-Type", "").split(";")[0].strip().lower() != "application/json":
                raise _Refused(415, "send JSON")
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                raise _Refused(400, "missing Content-Length") from None
            if length < 0:
                raise _Refused(400, "bad Content-Length")
            if length > MAX_BODY:
                raise _Refused(413, "more than 5 MB; split the text")
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                raise _Refused(400, "the request body is not JSON") from None
            if not isinstance(body, dict):
                raise _Refused(400, "send a JSON object")
            path = urlsplit(self.path).path
            if path == "/api/paste":
                return self._json(200, self.server.paste(body))
            if path == "/api/run":
                return self._json(200, self.server.run(body))
            raise _Refused(404, "no such route")
        except _Refused as exc:
            self._refuse(exc)


def make_server(cfg: Config, port: int = 8765, *, start_worker: bool = True) -> WikiServer:
    return WikiServer(cfg, port, start_worker)


def serve(cfg: Config, port: int = 8765) -> None:
    cfg.ensure_dirs()
    server = make_server(cfg, port)
    print(f"wiki front end on http://127.0.0.1:{server.server_address[1]}  (Ctrl-C stops it)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop_worker()
        server.server_close()
