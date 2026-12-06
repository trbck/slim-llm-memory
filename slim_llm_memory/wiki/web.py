"""``slim-memory wiki serve``: a local page for pasting material, reading the wiki, correcting the
filing by hand, running actions and asking the wiki what to do next.

Standard library only. The server listens on 127.0.0.1, answers only requests addressed to that
name, and takes changes only as JSON from its own page, so another site open in the browser cannot
post into the vault. One worker thread files pastes and runs actions; it opens the index for the
length of a job and never holds it in between.
"""
from __future__ import annotations

import base64
import binascii
import itertools
import json
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from . import WikiError, actions, chat, ingest, notes, pages, readers, sync
from .config import Config
from .state import State

DRAIN = 32 * 1024 * 1024                                   # a body up to this size is read and dropped before the 413
MAX_BODY = 5 * 1024 * 1024                                 # an uploaded file may be about 3.5 MB: base64 adds a third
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
    request_queue_size = 128                               # the default of 5 resets connections in a burst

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
            kind, key = job[0], job[1]
            try:
                if kind == "paste":
                    sync.sync(self.cfg, only=[key])
                    state = State.load(self.cfg.index_dir)
                    topics = sorted({state.items[d]["topic"] for d in sync.docs_of(state, key)})
                    if not topics:
                        raise WikiError("saved, but not filed; run `slim-memory wiki sync`")
                    self.recent.set(key, "filed", ", ".join(topics))
                elif kind == "run":
                    _, _, name, params, adhoc = job
                    self.recent.set(key, "done", str(actions.run(self.cfg, name, params=params, **adhoc)))
                elif kind == "theme":
                    self.recent.set(key, "done", str(actions.run_theme(self.cfg, job[2], job[3], days=job[4])))
                elif kind == "sync":
                    r = sync.sync(self.cfg)
                    self.recent.set(key, "done", f"filed {r.filed}, refreshed {r.refreshed}, removed {r.removed}, "
                                                 f"topic pages written {r.topics_written}")
                elif kind == "move":
                    self.recent.set(key, "done", f"{job[2]} → {sync.move(self.cfg, job[2], job[3])}")
                else:
                    self.recent.set(key, "done", f"{sync.rename(self.cfg, job[2], job[3])} items → {job[3]}")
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

    def upload(self, body: dict[str, Any]) -> dict[str, Any]:
        name, data = body.get("name"), body.get("data")
        if not isinstance(name, str) or not isinstance(data, str):
            raise _Refused(400, "send a file name and its content")
        try:
            path = ingest.save_upload(self.cfg, name, base64.b64decode(data, validate=True))
        except (binascii.Error, ValueError):
            raise _Refused(400, "the file content did not arrive whole") from None
        except WikiError as exc:
            raise _Refused(400, str(exc)) from None
        doc = f"{ingest.INBOX}/{path.name}"
        self.recent.add(doc, name, "paste")
        self.jobs.put(("paste", doc))
        return {"doc": doc}

    def run(self, body: dict[str, Any]) -> dict[str, Any]:
        if "theme" in body:
            theme, topic = body.get("theme"), body.get("topic")
            if not isinstance(theme, str) or theme not in self.cfg.themes:
                raise _Refused(400, f"no such theme: {theme} (known: {', '.join(sorted(self.cfg.themes)) or 'none'})")
            if not isinstance(topic, str) or not topic:
                raise _Refused(400, "name the topic")
            key = self._start(f"{theme}: {topic}", "run")
            self.jobs.put(("theme", key, theme, topic, None))
            return {"key": key}
        name, params = body.get("name"), body.get("params") or {}
        adhoc: dict[str, Any] = {}
        if name is None and "goal" in body:                # a goal typed into the page instead of a configured one
            goal, role = body.get("goal"), body.get("role")
            if not isinstance(goal, str) or not goal.strip():
                raise _Refused(400, "the goal is empty")
            adhoc = {"goal": goal.strip(), "role": role.strip() if isinstance(role, str) and role.strip() else None}
            days = str(body.get("days") or "").strip()
            if days:
                if not days.isdigit() or int(days) < 1:
                    raise _Refused(400, "days must be a whole number, 1 or more")
                adhoc["days"] = int(days)
        elif not isinstance(name, str) or name not in self.cfg.actions or not isinstance(params, dict):
            raise _Refused(400, f"no such action: {name}")
        key = self._start(adhoc["goal"] if adhoc else name, "run")
        self.jobs.put(("run", key, name, {str(k): str(v) for k, v in params.items() if str(v).strip()}, adhoc))
        return {"key": key}

    def _start(self, title: str, kind: str) -> str:
        key = f"{kind}-{next(self._run_ids)}"
        self.recent.add(key, title, kind)
        return key

    def sync_all(self, body: dict[str, Any]) -> dict[str, Any]:
        key = self._start("Sync", "sync")
        self.jobs.put(("sync", key))
        return {"key": key}

    def move(self, body: dict[str, Any]) -> dict[str, Any]:
        doc, topic = body.get("doc"), body.get("topic")
        if not isinstance(doc, str) or doc not in State.load(self.cfg.index_dir).items:
            raise _Refused(400, f"no such item: {doc}")
        if not isinstance(topic, str) or not notes.clean_topic(topic):
            raise _Refused(400, "name the topic to move it to")
        key = self._start(f"Move {doc}", "move")
        self.jobs.put(("move", key, doc, topic))
        return {"key": key}

    def rename(self, body: dict[str, Any]) -> dict[str, Any]:
        old, new = body.get("old"), body.get("new")
        state = State.load(self.cfg.index_dir)
        if not isinstance(old, str) or (old not in state.topics and not state.docs_in(old)):
            raise _Refused(400, f"no such topic: {old}")
        if not isinstance(new, str) or not notes.clean_topic(new):
            raise _Refused(400, "give the new name")
        key = self._start(f"Rename {old}", "rename")
        self.jobs.put(("rename", key, old, new))
        return {"key": key}

    def done(self, body: dict[str, Any]) -> dict[str, Any]:
        entry = body.get("id")
        if not isinstance(entry, str):
            raise _Refused(400, "name the ledger entry")
        try:
            return sync.set_done(self.cfg, entry, body.get("done") is not False)
        except WikiError as exc:
            raise _Refused(400, str(exc)) from None

    def chat(self, body: dict[str, Any]) -> dict[str, Any]:
        """A question to the wiki. It is answered on the thread of its own request, not by the worker: a
        sync that runs for minutes must not keep a question waiting behind it."""
        question, role = body.get("question"), body.get("role")
        if not isinstance(question, str) or not question.strip():
            raise _Refused(400, "the question is empty")
        try:
            return chat.answer(self.cfg, question, role if isinstance(role, str) else "", body.get("history"))
        except WikiError as exc:
            raise _Refused(400, str(exc)) from None

    def chat_stream(self, body: dict[str, Any]) -> Any:
        """The same question, answered as events while the model writes (see ``chat.answer_stream``)."""
        question, role = body.get("question"), body.get("role")
        if not isinstance(question, str) or not question.strip():
            raise _Refused(400, "the question is empty")
        try:
            return chat.answer_stream(self.cfg, question, role if isinstance(role, str) else "", body.get("history"))
        except WikiError as exc:
            raise _Refused(400, str(exc)) from None

    def _rel(self, path: Path) -> str:
        """The path as a link inside the vault; empty for a file that lives elsewhere."""
        try:
            return path.resolve().relative_to(self.cfg.vault.resolve()).as_posix()
        except ValueError:
            return ""

    def page_list(self) -> list[dict[str, str]]:
        """The pages the wiki wrote: index, filing log, topic pages, then action pages, newest first."""
        cfg, rows = self.cfg, []
        found = [(cfg.wiki_dir / "index.md", "wiki", "Index"), (cfg.wiki_dir / "filing.md", "wiki", "Filing log"),
                 (cfg.wiki_dir / "ledger.md", "wiki", "Ledger")]
        found += [(pages.page_path(cfg, t), "topic", t) for t in sorted(State.load(cfg.index_dir).topics)]
        if cfg.actions_dir.is_dir():
            found += [(p, "action", p.stem) for p in sorted(cfg.actions_dir.glob("*.md"), reverse=True)]
        for path, kind, name in found:
            if path.is_file():
                rows.append({"name": name, "kind": kind, "path": self._rel(path)})
        return rows

    def page(self, raw: str) -> dict[str, Any]:
        """One page of the wiki or one filed note. ``raw`` is a full path or a link inside the vault."""
        cfg, path = self.cfg, Path(raw)
        if raw and not path.is_absolute():
            path = cfg.vault / raw
            if not path.is_file():                         # a [[wikilink]] leaves the ending out
                path = path.with_name(path.name + ".md")
        want = path.resolve()
        filed = bool(raw) and any(Path(rec.get("source", "")).resolve() == want
                                  for rec in State.load(cfg.index_dir).items.values() if rec.get("source"))
        page = bool(raw) and path.suffix == ".md" and notes.inside(cfg.wiki_dir, path)
        if not (filed or page) or notes.inside(cfg.index_dir, path):
            raise _Refused(403, "only wiki pages and filed notes can be read here")
        try:
            if path.suffix == ".md":
                text = path.read_text(encoding="utf-8")
            else:                                          # a transcript: show the text it was filed as
                text = readers.read(path)[1]
            return {"text": text, "path": str(path.resolve()), "link": self._rel(path)}
        except (OSError, UnicodeDecodeError, ValueError):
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
        try:
            self.end_headers()
            self.wfile.write(body)
        except ConnectionError:                            # the other side hung up; nothing to tell it
            self.close_connection = True

    def _lines(self, events: Any) -> None:
        """One JSON value per line, each sent as soon as it exists. The length is not known ahead, so the
        end of the answer is the end of the connection."""
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", CSP)
        self.send_header("Connection", "close")
        try:
            self.end_headers()
            for event in events:
                self.wfile.write(json.dumps(event).encode("utf-8") + b"\n")
                self.wfile.flush()
        except ConnectionError:                            # the reader left: stop asking the model
            pass
        finally:
            events.close()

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
            if url.path == "/api/themes":
                return self._json(200, actions.list_themes(cfg))
            if url.path == "/api/actions":
                return self._json(200, actions.list_actions(cfg))
            if url.path == "/api/status":
                return self._json(200, sync.status(cfg))
            if url.path == "/api/changes":
                try:
                    minutes = int(query.get("minutes", "1440"))
                except ValueError:
                    raise _Refused(400, "minutes must be a number") from None
                return self._json(200, {"text": pages.changes_text(cfg, State.load(cfg.index_dir), minutes)})
            if url.path == "/api/ledger":
                return self._json(200, pages.ledger_rows(cfg, State.load(cfg.index_dir)))
            if url.path == "/api/roles":
                return self._json(200, chat.roles(cfg, State.load(cfg.index_dir)))
            if url.path == "/api/next":
                return self._json(200, chat.next_steps(cfg, State.load(cfg.index_dir), query.get("role", "")))
            if url.path == "/api/pages":
                return self._json(200, self.server.page_list())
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
                left = length if length <= DRAIN else 0    # take what the browser is still sending and drop it:
                while left > 0:                            # on Windows an answer sent before that reaches no one
                    chunk = self.rfile.read(min(left, 65536))
                    if not chunk:
                        break
                    left -= len(chunk)
                raise _Refused(413, "more than 5 MB; split the text or the file")
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                raise _Refused(400, "the request body is not JSON") from None
            if not isinstance(body, dict):
                raise _Refused(400, "send a JSON object")
            path = urlsplit(self.path).path
            if path == "/api/paste":
                return self._json(200, self.server.paste(body))
            if path == "/api/upload":
                return self._json(200, self.server.upload(body))
            if path == "/api/run":
                return self._json(200, self.server.run(body))
            if path == "/api/sync":
                return self._json(200, self.server.sync_all(body))
            if path == "/api/move":
                return self._json(200, self.server.move(body))
            if path == "/api/rename":
                return self._json(200, self.server.rename(body))
            if path == "/api/chat/stream":
                return self._lines(self.server.chat_stream(body))
            if path == "/api/chat":
                return self._json(200, self.server.chat(body))
            if path == "/api/done":
                return self._json(200, self.server.done(body))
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
