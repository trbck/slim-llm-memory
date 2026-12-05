"""The pipeline: look for changes, file them, summarise, rewrite the pages that changed.

State is saved after every item, so a run that stops (a model that is down, Ctrl-C) loses nothing
and the next run carries on with what is left.
"""
from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

from . import WikiError, ingest, notes, organize, pages
from .config import Config
from .state import State, WikiLock

LOCK_WAIT = 60.0


@dataclass
class Report:
    filed: int = 0
    refreshed: int = 0
    removed: int = 0
    summarized: int = 0
    topics_written: int = 0
    skipped: list[tuple[str, str]] = field(default_factory=list)
    pending: int = 0
    llm_calls: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _needs_summary(state: State, doc: str) -> bool:
    return pages.needs_summary(state.items[doc])


def _source_text(cfg: Config, state: State, doc: str) -> "str | None":
    try:
        return ingest.body_of(cfg, state.items[doc])
    except (OSError, UnicodeDecodeError, KeyError):
        return None


def docs_of(state: State, note: str) -> list[str]:
    """The items a note was filed as: itself, or its parts when it was long."""
    return sorted(d for d, rec in state.items.items() if d == note or rec.get("base") == note)


def plan(cfg: Config) -> Report:
    """What a sync would do, as counts. Writes nothing and asks no model."""
    state = State.load(cfg.index_dir)
    scan = ingest.scan(cfg, state)
    unfiled = [i for i in scan.new if not notes.clean_topic(i.front.get("topic", ""))]
    touched = {i.doc for i in scan.new + scan.changed}
    summaries = len(touched | {d for d in state.items if d not in scan.removed and _needs_summary(state, d)})
    targets = {notes.clean_topic(i.front["topic"]) for i in scan.new if i not in unfiled}
    targets |= {state.items[i.doc]["topic"] for i in scan.changed}
    targets |= {state.items[d]["topic"] for d in scan.removed}
    targets |= {t for t in state.topics if pages.topic_stale(cfg, state, t)}
    return Report(skipped=scan.skipped, pending=len(scan.new) + len(scan.changed),
                  llm_calls=len(unfiled) + summaries + len(targets) + (1 if unfiled else 0))


class _Asker:
    """Model calls that touch no state, ``parallel`` at a time. With one, a call runs where it is asked
    for, so the calls keep the order they always had. Answers are taken into the state by the caller."""

    def __init__(self, parallel: int) -> None:
        self._pool = ThreadPoolExecutor(parallel, thread_name_prefix="wiki-ask") if parallel > 1 else None
        self._waiting: list[tuple[Future, Callable[[str], None]]] = []

    def ask(self, call: Callable[[], str], keep: Callable[[str], None]) -> None:
        if self._pool is not None:
            future = self._pool.submit(call)
        else:
            future = Future()
            try:
                future.set_result(call())
            except Exception as exc:
                future.set_exception(exc)
        self._waiting.append((future, keep))

    def take(self, *, wait: bool = False) -> int:
        """Keep the answers that have arrived (all of them with ``wait``). Returns how many. When a call
        failed, the others are kept first and then its error is raised."""
        kept, failed = 0, None
        for pair in list(self._waiting):
            future, keep = pair
            if not wait and not future.done():
                continue
            self._waiting.remove(pair)
            try:
                keep(future.result())
                kept += 1
            except Exception as exc:
                failed = failed or exc
        if failed is not None:
            raise failed
        return kept

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)


def _write_pages(cfg: Config, state: State, topics: "set[str] | None", report: Report,
                 asker: "_Asker | None" = None) -> None:
    own = asker is None
    asker = asker or _Asker(1)
    try:
        for topic in sorted(set(state.topics) if topics is None else topics):
            prompt = pages.topic_prompt(cfg, state, topic)
            if prompt is not None:
                asker.ask(lambda prompt=prompt: pages.ask_topic(cfg, prompt),
                          lambda answer, topic=topic: pages.keep_topic(cfg, state, topic, answer))
                report.topics_written += asker.take()
        report.topics_written += asker.take(wait=True)
    finally:
        if own:
            asker.close()
    rows = pages.ledger_rows(cfg, state)
    for topic in sorted(state.topics):                     # a ledger that changed shows on the page, no model asked
        pages.render_topic(cfg, state, topic, rows=rows)
    pages.write_index(cfg, state)
    pages.write_filing(cfg, state)
    pages.write_ledger(cfg, state)


def sync(cfg: Config, *, limit: "int | None" = None, only: "list[str] | None" = None) -> Report:
    """Bring the wiki up to date with the sources. ``only`` narrows the run to the named items."""
    cfg.ensure_dirs()
    report = Report()
    with WikiLock(cfg.index_dir, "sync", wait=LOCK_WAIT):
        state = State.load(cfg.index_dir)
        lib = organize.open_library(cfg, state)            # "auto" looks at the waiting notes to pick a model
        asker = _Asker(cfg.parallel)

        def summarize(doc: str, text: str) -> None:        # the answer comes while filing goes on
            prompt = pages.item_prompt(cfg, state, doc, text)
            asker.ask(lambda: pages.ask_item(cfg, prompt), lambda answer: pages.keep_item(state, doc, answer))

        def settle(*, wait: bool = False) -> None:
            try:
                kept = asker.take(wait=wait)
            except Exception:
                state.save()                               # what arrived before the call that failed
                raise
            if kept:
                report.summarized += kept
                state.save()

        try:
            wanted = None if only is None else set(only)
            scan = ingest.scan(cfg, state, text=True if wanted is None else wanted)
            report.skipped = scan.skipped
            new = [i for i in scan.new if wanted is None or i.doc in wanted or i.note in wanted]
            changed = [i for i in scan.changed if wanted is None or i.doc in wanted or i.note in wanted]
            new.sort(key=organize.note_date)                 # oldest first: a later note can settle an earlier one
            if limit is not None:
                new, left = new[:max(0, limit)], new[max(0, limit):]
                report.pending = len(left)
            touched: set[str] = set()
            asked: set[str] = set()                        # items whose summary is on its way

            if wanted is None:
                for doc in scan.removed:
                    touched.add(state.items[doc]["topic"])
                    organize.remove_item(cfg, state, lib, doc)
                    report.removed += 1
                state.save()

            for item, is_new in [(i, False) for i in changed] + [(i, True) for i in new]:
                if is_new:
                    touched.add(organize.file_item(cfg, state, lib, item))
                    report.filed += 1
                else:
                    touched.add(state.items[item.doc]["topic"])
                    touched.add(organize.refresh_item(cfg, state, lib, item))
                    report.refreshed += 1
                state.save()                               # filed: a later failure must not lose this
                if _needs_summary(state, item.doc):
                    asked.add(item.doc)
                    summarize(item.doc, item.text)
                    settle()

            for doc in sorted(state.items):                # left without a summary by an earlier, interrupted run
                note = state.items[doc].get("base") or doc
                if ((wanted is None or doc in wanted or note in wanted) and doc not in asked
                        and _needs_summary(state, doc)):
                    text = _source_text(cfg, state, doc)
                    if text is not None:
                        summarize(doc, text)
                        touched.add(state.items[doc]["topic"])
                        settle()
            settle(wait=True)

            _write_pages(cfg, state, None if wanted is None else touched, report, asker)
            state.last_sync = datetime.now().isoformat(timespec="seconds")
            report.llm_calls = report.summarized + report.topics_written + sum(
                1 for i in new if state.items[i.doc].get("reason") != "set in the note")
        except Exception:
            try:                                           # a call failed: keep the answers still on their way,
                asker.take(wait=True)                      # they are paid for
            except Exception:
                pass
            raise
        finally:
            asker.close()
            state.save()
            lib.close()
    return report


def status(cfg: Config) -> dict[str, Any]:
    state = State.load(cfg.index_dir)
    scan = ingest.scan(cfg, state, text=False)
    return {"vault": str(cfg.vault), "topics": len(pages.list_topics(cfg, state)), "items": len(state.items),
            "embedder": organize.embedder_spec(cfg) if state.items or cfg.embedder != "auto" else "auto",
            "pending": len(scan.new) + len(scan.changed), "last_sync": state.last_sync}


def _edit(cfg: Config, command: str, change) -> Any:
    """Run one hand correction under the lock, then rewrite the pages it touched."""
    cfg.ensure_dirs()
    with WikiLock(cfg.index_dir, command, wait=LOCK_WAIT):
        state = State.load(cfg.index_dir)
        lib = organize.open_library(cfg)
        try:
            result = change(state, lib)
            _write_pages(cfg, state, None, Report())
        finally:
            state.save()
            lib.close()
    return result


def move(cfg: Config, doc: str, topic: str) -> str:
    def change(state: State, lib) -> str:
        organize.move(cfg, state, lib, doc, topic)
        return state.items[doc]["topic"]
    return _edit(cfg, "move", change)


def set_done(cfg: Config, entry: str, done: bool = True) -> dict[str, Any]:
    """Tick one ledger entry off, or put it back. No model is asked."""
    cfg.ensure_dirs()
    with WikiLock(cfg.index_dir, "done", wait=LOCK_WAIT):
        state = State.load(cfg.index_dir)
        row = next((r for r in pages.ledger_rows(cfg, state) if r["id"] == entry), None)
        if row is None:
            raise WikiError(f"no such ledger entry: {entry} (ids are in the last column of ledger.md)")
        today = datetime.now().date().isoformat()
        if done:
            if state.reopened.pop(entry, None) is None and not row["done"]:
                state.done[entry] = today              # reopened before: the note that settled it counts again
        else:
            state.done.pop(entry, None)
            if row["done_by"]:                             # a later note settled it: the user's word wins
                state.reopened[entry] = today
        pages.render_topic(cfg, state, row["topic"])
        state.save()
        pages.write_ledger(cfg, state)
    return next(r for r in pages.ledger_rows(cfg, state) if r["id"] == entry)


def rename(cfg: Config, old: str, new: str) -> int:
    return _edit(cfg, "rename", lambda state, lib: organize.rename(cfg, state, lib, old, new))
