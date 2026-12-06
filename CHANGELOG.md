# Changelog

## Unreleased

- Wiki front end, Ask view (`Alt+7`): the next steps of a role, read from the ledger without a model
  (everyone, an owner the ledger names, or a role from `wiki.toml`), and a chat that answers from that
  role's open entries and the notes, with each citation linked to its note. New routes: `/api/roles`,
  `/api/next`, `/api/chat`.
- Ask view: the answer appears while the model writes it (`ollama:` models; other backends still
  answer in one piece). New route `/api/chat/stream`, one JSON event per line: `sources`, `text`, `done`.
- Wiki front end: `f` filters the topics, pages, ledger and next steps; the status bar counts open and
  overdue steps; `n` and `/` put the cursor in their box from any view.
- Faster wiki sync: 400 notes with an instant model in 11.8 s instead of 32.9 s. The state file is
  written compact (it was the slow part: one indented dump per note), and filing a note builds the
  ledger of its own topic only. The changes page takes 16 ms instead of 49 ms.
- Faster queries over many topics: the readiness file of a topic is parsed once and read again only
  when it was replaced, and routing lists the topic folders without counting their documents. A
  question over 40 topics takes 108 ms instead of 293 ms, and the 400-note sync above takes about a
  third of the time it took before this change (8.0 s against 22.9 s, measured on a busy machine).
- Embeddings without Ollama: `pip install "slim-llm-memory[onnx]"`, then `embedder="onnx:minilm"`
  (English) or `"onnx:multilingual"` (multilingual-e5-small). A question is embedded in 7 to 30 ms
  instead of about 770 ms on a CPU.
- `embedder="auto"`: the embedder an index was built with; for a new index ONNX when installed, in
  the model that fits the language, else Ollama. New wiki vaults are set to `auto`, and
  `wiki status` names the embedder in use.

## 0.4.0 — 2026-11-30

- Wiki ledger: a later note settles an earlier open action, question or risk. The entry is ticked off
  with the note that did it and the reason; `wiki done <id> --undo` reopens it for good. No extra model
  call: the topic's open entries ride along with the summary and the topic page. Notes are filed
  oldest first.
- Wiki ledger: due dates as `YYYY-MM-DD` where the note allows it, overdue actions marked and listed
  first, `wiki ledger --owner/--topic/--overdue`.
- Wiki topic pages show what is open, what was decided and what was settled, from the ledger, and
  follow a tick without a model call. `wiki new` lists what the new notes settled.
- Wiki speed: the ledger of 6000 entries builds in 0.4 s (was 3 to 5 s).

## 0.3.0 — 2026-11-29

- **Wiki knowledge base** (`slim-memory wiki ...`, subpackage `slim_llm_memory.wiki`): an LLM-kept
  Markdown wiki inside an Obsidian vault. `sync` files new notes and pastes into topics, writes a page
  per topic and an ordered index; `run` answers a configured role and goal as a cited page; `serve` is
  a local keyboard-driven front end; `mcp` exposes search, topics, paste, sync and run to MCP clients.
  Models are pluggable per job: `claude` (the CLI), `ollama:<model>`, or any command-line tool.
  Hand edits are kept: text outside the generated block of a page survives, and `topic:` in a note's
  frontmatter decides where it is filed. Standard library only; the package root does not import it.
- Wiki: long notes are filed in parts; a ledger of action items, decisions, questions and risks;
  themes; connectors for any command-line model or OpenAI-format endpoint; `.vtt` transcripts.
- Wiki speed: a scan reads only files whose time or size changed (quiet scan of 2000 notes 309 ms →
  66 ms), and `[sync] parallel = N` asks for summaries and topic pages N at a time (a 40-note import
  40.9 s → 21.4 s at 4).
- The file lock, file replace and model commands no longer need POSIX (`slim_llm_memory.osfile`);
  `slim-memory` used to fail on import where `fcntl` does not exist.
- Windows: the store syncs and locks there too (the writer lock used to be a no-op), and the tests run
  on `windows-latest` in CI.
- Checkpointed indexing (`Topic.add(checkpoint_chunks=...)`) and a readiness gate that keeps retrieval
  off a store whose index run has not finished.

## 0.2.1 — 2026-09-14

Fixes from a review of 0.2.0, all with tests:

- MCP: a bad argument (unknown topic, empty text, `k < 1`) now reaches the client as a readable
  message instead of the SDK's generic "Error executing tool".
- `MemoryTools`: `recall`/`forget`/`answer` accept any spelling of a topic name that `remember`
  accepts (case, spaces, hyphens) and label hits and results with the topic's display name; `k` is
  validated; `dispatch()` rejects unknown and missing arguments by name; `answer()` no longer
  forwards arbitrary keyword arguments (a `stream=True` used to crash it).
- Topic names are slugged without a leading `_` or `.`, so an agent-chosen `_archive` or
  `.hidden` can no longer write a store into the library's own folders.
- Unnamed notes are keyed by 12 hex digits of their hash instead of 6 (silent overwrite of a
  different note after a few thousand notes).
- `Topic.add({doc: ""})` raises instead of silently deleting the doc's chunks; empty files in a
  folder still sync as before.
- Enrichment: when a chunk's text changes, the graph edges extracted from the old text are
  removed and the doc's `mentions` edges are rebuilt; a later `add(enrich=...)` re-extracts for
  chunks that carry no entities even when their text is unchanged.

## 0.2.0 — 2026-09-14

- New: `MemoryTools` — remember / recall / forget / answer / topics with JSON in and JSON out,
  plus `dispatch(name, args)`; `anthropic_tools()` and `openai_tools()` emit the tool definitions.
- New: `slim-memory-mcp`, an MCP server over the same five verbs (`pip install slim-llm-memory[mcp]`).
- New: `to_dict()` on `Result`, `Hit`, `Answer`, `Report`, `Route` and `Added`.
- New: `docs/llms.txt`, the whole API on one page for coding agents; shipped in the sdist.
- Fix: re-adding an unchanged document (re-indexing a folder, say) dropped the entities that
  `add(enrich=...)` had extracted for its chunks, because the meta-only update replaced the
  metadata wholesale. Entities now survive as long as the chunk text is unchanged.
- Docs: five use-case notebooks (`notebooks/1*_usecase_*.ipynb`): codebase Q&A, support ticket
  triage, agent memory across restarts, a judged semantic cache, notes housekeeping.

## 0.1.1 — 2026-09-13

- Fix: `Topic.add()` raised `ImportError` on a plain install (no `[graph]` extra) when a
  document contained a `[[wikilink]]` to another document in the store. The documents were
  saved, but the call failed. Links are now skipped when networkx is missing.
- Docs: README rewritten, quickstart first; benchmark tables moved to `docs/BENCHMARKS.md`.

## 0.1.0 — 2026-09-13

First packaged release.

- `Memory`: persistent vector index — hash-skip upsert, cosine search, atomic flush.
- `topic()` / `library()`: per-topic stores and a database of topics with routing.
- Hybrid retrieval (BM25 + embeddings), adaptive cross-encoder reranking (`rerank="auto"`).
- Grounded answers with validated `[n]` citations; `evaluate()` for MRR/recall.
- Extras: `graph`, `rerank`, `obsidian`. `gemini` and `anthropic` are declared but not implemented yet.
