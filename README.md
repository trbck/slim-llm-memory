# slim-llm-memory

Local memory and retrieval for LLM apps. Put your notes or docs into a store, ask a
question, and get back the passages to paste into a prompt, or a cited answer from a
local model.

It needs only numpy and httpx. Embeddings come from [Ollama](https://ollama.com) on your
own machine. It is meant for personal projects and research code, up to about 50,000
passages per store, where one numpy array is fast enough and a vector database is
extra work.

## Install

```bash
pip install slim-llm-memory
ollama pull nomic-embed-text      # embeddings
ollama pull llama3.2:3b           # only needed for answer()
```

Python 3.10 or newer. Optional extras:

| Extra | Adds |
|---|---|
| `slim-llm-memory[onnx]` | embeddings inside the process, no Ollama (onnxruntime, tokenizers) |
| `slim-llm-memory[rerank]` | cross-encoder reranking (sentence-transformers) |
| `slim-llm-memory[graph]` | links between documents (NetworkX) |
| `slim-llm-memory[mcp]` | the `slim-memory-mcp` server for MCP clients |
| `slim-llm-memory[obsidian]` | experimental Obsidian vault ingest; Python API only, no command yet |

The `[gemini]` and `[anthropic]` extras are placeholders. No code uses them yet.

### Embeddings without Ollama

```bash
pip install "slim-llm-memory[onnx]"
```

| `embedder=` | Model | Runs | Use it for |
|---|---|---|---|
| `"ollama:nomic-embed-text"` (default) | nomic-embed-text | in Ollama | English; long texts |
| `"onnx:minilm"` | all-MiniLM-L6-v2, 90 MB | in the process | English |
| `"onnx:multilingual"` | multilingual-e5-small, 118 MB | in the process | any other language, or mixed |
| `"auto"` | picks one of the above | | when you do not want to choose |

`"auto"` works by what it is asked to do. Opening an existing index, it takes the embedder that
index was built with, so it never mixes two models. Creating a new one, it takes ONNX when the extra
is installed and Ollama when not. The wiki goes one step further: it reads the notes that wait and
takes the English model when they read as English, the multilingual one otherwise.

The model file is fetched from huggingface.co on first use and kept in
`~/.cache/slim-llm-memory/onnx` (`SLIM_MEMORY_ONNX_DIR` moves it). Behind a firewall, copy
`model.onnx` and `tokenizer.json` into a folder and pass `embedder="onnx:/path/to/folder"`.

An index belongs to the model that built it. To change the model, delete the index folder and add the
documents again. Score thresholds (`refuse_below`, `min_score`) belong to the model too:
multilingual-e5-small scores nearly everything between 0.75 and 0.9, so a threshold set for another
model filters nothing there. An ONNX model reads the first 256 tokens of a text, which covers the
default chunk of 120 words.

Measured on an 8-core CPU without a GPU ([details](docs/BENCHMARKS.md#embedders)): a question is
embedded in 7 to 30 ms with ONNX and about 770 ms with Ollama. On German questions the multilingual
model ranked the right document first for 9 of 12, nomic-embed-text for 4 of 12.

## Quickstart

```python
from slim_llm_memory import topic

t = topic("nginx")                  # a store in ~/.slim-llm-memory/topics/nginx
t.add("docs/nginx/")                # every .md, .txt and .rst file in the folder
r = t.ask("how do I enable TLS?")   # the best matching passages
print(r)                            # hits, scores and timings
print(r.context)                    # numbered passages, ready to paste into a prompt

print(t.answer("how do I enable TLS?"))   # a local model answers from those passages and cites them
```

`add` also takes a single file, raw text, or a `{name: text}` dict. Running it again only
re-embeds what changed, and `t.forget("old.md")` removes a document. To try the API
without Ollama, pass `embedder="noop"`: every call works, but the similarity scores mean
nothing.

## Many topics

A library is a folder of topics that you can search together.

```python
from slim_llm_memory import library

db = library()                          # ~/.slim-llm-memory/topics
db.topic("nginx").add("docs/nginx/")
db.topic("cooking").add({"pasta.md": "Boil 100 g pasta per person in salted water."})

print(db)                               # a table of topics
db.ask("how do I enable TLS?")          # searches every topic; each hit names its topic
db.ask("...", topics=["nginx"])         # search only some topics
db.archive("cooking")                   # hide from ask(); db.restore("cooking") brings it back
```

Once a library holds more than 50,000 passages, `ask` first picks the topics closest to
the question and searches only those. `db.route(question)` shows that choice on its own.

## Better results

By default `ask` combines embedding search with keyword search (BM25), so exact names,
numbers and file names still match. You can change that per call:

```python
t.ask(q, mode="dense")          # embeddings only
t.ask(q, mode="keyword")        # keywords only
t.ask(q, rerank=True)           # a cross-encoder re-reads the top candidates (needs [rerank])
t.ask(q, rerank="auto")         # the same, but only when the top results are close together
t.answer(q, refuse_below=0.4)   # refuse instead of answering when no passage is close enough
t.answer(q, rewrite=True)       # the model rewrites the question as a search query first
```

Measure on your own questions before you tune anything:

```python
from slim_llm_memory import evaluate

# each case: a question, and a word from the right passage (or its document name)
evaluate(t, [("which file is the commit point?", "manifest")], k=5)   # hit@1, hit@5, MRR
```

On eight questions about this repo's docs, the default search had the right passage in
its top 5 for 7 of them, and adding the reranker found all 8. `rerank="auto"` gave the same
answers as always reranking and was 4.8× faster. Tables and setup:
[docs/BENCHMARKS.md](https://github.com/trbck/slim-llm-memory/blob/main/docs/BENCHMARKS.md).

## Links, entities and chat history

```python
t.link("nginx.md", "certbot.md", relation="uses")   # needs [graph]
t.related("nginx.md")                               # similar and linked documents
t.add("docs/", enrich=True)                         # a local model extracts names and relations (slow, needs [graph])
t.ask(q, entity="Postgres")                         # only passages that mention Postgres

s = db.session("2026-09-13 refactor")               # a conversation you can search later
s.turn("user", "the flaky test was the shared tmp dir")
s.recall("why were tests flaky?")
s.history(5)                                        # the last 5 turns, in order
```

With `[graph]` installed, `[[wikilinks]]` in your documents become links when you add them.

## Derived indexes for read-only agents

Install the CLI and MCP adapter with `uv tool install -e ".[mcp]"` (or `pip install ".[mcp]"`).
Use code to own the indexed facts and give agents only the read verbs:

```sh
slim-memory index --path ~/notes-memory --topic project ./notes ./decisions.md
slim-memory-mcp --read-only --mode keyword --path ~/notes-memory
claude mcp add -s user memory -- slim-memory-mcp --read-only --mode keyword --path ~/notes-memory
```

`index` recursively reads UTF-8 `.md`, `.txt`, and `.rst` files, skipping hidden
folder entries; explicit file arguments can use any suffix. Document names are
absolute resolved source paths, so duplicate basenames stay distinct and recall
hits can be cited directly. It emits one JSON object:
`{"topic":"project","docs":2,"changed":2,"removed":0,"ms":12.3}`.
`docs`, `changed`, and `removed` count documents, including all existing documents
in the topic for `docs`. An unchanged run reports `changed: 0` and makes no
embedding calls. Changed documents reuse unchanged chunks. Indexed files that
no longer exist are removed; omitted live files and manually stored notes stay.
An empty file clears its indexed passages. A hidden per-topic source hash
manifest is replaced atomically after successful indexing, so interrupted runs
can be retried. CLI index writers are serialized with a library lock acquired
before opening a topic snapshot.

The CLI persists real embedding progress every four chunks. Set
`--checkpoint-chunks N` to a positive batch size when a slower embedder needs
smaller requests. After interruption, matching persisted chunks are skipped;
the old tail is removed when the full replacement succeeds. Before a changed
checkpointed document is mutated, `.checkpoint-state.json` marks it pending.
While any document is pending, the affected topic refuses cited retrieval with
an explicit **unavailable** error and retry/Grep guidance. Topic, library fan-out,
keyword/dense/hybrid retrieval and read-only MCP obey the same boundary; unrelated
topics can still be queried explicitly. An unavailable index is not a zero-hit
search. MCP `topics` marks affected entries with `state: pending` and pending
document names. CLI `eval` reports unavailable JSON and exits 2.

The guard survives interruption/restart and clears only for documents whose full
replacement, stale-tail pruning and graph work complete. Persisted embeddings
remain reusable on retry, including when the source reverts to its earlier hash.
A readiness epoch checked before/after retrieval detects an update that begins
and clears during a query. Unchanged adds do not rewrite readiness metadata or
re-embed. Programmatic `Topic.add` retains its single-update default of
`checkpoint_chunks=0`; opt in with `checkpoint_chunks=N` for bounded durable
batches.

This is a conservative topic-level availability boundary over resumable in-place
checkpoints. It does not stage a private generation, provide collection-wide
transactions, redesign store power-loss durability, or retroactively identify
partial stores written by older versions. Inspect/complete or archive any known
legacy incomplete topic before serving it with a new reader. Raw store inspection
remains possible for recovery; it is not the cited retrieval surface.

Evaluate recorded retrieval cases without a chat-model call:

```sh
slim-memory eval --path ~/notes-memory --topic project cases.jsonl --mode keyword -k 10
```

Each JSONL row is `{"question":"why?","doc":"/absolute/source.md"}` (optional
`ts` is ignored); `expect` can replace `doc` for the evaluator's existing text,
document-name, or ID-prefix matching. Output is
`{"mode":"keyword","n":30,"mrr":0.8,"hit1":0.7,"hitk":0.9}`.
Empty cases return zero metrics. `-k` defaults to 10 and must be positive.
Both commands accept `--path` (default `~/.slim-llm-memory/topics`), required
`--topic`, `--embedder` (default `ollama:nomic-embed-text`), and `--ollama-url`
(default `http://localhost:11434`). Offline tests and demos use `--embedder noop:64`.
Indexing changed content uses the chosen embedder; `keyword` retrieval uses BM25
and does not contact an embedding model. Dense and hybrid evaluation use it.

`MemoryTools(..., read_only=False, mode="hybrid")` preserves the writable default.
Modes are `dense`, `keyword`, and `hybrid`. Read-only objects reject `remember`
and `forget` with `PermissionError`, including through dispatch.
`mem.anthropic_tools()` and `mem.openai_tools()` filter schemas to the object's
permissions; module-level adapters accept `read_only=True` too. Recall includes
its effective `mode` in JSON. Answer uses the selected retrieval mode and still
requires a chat model unless it refuses for insufficient evidence. Keyword answers
require at least one lexical match and ignore the cosine `refuse_below` threshold;
dense and hybrid answers retain the cosine threshold. Keyword hit scores remain
zero rather than presenting invented cosine confidence.

The MCP flags `--read-only` (default off) and `--mode` (default `hybrid`) apply
the same policy. Read-only servers advertise only `recall`, `answer`, and `topics`,
release topic locks after each call, and reload updated indexes on the next call.
An indexing writer and a read can briefly contend; clients should fall back to
source-file search on a tool error and retry on their next turn.

Check this surface without network or model loading:
`uv run --extra test --extra mcp pytest -q tests/test_tools.py tests/test_cli.py tests/test_packaging.py`.
The full suite includes optional model-loading checks and is excluded by the
Helm integration plan.

## For agents: five tools, an MCP server, and an API sheet

An agent needs five verbs: remember, recall, forget, answer, topics. `MemoryTools` gives them
JSON in and JSON out, and the two helpers emit the tool definitions in the shape each API expects.

```python
from slim_llm_memory import MemoryTools, anthropic_tools, openai_tools

mem = MemoryTools()                                  # one library, ~/.slim-llm-memory/topics
mem.remember("prefs", "The user prefers dark mode.", name="theme")
mem.recall("what theme does the user like?", k=2)   # {"hits": [...], "context": "...", "ms": ...}
mem.dispatch("forget", {"topic": "prefs", "doc": "theme"})

tools = anthropic_tools()                            # or openai_tools(); pass as tools=...
```

The same five verbs as an MCP server, for Claude Code, Claude Desktop, Cursor and friends:

```bash
pip install "slim-llm-memory[mcp]"
claude mcp add memory -- slim-memory-mcp            # Claude Code
slim-memory-mcp --path ~/notes-memory --model qwen2.5:7b-instruct   # or configure by hand
```

Every result type (`Result`, `Hit`, `Answer`, `Report`, `Route`, `Added`) has `to_dict()`.
[docs/llms.txt](https://github.com/trbck/slim-llm-memory/blob/main/docs/llms.txt) is the whole API
on one page, written for a coding agent: paste it into the context of whatever is writing code
against this package.

## Wiki knowledge base

A Markdown wiki in an Obsidian vault that a model keeps in order. You paste or drop material in; it is
filed into topics, each topic gets a summary page, and named actions turn the wiki into a cited page
for a role and a goal ("next steps for features, as a business process manager").

```sh
slim-memory wiki init  --vault ~/vault      # writes wiki.toml and the _wiki/ folder
slim-memory wiki sync  --vault ~/vault --dry-run    # counts items and model calls first
slim-memory wiki sync  --vault ~/vault      # file, summarise, rewrite the pages that changed
slim-memory wiki run next-steps-bpm --vault ~/vault
slim-memory wiki run meeting-prep --feature "Card checkout" --vault ~/vault
slim-memory wiki run --goal "List open risks" --role "QA lead" --scope "features/*" --vault ~/vault
slim-memory wiki serve --vault ~/vault      # front end on http://127.0.0.1:8765
slim-memory wiki mcp   --vault ~/vault      # MCP server over stdio
```

Also: `status`, `move <item> <topic>` (pins the item there), `rename <old> <new>` (merges when the new
name exists), `ledger`, `done <id>`, `new --days 1`.

```
vault/
  (your notes, never changed)
  wiki.toml                 models, sources, seed topics, actions
  _wiki/
    inbox/                  one file per paste or upload (text: .md .txt .vtt)
    topics/<name>.md        summary, key points, what is open, decisions, what was settled, sources
    actions/<date>-<action>.md
    index.md                topics, most recently changed first
    filing.md               where each item went and why
    ledger.md               action items, decisions, open questions and risks, with owner and due date
    .index/                 search index and state; safe to delete, sync rebuilds it
```

```toml
[models]                      # one model per job
file      = "claude"          # claude, claude:<model>, ollama:<model>, or a [backends] name
summarize = "ollama:qwen2.5:7b-instruct"
act       = "claude"

[backends.droid]              # a connector: any command-line model, prompt on stdin, answer on stdout
cmd = ["droid", "exec", "-"]

[backends.company]            # a connector: any endpoint in the OpenAI chat format
url     = "https://llm.example.com/v1/chat/completions"
model   = "gpt-4o"
key_env = "COMPANY_LLM_KEY"   # the key is read from this environment variable, never from this file

[themes.bpm-meeting-prep]     # a point of view you can turn on any topic
role     = "Business process manager"
goal     = "Prepare me for a meeting about {topic}"
sections = ["Where it stands", "Decisions already made", "Open action items and who owns them",
            "Questions I should ask in the meeting", "Risks to raise"]
model    = "droid"            # optional: the connector that answers this theme

[topics]                      # optional seed names the filing model prefers
"features/checkout" = "Checkout flow: requirements, decisions, open points"

[[sources]]
path = "."
include = ["**/*.md"]

[actions.meeting-prep]
goal  = "Prepare {feature} to be presented at the next meeting"
scope = ["features/*"]

[actions.daily-digest]
goal  = "What came in, what was decided, who has to do what next"
days  = 1                     # only what was filed in the last day

[split]                       # optional; these are the defaults
over = 600                    # a note of more words is filed in parts, each into its own topic
part = 350

[sync]
parallel = 4                  # model calls at a time for summaries and topic pages; 1 when left out
```

- **Your edits are kept.** Generated text sits between `<!-- wiki:begin -->` and `<!-- wiki:end -->`;
  whatever you write above or below survives every rewrite. `topic: <name>` in a note's frontmatter
  files it there and pins it.
- **Meetings, mails and chats.** Paste the text, or add it as a text file (`.txt`, `.md`, or a `.vtt`
  transcript, which loses its timing lines). A long one is cut into parts of about 350 words, and each
  part is filed by what it is about, so one meeting can feed several topics. A text already filed under
  another name is skipped. Mail files, Word files and PDFs are not read.
- **Themes.** `slim-memory wiki theme bpm-meeting-prep features/search` (or `p` on a topic in the
  page) writes a cited page for that one topic: the theme's role and goal, its headings in order, from
  the topic's notes and its open ledger entries. `topics = ["features/*"]` limits a theme to matching
  topics, `days = N` to recent notes. `wiki theme` alone lists the themes.
- **Connectors.** A `[backends.<name>]` entry is either a command (`cmd`; put `{prompt}` in an argument
  for a CLI that does not read stdin) or a web endpoint (`url`, `model`, `key_env`, and
  `key_header = "api-key"` for Azure). Use its name in `[models]`, an action or a theme.
- **Ledger.** Filing a note also takes its action items, decisions, open questions and risks, each
  with owner and due date. A due date is written as `2026-12-05` when the note lets the model work it
  out (a note's day comes from `date:` in its frontmatter, a date in its file name, or the file's
  time), and an action past its date is marked overdue and listed first. They are listed in
  `ledger.md`, in the Ledger view, on each topic's page and by `wiki ledger` (`--owner`, `--topic`,
  `--overdue`). `wiki done <id>` (or `x` in the page) ticks one off; the tick survives syncs.
  An entry's wording decides its id, so a note rewritten in other words reopens it.
- **Later notes settle earlier ones.** When a note reports an action as done, answers an open question
  or removes a risk, the entry is ticked off with the note that did it and the reason, for example
  "Who approves invoices above 10,000 EUR? — settled by 2026-11-09 notes finance weekly: the CFO
  approves them". This costs no extra model call: the open entries of the topic ride along with the
  summary and the topic page. Notes are filed oldest first, and the topic page checks its notes
  together, so the order they arrive in does not matter. A decision is never settled. If the model got
  one wrong, `wiki done <id> --undo` reopens it and it stays open. On a test vault of 13 notes with 9
  settled points, the ledger went from 27 open entries to 15 open and 9 to 11 settled, none wrongly.
- **What is new.** `wiki new --days 1` prints what was filed lately, by topic, with the ledger entries
  that came with it and the ones those notes settled, and asks no model. An action with `days = N` works only from those notes. For a
  digest every morning: `0 7 * * 1-5 slim-memory wiki sync --vault ~/vault && slim-memory wiki run
  daily-digest --vault ~/vault` in cron.
- **Unchanged material costs nothing.** A second `sync` makes no model call and embeds nothing, and
  reads no file that kept its time and size. State is saved after every item, so an interrupted run
  continues where it stopped.
- **Speed is the model's speed.** A sync asks the model once to file an item, once to summarise it and
  once per topic page that changed. With `[sync] parallel = 4` the summaries and pages are asked for
  four at a time while filing goes on, which about halves a first import. A 7B model on a CPU takes
  minutes per call; use a hosted model, a company endpoint or a GPU for more than a few notes.
  Numbers: [docs/BENCHMARKS.md](docs/BENCHMARKS.md#wiki).
- **`claude` sends note text to Anthropic.** It runs as a plain text model: no tools, no MCP servers,
  none of your Claude Code hooks or settings. An `ollama:` model keeps a job on this machine.
- **Front end.** Six views: Inbox `Alt+1` (paste, add or drop text files), Topics `Alt+2` (`m` moves an
  item, `e` renames or merges a topic), Actions `Alt+3` (configured ones, or your own goal, role and
  days), Wiki `Alt+4` (every page formatted, links clickable, what is new), Ledger `Alt+5` and Ask
  `Alt+7`. `s` syncs, `f` filters the list of a view. A command palette on Ctrl/Cmd+K, `?` for all shortcuts, the view and selection in the address
  bar, light and dark. It listens on 127.0.0.1 only, has no login, and refuses requests from other
  sites; put a proxy with a login in front before reaching it from another machine.
- **Ask.** Pick whose next steps to see: everyone, an owner the ledger names, or a role an action or
  theme in `wiki.toml` carries (its steps are the open entries of the topics it covers). The steps come
  straight from the ledger, overdue first, with no model call; `x` ticks one off, `q` asks about it.
  A typed question (`/` puts the cursor there) is answered by the `act` model from that role's open
  entries and the passages a search finds, with each `[n]` linked to its note. With an `ollama:`
  model the answer appears while it is written. When the model fails,
  the page still lists what the wiki holds for the question. The conversation survives a reload.
- **MCP.** `claude mcp add wiki -- slim-memory wiki mcp --vault ~/vault` gives a client
  `wiki_search`, `wiki_topics`, `wiki_topic`, `wiki_actions`, `wiki_themes`, `wiki_ledger`,
  `wiki_changes`, `wiki_paste`, `wiki_sync`, `wiki_run`, `wiki_theme`, `wiki_done`. `--read-only`
  leaves out the last five. Needs `pip install "slim-llm-memory[mcp]"`.

Linux, macOS and Windows; the test suite runs on Linux and Windows on every change. Python 3.11+, or
3.10 with `pip install tomli`.

## Low-level API

`topic()` is built on `Memory`, a vector index for when you want to manage ids and
splitting yourself.

```python
from slim_llm_memory import Embedder, Memory

with Memory("./mymemory", Embedder.ollama("nomic-embed-text")) as mem:
    mem.upsert([
        {"id": "doc1", "text": "how to set up nginx", "meta": {"kind": "note"}},
        {"id": "doc2", "text": "buy milk",            "meta": {"kind": "shopping"}},
    ])                                          # embeds only new or changed text
    hits = mem.search("nginx tutorial", k=5, kinds={"note"}, min_score=0.55)
    groups = mem.find_duplicates(threshold=0.86)
```

`Memory` also has `neighbours(id)`, `search_vector(vec)`, `update_text(id, text)`,
`remove(id)`, `stats()` and `flush()`. `Embedder.noop()` gives offline vectors for tests.

## How your data is stored

Each store is a plain folder:

```
items.vN.jsonl    one line per item: id, text, content hash, metadata
vectors.vN.npy    the embeddings, one row per item
manifest.json     points at the current version
.lock             only one process writes to a folder at a time
```

A save writes new versioned files first and switches `manifest.json` over only once they
are complete. If the process crashes mid-save, the previous version still loads.

## Speed and limits

Search is one numpy scan: 0.3 ms over 1,000 passages, 2.4 ms over 10,000 and 12 ms over
50,000 (median, 8-core CPU). The slow step is Ollama embedding the question, about 1.2 to
1.5 s on that CPU without a GPU.

It is built for one process on one machine. When that stops being enough:

| When | Replace |
|---|---|
| search takes over 100 ms at your size | `index.py` with faiss (HNSW) |
| a second process needs to write | `store.py` with SQLite + sqlite-vss |
| more than 1M items | both, with a vector database such as Qdrant or Weaviate |

## Notebooks and examples

Start with the four hello notebooks. Each is about ten lines and needs Ollama running.

| Notebook | Shows |
|---|---|
| [00_hello_topic](https://github.com/trbck/slim-llm-memory/blob/main/notebooks/00_hello_topic.ipynb) | `topic()`, `.add()`, `.ask()` |
| [01_hello_library](https://github.com/trbck/slim-llm-memory/blob/main/notebooks/01_hello_library.ipynb) | many topics behind one handle, and `route()` |
| [02_hello_memory](https://github.com/trbck/slim-llm-memory/blob/main/notebooks/02_hello_memory.ipynb) | the low-level `Memory` API |
| [03_hello_answer](https://github.com/trbck/slim-llm-memory/blob/main/notebooks/03_hello_answer.ipynb) | a cited answer, and refusal |

Then the five use-case notebooks. Each builds one small application end to end and measures it.

| Notebook | Use case |
|---|---|
| [10_usecase_codebase_qa](https://github.com/trbck/slim-llm-memory/blob/main/notebooks/10_usecase_codebase_qa.ipynb) | ask a repo questions; dense vs keyword vs hybrid on identifiers, cited answer |
| [11_usecase_ticket_triage](https://github.com/trbck/slim-llm-memory/blob/main/notebooks/11_usecase_ticket_triage.ipynb) | route support tickets to an area, draft a reply, escalate with `refuse_below` |
| [12_usecase_agent_memory](https://github.com/trbck/slim-llm-memory/blob/main/notebooks/12_usecase_agent_memory.ipynb) | an agent that recalls facts and earlier turns, and survives a restart |
| [13_usecase_semantic_cache](https://github.com/trbck/slim-llm-memory/blob/main/notebooks/13_usecase_semantic_cache.ipynb) | cache expensive calls by meaning; choose the threshold from measured scores |
| [14_usecase_notes_housekeeping](https://github.com/trbck/slim-llm-memory/blob/main/notebooks/14_usecase_notes_housekeeping.ipynb) | re-index a notes folder cheaply, find duplicates, `related()` over `[[wikilinks]]`, `forget()` |

The longer notebooks in [notebooks/](https://github.com/trbck/slim-llm-memory/tree/main/notebooks)
measure things. `use_cases_demo` tests cited answers, paraphrased questions, other
languages and chat memory, and ends with a list of what is missing compared with a full
RAG stack.

Scripts in [examples/](https://github.com/trbck/slim-llm-memory/tree/main/examples):
`01_minimal.py` runs offline, `02_topic_context.py` is the full question-to-answer flow,
and `03_routing_bench.py` and `04_rerank_bench.py` produce the benchmark numbers.

## Development

```bash
git clone https://github.com/trbck/slim-llm-memory && cd slim-llm-memory
pip install -e ".[test]"
pytest          # no network needed; tests for extras you have not installed are skipped
```

Install the package instead of running with `PYTHONPATH=.`, which hides packaging bugs.

- [docs/IMPLEMENTATION.md](https://github.com/trbck/slim-llm-memory/blob/main/docs/IMPLEMENTATION.md): the original design plan
- [RELEASING.md](https://github.com/trbck/slim-llm-memory/blob/main/RELEASING.md): how to publish a new version
- [CHANGELOG.md](https://github.com/trbck/slim-llm-memory/blob/main/CHANGELOG.md): what changed

## License

MIT
