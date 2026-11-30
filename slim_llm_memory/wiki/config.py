"""``wiki.toml``: where the vault is, which model does which job, and the action list."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from pathlib import Path

from . import WikiError, llms, notes

try:
    import tomllib as _toml
except ImportError:                                   # Python 3.10
    try:
        import tomli as _toml                         # type: ignore[no-redef]
    except ImportError:
        _toml = None                                  # type: ignore[assignment]

CONFIG_NAME = "wiki.toml"
JOBS = ("file", "summarize", "act")

TEMPLATE = '''# Wiki knowledge base. Commands: slim-memory wiki sync | run | serve | mcp | status

[vault]
folder = "_wiki"              # everything the wiki writes lives in this folder

[models]                      # one spec per job: claude, claude:<model>, ollama:<model>, or a [backends] name
file      = "claude"          # filing items into topics
summarize = "claude"          # topic pages
act       = "claude"          # default for actions
# "claude" sends note text to Anthropic. "ollama:qwen2.5:7b-instruct" keeps a job on this machine.

[index]
# auto: the embedder the index was built with; for a new wiki, the in-process ONNX model that fits the
# language of your notes when `pip install "slim-llm-memory[onnx]"` was done, else Ollama.
# Or name one: "onnx:minilm" (English), "onnx:multilingual", "ollama:nomic-embed-text".
embedder  = "auto"
min_score = 0.3

[sync]
parallel = 4                  # summaries and topic pages asked from the model at a time; filing stays one by one

# A long note (a meeting transcript, a mail thread) is filed in parts, so each part can go to its own
# topic. `over = 0` files every note whole.
# [split]
# over = 600                  # words; longer notes are cut
# part = 350                  # about this many words per part

# Connectors: any other model, used by its name in [models], an action or a theme.
# A command: the prompt arrives on stdin (or in place of {prompt}), the answer is read from stdout.
# [backends.droid]
# cmd = ["droid", "exec", "-"]
# [backends.codex]
# cmd = ["codex", "exec", "-"]
# A web endpoint in the OpenAI chat format: Azure OpenAI, OpenRouter, vLLM, LM Studio, Ollama's /v1.
# The key is read from the environment variable you name; it is never written here.
# [backends.company]
# url     = "https://llm.example.com/v1/chat/completions"
# model   = "gpt-4o"
# key_env = "COMPANY_LLM_KEY"
# key_header = "api-key"      # Azure; leave out for "Authorization: Bearer <key>"

# Optional seed topics. The filing model prefers these names and may add new ones.
# [topics]
# "features/checkout" = "Checkout flow: requirements, decisions, open points"
# "meetings"          = "Meeting notes and follow-ups"

[[sources]]
path = "."                    # this vault; the wiki folder itself is always skipped
include = ["**/*.md"]

# [[sources]]
# path = "~/workspace/some-repo"
# include = ["README.md", "docs/**/*.md", "src/**/*.py"]

[actions.next-steps-bpm]
role  = "Business process manager"
goal  = "Show next steps for features"
# scope = ["features/*"]      # topic globs; leave out for all topics
k     = 12

[actions.meeting-prep]
goal  = "Prepare {feature} to be presented at the next meeting"

# A theme is a point of view you can turn on any topic: `slim-memory wiki theme bpm-meeting-prep <topic>`.
[themes.bpm-meeting-prep]
role     = "Business process manager"
goal     = "Prepare me for a meeting about {topic}"
sections = ["Where it stands", "Decisions already made", "Open action items and who owns them",
            "Questions I should ask in the meeting", "Risks to raise"]
# topics = ["features/*"]     # topic globs this theme is meant for; leave out for any topic
# model  = "droid"            # a connector for this theme only

[actions.daily-digest]
role  = "Chief of staff"
goal  = "What came in, what was decided, who has to do what next"
days  = 1                     # only what was filed in the last day; run it from cron for a morning digest
'''


@dataclass(frozen=True)
class Source:
    label: str
    path: Path
    include: tuple[str, ...]


@dataclass(frozen=True)
class Action:
    name: str
    goal: str
    role: "str | None"
    scope: tuple[str, ...]
    k: int
    model: "str | None"
    days: "int | None" = None   # only what was filed in the last N days; None means everything


@dataclass(frozen=True)
class Theme:
    """A point of view that can be turned on any topic: who is reading, what they want, in which shape."""
    name: str
    goal: str                   # may hold {topic}
    role: "str | None"
    sections: tuple[str, ...]   # the headings of the page, in order; empty leaves the shape to the model
    topics: tuple[str, ...]     # topic globs the theme is meant for; empty means any topic
    k: int
    model: "str | None"
    days: "int | None" = None


@dataclass(frozen=True)
class Config:
    vault: Path
    models: dict[str, str]
    backends: dict[str, Any]    # name → ["program", "arg", ...] or {"url": ..., "model": ..., "key_env": ...}
    topics: dict[str, str]
    sources: tuple[Source, ...]
    actions: dict[str, Action]
    embedder: str
    min_score: float
    folder: str
    split_over: int = 600       # a note of more words than this is filed in parts, each into its own topic
    split_part: int = 350       # about how many words one part holds
    themes: dict[str, Theme] = field(default_factory=dict)
    parallel: int = 1           # how many summaries and topic pages are asked from the model at a time

    @property
    def wiki_dir(self) -> Path:
        return self.vault / self.folder

    @property
    def inbox_dir(self) -> Path:
        return self.wiki_dir / "inbox"

    @property
    def topics_dir(self) -> Path:
        return self.wiki_dir / "topics"

    @property
    def actions_dir(self) -> Path:
        return self.wiki_dir / "actions"

    @property
    def index_dir(self) -> Path:
        return self.wiki_dir / ".index"

    def ensure_dirs(self) -> None:
        for d in (self.inbox_dir, self.topics_dir, self.actions_dir, self.index_dir):
            d.mkdir(parents=True, exist_ok=True)


def _folder(raw: object) -> str:
    name = str(raw).strip()
    if not name or "/" in name or "\\" in name or name in (".", ".."):
        raise WikiError(f"{CONFIG_NAME}: [vault] folder must be one folder name, got {raw!r}")
    return name


def load(vault: "str | Path") -> Config:
    vault = Path(vault).expanduser().resolve()
    path = vault / CONFIG_NAME
    if not path.is_file():
        raise WikiError(f"no {CONFIG_NAME} in {vault}; run `slim-memory wiki init --vault {vault}` first")
    if _toml is None:
        raise WikiError("wiki needs Python 3.11+ or `pip install tomli`")
    try:
        raw = _toml.loads(path.read_text(encoding="utf-8"))
    except (_toml.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise WikiError(f"{CONFIG_NAME} cannot be read: {exc}") from None

    def table(value: object, where: str) -> dict:
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise WikiError(f"{CONFIG_NAME}: {where} must be a table")
        return value

    def strings(value: object, where: str) -> tuple[str, ...]:
        if isinstance(value, str):
            return (value,)
        if isinstance(value, list) and all(isinstance(v, str) for v in value):
            return tuple(value)
        raise WikiError(f"{CONFIG_NAME}: {where} must be a text or a list of texts")

    def number(value: object, where: str, kind: type) -> "int | float":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise WikiError(f"{CONFIG_NAME}: {where} must be a number, got {value!r}")
        return kind(value)

    backends = {}
    for name, entry in table(raw.get("backends"), "[backends]").items():
        entry = table(entry, f"[backends.{name}]")
        cmd = entry.get("cmd")
        if "url" in entry:                                 # a web endpoint in the OpenAI chat format
            if not isinstance(entry["url"], str) or not entry["url"].startswith(("http://", "https://")):
                raise WikiError(f"{CONFIG_NAME}: [backends.{name}] url must start with http:// or https://")
            if not isinstance(entry.get("model"), str) or not entry["model"]:
                raise WikiError(f"{CONFIG_NAME}: [backends.{name}] needs model = \"...\" next to url")
            if "key" in entry or "api_key" in entry:
                raise WikiError(f"{CONFIG_NAME}: [backends.{name}] must not hold the key itself; "
                                f"name an environment variable with key_env = \"...\"")
            backends[name] = {k: entry[k] for k in ("url", "model", "key_env", "key_header", "headers", "timeout")
                              if k in entry}
            continue
        if not isinstance(cmd, list) or not cmd or not all(isinstance(a, str) for a in cmd):
            raise WikiError(f"{CONFIG_NAME}: [backends.{name}] needs cmd = [\"program\", \"arg\", ...] "
                            f"or url = \"https://...\" with model = \"...\"")
        backends[name] = list(cmd)

    def model(spec: object, where: str) -> str:
        if not llms.known(spec, backends):                    # type: ignore[arg-type]
            raise WikiError(f"{CONFIG_NAME}: {where} names an unknown model {spec!r}; use claude, "
                            f"claude:<model>, ollama:<model> or a [backends] name")
        return str(spec)

    models_raw = table(raw.get("models"), "[models]")
    models = {}
    for job in JOBS:
        if job not in models_raw:
            raise WikiError(f"{CONFIG_NAME}: [models] needs `{job}`")
        models[job] = model(models_raw[job], f"[models] {job}")

    sources = []
    listed = raw.get("sources", [{"path": ".", "include": ["**/*.md"]}])
    if not isinstance(listed, list):
        raise WikiError(f"{CONFIG_NAME}: sources must be written as [[sources]] tables")
    for src in listed:
        src = table(src, "[[sources]]")
        p = Path(str(src.get("path", "."))).expanduser()
        p = p if p.is_absolute() else vault / p
        p = Path(p).resolve()
        label = str(src.get("label") or ("vault" if p == vault else p.name))
        taken = [s.label for s in sources]
        if label in taken or label == "inbox" or (label == "vault" and p != vault) or "/" in label or not label:
            raise WikiError(f"{CONFIG_NAME}: the source {p} needs its own `label = \"...\"`; "
                            f"{label!r} is taken or reserved (item names start with the label)")
        sources.append(Source(label, p, strings(src.get("include", ["**/*.md"]), f"[[sources]] include of {label}")))

    actions = {}
    for name, a in table(raw.get("actions"), "[actions]").items():
        a = table(a, f"[actions.{name}]")
        if not a.get("goal") or not isinstance(a["goal"], str):
            raise WikiError(f"{CONFIG_NAME}: [actions.{name}] needs a goal")
        k = number(a.get("k", 8), f"[actions.{name}] k", int)
        if k < 1:
            raise WikiError(f"{CONFIG_NAME}: [actions.{name}] k must be at least 1")
        days = int(number(a["days"], f"[actions.{name}] days", int)) if "days" in a else None
        if days is not None and days < 1:
            raise WikiError(f"{CONFIG_NAME}: [actions.{name}] days must be at least 1")
        actions[name] = Action(name=name, goal=a["goal"], role=str(a["role"]) if a.get("role") else None, days=days,
                               scope=strings(a.get("scope", []), f"[actions.{name}] scope"), k=int(k),
                               model=model(a["model"], f"[actions.{name}] model") if a.get("model") else None)

    themes = {}
    for name, t in table(raw.get("themes"), "[themes]").items():
        t = table(t, f"[themes.{name}]")
        if not t.get("goal") or not isinstance(t["goal"], str):
            raise WikiError(f"{CONFIG_NAME}: [themes.{name}] needs a goal")
        k = int(number(t.get("k", 10), f"[themes.{name}] k", int))
        days = int(number(t["days"], f"[themes.{name}] days", int)) if "days" in t else None
        if k < 1 or (days is not None and days < 1):
            raise WikiError(f"{CONFIG_NAME}: [themes.{name}] k and days must be at least 1")
        themes[name] = Theme(name=name, goal=t["goal"], role=str(t["role"]) if t.get("role") else None,
                             sections=strings(t.get("sections", []), f"[themes.{name}] sections"),
                             topics=strings(t.get("topics", []), f"[themes.{name}] topics"), k=k, days=days,
                             model=model(t["model"], f"[themes.{name}] model") if t.get("model") else None)

    index = table(raw.get("index"), "[index]")
    seeds = {}
    for seed, description in table(raw.get("topics"), "[topics]").items():
        cleaned = notes.clean_topic(seed)               # the same form the filing model's answers are brought to
        if not cleaned:
            raise WikiError(f"{CONFIG_NAME}: [topics] {seed!r} is not a usable topic name")
        seeds[cleaned] = str(description)
    split = table(raw.get("split"), "[split]")
    split_over = int(number(split.get("over", 600), "[split] over", int))
    split_part = int(number(split.get("part", 350), "[split] part", int))
    if split_over > 0 and split_part < 20:
        raise WikiError(f"{CONFIG_NAME}: [split] part must be at least 20 words")
    parallel = int(number(table(raw.get("sync"), "[sync]").get("parallel", 1), "[sync] parallel", int))
    if not 1 <= parallel <= 16:
        raise WikiError(f"{CONFIG_NAME}: [sync] parallel must be between 1 and 16")
    return Config(vault=vault, models=models, backends=backends, topics=seeds, split_over=split_over,
                  split_part=split_part, themes=themes, parallel=parallel,
                  sources=tuple(sources), actions=actions,
                  embedder=str(index.get("embedder", "ollama:nomic-embed-text")),
                  min_score=float(number(index.get("min_score", 0.3), "[index] min_score", float)),
                  folder=_folder(table(raw.get("vault"), "[vault]").get("folder", "_wiki")))


def init(vault: "str | Path") -> Path:
    """Write the template ``wiki.toml`` unless one exists, and create the wiki folders."""
    vault = Path(vault).expanduser().resolve()
    vault.mkdir(parents=True, exist_ok=True)
    path = vault / CONFIG_NAME
    if not path.exists():
        path.write_text(TEMPLATE, encoding="utf-8")
    try:
        load(vault).ensure_dirs()
    except WikiError:                                  # an existing config we cannot read: still make the default tree
        for d in ("inbox", "topics", "actions", ".index"):
            (vault / "_wiki" / d).mkdir(parents=True, exist_ok=True)
    return path
