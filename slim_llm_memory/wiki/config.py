"""``wiki.toml``: where the vault is, which model does which job, and the action list."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from . import WikiError, llms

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
embedder  = "ollama:nomic-embed-text"
min_score = 0.3

# A command-line model: the prompt arrives on stdin, the answer is read from stdout.
# [backends.droid]
# cmd = ["droid", "exec", "-"]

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


@dataclass(frozen=True)
class Config:
    vault: Path
    models: dict[str, str]
    backends: dict[str, list[str]]
    topics: dict[str, str]
    sources: tuple[Source, ...]
    actions: dict[str, Action]
    embedder: str
    min_score: float
    folder: str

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

    backends = {name: [str(a) for a in (b.get("cmd") or [])] for name, b in (raw.get("backends") or {}).items()}
    for name, argv in backends.items():
        if not argv:
            raise WikiError(f"{CONFIG_NAME}: [backends.{name}] needs cmd = [\"program\", \"arg\", ...]")

    def model(spec: object, where: str) -> str:
        if not llms.known(spec, backends):                    # type: ignore[arg-type]
            raise WikiError(f"{CONFIG_NAME}: {where} names an unknown model {spec!r}; use claude, "
                            f"claude:<model>, ollama:<model> or a [backends] name")
        return str(spec)

    models_raw = raw.get("models") or {}
    models = {}
    for job in JOBS:
        if job not in models_raw:
            raise WikiError(f"{CONFIG_NAME}: [models] needs `{job}`")
        models[job] = model(models_raw[job], f"[models] {job}")

    sources = []
    for src in raw.get("sources") or [{"path": ".", "include": ["**/*.md"]}]:
        p = Path(str(src.get("path", "."))).expanduser()
        p = p if p.is_absolute() else vault / p
        p = Path(p).resolve()
        label = str(src.get("label") or ("vault" if p == vault else p.name))
        sources.append(Source(label, p, tuple(src.get("include") or ["**/*.md"])))

    actions = {}
    for name, a in (raw.get("actions") or {}).items():
        if not a.get("goal"):
            raise WikiError(f"{CONFIG_NAME}: [actions.{name}] needs a goal")
        scope = a.get("scope") or ()
        actions[name] = Action(name=name, goal=str(a["goal"]), role=a.get("role") or None,
                               scope=tuple([scope] if isinstance(scope, str) else scope), k=int(a.get("k", 8)),
                               model=model(a["model"], f"[actions.{name}] model") if a.get("model") else None)

    index = raw.get("index") or {}
    return Config(vault=vault, models=models, backends=backends,
                  topics={str(k): str(v) for k, v in (raw.get("topics") or {}).items()},
                  sources=tuple(sources), actions=actions,
                  embedder=str(index.get("embedder", "ollama:nomic-embed-text")),
                  min_score=float(index.get("min_score", 0.3)),
                  folder=_folder((raw.get("vault") or {}).get("folder", "_wiki")))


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
