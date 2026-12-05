"""Embedder factories — ``noop`` for tests, ``ollama`` for local embeddings.

The ``Embedder`` abstract is dead simple: a name, a dim, and an
``embed(texts) -> list[list[float]]`` synchronous method. Async
wrappers are the caller's job (asyncio.to_thread).

Two factories ship in phase 1:

    Embedder.noop(dim=384)
        Deterministic SHA-256-derived float32 vectors. Used by tests
        so they can run with zero network and zero models. Same text
        always produces the same vector, so equality assertions work.

    Embedder.ollama(model="nomic-embed-text", base_url=..., timeout=60)
        Calls the Ollama HTTP API at ``{base_url}/api/embed`` with a
        batched payload. Default base_url is the Ollama default
        (http://localhost:11434). Lazy-imports httpx.

``Embedder.gemini`` lives in phase 2 and isn't shipped here.
"""

from __future__ import annotations

import os
from pathlib import Path

import hashlib
from abc import ABC, abstractmethod


class EmbedderError(RuntimeError):
    """Raised when an embedder cannot return vectors."""


class Embedder(ABC):
    """The whole interface a callable embedder must satisfy."""

    name: str
    dim: int

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one vector per input text, in order. Raise ``EmbedderError``
        on any failure that left the batch unfulfilled.
        """
        raise NotImplementedError

    # ─── factories ────────────────────────────────────────────────────────

    @staticmethod
    def noop(dim: int = 384) -> "Embedder":
        return _NoopEmbedder(dim=dim)

    @staticmethod
    def ollama(
        model: str = "nomic-embed-text",
        base_url: str = "http://localhost:11434",
        timeout: float = 60.0,
        batch_size: int = 16,
    ) -> "Embedder":
        """``batch_size`` texts per HTTP request; ``timeout`` applies per request."""
        return _OllamaEmbedder(model=model, base_url=base_url, timeout=timeout, batch_size=batch_size)

    @staticmethod
    def onnx(model: str = "minilm", cache: "str | os.PathLike | None" = None, batch_size: int = 32) -> "Embedder":
        """A sentence model run inside this process with ONNX Runtime: no server.

        ``model`` is ``minilm`` (English, all-MiniLM-L6-v2, 90 MB), ``multilingual``
        (about 100 languages, multilingual-e5-small, 118 MB), a Hugging Face
        repository that holds ``onnx/model.onnx`` and ``tokenizer.json``, or a
        folder that holds ``model.onnx`` and ``tokenizer.json``. Needs
        ``pip install "slim-llm-memory[onnx]"``. The model file is fetched once.
        """
        return _OnnxEmbedder(model=model, cache=cache, batch_size=batch_size)

    @staticmethod
    def make(spec: "str | Embedder", *, ollama_url: str = "http://localhost:11434",
             path: "str | os.PathLike | None" = None, sample: "list[str] | None" = None) -> "Embedder":
        """An embedder from its spec: ``ollama[:model]``, ``onnx[:model]``, ``noop[:dim]`` or ``auto``.

        ``auto`` takes the embedder the index at ``path`` was built with. For a
        new index it picks one: ONNX when it is installed (the English model
        when ``sample`` reads as English, else the multilingual one), else Ollama.
        """
        if isinstance(spec, Embedder):
            return spec
        if str(spec) == "auto":
            spec = recorded(path) or pick(sample)
        kind, _, arg = str(spec).partition(":")
        if kind == "ollama":
            return Embedder.ollama(arg or "nomic-embed-text", base_url=ollama_url)
        if kind == "onnx":
            return Embedder.onnx(arg or "minilm")
        if kind == "noop":
            return Embedder.noop(int(arg or 384))
        raise ValueError(f"unknown embedder {spec!r}: use 'auto', 'ollama[:model]', 'onnx[:model]', "
                         f"'noop[:dim]' or an Embedder")



# ─── noop ─────────────────────────────────────────────────────────────────

class _NoopEmbedder(Embedder):
    """Deterministic embedder for tests. Pure stdlib.

    Algorithm: SHA-256 of the text → repeat & truncate to ``dim`` bytes
    → unpack as float32 → normalise to unit length. Same text always
    yields the same vector, so test assertions are stable.
    """

    def __init__(self, dim: int = 384) -> None:
        if dim <= 0 or dim > 8192:
            raise ValueError("dim must be in 1..8192")
        self.dim = dim
        self.name = f"noop:{dim}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for t in texts:
            seed = hashlib.sha256((t or "").encode("utf-8")).digest()
            # Stretch via repeated SHA-256 to fill ``dim`` bytes.
            buf = bytearray()
            cur = seed
            while len(buf) < self.dim:
                buf.extend(cur)
                cur = hashlib.sha256(cur).digest()
            # Each byte → float in [-1, 1) — bounded, deterministic, never
            # NaN or inf. (Raw-byte reinterpret as float32 produces NaN
            # bit patterns ~1% of the time, which breaks cosine maths.)
            vals = [(b - 127.5) / 127.5 for b in buf[:self.dim]]
            # Normalise to unit length so cosine math stays sane.
            norm = sum(v * v for v in vals) ** 0.5
            if norm == 0:
                vals = [1.0 / (self.dim ** 0.5)] * self.dim
                norm = 1.0
            out.append([v / norm for v in vals])
        return out


# ─── ollama ───────────────────────────────────────────────────────────────

# Models we know about — used only as a hint when probing dim. Ollama
# doesn't return dim in the embed response on older versions, so the first
# successful embed call sets the dim on the instance.
_KNOWN_OLLAMA_DIMS: dict[str, int] = {
    "nomic-embed-text": 768,
    "mxbai-embed-large": 1024,
    "all-minilm": 384,
}


class _OllamaEmbedder(Embedder):
    def __init__(self, model: str, base_url: str, timeout: float, batch_size: int = 16) -> None:
        if not model or not isinstance(model, str):
            raise ValueError("model must be a non-empty string")
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        self.batch_size = int(batch_size)
        self.name = f"ollama:{model}"
        self.dim = _KNOWN_OLLAMA_DIMS.get(model, 0)
        self._http = None  # lazy

    def _client(self):
        if self._http is None:
            import httpx
            self._http = httpx.Client(timeout=self.timeout)
        return self._http

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        # One HTTP request per ``batch_size`` texts: a CPU-only Ollama embeds
        # ~100-word chunks at roughly 0.5–1 s each, so an unbounded batch of a
        # whole corpus would blow the per-request timeout.
        out: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            out.extend(self._embed_batch(texts[start:start + self.batch_size]))
        return out

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        # Ollama /api/embed accepts {"model": ..., "input": [str|list]}.
        payload = {"model": self.model, "input": texts}
        try:
            resp = self._client().post(f"{self.base_url}/api/embed", json=payload)
        except Exception as exc:
            raise EmbedderError(f"ollama transport error: {exc}") from exc

        if resp.status_code != 200:
            raise EmbedderError(
                f"ollama returned {resp.status_code}: {resp.text[:200]}"
            )
        try:
            data = resp.json()
        except Exception as exc:
            raise EmbedderError(f"ollama returned non-JSON: {exc}") from exc

        # Newer Ollama: {"embeddings": [[...], [...]]}
        # Older: {"embedding": [...]} (single).  Normalise both.
        embeddings = data.get("embeddings")
        if embeddings is None and "embedding" in data:
            embeddings = [data["embedding"]]
        if not isinstance(embeddings, list) or len(embeddings) != len(texts):
            raise EmbedderError(
                f"ollama returned {len(embeddings) if isinstance(embeddings, list) else '?'} "
                f"vectors for {len(texts)} inputs"
            )

        # Set dim from the first successful response if we didn't know it.
        if self.dim == 0 and embeddings and isinstance(embeddings[0], list):
            self.dim = len(embeddings[0])

        # Validate shape.
        if self.dim:
            for i, v in enumerate(embeddings):
                if not isinstance(v, list) or len(v) != self.dim:
                    raise EmbedderError(
                        f"ollama returned mismatched vector at index {i} "
                        f"(expected dim {self.dim}, got {len(v) if isinstance(v, list) else type(v).__name__})"
                    )
        return embeddings  # type: ignore[return-value]


# ─── onnx ─────────────────────────────────────────────────────────────────

# alias → (repository, model file for x86, model file for ARM, tokenizer file, text put in front of every input)
# multilingual-e5-small expects a marker in front of each text. "query: " on both sides was measured against
# "passage: " for documents: no gain through the search the stores really use, so one marker it is.
_ONNX_MODELS: dict[str, tuple[str, str, str, str, str]] = {
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", "onnx/model.onnx", "onnx/model.onnx", "tokenizer.json", ""),
    "multilingual": ("intfloat/multilingual-e5-small", "onnx/model_qint8_avx512_vnni.onnx", "onnx/model.onnx",
                     "onnx/tokenizer.json", "query: "),
}
_HUB = "https://huggingface.co/{repo}/resolve/main/{file}"


def onnx_available() -> bool:
    from importlib.util import find_spec
    return find_spec("onnxruntime") is not None and find_spec("tokenizers") is not None


def _onnx_home() -> Path:
    return Path(os.environ.get("SLIM_MEMORY_ONNX_DIR") or Path.home() / ".cache" / "slim-llm-memory" / "onnx")


class _OnnxEmbedder(Embedder):
    """Mean-pooled, unit-length sentence vectors from a transformer exported to ONNX. The model is
    loaded on the first ``embed`` call, so opening an index costs nothing."""

    def __init__(self, model: str, cache: "str | os.PathLike | None" = None, batch_size: int = 32) -> None:
        if not model or not isinstance(model, str):
            raise ValueError("model must be a non-empty string")
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.model = model
        self.name = f"onnx:{model}"
        self.batch_size = int(batch_size)
        self.max_tokens = 256                              # a chunk of 120 words is about 200 tokens
        self.prefix = ""
        local = Path(model).expanduser()
        if local.is_dir():                                 # a folder the user filled by hand
            self.dir, self._files = local, None
        else:
            import platform
            repo, x86, arm, tokenizer, self.prefix = _ONNX_MODELS.get(
                model, (model, "onnx/model.onnx", "onnx/model.onnx", "tokenizer.json", ""))
            if model not in _ONNX_MODELS and model.count("/") != 1:
                raise ValueError(f"unknown ONNX model {model!r}: use {', '.join(_ONNX_MODELS)}, "
                                 f"'<owner>/<repository>' or a folder with model.onnx and tokenizer.json")
            arm_cpu = platform.machine().lower() in ("arm64", "aarch64")
            self.dir = Path(cache).expanduser() if cache else _onnx_home() / repo.replace("/", "--")
            self._files = {"model.onnx": _HUB.format(repo=repo, file=arm if arm_cpu else x86),
                           "tokenizer.json": _HUB.format(repo=repo, file=tokenizer)}
        self.dim = 384 if model in _ONNX_MODELS else 0
        self._session = None
        self._tokenizer = None
        self._inputs: list[str] = []
        if self.dim == 0:                                  # an index needs the size before the first text
            self._load()

    def _fetch(self, name: str, url: str) -> None:
        import httpx
        from . import osfile
        self.dir.mkdir(parents=True, exist_ok=True)
        part = self.dir / f"{name}.part"
        try:
            with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as resp:
                if resp.status_code != 200:
                    raise EmbedderError(f"HTTP {resp.status_code}")
                with open(part, "wb") as f:
                    for chunk in resp.iter_bytes(1 << 20):
                        f.write(chunk)
            osfile.replace(part, self.dir / name)
        except Exception as exc:
            part.unlink(missing_ok=True)
            raise EmbedderError(f"onnx: cannot fetch {url}: {exc}. Without a way out to huggingface.co, put "
                                f"model.onnx and tokenizer.json into {self.dir}") from exc

    def _load(self) -> None:
        if self._session is not None:
            return
        try:
            import onnxruntime
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise EmbedderError(f"onnx: {exc}. Install with: pip install \"slim-llm-memory[onnx]\"") from exc
        for name in ("model.onnx", "tokenizer.json"):
            if not (self.dir / name).is_file():
                if self._files is None:
                    raise EmbedderError(f"onnx: {self.dir} has no {name}")
                self._fetch(name, self._files[name])
        try:
            options = onnxruntime.SessionOptions()
            options.log_severity_level = 3
            session = onnxruntime.InferenceSession(str(self.dir / "model.onnx"), options,
                                                   providers=["CPUExecutionProvider"])
            tokenizer = Tokenizer.from_file(str(self.dir / "tokenizer.json"))
        except Exception as exc:
            raise EmbedderError(f"onnx: cannot load the model in {self.dir}: {exc}") from exc
        tokenizer.enable_truncation(max_length=self.max_tokens)
        tokenizer.enable_padding()
        self._inputs = [i.name for i in session.get_inputs()]
        size = session.get_outputs()[0].shape[-1]
        if isinstance(size, int) and size > 0:
            self.dim = size
        self._session, self._tokenizer = session, tokenizer

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        import numpy as np
        self._load()
        out: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            try:
                rows = self._tokenizer.encode_batch([self.prefix + (t or "") for t in texts[start:start + self.batch_size]])
                mask = np.array([r.attention_mask for r in rows], dtype=np.int64)
                feed = {"input_ids": np.array([r.ids for r in rows], dtype=np.int64), "attention_mask": mask,
                        "token_type_ids": np.array([r.type_ids for r in rows], dtype=np.int64)}
                hidden = self._session.run(None, {k: v for k, v in feed.items() if k in self._inputs})[0]
            except Exception as exc:
                raise EmbedderError(f"onnx: {self.model} failed on a batch: {exc}") from exc
            weights = mask[:, :, None].astype(np.float32)
            pooled = (hidden * weights).sum(axis=1) / np.maximum(weights.sum(axis=1), 1e-9)
            pooled /= np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
            out.extend(pooled.astype(np.float32).tolist())
        self.dim = self.dim or len(out[0])
        return out


# ─── auto ─────────────────────────────────────────────────────────────────

_ENGLISH = frozenset("the and of to is that for with this was are have not you from it on be as".split())


def looks_english(texts: "list[str] | None") -> bool:
    """True when the sample reads as English: common English words make up a good share of it and
    letters outside a to z are rare. An empty sample is not English: the multilingual model is the safe pick."""
    import re
    words = re.findall(r"[^\W\d_]+", " ".join(texts or [])[:200_000].lower())
    if len(words) < 20:
        return False
    plain = sum(1 for w in words if w.isascii())
    return sum(1 for w in words if w in _ENGLISH) / len(words) >= 0.10 and plain / len(words) >= 0.97


def recorded(path: "str | os.PathLike | None") -> "str | None":
    """The embedder an index at ``path`` (a store, or a folder of stores) was built with."""
    import json
    if not path:
        return None
    root = Path(path).expanduser()
    for manifest in [root / "manifest.json", *sorted(root.glob("*/manifest.json")), *sorted(root.glob("*/*/manifest.json"))]:
        try:
            name = json.loads(manifest.read_text(encoding="utf-8")).get("embedder", {}).get("name")
        except (OSError, ValueError, AttributeError):
            continue
        if name:
            return str(name)
    return None


def pick(sample: "list[str] | None" = None) -> str:
    """The embedder for a new index: ONNX when it is installed, in the model that fits the sample's
    language; else Ollama."""
    if onnx_available():
        return "onnx:minilm" if looks_english(sample) else "onnx:multilingual"
    return "ollama:nomic-embed-text"
