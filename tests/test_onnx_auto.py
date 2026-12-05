"""The in-process ONNX embedder and ``embedder="auto"``. Offline: the model and tokenizer are stand-ins."""
import os

import numpy as np
import pytest

from slim_llm_memory import embed, topic
from slim_llm_memory.embed import Embedder, EmbedderError

ENGLISH = ["The meeting is on Monday and we have to send the report to the team for review."] * 3
GERMAN = ["Die Besprechung ist am Montag und wir müssen den Bericht an das Team schicken."] * 3


class _Row:
    def __init__(self, text, width):
        words = text.split()
        self.ids = [len(w) for w in words] + [0] * (width - len(words))
        self.attention_mask = [1] * len(words) + [0] * (width - len(words))
        self.type_ids = [0] * width


class _Tokenizer:
    def __init__(self):
        self.seen = []

    def encode_batch(self, texts):
        self.seen.append(list(texts))
        width = max(len(t.split()) for t in texts)
        return [_Row(t, width) for t in texts]


class _Session:
    """Every token becomes a vector of its id in the first place and 1 in the second; padding is noise."""

    def __init__(self):
        self.feeds = []

    def run(self, _, feed):
        self.feeds.append(sorted(feed))
        ids = feed["input_ids"].astype(np.float32)
        hidden = np.stack([ids, np.ones_like(ids), np.zeros_like(ids)], axis=2)
        hidden[feed["attention_mask"] == 0] = 99.0
        return [hidden]


def stand_in(model="minilm", inputs=("input_ids", "attention_mask", "token_type_ids")):
    e = Embedder.onnx(model)
    e._session, e._tokenizer, e._inputs = _Session(), _Tokenizer(), list(inputs)
    return e


def test_vectors_are_the_mean_of_the_real_tokens_at_unit_length():
    e = stand_in()
    a, b = np.array(e.embed(["aa bbbb", "c"]))
    assert np.allclose(a, np.array([3, 1, 0]) / np.sqrt(10)) and np.allclose(b, np.array([1, 1, 0]) / np.sqrt(2))
    assert e.embed([]) == [] and e.name == "onnx:minilm" and e.dim == 384


def test_batches_the_marker_of_the_multilingual_model_and_only_the_inputs_the_model_has():
    e = stand_in("multilingual", inputs=("input_ids", "attention_mask"))
    e.batch_size = 2
    assert len(e.embed(["a", "b", "c"])) == 3
    assert e._tokenizer.seen == [["query: a", "query: b"], ["query: c"]]
    assert e._session.feeds == [["attention_mask", "input_ids"]] * 2


def test_unknown_model_names_and_folders_without_a_model_say_what_is_wrong(tmp_path):
    with pytest.raises(ValueError, match="unknown ONNX model"):
        Embedder.onnx("no-such-alias")
    pytest.importorskip("onnxruntime")
    with pytest.raises(EmbedderError, match="has no model.onnx"):
        Embedder.onnx(str(tmp_path))


def test_without_the_packages_the_error_says_how_to_install_them(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "onnxruntime", None)    # as if it were not installed
    with pytest.raises(EmbedderError, match=r'pip install "slim-llm-memory\[onnx\]"'):
        Embedder.onnx("minilm").embed(["x"])


def test_a_model_that_cannot_be_fetched_names_the_folder_to_fill_by_hand(tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    import httpx

    def refuse(*args, **kwargs):
        raise httpx.ConnectError("no way out")
    monkeypatch.setattr(httpx, "stream", refuse)
    e = Embedder.onnx("minilm", cache=tmp_path / "m")
    with pytest.raises(EmbedderError, match="put model.onnx and tokenizer.json into"):
        e.embed(["x"])
    assert not list((tmp_path / "m").glob("*.part"))


def test_specs():
    assert Embedder.make("noop:8").name == "noop:8" and Embedder.make("ollama").name == "ollama:nomic-embed-text"
    assert Embedder.make("onnx").name == "onnx:minilm" and Embedder.make("onnx:multilingual").name == "onnx:multilingual"
    with pytest.raises(ValueError, match="'auto'"):
        Embedder.make("word2vec")


def test_the_language_of_a_sample_decides_the_model(monkeypatch):
    assert embed.looks_english(ENGLISH) and not embed.looks_english(GERMAN)
    assert not embed.looks_english([]) and not embed.looks_english(["too short"])
    assert not embed.looks_english(["the and of to is that for with " * 3 + "ż ó ł ę ą ś ć ń " * 3])
    monkeypatch.setattr(embed, "onnx_available", lambda: True)
    assert (embed.pick(ENGLISH), embed.pick(GERMAN), embed.pick(None)) == ("onnx:minilm", "onnx:multilingual", "onnx:multilingual")
    monkeypatch.setattr(embed, "onnx_available", lambda: False)
    assert embed.pick(ENGLISH) == "ollama:nomic-embed-text"


def test_auto_keeps_the_embedder_an_index_was_built_with(tmp_path, monkeypatch):
    with topic("t", path=tmp_path / "i", embedder="noop:16") as t:
        t.add({"a": "alpha beta"})
    assert embed.recorded(tmp_path / "i") == "noop:16" and embed.recorded(tmp_path) == "noop:16"
    assert embed.recorded(tmp_path / "nothing") is None and embed.recorded(None) is None
    monkeypatch.setattr(embed, "pick", lambda sample=None: "noop:32")
    with topic("t", path=tmp_path / "i", embedder="auto") as t:
        assert t.memory.embedder.name == "noop:16" and t.ask("alpha", k=1)
    with topic("new", path=tmp_path / "j", embedder="auto") as t:
        assert t.memory.embedder.name == "noop:32"


@pytest.mark.skipif(os.environ.get("SLIM_ONNX_REAL") != "1", reason="set SLIM_ONNX_REAL=1: fetches two models")
def test_real_models_rank_the_right_text_first():
    for model, texts in (("minilm", ["How do I get my money back?", "Refunds are issued within 30 days.",
                                     "The staging server was down."]),
                         ("multilingual", ["Wie bekomme ich mein Geld zurück?",
                                           "Rückerstattungen erfolgen innerhalb von 30 Tagen.",
                                           "Der Server war zwei Stunden nicht erreichbar."])):
        q, right, wrong = np.array(Embedder.onnx(model).embed(texts))
        assert q @ right > q @ wrong and abs(np.linalg.norm(q) - 1) < 1e-4


