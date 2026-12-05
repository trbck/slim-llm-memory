# Benchmarks

Everything here was measured on one 8-core CPU machine with Ollama running on the CPU
(no GPU). Re-run the scripts to get numbers for your own hardware.

## Retrieval accuracy

Eight questions about this repo's own docs, from `notebooks/accuracy_demo.ipynb`. Four of
them include the product name, which pulls the intro passages up and makes them harder.

| retrieval | hit@1 | hit@5 | MRR |
|---|---|---|---|
| dense | 0.38 | 0.62 | 0.47 |
| hybrid (default) | 0.38 | 0.88 | 0.56 |
| hybrid + cross-encoder rerank | 0.62 | 1.00 | 0.76 |

Passages are split at headings, about 120 words each with a 20-word overlap
(`topic(..., chunk_words=120, overlap=20)`). The notebook also runs a grid over chunk size,
overlap and the fusion weight, and it confirms those defaults. Tune for your own documents
with `evaluate()`.

## Adaptive reranking

`examples/04_rerank_bench.py`: 14 documents, 10 questions, `nomic-embed-text` embeddings
and the `bge-reranker-v2-m3` cross-encoder.

| policy | MRR | hit@1 | reranker calls | ms/query |
|---|---|---|---|---|
| off | 1.00 | 1.00 | 0 | 447 |
| auto | 1.00 | 1.00 | 0 of 10 | 749 |
| always | 1.00 | 1.00 | 10 | 3622 |

`auto` gave the same answers as `always` and was 4.8× faster. It compares the leader's lead
over the runner-up with the spread of the candidate pool, and skips the reranker when that
gap is at least `rerank_margin` (default 0.15).

With `--offline` (no network, a harder setup where plain retrieval gets one question
wrong), `auto` reranked 3 of 10 questions and reached the same MRR as `always`.

## Question to context, and search speed

`examples/02_topic_context.py` and `notebooks/topic_context_demo.ipynb`, using this repo's
docs as the topic.

| Step | Cost | Where the time goes |
|------|------|---------------------|
| Question → context (33 chunks) | 1.2 to 1.5 s | Ollama embedding the question: >99.9 %. Search: 0.2 to 0.5 ms |
| Re-index after one edit | 1 embed call | 32 chunks unchanged, 1 re-embedded |
| Search, 1k × 768 | 0.3 ms p50 / 1.3 ms p95 | numpy matrix-vector product + argpartition |
| Search, 10k × 768 | 2.4 ms p50 / 7.3 ms p95 | |
| Search, 50k × 768 | 12 ms p50 / 22 ms p95 | |

At this size the search is never the slow part; the embedding call is. With a GPU, a hosted
embedder or an in-process ONNX model, question-to-context time drops to tens of milliseconds.

## Embedders

Which document comes first for a question, by embedder. i7-9700, 8 cores, no GPU. "Vectors" ranks by
cosine alone; "with keywords" is `Topic.ask` as shipped (vectors and BM25 fused). English: the 14
documents and 10 questions of `examples/04_rerank_bench.py`. German: 12 short documents on four work
subjects and 12 questions worded differently from the documents, written for this comparison.

| Embedder | English, right one first | German, vectors | German, with keywords | One question |
|---|---|---|---|---|
| `ollama:nomic-embed-text` | 10 of 10 | 4 of 12 | 9 of 12 | about 770 ms |
| `onnx:minilm` | 10 of 10 | 5 of 12 | 10 of 12 | 7 to 15 ms |
| `onnx:multilingual` | 10 of 10 | 9 of 12 | 11 of 12 | 10 to 30 ms |

The English set is too easy to tell the models apart. The German set is small: one question is 8
points. Indexing 64 chunks of 120 words takes 2.4 s with `onnx:minilm`; loading a model takes 2 to 3 s
once per process.

In the wiki, the 13-note test vault (30 model calls with `claude`, 4 at a time) synced in 48 s with
`embedder = "auto"` (it chose `onnx:minilm`) and in 72 s with Ollama, run one after the other. Filing
(78 of 78 pairs) and the ledger were the same.

Tried and not kept: paraphrase-multilingual-MiniLM-L12-v2 as the multilingual model (German 6 of 12
by vectors, 10 of 12 with keywords), and marking documents with `passage: ` for multilingual-e5-small
(vectors 9 → 10 of 12, with keywords 11 → 10 of 12).

```bash
python examples/02_topic_context.py --fresh               # cold build, questions, scale table
python examples/02_topic_context.py --llm llama3.2:3b     # plus a grounded answer
```

## Wiki

What the wiki itself costs, without the model. `examples/07_wiki_stress.py` runs the front end against
a stand-in model that answers at once.

| Step | 200 notes | 2000 notes |
|---|---|---|
| Scan when nothing changed (every paste and every status poll pays this) | 6.5 ms | 66 ms |
| `status` while every note still waits to be filed | 7.1 ms | 72 ms |
| The same two before unchanged files were skipped | 33 ms, 24 ms | 309 ms, 238 ms |

Filing one pasted note while 200 wait costs about 26 ms of the wiki's own work (scan, index, state,
pages), measured with a model that answers at once inside the process; it was 34 ms before a paste's
sync stopped reading the other waiting pastes. 200 pastes from 20 clients at once are all accepted in about 3 s and all
filed; 400 malformed requests are refused and the server keeps answering.

What the model costs. Each new item is one call to file it and one to summarise it, and each topic that
changed is one call for its page.

| Run | Model | Time |
|---|---|---|
| 5 items (a transcript in 3 parts, a mail, a note): 2 filed, 5 summarised, 1 page | `claude`, one call at a time | 112 s, about 14 s per call |
| One action page from that wiki | `claude` | about 20 s |
| The same 5 items | `ollama:qwen2.5:7b-instruct` on the CPU | 3 filed after 25 minutes |
| First import of 40 notes, model answering in 0.5 s, 81 calls | `parallel = 1` | 40.9 s |
| | `parallel = 4` | 21.4 s |
| | `parallel = 8` | 21.5 s |

Parallel calls stop helping at about 4 because filing stays one by one: each choice of topic depends
on the topics that exist by then.

## Topic routing

`examples/03_routing_bench.py`: at 500 topics × 200 chunks, searching only the topics whose
centroid is closest to the question cut the search from about 40 ms to about 2 ms.
