"""How well does the wiki file notes and find them again? Scores a vault against an answer key.

    python examples/06_wiki_accuracy.py VAULT            # sync first (model calls), then score
    python examples/06_wiki_accuracy.py VAULT --no-sync  # score what is already filed

The answer key is ``VAULT/expected.json``:

    {"groups":    {"hiring": ["backend-role.md", ...], ...},   notes that belong together
     "seeded":    {"checkout": "features/checkout"},           groups whose topic name is fixed in wiki.toml
     "questions": [["How long was the database down?", "2026-11-03-db-outage.md"], ...]}

Filing is scored two ways. Grouping: each group's notes should share one topic, and no two groups
should share theirs. Seeded: a group with a fixed topic name must land in exactly that topic.
Search is scored as the share of questions whose note is the first hit, and within the first three.
"""
import json
import sys
import time
from collections import Counter
from pathlib import Path

from slim_llm_memory.wiki import config, sync
from slim_llm_memory.wiki.mcp import WikiTools
from slim_llm_memory.wiki.state import State

vault = Path(sys.argv[1]).expanduser()
cfg = config.load(vault)
key = json.loads((vault / "expected.json").read_text())

if "--no-sync" not in sys.argv:
    start = time.monotonic()
    print("sync:", sync.sync(cfg).to_dict(), f"in {time.monotonic() - start:.0f} s")

items = State.load(cfg.index_dir).items
topic_of = {Path(rec["source"]).name: rec["topic"] for rec in items.values()}

print("\nFILING")
majority, right, total = {}, 0, 0
for group, names in key["groups"].items():
    topics = [topic_of.get(n, "(not filed)") for n in names]
    majority[group] = Counter(topics).most_common(1)[0][0]
    for name, topic in zip(names, topics):
        mark = "ok " if topic == majority[group] else "OFF"
        print(f"  {mark} {group:12} {name:34} -> {topic}")
shared = {t for t, n in Counter(majority.values()).items() if n > 1}
for group, names in key["groups"].items():
    for name in names:
        total += 1
        right += topic_of.get(name) == majority[group] and majority[group] not in shared
print(f"  grouping: {right}/{total} notes sit with their group in a topic of its own"
      + (f"; topics shared by two groups: {sorted(shared)}" if shared else ""))
seeded = [(n, want) for g, want in key.get("seeded", {}).items() for n in key["groups"][g]]
if seeded:
    hit = sum(topic_of.get(n) == want for n, want in seeded)
    print(f"  seeded topic names: {hit}/{len(seeded)} notes in the exact topic named in wiki.toml")
print(f"  topics in use: {sorted(set(topic_of.values()))}")

print("\nSEARCH")
tools, first, top3, times = WikiTools(cfg, read_only=True), 0, 0, []
for question, want in key["questions"]:
    start = time.monotonic()
    hits = tools.search(question, k=3)["hits"]
    times.append(time.monotonic() - start)
    names = [Path(h["doc"]).name for h in hits]
    first += names[:1] == [want]
    top3 += want in names
    if names[:1] != [want]:
        print(f"  miss@1  {question!r}: wanted {want}, got {names}")
n = len(key["questions"])
times.sort()
print(f"  first hit right: {first}/{n}   in the first three: {top3}/{n}")
print(f"  time per search: median {times[n // 2] * 1000:.0f} ms, slowest {times[-1] * 1000:.0f} ms")
