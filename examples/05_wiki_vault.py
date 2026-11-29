"""A wiki in a folder: three notes in, filed topics, topic pages and one cited action page out.

    python examples/05_wiki_vault.py                       # uses the `claude` CLI and Ollama embeddings
    python examples/05_wiki_vault.py ollama:qwen2.5:7b-instruct

Open the printed folder in Obsidian to read the result.
"""
import sys
import tempfile
from pathlib import Path

from slim_llm_memory.wiki import actions, config, sync

model = sys.argv[1] if len(sys.argv) > 1 else "claude"
vault = Path(tempfile.mkdtemp(prefix="wiki-vault-"))
(vault / "wiki.toml").write_text(f'''
[models]
file = "{model}"
summarize = "{model}"
act = "{model}"

[[sources]]
path = "."
include = ["*.md"]

[actions.next-steps-bpm]
role = "Business process manager"
goal = "Show next steps for features"
''')
(vault / "refunds.md").write_text("Customers ask for a refund button on the card payment form.")
(vault / "saved-cards.md").write_text("Returning customers want saved cards. Open: who stores the tokens?")
(vault / "standup.md").write_text("Standup: the release moves to the 14th. Ana is away next week.")

cfg = config.load(vault)
print("would cost:", sync.plan(cfg).llm_calls, "model calls")
print("sync:", sync.sync(cfg).to_dict())
print("index:", cfg.wiki_dir / "index.md")
print("action page:", actions.run(cfg, "next-steps-bpm"))
print("\nopen in Obsidian:", vault)
