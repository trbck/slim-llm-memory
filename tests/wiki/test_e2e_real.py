"""One run against real models. Off by default: it needs Ollama and a logged-in ``claude`` CLI.

    SLIM_WIKI_REAL=1 python -m pytest tests/wiki/test_e2e_real.py -q -m real
    SLIM_WIKI_MODEL=ollama:qwen2.5:7b-instruct ...     # another model for all three jobs
"""
import os

import pytest

from slim_llm_memory.wiki import actions, config, sync

pytestmark = [pytest.mark.real,
              pytest.mark.skipif(os.environ.get("SLIM_WIKI_REAL") != "1", reason="set SLIM_WIKI_REAL=1 to run")]

NOTES = {
    "checkout-refunds.md": "Checkout: customers ask for a refund button on the card payment form. "
                           "Finance wants refunds capped at 30 days after purchase.",
    "checkout-saved-cards.md": "Checkout: saved cards are requested by returning customers. "
                               "Open point: which payment provider stores the card tokens.",
    "checkout-demo.md": "In the checkout demo the card payment failed twice with a timeout after 8 seconds.",
    "standup-monday.md": "Team standup, Monday: Ana is on holiday next week. The release moves to the 14th.",
    "standup-thursday.md": "Team standup, Thursday: the staging server was down for two hours. "
                           "Ben takes over the on-call rota.",
}


def test_real_models_end_to_end(tmp_path):
    model = os.environ.get("SLIM_WIKI_MODEL", "claude")
    (tmp_path / "wiki.toml").write_text(
        f'[models]\nfile = "{model}"\nsummarize = "{model}"\nact = "{model}"\n'
        '[index]\nembedder = "ollama:nomic-embed-text"\nmin_score = 0.0\n'
        '[[sources]]\npath = "."\ninclude = ["*.md"]\n')
    for name, text in NOTES.items():
        (tmp_path / name).write_text(text)
    cfg = config.load(tmp_path)

    report = sync.sync(cfg)
    assert report.filed == 5 and report.pending == 0
    assert len(list(cfg.topics_dir.glob("*.md"))) >= 2 and (cfg.wiki_dir / "index.md").exists()

    page = actions.run(cfg, goal="List the next steps for the checkout feature", role="Business process manager")
    text = page.read_text()
    assert "[1]" in text and "## Sources" in text

    again = sync.sync(cfg)
    assert (again.filed, again.summarized, again.topics_written) == (0, 0, 0)
