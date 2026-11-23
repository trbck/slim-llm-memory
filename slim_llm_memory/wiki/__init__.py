"""An LLM-kept Markdown wiki on top of slim-llm-memory (``slim-memory wiki ...``).

The package root never imports this subpackage, and nothing in here needs more than the
standard library plus the core. Start at :mod:`.config` (``wiki.toml``) and :mod:`.sync`.
"""


class WikiError(Exception):
    """A problem the user can act on; the CLI prints it as one line and exits with 2."""
