from datetime import date

import pytest

from slim_llm_memory.wiki import WikiError, actions, config, llms, notes, pages, sync
from slim_llm_memory.wiki import cli as wiki_cli

BOTH = '{"topic": "features/checkout", "reason": "r"}\nLINE: Checkout line.\n## Summary\nCheckout summary text.'


@pytest.fixture
def cfg(vault, fake_llm):
    (vault / "a.md").write_text("The card payment form needs a refund button.")
    (vault / "c.md").write_text("Checkout must support saved cards.")
    (vault / "b.md").write_text("---\ntopic: meetings\n---\nStandup: discussed the roadmap.")
    fake_llm.default = BOTH
    cfg = config.load(vault)
    sync.sync(cfg)
    fake_llm.calls.clear()
    fake_llm.default = "ok [1]"
    return cfg


def test_scope_topics(cfg):
    from slim_llm_memory.wiki.state import State
    st = State.load(cfg.index_dir)
    assert actions.scope_topics(st, ("features/*",)) == ["features/checkout"]
    assert actions.scope_topics(st, ()) == ["features/checkout", "meetings"]
    assert actions.scope_topics(st, ("nothing/*",)) == []


def test_named_action_writes_cited_page(cfg, fake_llm):
    fake_llm.replies = ["Next: ship the card form [1]. Then test refunds [2] [99]."]
    p = actions.run(cfg, "next-steps-bpm")
    front, body = notes.split(p.read_text())
    assert p.parent == cfg.actions_dir and p.name == f"{date.today()}-next-steps-bpm.md"
    assert front["role"] == "Business process manager" and front["action"] == "next-steps-bpm"
    assert front["goal"] == "Show next steps for features" and front["model"] == "fake"
    assert "[99]" not in body and "ship the card form [1]" in body and "## Sources" in body
    assert "# Show next steps for features" in body
    prompt, system = fake_llm.calls[-1]
    assert system == "You are acting as Business process manager." and "Show next steps for features" in prompt
    assert "topic summary: features/checkout" in prompt and "Checkout summary text." in prompt
    assert "meetings" not in prompt and "roadmap" not in prompt


def test_sources_list_links_back(cfg, fake_llm):
    fake_llm.replies = ["Do it [1] [2]."]
    body = actions.run(cfg, "next-steps-bpm").read_text()
    sources = body.split("## Sources")[1]
    assert "1. [[_wiki/topics/features--checkout]]" in sources
    assert "[[a]]" in sources and "[[c]]" in sources and "[[b]]" not in sources


def test_param_fills_goal_and_filename(cfg, fake_llm):
    fake_llm.replies = ["Slides outline [1]."]
    p = actions.run(cfg, "meeting-prep", params={"feature": "Card Checkout"})
    assert p.name.endswith("-meeting-prep-card-checkout.md")
    assert "Prepare Card Checkout to be presented" in p.read_text()
    assert fake_llm.calls[-1][1] is None


def test_missing_param_names_it(cfg):
    with pytest.raises(WikiError, match="--feature"):
        actions.run(cfg, "meeting-prep")


def test_unknown_action(cfg):
    with pytest.raises(WikiError, match="next-steps-bpm"):
        actions.run(cfg, "nope")


def test_empty_scope_lists_topics(cfg, fake_llm):
    with pytest.raises(WikiError, match="features/checkout"):
        actions.run(cfg, goal="g", scope=("nothing/*",))


def test_goal_is_required_for_adhoc(cfg):
    with pytest.raises(WikiError, match="goal"):
        actions.run(cfg)


def test_uncited_answer_retried_then_fails_without_page(cfg, fake_llm):
    fake_llm.replies = ["no cites", "still none [77]"]
    with pytest.raises(WikiError, match="cited no sources"):
        actions.run(cfg, "next-steps-bpm")
    assert list(cfg.actions_dir.iterdir()) == [] and len(fake_llm.calls) == 2


def test_uncited_then_cited(cfg, fake_llm):
    fake_llm.replies = ["no cites", "Now cited [1]."]
    assert "Now cited [1]." in actions.run(cfg, "next-steps-bpm").read_text() and len(fake_llm.calls) == 2


def test_adhoc_goal_and_role(cfg, fake_llm):
    fake_llm.replies = ["Answer [1]."]
    p = actions.run(cfg, goal="What was discussed?", role="Product owner", scope=("meetings",))
    front, _ = notes.split(p.read_text())
    assert p.name == f"{date.today()}-adhoc-what-was-discussed.md" and front["role"] == "Product owner"
    assert "roadmap" in fake_llm.calls[-1][0]


def test_same_day_rerun_replaces_generated_part_only(cfg, fake_llm):
    fake_llm.replies = ["First answer [1].", "Second answer [1]."]
    p = actions.run(cfg, "next-steps-bpm")
    p.write_text(p.read_text() + "\nMy remark for the meeting.\n")
    assert actions.run(cfg, "next-steps-bpm") == p
    text = p.read_text()
    assert "Second answer [1]." in text and "First answer" not in text
    assert text.index(pages.END) < text.index("My remark for the meeting.")
    assert len(list(cfg.actions_dir.iterdir())) == 1


def test_action_model_overrides_default(cfg, fake_llm, vault):
    seen = []
    llms.register("other", lambda prompt, system, timeout: seen.append(prompt) or "Other says [1].")
    try:
        (vault / "wiki.toml").write_text((vault / "wiki.toml").read_text().replace(
            'goal = "Prepare {feature}', 'model = "other"\ngoal = "Prepare {feature}'))
        cfg2 = config.load(vault)
        p = actions.run(cfg2, "meeting-prep", params={"feature": "X"})
        assert seen and fake_llm.calls == [] and notes.split(p.read_text())[0]["model"] == "other"
    finally:
        llms.unregister("other")


def test_list_actions(cfg):
    acts = {a["name"]: a for a in actions.list_actions(cfg)}
    assert acts["meeting-prep"]["params"] == ["feature"] and acts["next-steps-bpm"]["params"] == []
    assert acts["next-steps-bpm"]["role"] == "Business process manager"


def test_cli_run_collects_params(cfg, fake_llm, capsys, vault):
    fake_llm.replies = ["Outline [1]."]
    assert wiki_cli.main(["run", "meeting-prep", "--feature", "X Y", "--vault", str(vault)]) == 0
    out = capsys.readouterr().out.strip()
    assert out.endswith("-meeting-prep-x-y.md") and "Prepare X Y to be presented" in open(out).read()


def test_cli_run_adhoc(cfg, fake_llm, capsys, vault):
    fake_llm.replies = ["Answer [1]."]
    assert wiki_cli.main(["run", "--goal", "List risks", "--role", "QA lead", "--scope", "features/*",
                          "--vault", str(vault)]) == 0
    assert capsys.readouterr().out.strip().endswith("-adhoc-list-risks.md")


def test_two_adhoc_goals_on_one_day_get_two_pages(cfg, fake_llm):
    fake_llm.replies = ["First [1].", "Second [1]."]
    a = actions.run(cfg, goal="List open risks")
    b = actions.run(cfg, goal="Summarise the decisions")
    assert a != b and "First [1]." in a.read_text() and "Second [1]." in b.read_text()
    assert a.name == f"{date.today()}-adhoc-list-open-risks.md"
