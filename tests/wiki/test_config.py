import subprocess
import sys

import pytest

from slim_llm_memory import cli as slim_cli
from slim_llm_memory.wiki import WikiError, config
from slim_llm_memory.wiki import cli as wiki_cli


def test_init_writes_template_and_dirs(tmp_path):
    p = config.init(tmp_path)
    assert p == tmp_path / "wiki.toml" and "[models]" in p.read_text()
    for d in ("inbox", "topics", "actions", ".index"):
        assert (tmp_path / "_wiki" / d).is_dir()


def test_template_loads(tmp_path):
    config.init(tmp_path)
    cfg = config.load(tmp_path)
    assert cfg.models == {"file": "claude", "summarize": "claude", "act": "claude"}
    assert "next-steps-bpm" in cfg.actions and cfg.min_score == 0.3


def test_init_keeps_existing_config(tmp_path):
    (tmp_path / "wiki.toml").write_text("# mine\n[models]\nfile='a'\nsummarize='a'\nact='a'\n")
    config.init(tmp_path)
    assert (tmp_path / "wiki.toml").read_text().startswith("# mine")


def test_load_reads_actions_and_sources(vault):
    cfg = config.load(vault)
    a = cfg.actions["next-steps-bpm"]
    assert (a.role, a.goal, a.scope, a.k) == ("Business process manager", "Show next steps for features",
                                              ("features/*",), 12)
    assert cfg.actions["meeting-prep"].k == 8 and cfg.actions["meeting-prep"].role is None
    assert cfg.sources[0].label == "vault" and cfg.topics == {"features/checkout": "Checkout flow"}
    assert cfg.embedder == "noop:64" and cfg.index_dir == vault / "_wiki" / ".index"


def test_folder_is_configurable(vault):
    (vault / "wiki.toml").write_text((vault / "wiki.toml").read_text() + '\n[vault]\nfolder = "kb"\n')
    cfg = config.load(vault)
    assert cfg.wiki_dir == vault / "kb" and cfg.inbox_dir == vault / "kb" / "inbox"


@pytest.mark.parametrize("bad", ["", "a/b", "..", "."])
def test_bad_folder_is_error(vault, bad):
    (vault / "wiki.toml").write_text((vault / "wiki.toml").read_text() + f'\n[vault]\nfolder = "{bad}"\n')
    with pytest.raises(WikiError, match="folder"):
        config.load(vault)


def test_missing_config_is_one_line_exit_2(tmp_path, capsys):
    assert wiki_cli.main(["status", "--vault", str(tmp_path)]) == 2
    err = capsys.readouterr().err
    assert "wiki init" in err and "Traceback" not in err


def test_missing_model_job_is_error(tmp_path):
    (tmp_path / "wiki.toml").write_text("[models]\nfile='claude'\n")
    with pytest.raises(WikiError, match="summarize"):
        config.load(tmp_path)


def test_broken_toml_is_wiki_error(tmp_path):
    (tmp_path / "wiki.toml").write_text("[models\n")
    with pytest.raises(WikiError, match="wiki.toml"):
        config.load(tmp_path)


def test_core_import_does_not_import_wiki():
    out = subprocess.run(
        [sys.executable, "-c",
         "import sys, slim_llm_memory; print(any(m.startswith('slim_llm_memory.wiki') for m in sys.modules))"],
        capture_output=True, text=True, check=True).stdout
    assert out.strip() == "False"


def test_slim_memory_wiki_init(tmp_path):
    with pytest.raises(SystemExit) as e:
        slim_cli.main(["wiki", "init", "--vault", str(tmp_path)])
    assert e.value.code == 0 and (tmp_path / "wiki.toml").exists()


BASE = "[models]\nfile='claude'\nsummarize='claude'\nact='claude'\n"


def test_two_sources_with_one_folder_name_are_refused(tmp_path):
    for name in ("x", "y"):
        (tmp_path / name / "docs").mkdir(parents=True)
    (tmp_path / "wiki.toml").write_text(
        BASE + f"[[sources]]\npath = '{tmp_path}/x/docs'\n[[sources]]\npath = '{tmp_path}/y/docs'\n")
    with pytest.raises(WikiError, match="label"):
        config.load(tmp_path)
    (tmp_path / "wiki.toml").write_text(
        BASE + f"[[sources]]\npath = '{tmp_path}/x/docs'\n[[sources]]\npath = '{tmp_path}/y/docs'\nlabel = 'ydocs'\n")
    assert [s.label for s in config.load(tmp_path).sources] == ["docs", "ydocs"]


@pytest.mark.parametrize("label", ["inbox", "vault"])
def test_reserved_source_labels_are_refused(tmp_path, label):
    (tmp_path / "other" / label).mkdir(parents=True)
    (tmp_path / "wiki.toml").write_text(BASE + f"[[sources]]\npath = '{tmp_path}/other/{label}'\n")
    with pytest.raises(WikiError, match="label"):
        config.load(tmp_path)


@pytest.mark.parametrize("extra,word", [
    ("[backends]\ndroid = 'x'\n", "backends"),
    ("[backends.droid]\ncmd = 'droid exec'\n", "cmd"),
    ("[actions.a]\ngoal = 'g'\nk = 'many'\n", "k"),
    ("[index]\nmin_score = 'high'\n", "min_score"),
    ("sources = 'here'\n", "sources"),
])
def test_wrong_value_types_are_one_line_errors(tmp_path, extra, word):
    (tmp_path / "wiki.toml").write_text(extra + BASE if extra.startswith("sources") else BASE + extra)
    with pytest.raises(WikiError, match=word):
        config.load(tmp_path)


def test_include_may_be_one_string(tmp_path):
    (tmp_path / "wiki.toml").write_text(BASE + "[[sources]]\npath = '.'\ninclude = '**/*.md'\n")
    assert config.load(tmp_path).sources[0].include == ("**/*.md",)


def test_seed_topic_names_are_cleaned(tmp_path):
    (tmp_path / "wiki.toml").write_text(BASE + '[topics]\n"Features/Check Out" = "d"\n')
    assert config.load(tmp_path).topics == {"features/check-out": "d"}
