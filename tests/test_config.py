"""Config loading: shapes, back-compat, key resolution."""
import os

import pytest

from pcj.config import load_config

MINIMAL = """
proposers:
  - {{ model: "a/one", family: "a" }}
critics:
  - {{ model: "b/two", family: "b" }}
{judges}
settings:
  max_revisions: 2
"""


def write_cfg(tmp_path, judges_block, extra=""):
    text = MINIMAL.format(judges=judges_block) + extra
    p = tmp_path / "config.yaml"
    p.write_text(text, encoding="utf-8")
    return str(p)


def test_judges_list(tmp_path):
    path = write_cfg(tmp_path, 'judges:\n  - { model: "c/three", family: "c" }\n  - { model: "d/four", family: "d" }')
    cfg = load_config(path)
    assert [j.model for j in cfg.judges] == ["c/three", "d/four"]


def test_single_judge_backcompat(tmp_path):
    path = write_cfg(tmp_path, 'judge: { model: "c/three", family: "c" }')
    cfg = load_config(path)
    assert [j.model for j in cfg.judges] == ["c/three"]


def test_missing_judges_raises(tmp_path):
    path = write_cfg(tmp_path, "")
    with pytest.raises(KeyError):
        load_config(path)


def test_settings_and_reasoning_effort(tmp_path):
    judges = 'judges:\n  - { model: "c/three", family: "c", reasoning_effort: "minimal" }'
    path = write_cfg(tmp_path, judges)
    cfg = load_config(path)
    assert cfg.settings.max_revisions == 2
    assert cfg.judges[0].reasoning_effort == "minimal"
    assert cfg.proposers[0].reasoning_effort is None


def test_key_fallback_string_backcompat(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    env_file = tmp_path / "some.env"
    env_file.write_text("OPENROUTER_API_KEY=sk-or-test-sentinel\n", encoding="utf-8")
    judges = 'judges:\n  - { model: "c/three", family: "c" }'
    extra = f'openrouter:\n  key_env_fallback: "{env_file.as_posix()}"\n'
    load_config(write_cfg(tmp_path, judges, extra))
    assert os.environ.get("OPENROUTER_API_KEY") == "sk-or-test-sentinel"


def test_key_fallback_list_first_existing_wins(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    present = tmp_path / "present.env"
    present.write_text("OPENROUTER_API_KEY=sk-or-from-list\n", encoding="utf-8")
    judges = 'judges:\n  - { model: "c/three", family: "c" }'
    extra = (
        "openrouter:\n  key_env_fallback:\n"
        f'    - "{(tmp_path / "missing.env").as_posix()}"\n'
        f'    - "{present.as_posix()}"\n'
    )
    load_config(write_cfg(tmp_path, judges, extra))
    assert os.environ.get("OPENROUTER_API_KEY") == "sk-or-from-list"


def test_real_env_var_wins_over_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-real-env")
    env_file = tmp_path / "some.env"
    env_file.write_text("OPENROUTER_API_KEY=sk-or-should-lose\n", encoding="utf-8")
    judges = 'judges:\n  - { model: "c/three", family: "c" }'
    extra = f'openrouter:\n  key_env_fallback: "{env_file.as_posix()}"\n'
    cfg = load_config(write_cfg(tmp_path, judges, extra))
    assert os.environ["OPENROUTER_API_KEY"] == "sk-or-real-env"
    assert cfg.key_source == "process-env"


def test_key_file_wins_beats_env_var(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-wrong-account")
    env_file = tmp_path / "hermes.env"
    env_file.write_text("OPENROUTER_API_KEY=sk-or-intended\n", encoding="utf-8")
    judges = 'judges:\n  - { model: "c/three", family: "c" }'
    extra = (f'openrouter:\n  key_env_fallback: "{env_file.as_posix()}"\n'
             "  key_file_wins: true\n")
    cfg = load_config(write_cfg(tmp_path, judges, extra))
    assert os.environ["OPENROUTER_API_KEY"] == "sk-or-intended"
    assert cfg.key_source.startswith("fallback-file:")


def test_key_file_wins_falls_back_to_env_when_no_file(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-only-env")
    judges = 'judges:\n  - { model: "c/three", family: "c" }'
    extra = (f'openrouter:\n  key_env_fallback: "{(tmp_path / "missing.env").as_posix()}"\n'
             "  key_file_wins: true\n")
    cfg = load_config(write_cfg(tmp_path, judges, extra))
    assert os.environ["OPENROUTER_API_KEY"] == "sk-or-only-env"
    assert cfg.key_source == "process-env"


def test_sibling_vars_loaded_from_fallback_file(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    env_file = tmp_path / "hermes.env"
    env_file.write_text("OPENROUTER_API_KEY=sk-or-x\nTAVILY_API_KEY=tvly-from-file\n",
                        encoding="utf-8")
    judges = 'judges:\n  - { model: "c/three", family: "c" }'
    extra = f'openrouter:\n  key_env_fallback: "{env_file.as_posix()}"\n'
    load_config(write_cfg(tmp_path, judges, extra))
    assert os.environ.get("TAVILY_API_KEY") == "tvly-from-file"


def test_sibling_vars_never_override_env(tmp_path, monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-real-env")
    env_file = tmp_path / "hermes.env"
    env_file.write_text("OPENROUTER_API_KEY=sk-or-x\nTAVILY_API_KEY=tvly-should-lose\n",
                        encoding="utf-8")
    judges = 'judges:\n  - { model: "c/three", family: "c" }'
    extra = f'openrouter:\n  key_env_fallback: "{env_file.as_posix()}"\n'
    load_config(write_cfg(tmp_path, judges, extra))
    assert os.environ["TAVILY_API_KEY"] == "tvly-real-env"


def test_quoted_key_in_file_parsed(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    env_file = tmp_path / "q.env"
    env_file.write_text('OPENROUTER_API_KEY="sk-or-quoted"\n', encoding="utf-8")
    judges = 'judges:\n  - { model: "c/three", family: "c" }'
    extra = f'openrouter:\n  key_env_fallback: "{env_file.as_posix()}"\n'
    load_config(write_cfg(tmp_path, judges, extra))
    assert os.environ["OPENROUTER_API_KEY"] == "sk-or-quoted"


def test_usage_list_starts_empty_per_config(tmp_path):
    judges = 'judges:\n  - { model: "c/three", family: "c" }'
    cfg1 = load_config(write_cfg(tmp_path, judges))
    cfg1.usage.append({"model": "x", "role": "r", "input_tokens": 1, "output_tokens": 1})
    cfg2 = load_config(write_cfg(tmp_path, judges))
    assert cfg2.usage == []  # no shared mutable default
