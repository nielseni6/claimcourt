"""Provenance: manifest assembly and token-usage capture."""
from conftest import make_cfg

import pcj.nodes as nodes
from pcj.manifest import build_manifest, summarize_usage


def test_summarize_usage_totals_and_grouping():
    usage = [
        {"model": "m1", "role": "proposer", "input_tokens": 100, "output_tokens": 50},
        {"model": "m1", "role": "proposer", "input_tokens": 10, "output_tokens": 5},
        {"model": "m2", "role": "judge", "input_tokens": 7, "output_tokens": 3},
    ]
    s = summarize_usage(usage)
    assert s["totals"] == {"calls": 3, "input_tokens": 117, "output_tokens": 58}
    rows = {(r["model"], r["role"]): r for r in s["by_model_role"]}
    assert rows[("m1", "proposer")]["calls"] == 2
    assert rows[("m1", "proposer")]["input_tokens"] == 110
    assert rows[("m2", "judge")]["output_tokens"] == 3


def test_summarize_usage_empty():
    s = summarize_usage([])
    assert s["totals"] == {"calls": 0, "input_tokens": 0, "output_tokens": 0}
    assert s["by_model_role"] == []


def test_build_manifest_fields():
    cfg = make_cfg()
    cfg.usage.append({"model": "m", "role": "proposer", "input_tokens": 1, "output_tokens": 2})
    state = {"iteration": 2, "timings": {"propose": [4.2], "jury": [9.9]}}
    m = build_manifest(cfg, state, task="the task", config_path="config.yaml")
    assert m["task"] == "the task"
    assert m["revise_passes"] == 2
    assert m["timings_s"]["jury"] == [9.9]
    assert m["settings"]["max_revisions"] == cfg.settings.max_revisions
    assert [p["model"] for p in m["models"]["proposers"]] == ["p-glm", "p-claude", "p-gemini"]
    assert m["models"]["critics"][1]["reasoning_effort"] == "minimal"
    assert m["usage"]["totals"]["calls"] == 1
    assert m["timestamp_utc"].endswith("+00:00")
    assert m["python"].count(".") >= 1
    # git commit is best-effort: present in this repo, but must never crash
    assert "pipeline_git_commit" in m


def test_manifest_key_provenance(monkeypatch):
    cfg = make_cfg()
    cfg.key_source = "fallback-file:/x/.env"
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-abc")
    m = build_manifest(cfg, {}, "t", "config.yaml")
    assert m["api_key"]["source"] == "fallback-file:/x/.env"
    assert len(m["api_key"]["sha256_10"]) == 10
    monkeypatch.delenv("OPENROUTER_API_KEY")
    m2 = build_manifest(cfg, {}, "t", "config.yaml")
    assert m2["api_key"]["sha256_10"] is None


class _FakeResp:
    def __init__(self, content, usage):
        self.content = content
        self.usage_metadata = usage


class _FakeLLM:
    def __init__(self, resp):
        self._resp = resp

    def invoke(self, _msgs):
        return self._resp


def test_call_captures_usage(monkeypatch):
    cfg = make_cfg()
    resp = _FakeResp("hello", {"input_tokens": 11, "output_tokens": 22})
    monkeypatch.setattr(nodes, "make_llm", lambda *a, **k: _FakeLLM(resp))
    out = nodes._call(cfg, cfg.proposers[0], 0.7, "sys", "human", role="proposer")
    assert out == "hello"
    assert cfg.usage == [{"model": "p-glm", "role": "proposer",
                          "input_tokens": 11, "output_tokens": 22}]


def test_call_tolerates_missing_usage_metadata(monkeypatch):
    cfg = make_cfg()
    resp = _FakeResp("hi", None)
    monkeypatch.setattr(nodes, "make_llm", lambda *a, **k: _FakeLLM(resp))
    assert nodes._call(cfg, cfg.proposers[0], 0.7, "sys", "human") == "hi"
    assert cfg.usage == []
