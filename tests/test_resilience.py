"""Failure tolerance: bad models must degrade the run, never kill it."""
import pytest
from conftest import invoke

import pcj.nodes as nodes


def test_one_proposer_fails_run_continues(cfg, scripted):
    scripted.fail_models = {"p-claude"}
    s = invoke(cfg)
    assert [c["id"] for c in s["candidates"]] == [0, 2]
    assert s["final"]


def test_all_proposers_fail_raises(cfg, scripted):
    scripted.fail_models = {"p-glm", "p-claude", "p-gemini"}
    with pytest.raises(Exception, match="All proposers failed"):
        nodes.propose({"task": "t"}, cfg)


def test_json_retry_recovers_flaky_critic(cfg, scripted):
    scripted.fail_json_once = {"c-qwen", "c-grok", "c-gemini", "c-minimax", "c-deepseek"}
    s = invoke(cfg)
    assert all("critique unavailable" not in cr["summary"] for cr in s["critiques"])


def test_exhausted_retries_fall_back_to_accept(cfg, scripted):
    scripted.fail_json_always = {"c-qwen", "c-grok", "c-gemini", "c-minimax", "c-deepseek"}
    s = invoke(cfg)
    assert all(cr["verdict"] == "accept" for cr in s["critiques"])
    assert s.get("iteration", 0) == 0  # fallback verdicts must not spin the loop
    assert s["final"]


def test_failed_judge_dropped_from_panel(cfg, scripted):
    scripted.fail_models = set()
    scripted.fail_json_always = {"c-grok"}  # judge returns empty every time
    s = invoke(cfg)
    d = s["decision"]
    assert len(d["panel"]) == len(cfg.judges) - 1
    assert sum(d["votes"].values()) == len(cfg.judges) - 1


def test_all_judges_fail_falls_back_to_first_candidate(cfg, scripted):
    scripted.fail_json_always = {j.model for j in cfg.judges}
    s = invoke(cfg)
    assert s["decision"]["method"] == "fallback"
    assert s["decision"]["winner_id"] == 0
    assert s["final"] == s["candidates"][0]["text"]


def test_invalid_judge_winner_coerced(cfg, scripted):
    scripted.judge_winner = 99  # not a real candidate id
    s = invoke(cfg)
    assert s["decision"]["winner_id"] in {c["id"] for c in s["candidates"]}


def test_failed_revision_keeps_original_draft(cfg, scripted):
    scripted.verdict = "revise"
    original_call = scripted.__call__

    def flaky_revise(cfg_, ref, temperature, system, human, role="unspecified"):
        if system == nodes.REVISE_SYS and ref.model == "p-glm":
            raise RuntimeError("revise failed")
        return original_call(cfg_, ref, temperature, system, human, role)

    nodes._call = flaky_revise
    s = invoke(cfg)
    glm = next(c for c in s["candidates"] if c["model"] == "p-glm")
    assert glm["text"] == "draft by p-glm"  # original preserved
    assert not glm.get("revised")
