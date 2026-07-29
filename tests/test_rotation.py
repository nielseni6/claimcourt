"""Critic assignment: never same-family, rotates per candidate and per pass."""
from conftest import invoke, make_cfg

from pcj.config import ModelRef
from pcj.nodes import _pick_critic


def test_never_same_family_exhaustive(cfg):
    for proposer in cfg.proposers:
        for seed in range(20):
            critic = _pick_critic(proposer.family, seed, cfg)
            assert critic.family != proposer.family


def test_rotation_uses_multiple_critics(cfg):
    seen = {_pick_critic("glm", seed, cfg).model for seed in range(len(cfg.critics))}
    assert len(seen) >= 2


def test_fresh_critic_per_revise_pass(cfg, scripted):
    scripted.verdict = "reject"
    invoke(cfg)
    # group critic calls by candidate order within each pass: candidate 0 is
    # critiqued (passes+1) times; assert it saw more than one distinct critic
    critic_calls = [c for c in scripted.calls if c["role"] == "critic"]
    n_cands = len(cfg.proposers)
    per_candidate: dict[int, set[str]] = {}
    for i, call in enumerate(critic_calls):
        per_candidate.setdefault(i % n_cands, set()).add(call["model"])
    assert any(len(models) > 1 for models in per_candidate.values())


def test_all_same_family_pool_falls_back():
    cfg = make_cfg()
    cfg.critics = [ModelRef("only", "glm")]
    ref = _pick_critic("glm", 0, cfg)  # no different-family critic exists
    assert ref.model == "only"


def test_critic_temperature_used(cfg, scripted):
    invoke(cfg)
    critic_temps = {c["temperature"] for c in scripted.calls if c["role"] == "critic"}
    assert critic_temps == {cfg.settings.critic_temperature}
    judge_temps = {c["temperature"] for c in scripted.calls if c["role"] == "judge"}
    assert judge_temps == {cfg.settings.judge_temperature}
