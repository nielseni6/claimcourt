"""Claim-level verification mode: decomposition, assessment, aggregation."""
import pytest
from conftest import make_cfg

import pcj.nodes as nodes
from pcj.verify import _aggregate_claim, assess_claims, decompose


def test_decompose_returns_claims(cfg, scripted):
    claims = decompose(cfg, "Statement with two facts.")
    assert claims == ["claim one", "claim two"]
    assert scripted.calls[0]["role"] == "decomposer"


def test_decompose_empty_raises(cfg, scripted):
    scripted.decomposed = []
    with pytest.raises(RuntimeError, match="no claims"):
        decompose(cfg, "vague statement")


def test_unanimous_true(cfg, scripted):
    results = assess_claims(cfg, ["the sky is blue"])
    r = results[0]
    assert r["verdict"] == "true"
    assert r["agreement"] == 1.0
    assert r["mean_confidence"] == 80.0
    assert r["panel_size"] == {"intended": 5, "actual": 5}


def test_majority_false(cfg, scripted):
    scripted.claim_verdict = "false"
    scripted.claim_verdicts = {"c-qwen": "true"}
    r = assess_claims(cfg, ["claim"])[0]
    assert r["verdict"] == "false"
    assert r["votes"] == {"false": 4, "true": 1}
    assert r["agreement"] == 0.8


def test_true_false_split_resolves_contested():
    # 2-2 polar split: the polar-conflict veto fires -> 'contested' (v3).
    panel = [
        {"verdict": "true", "confidence": 90},
        {"verdict": "true", "confidence": 80},
        {"verdict": "false", "confidence": 85},
        {"verdict": "false", "confidence": 70},
    ]
    agg = _aggregate_claim(panel)
    assert agg["verdict"] == "contested"
    assert agg["abstain_reason"] == "polar-conflict-veto"
    assert agg["votes"] == {"true": 2, "false": 2}


def test_empty_panel_uncertain():
    agg = _aggregate_claim([])
    assert agg["verdict"] == "uncertain"
    assert agg["agreement"] is None


def test_off_schema_verdict_coerced(cfg, scripted):
    scripted.claim_verdicts = {m: "PROBABLY!" for m in
                               ["c-qwen", "c-grok", "c-gemini", "c-minimax", "c-deepseek"]}
    r = assess_claims(cfg, ["claim"])[0]
    assert r["verdict"] == "uncertain"
    assert r["votes"] == {"uncertain": 5}


def test_failed_verifier_dropped(cfg, scripted):
    scripted.fail_json_always = {"c-grok"}
    r = assess_claims(cfg, ["claim"])[0]
    assert r["panel_size"] == {"intended": 5, "actual": 4}
    assert sum(r["votes"].values()) == 4


def test_multiple_claims_assessed_independently(cfg, scripted):
    results = assess_claims(cfg, ["c1", "c2", "c3"])
    assert [r["claim_id"] for r in results] == [0, 1, 2]
    assert all(r["verdict"] == "true" for r in results)


def test_verifier_role_and_temperature(cfg, scripted):
    assess_claims(cfg, ["claim"])
    verifier_calls = [c for c in scripted.calls if c["role"] == "verifier"]
    assert len(verifier_calls) == 5
    assert {c["temperature"] for c in verifier_calls} == {cfg.settings.judge_temperature}


def test_confidence_clamped(cfg, scripted, monkeypatch):
    import json as _json
    original = scripted.__call__

    def wild_confidence(cfg_, ref, temperature, system, human, role="unspecified"):
        from pcj.verify import VERIFY_SYS
        if system == VERIFY_SYS:
            return _json.dumps({"verdict": "true", "confidence": 900, "justification": "j"})
        return original(cfg_, ref, temperature, system, human, role)

    monkeypatch.setattr(nodes, "_call", wild_confidence)
    r = assess_claims(make_cfg(), ["claim"])[0]
    assert r["mean_confidence"] == 100.0
