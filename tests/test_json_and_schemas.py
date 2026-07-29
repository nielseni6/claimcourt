"""Tolerant JSON extraction and pydantic schema parsing."""
import pytest

from pcj.schemas import Critique, Decision
from pcj.util import parse_json


def test_fenced_json():
    assert parse_json('text\n```json\n{"a": 1}\n```\nmore')["a"] == 1


def test_fence_without_language_tag():
    assert parse_json('```\n{"a": 2}\n```')["a"] == 2


def test_embedded_in_prose():
    assert parse_json('Sure! {"a": {"b": 3}} hope that helps')["a"]["b"] == 3


def test_bare_json():
    assert parse_json('{"x": [1, 2, 3]}')["x"] == [1, 2, 3]


def test_nested_braces_in_strings():
    assert parse_json('{"code": "if (x) { y(); }", "n": 1}')["n"] == 1


@pytest.mark.parametrize("bad", ["", "no json at all", "{broken", "null-ish words"])
def test_rejects_non_json(bad):
    with pytest.raises(Exception):
        parse_json(bad)


def test_critique_tolerates_missing_fields():
    c = Critique(candidate_id=1)
    assert c.verdict == "revise" and c.issues == [] and c.summary == ""


def test_critique_parses_full_payload():
    c = Critique(candidate_id=0, critic_model="m", summary="s",
                 issues=[{"severity": "critical", "description": "d"}],
                 verdict="reject")
    assert c.issues[0].severity == "critical"
    assert c.issues[0].suggested_fix == ""


def test_decision_defaults():
    d = Decision(winner_id=2)
    assert d.scores == [] and d.rationale == ""


def test_decision_scores_coerced():
    d = Decision(winner_id=0, scores=[{"candidate_id": 0, "score": 7.5, "reason": "r"}])
    assert d.scores[0].score == 7.5
