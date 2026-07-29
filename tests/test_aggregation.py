"""Jury aggregation: votes, tie-breaks, modes, agreement."""
import pytest

from pcj.nodes import _aggregate

IDS = [0, 1, 2]


def panel(*entries):
    return [
        {"winner_id": w, "scores": [{"candidate_id": c, "score": s} for c, s in scores]}
        for w, scores in entries
    ]


def test_majority_vote_wins():
    p = panel((1, [(0, 6), (1, 9), (2, 4)]),
              (1, [(0, 5), (1, 8), (2, 7)]),
              (2, [(0, 3), (1, 6), (2, 9)]))
    winner, dec = _aggregate(IDS, p, "majority_vote")
    assert winner == 1
    assert dec["votes"] == {0: 0, 1: 2, 2: 1}
    assert dec["method"] == "majority_vote"


def test_three_way_tie_broken_by_mean_score():
    p = panel((0, [(0, 9)]), (1, [(1, 7)]), (2, [(2, 8)]))
    winner, dec = _aggregate(IDS, p, "majority_vote")
    assert winner == 0  # highest mean among tied candidates
    assert dec["mean_scores"][0] == 9.0


def test_mean_score_mode():
    p = panel((0, [(0, 5), (1, 9)]), (0, [(0, 5), (1, 9)]))
    winner, _ = _aggregate([0, 1], p, "mean_score")
    assert winner == 1  # mean 9 beats mean 5 despite zero votes


def test_agreement_unanimous():
    p = panel((0, [(0, 8)]), (0, [(0, 7)]), (0, [(0, 9)]))
    _, dec = _aggregate(IDS, p, "majority_vote")
    assert dec["agreement"] == 1.0


def test_agreement_split():
    p = panel((0, [(0, 8)]), (0, [(0, 8)]), (1, [(1, 9)]), (2, [(2, 9)]))
    _, dec = _aggregate(IDS, p, "majority_vote")
    assert dec["agreement"] == 0.5


def test_judge_with_no_scores_still_counts_as_vote():
    p = [{"winner_id": 2, "scores": []}, {"winner_id": 2, "scores": []}]
    winner, dec = _aggregate(IDS, p, "majority_vote")
    assert winner == 2
    assert dec["mean_scores"] == {0: 0.0, 1: 0.0, 2: 0.0}


@pytest.mark.parametrize("method", ["majority_vote", "mean_score"])
def test_two_candidate_panel(method):
    p = panel((1, [(0, 4), (1, 8)]), (1, [(0, 5), (1, 7)]))
    winner, dec = _aggregate([0, 1], p, method)
    assert winner == 1
    assert dec["agreement"] == 1.0
