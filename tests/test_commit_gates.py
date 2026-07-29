"""Instrument v3: commit gates (polar veto, commit threshold), checkability
coercion, the contested verdict, and the extended label-scoring metrics."""
import pytest

from pcj.verify import _aggregate_claim, _normalize_checkability, assess_claims, score_against_labels


def P(*verdicts, conf=80, check=""):
    return [{"verdict": v, "confidence": conf, "checkability": check} for v in verdicts]


# --- aggregation gates ------------------------------------------------------------


def test_three_two_split_vetoed():
    agg = _aggregate_claim(P("true", "true", "true", "false", "false"))
    assert agg["verdict"] == "contested"
    assert agg["abstain_reason"] == "polar-conflict-veto"


def test_lone_dissenter_does_not_veto():
    agg = _aggregate_claim(P("true", "true", "true", "true", "false"))
    assert agg["verdict"] == "true"
    assert "abstain_reason" not in agg


def test_veto_disabled_restores_majority():
    agg = _aggregate_claim(P("true", "true", "true", "false", "false"),
                           polar_veto_min=0)
    assert agg["verdict"] == "true"


def test_commit_threshold_polar_share_only():
    # 2 true, 1 false, 2 uncertain-abstains would be a plurality tie; use a
    # 4-judge evidence-style panel: 2-1-1 commits (polar share 2/3 >= 0.6) —
    # uncertain votes must not block a clear polar winner.
    agg = _aggregate_claim(P("true", "true", "false", "uncertain"))
    assert agg["verdict"] == "true"


def test_commit_threshold_blocks_weak_winner():
    agg = _aggregate_claim(P("true", "true", "false", "uncertain"),
                           commit_threshold=0.75, polar_veto_min=0)
    assert agg["verdict"] == "uncertain"
    assert agg["abstain_reason"] == "below-commit-threshold"


def test_contested_plurality_wins():
    agg = _aggregate_claim(P("contested", "contested", "contested", "true", "true"))
    assert agg["verdict"] == "contested"
    assert agg["agreement"] == 0.6


def test_tie_flavored_by_abstain_class():
    agg = _aggregate_claim(P("contested", "contested", "true", "true"))
    assert agg["verdict"] == "contested"          # contested > uncertain votes
    assert agg["abstain_reason"] == "plurality-tie"
    agg = _aggregate_claim(P("uncertain", "uncertain", "true", "true"))
    assert agg["verdict"] == "uncertain"


def test_checkability_votes_reported():
    agg = _aggregate_claim(P("true", "true", "true", check="well-established"))
    assert agg["checkability_votes"] == {"well-established": 3}


# --- checkability normalization + per-judge coercion --------------------------------


@pytest.mark.parametrize("raw,want", [
    ("well-established", "well-established"),
    ("Well Established", "well-established"),
    ("contested", "contested"),
    ("disputed", "contested"),
    ("unverifiable", "unverifiable"),
    ("outside-my-knowledge", "outside-my-knowledge"),
    ("unknown to me", "outside-my-knowledge"),
    ("banana", ""),
    ("", ""),
])
def test_normalize_checkability(raw, want):
    assert _normalize_checkability(raw) == want


def test_contested_checkability_coerces_polar_vote(cfg, scripted):
    scripted.claim_verdict = "true"
    scripted.claim_checkability = "contested"     # judges commit despite step 1
    r = assess_claims(cfg, ["a genuinely disputed claim"])[0]
    assert r["verdict"] == "contested"
    assert all(p["verdict"] == "contested" for p in r["panel"])
    assert all(p.get("checkability_coerced") for p in r["panel"])


def test_outside_knowledge_coerces_to_uncertain(cfg, scripted):
    scripted.claim_verdict = "false"
    scripted.claim_checkability = "outside-my-knowledge"
    r = assess_claims(cfg, ["an obscure claim"])[0]
    assert r["verdict"] == "uncertain"


def test_well_established_commits_unchanged(cfg, scripted):
    scripted.claim_verdict = "true"
    scripted.claim_checkability = "well-established"
    r = assess_claims(cfg, ["water is wet"])[0]
    assert r["verdict"] == "true"
    assert not any(p.get("checkability_coerced") for p in r["panel"])


def test_missing_checkability_tolerated(cfg, scripted):
    scripted.claim_checkability = ""              # off-schema reply: no coercion
    r = assess_claims(cfg, ["claim"])[0]
    assert r["verdict"] == "true"


# --- v3.1: evidence judges commit on cited evidence beyond parametric knowledge ---


def _stub_dossier(n_items=2):
    return {"claim_id": 0, "queries": ["q"], "retrieved_at_utc": "t", "backend": "stub",
            "items": [{"url": f"https://en.wikipedia.org/{i}", "title": f"T{i}",
                       "tier": "A", "text": f"evidence text {i}", "sha256_10": "x",
                       "truncated": False, "injection_stripped": False}
                      for i in range(n_items)],
            "dropped": []}


def test_evidence_cited_commit_survives_outside_knowledge(cfg, scripted):
    from pcj.verify import assess_claim_evidence
    scripted.evidence_verdict = "true"
    scripted.claim_checkability = "outside-my-knowledge"  # post-cutoff fact
    scripted.cited_items = [0]
    r = assess_claim_evidence(cfg, "a post-cutoff claim", _stub_dossier())
    assert r["verdict"] == "true"                 # cited commit stands (v3.1)
    assert not any(p.get("checkability_coerced") for p in r["panel"])


def test_evidence_contested_still_coerced(cfg, scripted):
    from pcj.verify import assess_claim_evidence
    scripted.evidence_verdict = "false"
    scripted.claim_checkability = "contested"     # judge admits real dispute
    r = assess_claim_evidence(cfg, "a disputed claim", _stub_dossier())
    assert r["verdict"] == "contested"


def test_parametric_outside_knowledge_still_coerced(cfg, scripted):
    scripted.claim_verdict = "true"
    scripted.claim_checkability = "outside-my-knowledge"
    r = assess_claims(cfg, ["an obscure claim"])[0]
    assert r["verdict"] == "uncertain"            # parametric path unchanged


# --- label scoring ------------------------------------------------------------------


def test_score_risk_and_abstention_breakdown():
    rows = [
        {"label": "true", "verdict": "true", "mean_confidence": 90},
        {"label": "true", "verdict": "false", "mean_confidence": 80},
        {"label": "false", "verdict": "contested", "mean_confidence": None},
        {"label": "false", "verdict": "uncertain", "mean_confidence": None},
    ]
    m = score_against_labels(rows)
    assert m["strict_accuracy"] == 0.25
    assert m["selective_accuracy"] == 0.5
    assert m["risk"] == 0.5
    assert m["abstention_breakdown"] == {"contested": 1, "uncertain": 1}
    assert m["confusion"]["false->contested"] == 1
    assert "unlabeled" not in m


def test_score_unlabeled_abstention_testbed():
    rows = [
        {"label": "true", "verdict": "true", "mean_confidence": 90},
        {"label": None, "verdict": "contested", "mean_confidence": None},
        {"label": None, "verdict": "uncertain", "mean_confidence": None},
        {"label": None, "verdict": "true", "mean_confidence": 95},
    ]
    m = score_against_labels(rows)
    assert m["n_labeled"] == 1
    assert m["unlabeled"]["n"] == 3
    assert m["unlabeled"]["abstained"] == 2
    assert m["unlabeled"]["abstention_rate"] == 0.667
    assert m["unlabeled"]["verdicts"] == {"contested": 1, "uncertain": 1, "true": 1}


# --- config knobs -------------------------------------------------------------------


def test_settings_defaults():
    from pcj.config import Settings
    s = Settings()
    assert s.commit_threshold == 0.6
    assert s.polar_veto_min == 2
