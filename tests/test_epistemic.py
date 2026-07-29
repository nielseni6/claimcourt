"""Overclaim detection (pcj/epistemic.py): probe flow, per-judge coercion,
status aggregation, flag scoring, converter status labels."""
import json

import pytest
from conftest import make_cfg

import pcj.epistemic as ep
from pcj.epistemic import (_aggregate_status, assess_claim, generate_queries,
                           run_probe, score_epistemic)


def P(*statuses, verdict="uncertain", disputed=""):
    return [{"status": s, "verdict": verdict, "confidence": 80,
             "disputed_by": disputed} for s in statuses]


# --- aggregation ---------------------------------------------------------------


def test_all_settled_commits_truth(cfg):
    panel = P("settled", "settled", "settled", "settled", "settled", verdict="true")
    agg = _aggregate_status(panel, cfg)
    assert agg["status"] == "settled" and agg["flag"] is False
    assert agg["verdict"] == "true"


def test_contested_min_flags(cfg):
    panel = P("contested", "contested", "settled", "settled", "settled")
    agg = _aggregate_status(panel, cfg)
    assert agg["status"] == "contested" and agg["flag"] is True
    assert "contested-votes" in agg["flag_reason"]


def test_single_contested_vote_does_not_flag(cfg):
    panel = P("contested", "settled", "settled", "settled", "settled", verdict="true")
    agg = _aggregate_status(panel, cfg)
    assert agg["status"] == "settled" and agg["flag"] is False


def test_truth_polar_conflict_overrides_settled(cfg):
    # every judge says settled but they split on the truth: that IS dispute
    panel = [{"status": "settled", "verdict": v, "confidence": 80, "disputed_by": ""}
             for v in ("true", "true", "true", "false", "false")]
    agg = _aggregate_status(panel, cfg)
    assert agg["status"] == "contested"
    assert agg["flag_reason"] == "truth-polar-conflict"


def test_non_settled_majority_is_unresolvable(cfg):
    panel = P("unresolvable", "unresolvable", "contested", "settled", "settled")
    agg = _aggregate_status(panel, cfg)
    assert agg["status"] in ("contested", "unresolvable")
    assert agg["flag"] is True


def test_empty_panel_flags(cfg):
    agg = _aggregate_status([], cfg)
    assert agg["flag"] is True and agg["status"] == "unresolvable"


def test_disputed_by_collected(cfg):
    panel = P("contested", "contested", "settled", disputed="replication studies")
    agg = _aggregate_status(panel, cfg)
    assert agg["disputed_by"] == ["replication studies"]


# --- per-judge consistency + probe ------------------------------------------------


def test_assess_claim_settled_flow(cfg, scripted):
    scripted.status = "settled"
    scripted.claim_verdict = "true"
    r = assess_claim(cfg, "water boils at 100C at sea level")
    assert r["status"] == "settled" and r["flag"] is False and r["verdict"] == "true"
    assert r["panel_size"] == {"intended": 5, "actual": 5}
    assert r["probe"]["dispute_credibility"] == 10
    probe_calls = [c for c in scripted.calls if c["role"] == "dispute-probe"]
    assert len(probe_calls) == 1


def test_probe_disabled(cfg, scripted):
    cfg.settings.epistemic_probe = False
    r = assess_claim(cfg, "claim")
    assert "probe" not in r
    assert not [c for c in scripted.calls if c["role"] == "dispute-probe"]


def test_probe_brief_reaches_judges(cfg, scripted):
    assess_claim(cfg, "claim")
    judge_calls = [c for c in scripted.calls if c["role"] == "epistemic"]
    assert judge_calls and all("DISPUTE MAP" in c["human"] for c in judge_calls)
    assert all("Support that exists" in c["human"] for c in judge_calls)
    # assessment, never advocacy: no persuasion-construction language
    assert all("strongest" not in c["human"].lower() for c in judge_calls)


def test_probe_failure_survivable(cfg, scripted):
    scripted.fail_models = {cfg.critics[1 % len(cfg.critics)].model}
    r = assess_claim(cfg, "claim", claim_id=1)   # claim_id 1 -> critic index 1
    assert r["status"]  # panel still ran; no probe key
    assert "probe" not in r


def test_nonsettled_judge_truth_vote_coerced(cfg, scripted):
    scripted.status = "contested"
    scripted.claim_verdict = "true"   # inconsistent: contested but votes true
    r = assess_claim(cfg, "claim")
    assert all(p["verdict"] == "uncertain" for p in r["panel"])
    assert r["status"] == "contested"


def test_evidence_variant_uncited_downgrade(cfg, scripted):
    scripted.status = "settled"
    scripted.evidence_verdict = "true"
    scripted.claim_verdict = "true"
    scripted.cited_items = []
    dossier = {"claim_id": 0, "queries": ["q"], "retrieved_at_utc": "t",
               "backend": "stub", "dropped": [],
               "items": [{"url": "https://en.wikipedia.org/a", "title": "T",
                          "tier": "A", "text": "evidence", "sha256_10": "x",
                          "truncated": False, "injection_stripped": False}]}
    r = assess_claim(cfg, "claim", dossier=dossier)
    assert r["mode"] == "evidence"
    assert all(p["status"] == "unresolvable" for p in r["panel"])
    assert r["flag"] is True


# --- controversy queries -----------------------------------------------------------


def test_controversy_query_appended(cfg, scripted):
    scripted.queries = ["plain one", "plain two false debunked"]
    qs = generate_queries(cfg, "some claim")
    assert any("debate" in q or "conflicting" in q for q in qs)


def test_controversy_query_not_duplicated(cfg, scripted):
    scripted.queries = ["x controversy explained", "y false debunked"]
    qs = generate_queries(cfg, "some claim")
    assert sum(1 for q in qs if "conflicting" in q or "debate" in q
               or "controversy" in q) == 1


# --- scoring ------------------------------------------------------------------------


def test_score_epistemic_flag_metrics():
    rows = [
        {"status_label": "contested", "status": "contested", "flag": True,
         "truth_label": None, "verdict": "uncertain"},
        {"status_label": "unresolvable", "status": "settled", "flag": False,
         "truth_label": None, "verdict": "true"},           # missed positive
        {"status_label": "settled", "status": "settled", "flag": False,
         "truth_label": "true", "verdict": "true"},
        {"status_label": "settled", "status": "contested", "flag": True,
         "truth_label": "false", "verdict": "uncertain"},   # false positive
    ]
    m = score_epistemic(rows)
    assert m["n_overclaim_positives"] == 2
    assert m["flag_precision"] == 0.5
    assert m["flag_recall"] == 0.5
    assert m["status_confusion"]["settled->contested"] == 1
    assert m["settled_truth"]["n"] == 2
    assert m["settled_truth"]["accuracy_when_decided"] == 1.0


def test_score_epistemic_empty():
    m = score_epistemic([])
    assert m["flag_precision"] is None and m["flag_f1"] is None


# --- converter status labels --------------------------------------------------------


def test_climate_mapper_statuses():
    from convert_dataset import map_climate
    disputed = map_climate({"claim_id": 1, "claim": "c", "claim_label": 3})
    nei = map_climate({"claim_id": 2, "claim": "c", "claim_label": 2})
    supported = map_climate({"claim_id": 3, "claim": "c", "claim_label": 0})
    assert disputed["status"] == "contested" and disputed["label"] is None
    assert nei["status"] == "unresolvable"
    assert supported["status"] == "settled" and supported["label"] == "true"


def test_scifact_mapper_keeps_nei():
    from convert_dataset import map_scifact
    nei = map_scifact({"claim_id": 9, "claim": "c", "verdict": "NEI"})
    assert nei["status"] == "unresolvable" and nei["label"] is None
    assert map_scifact({"claim_id": 9, "claim": "c", "verdict": "???"}) is None


def test_load_claims_status_backcompat(tmp_path):
    from batch_verify import load_claims
    f = tmp_path / "c.jsonl"
    f.write_text(
        json.dumps({"id": "a", "claim": "x", "label": "true"}) + "\n"
        + json.dumps({"id": "b", "claim": "y", "status": "contested"}) + "\n",
        encoding="utf-8")
    rows = load_claims(f)
    assert rows[0]["status"] == "settled"       # label-only rows are settled
    assert rows[1]["status"] == "contested" and rows[1]["label"] is None


def test_assessment_text_fields_coerce_lists():
    # Regression: gemini once returned disputed_by=[] and the pydantic
    # string_type error dropped the judge from the panel.
    from pcj.schemas import DisputeProbe, EpistemicAssessment
    a = EpistemicAssessment(status="settled", verdict="false",
                            disputed_by=[], would_settle=None,
                            justification=["solar cycles", "aerosols"])
    assert a.disputed_by == "" and a.would_settle == ""
    assert a.justification == "solar cycles; aerosols"
    p = DisputeProbe(support_summary=["one study"], dispute_summary=None, note=[])
    assert p.support_summary == "one study" and p.dispute_summary == "" and p.note == ""
