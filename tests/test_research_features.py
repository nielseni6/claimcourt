"""Trace mode, seed passthrough, conflicted-judge exclusion, instrument scoring."""
from conftest import invoke, make_cfg

import pcj.nodes as nodes
from pcj.verify import score_against_labels

# --- trace mode ---------------------------------------------------------------


class _FakeResp:
    content = "response text"
    usage_metadata = {"input_tokens": 1, "output_tokens": 2}


class _FakeLLM:
    def invoke(self, _msgs):
        return _FakeResp()


def test_trace_off_by_default(monkeypatch):
    cfg = make_cfg()
    monkeypatch.setattr(nodes, "make_llm", lambda *a, **k: _FakeLLM())
    nodes._call(cfg, cfg.proposers[0], 0.7, "sys", "human", role="proposer")
    assert cfg.trace_log == []


def test_trace_captures_full_call(monkeypatch):
    cfg = make_cfg(trace=True)
    monkeypatch.setattr(nodes, "make_llm", lambda *a, **k: _FakeLLM())
    nodes._call(cfg, cfg.proposers[0], 0.7, "sys prompt", "human prompt", role="proposer")
    assert len(cfg.trace_log) == 1
    entry = cfg.trace_log[0]
    assert entry["system"] == "sys prompt"
    assert entry["human"] == "human prompt"
    assert entry["response"] == "response text"
    assert entry["model"] == "p-glm"
    assert entry["role"] == "proposer"


# --- seed passthrough -----------------------------------------------------------


def test_seed_reaches_client():
    from pcj.llm import make_llm
    llm = make_llm("m/x", 0.5, "http://t.invalid/v1", 60, seed=1234)
    assert llm.seed == 1234


def test_seed_recorded_in_manifest():
    from pcj.manifest import build_manifest
    cfg = make_cfg(seed=42)
    m = build_manifest(cfg, {}, "task", "config.yaml")
    assert m["settings"]["seed"] == 42


# --- conflicted-judge exclusion --------------------------------------------------


def test_conflicted_judge_excluded(scripted):
    cfg = make_cfg(exclude_conflicted_judges=True)
    # c-gemini shares family "google" with proposer p-gemini
    s = invoke(cfg)
    d = s["decision"]
    assert d["conflicted_excluded"] == ["c-gemini"]
    assert d["panel_size"] == {"intended": 4, "actual": 4}
    assert all(p["judge_model"] != "c-gemini" for p in d["panel"])


def test_no_exclusion_by_default(cfg, scripted):
    s = invoke(cfg)
    assert "conflicted_excluded" not in s["decision"]
    assert s["decision"]["panel_size"]["intended"] == 5


def test_all_conflicted_keeps_full_panel(scripted):
    cfg = make_cfg(exclude_conflicted_judges=True)
    for j in cfg.judges:  # make every judge share a family with a candidate
        j.family = "glm"
    s = invoke(cfg)
    d = s["decision"]
    assert d["panel_size"]["intended"] == 5  # fallback: full panel retained
    assert "conflicted_excluded" not in d


# --- instrument scoring -----------------------------------------------------------


def row(label, verdict, conf=80.0):
    return {"label": label, "verdict": verdict, "mean_confidence": conf}


def test_perfect_instrument():
    rows = [row("true", "true"), row("false", "false")]
    m = score_against_labels(rows)
    assert m["strict_accuracy"] == 1.0
    assert m["selective_accuracy"] == 1.0
    assert m["coverage"] == 1.0
    assert m["uncertain_rate"] == 0.0


def test_uncertain_hits_strict_not_selective():
    rows = [row("true", "true"), row("false", "uncertain")]
    m = score_against_labels(rows)
    assert m["strict_accuracy"] == 0.5
    assert m["selective_accuracy"] == 1.0
    assert m["coverage"] == 0.5
    assert m["uncertain_rate"] == 0.5


def test_confusion_table():
    rows = [row("true", "true"), row("true", "false"), row("false", "false"),
            row("false", "uncertain")]
    m = score_against_labels(rows)
    assert m["confusion"] == {"false->false": 1, "false->uncertain": 1,
                              "true->false": 1, "true->true": 1}


def test_confidence_calibration_split():
    rows = [row("true", "true", 90.0), row("true", "false", 60.0)]
    m = score_against_labels(rows)
    assert m["mean_confidence_correct"] == 90.0
    assert m["mean_confidence_incorrect"] == 60.0


def test_unlabeled_rows_excluded_from_metrics():
    rows = [row(None, "true"), row("true", "true")]
    m = score_against_labels(rows)
    assert m["n_rows"] == 2
    assert m["n_labeled"] == 1
    assert m["strict_accuracy"] == 1.0


def test_empty_dataset_yields_none_metrics():
    m = score_against_labels([])
    assert m["strict_accuracy"] is None
    assert m["coverage"] is None
    assert m["confusion"] == {}
