"""End-to-end graph behavior with scripted models: loop control, state shape."""
from conftest import invoke, make_cfg

from pcj.nodes import route_after_critique


def test_accept_first_pass_skips_revision(cfg, scripted):
    scripted.verdict = "accept"
    s = invoke(cfg)
    assert s.get("iteration", 0) == 0
    assert not any(c.get("revised") for c in s["candidates"])
    assert s["final"]


def test_persistent_reject_hits_cap(cfg, scripted):
    scripted.verdict = "reject"
    s = invoke(cfg)
    assert s["iteration"] == cfg.settings.max_revisions
    assert all(c.get("revised") for c in s["candidates"])
    assert s["final"]


def test_revision_disabled_bypasses_loop(scripted):
    cfg = make_cfg(enable_revision=False)
    scripted.verdict = "reject"  # would loop if revision were enabled
    s = invoke(cfg)
    assert s.get("iteration", 0) == 0
    assert s["final"]


def test_timings_recorded_per_phase(cfg, scripted):
    scripted.verdict = "reject"
    s = invoke(cfg)
    t = s["timings"]
    assert set(t) == {"propose", "critique", "revise", "jury"}
    assert len(t["propose"]) == 1
    assert len(t["critique"]) == cfg.settings.max_revisions + 1  # initial + per pass
    assert len(t["revise"]) == cfg.settings.max_revisions
    assert len(t["jury"]) == 1


def test_all_candidates_present_and_ordered(cfg, scripted):
    s = invoke(cfg)
    assert [c["id"] for c in s["candidates"]] == [0, 1, 2]
    assert [c["model"] for c in s["candidates"]] == ["p-glm", "p-claude", "p-gemini"]


def test_unicode_task_and_output_survive(cfg, scripted):
    s = invoke(cfg, task="Explain → why ≤ and ≥ matter — with émphasis")
    assert s["final"].startswith("draft by")


# --- router unit tests: mixed verdicts without full graph runs ---------------

def _state(verdicts, iteration=0):
    return {"iteration": iteration,
            "critiques": [{"verdict": v} for v in verdicts]}


def test_router_any_revise_loops(cfg):
    assert route_after_critique(_state(["accept", "revise", "accept"]), cfg) == "revise"


def test_router_any_reject_loops(cfg):
    assert route_after_critique(_state(["accept", "accept", "reject"]), cfg) == "revise"


def test_router_all_accept_goes_to_jury(cfg):
    assert route_after_critique(_state(["accept", "accept", "accept"]), cfg) == "jury"


def test_router_respects_cap(cfg):
    s = _state(["reject"] * 3, iteration=cfg.settings.max_revisions)
    assert route_after_critique(s, cfg) == "jury"


def test_router_disabled_revision(cfg):
    cfg.settings.enable_revision = False
    assert route_after_critique(_state(["reject"]), cfg) == "jury"
