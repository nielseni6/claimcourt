"""Offline self-test: exercises the full graph with stubbed model calls.

    python selftest.py

No API key or network needed, zero cost. Verifies:
  - graph wiring (propose -> critique -> revise loop -> jury)
  - loop cap + early exit + revision-disabled bypass
  - JSON-retry recovery when a checker returns non-JSON on the first try
  - critic rotation (different critic per revise pass, never same-family)
  - jury aggregation (majority vote, mean-score tie-break, mean_score mode)
  - tolerant JSON extraction (fences, surrounding prose)
"""
from __future__ import annotations

import json
import sys

import pcj.nodes as nodes
from pcj.config import load_config
from pcj.graph import build_graph
from pcj.nodes import _aggregate
from pcj.util import parse_json

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILURES.append(name)


def main() -> None:  # noqa: PLR0915
    cfg = load_config("config.yaml")

    # --- stub the model call layer -------------------------------------------
    VERDICT = {"v": "reject"}
    FLAKY = {"remaining": 0}          # first N JSON calls return garbage
    CRITICS_USED: list[tuple[int, str]] = []

    real_pick = nodes._pick_critic

    def spy_pick(candidate_family, seed, c):
        ref = real_pick(candidate_family, seed, c)
        CRITICS_USED.append((seed, ref.model))
        return ref

    def fake_call(cfg_, ref, temperature, system, human, role="unspecified"):
        if system == nodes.PROPOSER_SYS:
            return f"draft by {ref.model}"
        if system == nodes.CRITIC_SYS:
            if FLAKY["remaining"] > 0 and nodes.JSON_NUDGE not in human:
                FLAKY["remaining"] -= 1
                return ""  # simulate a thinking model returning empty content
            return json.dumps({"summary": "s", "issues": [{"severity": "major", "description": "x"}], "verdict": VERDICT["v"]})
        if system == nodes.REVISE_SYS:
            return f"revised by {ref.model}"
        if system == nodes.JUDGE_SYS:
            return json.dumps({"winner_id": 0, "rationale": "best", "scores": [{"candidate_id": 0, "score": 8}]})
        return "?"

    nodes._call = fake_call
    nodes._pick_critic = spy_pick
    limit = {"recursion_limit": 2 * cfg.settings.max_revisions + 15}

    # --- 1. loop runs to cap on persistent rejects ----------------------------
    VERDICT["v"] = "reject"
    app = build_graph(cfg)
    s = app.invoke({"task": "t"}, limit)
    check("loop capped at max_revisions", s.get("iteration") == cfg.settings.max_revisions,
          f"iterations={s.get('iteration')}")
    check("all candidates revised", all(c.get("revised") for c in s["candidates"]))
    check("jury produced a final answer", bool(s.get("final")))

    # --- 2. critic rotation: fresh critic per pass, never same-family ---------
    per_cand: dict[int, set[str]] = {}
    for seed, model in CRITICS_USED:
        per_cand.setdefault(seed % len(cfg.proposers), set()).add(model)
    rotated = any(len(models) > 1 for models in per_cand.values())
    check("critic rotates across revise passes", rotated,
          f"distinct critics per candidate: {[len(v) for v in per_cand.values()]}")
    same_family = False
    for i, p in enumerate(cfg.proposers):
        for seed in range(cfg.settings.max_revisions + 1):
            ref = real_pick(p.family, i + seed, cfg)
            if ref.family == p.family:
                same_family = True
    check("no same-family critic across any pass", not same_family)

    # --- 3. early exit on accept ----------------------------------------------
    VERDICT["v"] = "accept"
    s = app.invoke({"task": "t"}, limit)
    check("early exit when critics accept", s.get("iteration", 0) == 0)

    # --- 4. JSON retry recovers a flaky checker -------------------------------
    VERDICT["v"] = "accept"
    FLAKY["remaining"] = 1
    s = app.invoke({"task": "t"}, limit)
    recovered = all("(critique unavailable" not in cr.get("summary", "") for cr in s.get("critiques", []))
    check("json retry recovers empty-output critic", recovered)

    # --- 5. revision disabled --------------------------------------------------
    cfg.settings.enable_revision = False
    s = build_graph(cfg).invoke({"task": "t"}, {"recursion_limit": 40})
    check("enable_revision=false bypasses loop", s.get("iteration", 0) == 0 and bool(s.get("final")))
    cfg.settings.enable_revision = True

    # --- 6. aggregation ---------------------------------------------------------
    ids = [0, 1, 2]
    panel = [
        {"winner_id": 1, "scores": [{"candidate_id": 0, "score": 6}, {"candidate_id": 1, "score": 9}, {"candidate_id": 2, "score": 4}]},
        {"winner_id": 1, "scores": [{"candidate_id": 0, "score": 5}, {"candidate_id": 1, "score": 8}, {"candidate_id": 2, "score": 7}]},
        {"winner_id": 2, "scores": [{"candidate_id": 0, "score": 3}, {"candidate_id": 1, "score": 6}, {"candidate_id": 2, "score": 9}]},
    ]
    w, _ = _aggregate(ids, panel, "majority_vote")
    check("majority vote picks 2-vote winner", w == 1)
    tie = [{"winner_id": i, "scores": [{"candidate_id": i, "score": sc}]} for i, sc in [(0, 9), (1, 7), (2, 8)]]
    w, _ = _aggregate(ids, tie, "majority_vote")
    check("3-way tie broken by mean score", w == 0)
    w, _ = _aggregate(ids, panel, "mean_score")
    check("mean_score mode picks highest mean", w == 1)

    # --- 7. tolerant JSON parsing -----------------------------------------------
    check("parse fenced json", parse_json('here:\n```json\n{"a": 1}\n```\nbye')["a"] == 1)
    check("parse embedded json", parse_json('Sure! {"a": {"b": 2}} hope that helps')["a"]["b"] == 2)
    try:
        parse_json("no json at all")
        check("reject non-json", False)
    except Exception:
        check("reject non-json", True)

    # --- summary ------------------------------------------------------------------
    print(f"\n{len(FAILURES)} failure(s)" if FAILURES else "\nALL CHECKS PASSED")
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
