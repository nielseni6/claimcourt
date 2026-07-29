"""Shared fixtures: a programmatic Config (no dependence on the user's
config.yaml) and a scripted stand-in for the model-call layer, so every test
is offline, deterministic, and free."""
from __future__ import annotations

import json

import pytest

import pcj.epistemic as epistemic_mod
import pcj.evidence as evidence_mod
import pcj.nodes as nodes
import pcj.verify as verify_mod
from pcj.config import Config, ModelRef, Settings


def make_cfg(**settings_overrides) -> Config:
    proposers = [
        ModelRef("p-glm", "glm"),
        ModelRef("p-claude", "anthropic"),
        ModelRef("p-gemini", "google"),
    ]
    checkers = [
        ModelRef("c-qwen", "qwen"),
        ModelRef("c-grok", "xai", reasoning_effort="minimal"),
        ModelRef("c-gemini", "google"),
        ModelRef("c-minimax", "minimax"),
        ModelRef("c-deepseek", "deepseek"),
    ]
    defaults = dict(max_revisions=2, json_retries=1, max_concurrency=4)
    return Config(
        base_url="http://test.invalid/v1",
        proposers=proposers,
        critics=list(checkers),
        judges=list(checkers),
        settings=Settings(**{**defaults, **settings_overrides}),
    )


class ScriptedLLM:
    """Deterministic fake for nodes._call, steerable per test.

    Knobs:
      verdict            critic verdict for every candidate
      judge_winner       winner_id every judge returns
      fail_models        model names whose calls raise (any role)
      fail_json_once     model names that return garbage until the JSON nudge
      fail_json_always   model names that always return garbage on JSON tasks
    """

    def __init__(self):
        self.verdict = "accept"
        self.judge_winner = 0
        self.claim_verdict = "true"          # default verifier verdict
        self.claim_verdicts: dict[str, str] = {}  # per-model override
        self.claim_checkability = "well-established"   # v3: verifier step-1 label
        self.claim_checkabilities: dict[str, str] = {}  # per-model override
        self.status = "settled"                       # epistemic: default status
        self.statuses: dict[str, str] = {}            # per-model status override
        self.disputed_by = ""                         # epistemic: dispute attribution
        self.probe_credibility = 10                   # dispute-map credibility rating
        self.decomposed = ["claim one", "claim two"]
        self.router_route = "parametric"     # stage-2 router output
        self.queries = ["q one", "q two false debunked"]
        self.evidence_verdict = "true"       # dossier-judge verdict
        self.cited_items = [0]               # dossier-judge citations
        self.fail_models: set[str] = set()
        self.fail_json_once: set[str] = set()
        self.fail_json_always: set[str] = set()
        self.calls: list[dict] = []

    def __call__(self, cfg, ref, temperature, system, human, role="unspecified"):
        self.calls.append({"model": ref.model, "role": role, "system": system,
                           "temperature": temperature, "human": human})
        if ref.model in self.fail_models:
            raise RuntimeError(f"scripted failure for {ref.model}")
        if system == verify_mod.DECOMPOSE_SYS:
            return json.dumps({"claims": self.decomposed})
        if system == evidence_mod.ROUTER_SYS:
            return json.dumps({"route": self.router_route, "reasons": ["scripted"]})
        if system == evidence_mod.QUERYGEN_SYS:
            return json.dumps({"queries": self.queries})
        if system == epistemic_mod.PROBE_SYS:
            return json.dumps({"support_summary": "support exists",
                               "dispute_summary": "dispute exists",
                               "belief_origin": "origin",
                               "dispute_credibility": self.probe_credibility,
                               "note": "scripted"})
        if system in (epistemic_mod.EPISTEMIC_SYS, epistemic_mod.EPISTEMIC_EVIDENCE_SYS):
            if self._json_garbled(ref, human):
                return ""
            status = self.statuses.get(ref.model, self.status)
            verdict = self.claim_verdicts.get(ref.model, self.claim_verdict)
            out = {"status": status, "verdict": verdict, "confidence": 80,
                   "disputed_by": self.disputed_by, "would_settle": "a study",
                   "justification": "because"}
            if system == epistemic_mod.EPISTEMIC_EVIDENCE_SYS:
                out["cited_items"] = self.cited_items
            return json.dumps(out)
        if system == verify_mod.EVIDENCE_VERIFY_SYS:
            if self._json_garbled(ref, human):
                return ""
            verdict = self.claim_verdicts.get(ref.model, self.evidence_verdict)
            check = self.claim_checkabilities.get(ref.model, self.claim_checkability)
            return json.dumps({"checkability": check, "verdict": verdict,
                               "confidence": 85, "justification": "grounded",
                               "cited_items": self.cited_items})
        if system == verify_mod.VERIFY_SYS:
            if self._json_garbled(ref, human):
                return ""
            verdict = self.claim_verdicts.get(ref.model, self.claim_verdict)
            check = self.claim_checkabilities.get(ref.model, self.claim_checkability)
            return json.dumps({"checkability": check, "verdict": verdict,
                               "confidence": 80, "justification": "because"})
        if system == nodes.PROPOSER_SYS:
            return f"draft by {ref.model}"
        if system == nodes.CRITIC_SYS:
            if self._json_garbled(ref, human):
                return "sorry, no JSON here"
            issues = [] if self.verdict == "accept" else [
                {"severity": "major", "description": "issue", "suggested_fix": "fix"}]
            return json.dumps({"summary": "s", "issues": issues, "verdict": self.verdict})
        if system == nodes.REVISE_SYS:
            return f"revised by {ref.model}"
        if system == nodes.JUDGE_SYS:
            if self._json_garbled(ref, human):
                return ""
            return json.dumps({
                "winner_id": self.judge_winner,
                "rationale": "because",
                "scores": [{"candidate_id": i, "score": 8 - i} for i in range(3)],
            })
        raise AssertionError(f"unknown system prompt: {system[:40]}")

    def _json_garbled(self, ref, human) -> bool:
        if ref.model in self.fail_json_always:
            return True
        return ref.model in self.fail_json_once and nodes.JSON_NUDGE not in human


@pytest.fixture
def scripted(monkeypatch) -> ScriptedLLM:
    llm = ScriptedLLM()
    monkeypatch.setattr(nodes, "_call", llm)
    return llm


@pytest.fixture
def cfg() -> Config:
    return make_cfg()


def invoke(cfg: Config, task: str = "test task"):
    from pcj.graph import build_graph
    app = build_graph(cfg)
    return app.invoke({"task": task}, {"recursion_limit": 2 * cfg.settings.max_revisions + 15})
