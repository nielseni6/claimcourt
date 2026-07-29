"""Pydantic schemas for critic and judge output. All fields tolerant so a
slightly-malformed model response still parses instead of crashing the run."""
from __future__ import annotations

from pydantic import BaseModel, field_validator


def _coerce_text(v):
    """Models occasionally emit a list (or null) for a free-text field —
    e.g. gemini returning disputed_by=[] — which must not cost us the judge."""
    if v is None:
        return ""
    if isinstance(v, list):
        return "; ".join(s for s in (str(x).strip() for x in v) if s)
    return v


class Issue(BaseModel):
    severity: str = "minor"          # critical | major | minor | nit
    description: str = ""
    suggested_fix: str = ""


class Critique(BaseModel):
    candidate_id: int
    critic_model: str = ""
    summary: str = ""
    issues: list[Issue] = []
    verdict: str = "revise"          # accept | revise | reject


class JudgeScore(BaseModel):
    candidate_id: int
    score: float = 0.0               # 0-10
    reason: str = ""


class Decision(BaseModel):
    winner_id: int
    rationale: str = ""
    scores: list[JudgeScore] = []


class ClaimAssessment(BaseModel):
    checkability: str = ""           # well-established | contested | unverifiable | outside-my-knowledge
    verdict: str = "uncertain"       # true | false | contested | uncertain
    confidence: float = 0.0          # 0-100
    justification: str = ""
    cited_items: list[int] = []      # evidence mode: dossier item indices


class EpistemicAssessment(BaseModel):
    """Per-judge output for overclaim detection (pcj/epistemic.py)."""
    status: str = "unresolvable"     # settled | contested | unresolvable
    verdict: str = "uncertain"       # truth lean when settled: true | false | uncertain
    confidence: float = 0.0          # 0-100
    disputed_by: str = ""            # who/what credibly disputes it ('' = nobody)
    would_settle: str = ""           # what evidence would settle it
    justification: str = ""
    cited_items: list[int] = []      # evidence mode: dossier item indices

    _text_fields = field_validator("disputed_by", "would_settle",
                                   "justification", mode="before")(_coerce_text)


class DisputeProbe(BaseModel):
    """Dispute-mapping probe output (pcj/epistemic.py). Maps the evidence
    landscape — assessment, never advocacy: constructing persuasive cases for
    arbitrary claims is a dual-use operation several models (correctly)
    refuse, which would silently bias the probe toward refusal-shaped output."""
    support_summary: str = ""      # best ACTUAL support that exists for the claim
    dispute_summary: str = ""      # who/what credibly disputes it, on what evidence
    belief_origin: str = ""        # where belief comes from when support is weak
    dispute_credibility: float = 0.0  # 0 frivolous .. 50 live controversy .. 100 dispute IS the consensus
    note: str = ""

    _text_fields = field_validator("support_summary", "dispute_summary",
                                   "belief_origin", "note", mode="before")(_coerce_text)
