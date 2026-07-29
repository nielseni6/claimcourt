"""Load model-role configuration from config.yaml + secrets from .env."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv


@dataclass
class ModelRef:
    model: str
    family: str
    reasoning_effort: str | None = None  # per-model override: "minimal"|"low"|"medium"|"high" (OpenRouter unified reasoning)


@dataclass
class Settings:
    enable_revision: bool = True
    max_revisions: int = 3           # cap on critique->revise loop passes
    temperature: float = 0.7         # proposer/revise sampling
    critic_temperature: float = 0.2  # evaluation should be near-deterministic
    judge_temperature: float = 0.0
    json_retries: int = 1            # extra attempts when a critic/judge returns non-JSON
    max_concurrency: int = 8         # keep >= jury size so voting runs in one wave
    request_timeout: int = 120
    max_tokens: int | None = 4096    # cap per-call output; None = unbounded (slower, pricier)
    provider_sort: str | None = "throughput"  # OpenRouter backend routing: throughput | latency | price | None
    panel_aggregation: str = "majority_vote"   # majority_vote | mean_score
    # Claim-verification commit gates (instrument v3). A committed true/false
    # verdict must (a) not face polar_veto_min+ opposing polar votes, and
    # (b) hold >= commit_threshold of the polar (true+false) votes.
    commit_threshold: float = 0.6    # winner's share of polar votes required to commit
    polar_veto_min: int = 2          # true AND false each >= this -> jury is split -> abstain (0 disables)
    # Overclaim detection (pcj/epistemic.py). Validated 2026-07-24 on the
    # hand-curated overclaims_v1 set: flag precision 1.000 / recall 0.854.
    # An offline sweep of alternative gates found none better; probe-credibility
    # banding did not generalize and is deliberately not used as a gate.
    epistemic_contested_min: int = 2  # judges voting contested to flag a claim contested
    epistemic_probe: bool = True      # run the dispute-map probe before the panel
    seed: int | None = None          # sampling seed, honored by some providers; recorded in manifest
    trace: bool = False              # archive exact prompts + raw responses per call (audit trail)
    exclude_conflicted_judges: bool = False  # drop judges sharing a family with any candidate


@dataclass
class EvidenceSettings:
    """Evidence mode (docs/evidence_mode_spec.md). Mode itself comes from the
    CLI (off | auto | evidence); these are the knobs behind it."""
    backend: str = "tavily"              # tavily | brave | searxng
    searxng_base_url: str = ""           # required only for backend: searxng
    retriever: ModelRef | None = None    # query generation; None = first proposer
    router: ModelRef | None = None       # stage-2 router; None = retriever
    results_per_query: int = 3
    max_source_tokens: int = 1500
    max_dossier_tokens: int = 6000
    blind_judges: int = 1                # taken from the END of the judges list
    count_blind_votes: bool = False
    cutoff_year: int = 2025              # stage-1: explicit years >= this route to evidence
    escalation_agreement: float = 0.8    # stage-3: parametric agreement below this escalates
    tier_a_domains: list = field(default_factory=lambda: [
        "wikipedia.org", "reuters.com", "apnews.com", ".gov"])
    tier_b_domains: list = field(default_factory=lambda: [
        "nytimes.com", "bbc.", "theguardian.com", "washingtonpost.com",
        "cnn.com", "nbcnews.com", "espn.com", "nature.com", "science.org"])


@dataclass
class Config:
    base_url: str
    proposers: list[ModelRef]
    critics: list[ModelRef]
    judges: list[ModelRef]
    settings: Settings
    evidence: EvidenceSettings = field(default_factory=EvidenceSettings)
    # Per-call token accounting, appended by nodes._call during a run
    # (list.append is thread-safe under the GIL). Reset per Config instance.
    usage: list[dict] = field(default_factory=list)
    # Full call transcript when settings.trace is on: prompts + raw responses.
    trace_log: list[dict] = field(default_factory=list)
    # Which source supplied OPENROUTER_API_KEY (provenance; see manifest).
    key_source: str = "unknown"


def _read_key_from_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("OPENROUTER_API_KEY="):
            value = line.split("=", 1)[1].strip().strip('"').strip("'")
            return value or None
    return None


def _resolve_api_key(d: dict[str, Any]) -> str:
    """Populate OPENROUTER_API_KEY and return which source supplied it.

    Default priority: process environment variable > project ./.env > first
    existing fallback file (e.g. a local Hermes Agent install).

    With openrouter.key_file_wins: true the FILE sources take priority over an
    inherited environment variable — for machines where an unrelated project
    exports OPENROUTER_API_KEY user-wide and would otherwise silently win
    (and silently bill the wrong account).
    """
    load_dotenv(override=False)  # project ./.env may carry other variables

    o = d.get("openrouter", {})
    fallback = o.get("key_env_fallback", ["~/AppData/Local/hermes/.env", "~/.hermes/.env"])
    if isinstance(fallback, str):  # back-compat: a single path is fine too
        fallback = [fallback] if fallback else []

    env_key = os.environ.get("OPENROUTER_API_KEY")
    project_key = _read_key_from_file(Path(".env"))
    fb_key, fb_path = None, None
    for fb in fallback:
        p = Path(fb).expanduser()
        if p.is_file() and fb_path is None:
            # Load the OTHER variables from the first existing fallback file
            # (e.g. TAVILY_API_KEY living next to the OpenRouter key). Never
            # overrides real env vars; OPENROUTER_API_KEY itself still follows
            # the explicit precedence below (env_key was captured first).
            load_dotenv(p, override=False)
            fb_path = str(p)
            fb_key = _read_key_from_file(p)
    if fb_key is None:
        fb_path = None

    ordered = [("project-env-file", project_key), (f"fallback-file:{fb_path}", fb_key),
               ("process-env", env_key)]
    if not o.get("key_file_wins", False):
        ordered = [ordered[-1], *ordered[:-1]]

    for source, key in ordered:
        if key:
            os.environ["OPENROUTER_API_KEY"] = key
            return source
    return "none"


def load_config(path: str = "config.yaml") -> Config:
    with open(path, "r", encoding="utf-8") as f:
        d: dict[str, Any] = yaml.safe_load(f)

    key_source = _resolve_api_key(d)

    base_url = d.get("openrouter", {}).get("base_url", "https://openrouter.ai/api/v1")
    proposers = [ModelRef(**m) for m in d["proposers"]]
    critics = [ModelRef(**m) for m in d["critics"]]

    # Accept a jury (`judges:` list) or a single `judge:` for backward compat.
    if d.get("judges"):
        judges = [ModelRef(**m) for m in d["judges"]]
    elif d.get("judge"):
        judges = [ModelRef(**d["judge"])]
    else:
        raise KeyError("config.yaml must define 'judges' (a list) or 'judge'")

    settings = Settings(**d.get("settings", {}))

    ev_kwargs = dict(d.get("evidence", {}) or {})
    for role in ("retriever", "router"):
        if ev_kwargs.get(role):
            ev_kwargs[role] = ModelRef(**ev_kwargs[role])
    evidence = EvidenceSettings(**ev_kwargs)

    return Config(base_url=base_url, proposers=proposers, critics=critics,
                  judges=judges, settings=settings, evidence=evidence,
                  key_source=key_source)
