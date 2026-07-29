"""Evidence mode: mode routing, web retrieval, guards, and dossier building.

Design: docs/evidence_mode_spec.md. Key principles implemented here:
- route on claim properties, never model introspection (stage 1 regex,
  stage 2 volatility router; router failure errs toward evidence)
- one shared, archivable dossier per claim (not per-judge search)
- guards: circular-source (virality is not evidence), injection stripping,
  source quality tiers, per-source and per-dossier token caps
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from html.parser import HTMLParser

from . import nodes
from .config import Config, ModelRef

QUERYGEN_SYS = (
    "You generate web search queries to verify a factual claim. Produce 2-4 "
    "short, distinct queries. At least one query must be NEGATION-SEEKING "
    "(e.g. appending 'false', 'debunked', 'fact check') so retrieval is not "
    "confirmation-biased. Respond ONLY with JSON:\n"
    '{"queries": ["...", "..."]}'
)

ROUTER_SYS = (
    "You decide whether verifying a claim requires WEB EVIDENCE or can rely "
    "on stable general knowledge. Judge the CLAIM'S PROPERTIES only — do not "
    "consider whether you personally know the answer.\n"
    "Route 'evidence' when the claim involves mutable facts (officeholders, "
    "records, rankings, prices, statistics, product versions, sports results, "
    "ongoing situations), recent or dated events, or long-tail/obscure "
    "entities. Route 'parametric' for immutable facts (mathematics, settled "
    "history, geography, physical constants, definitions). Respond ONLY with "
    'JSON:\n{"route": "evidence|parametric", "reasons": ["..."]}'
)

FRESHNESS_RE = re.compile(
    r"\b(current(ly)?|latest|recent(ly)?|as of|this (year|month|week)|today|now|ongoing)\b",
    re.IGNORECASE,
)
YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")

INJECTION_LINE_RE = re.compile(
    r"ignore (all|any|previous|prior)|disregard .{0,30}instructions|you are now"
    r"|system prompt|<\s*/?(system|tool|function)|^\s*assistant\s*:|BEGIN INSTRUCTIONS",
    re.IGNORECASE,
)

USER_AGENT = "pcj-evidence/1.0"


# --- mode routing ---------------------------------------------------------------


def stage1_route(claim: str, cutoff_year: int) -> dict | None:
    """Free deterministic router: explicit recent dates or freshness words."""
    years = [int(y) for y in YEAR_RE.findall(claim)]
    if any(y >= cutoff_year for y in years):
        return {"route": "evidence", "stage": 1,
                "reasons": [f"explicit year >= {cutoff_year}"]}
    m = FRESHNESS_RE.search(claim)
    if m:
        return {"route": "evidence", "stage": 1,
                "reasons": [f"freshness indexical: {m.group(0)!r}"]}
    return None


def _router_ref(cfg: Config) -> ModelRef:
    return cfg.evidence.router or cfg.evidence.retriever or cfg.proposers[0]


def decide_route(cfg: Config, claim: str) -> dict:
    """Stages 1-2. Router failure routes to evidence (errs toward grounding)."""
    hit = stage1_route(claim, cfg.evidence.cutoff_year)
    if hit:
        return hit
    try:
        data = nodes._call_json(cfg, _router_ref(cfg), 0.0, ROUTER_SYS,
                                f"CLAIM:\n{claim}", role="router")
        route = "evidence" if str(data.get("route", "")).lower().startswith("e") else "parametric"
        return {"route": route, "stage": 2,
                "reasons": [str(r) for r in data.get("reasons", [])][:4]}
    except Exception as e:  # noqa: BLE001
        return {"route": "evidence", "stage": 2, "reasons": [f"router failed: {e}"]}


# --- search backends --------------------------------------------------------------


def check_backend_ready(cfg: Config) -> None:
    """Hard startup error (spec 8) instead of 30 per-claim failures."""
    b = cfg.evidence.backend
    if b == "tavily" and not os.environ.get("TAVILY_API_KEY"):
        raise RuntimeError("evidence backend 'tavily' needs TAVILY_API_KEY (env or .env)")
    if b == "brave" and not os.environ.get("BRAVE_API_KEY"):
        raise RuntimeError("evidence backend 'brave' needs BRAVE_API_KEY (env or .env)")
    if b == "searxng" and not cfg.evidence.searxng_base_url:
        raise RuntimeError("evidence backend 'searxng' needs evidence.searxng_base_url in config.yaml")
    if b not in ("tavily", "brave", "searxng"):
        raise RuntimeError(f"unknown evidence backend: {b!r}")


def _http(url: str, headers: dict | None = None, payload: dict | None = None, timeout: int = 30):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data,
                                 headers={"User-Agent": USER_AGENT, **(headers or {})})
    if payload is not None:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def search(cfg: Config, query: str) -> list[dict]:
    """Returns [{title, url, snippet}] from the configured backend."""
    ev = cfg.evidence
    k = ev.results_per_query
    if ev.backend == "tavily":
        out = _http("https://api.tavily.com/search",
                    payload={"api_key": os.environ["TAVILY_API_KEY"],
                             "query": query, "max_results": k})
        return [{"title": r.get("title", ""), "url": r.get("url", ""),
                 "snippet": r.get("content", "")} for r in out.get("results", [])[:k]]
    if ev.backend == "brave":
        q = urllib.parse.quote(query)
        out = _http(f"https://api.search.brave.com/res/v1/web/search?q={q}&count={k}",
                    headers={"X-Subscription-Token": os.environ["BRAVE_API_KEY"],
                             "Accept": "application/json"})
        return [{"title": r.get("title", ""), "url": r.get("url", ""),
                 "snippet": r.get("description", "")}
                for r in out.get("web", {}).get("results", [])[:k]]
    if ev.backend == "searxng":
        q = urllib.parse.quote(query)
        base = ev.searxng_base_url.rstrip("/")
        out = _http(f"{base}/search?q={q}&format=json")
        return [{"title": r.get("title", ""), "url": r.get("url", ""),
                 "snippet": r.get("content", "")} for r in out.get("results", [])[:k]]
    raise RuntimeError(f"unknown evidence backend: {ev.backend!r}")


# --- fetch + extract ---------------------------------------------------------------


class _TextExtractor(HTMLParser):
    _SKIP = {"script", "style", "noscript", "svg", "nav", "footer", "header", "aside"}

    def __init__(self):
        super().__init__()
        self._skip_depth = 0
        self.chunks: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self._skip_depth += 1

    def handle_endtag(self, tag):
        if tag in self._SKIP and self._skip_depth:
            self._skip_depth -= 1

    def handle_data(self, data):
        if not self._skip_depth and data.strip():
            self.chunks.append(data.strip())


def extract_text(html: str) -> str:
    p = _TextExtractor()
    try:
        p.feed(html)
    except Exception:  # noqa: BLE001 - malformed HTML: keep what we got
        pass
    return re.sub(r"\s+", " ", " ".join(p.chunks)).strip()


def fetch_text(url: str, timeout: int = 20, max_bytes: int = 1_500_000) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read(max_bytes)
    return extract_text(raw.decode("utf-8", errors="replace"))


# --- guards -----------------------------------------------------------------------


def domain_tier(url: str, cfg: Config) -> str:
    netloc = urllib.parse.urlparse(url).netloc.lower()
    for d in cfg.evidence.tier_a_domains:
        if d.lower() in netloc or netloc.endswith(d.lower()):
            return "A"
    for d in cfg.evidence.tier_b_domains:
        if d.lower() in netloc:
            return "B"
    return "C"


def _content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) >= 4}


def is_circular(claim: str, text: str) -> bool:
    """Near-duplicate of the claim with little novel content = not evidence.
    Measured on the TEXT side: mostly claim words, few novel words."""
    cw, tw = _content_words(claim), _content_words(text)
    if not cw or not tw:
        return not tw  # empty text is useless either way
    claim_fraction = len(cw & tw) / len(tw)
    novel = len(tw - cw)
    return claim_fraction > 0.5 and novel < 20


def strip_injection(text: str) -> tuple[str, bool]:
    """Remove instruction-shaped lines; report whether anything was removed."""
    kept, hit = [], False
    for line in text.splitlines() or [text]:
        if INJECTION_LINE_RE.search(line):
            hit = True
        else:
            kept.append(line)
    return "\n".join(kept).strip(), hit


# --- dossier -----------------------------------------------------------------------

_TIER_ORDER = {"A": 0, "B": 1, "C": 2}


def _truncate_tokens(text: str, max_tokens: int) -> tuple[str, bool]:
    limit = max_tokens * 4  # ~4 chars/token
    return (text[:limit], True) if len(text) > limit else (text, False)


def generate_queries(cfg: Config, claim: str) -> list[str]:
    ref = cfg.evidence.retriever or cfg.proposers[0]
    data = nodes._call_json(cfg, ref, cfg.settings.critic_temperature, QUERYGEN_SYS,
                            f"CLAIM:\n{claim}", role="query-gen")
    queries = [str(q).strip() for q in data.get("queries", []) if str(q).strip()][:4]
    if not queries:
        queries = [claim]
    negation_markers = ("false", "debunk", "fact check", "fact-check", "myth", "not true")
    if not any(m in q.lower() for q in queries for m in negation_markers):
        queries.append(f"{claim} fact check")
    return queries


def build_dossier(cfg: Config, claim: str, claim_id: int = 0,
                  queries: list[str] | None = None) -> dict:
    """Query -> search -> fetch -> guard -> tiered, token-capped dossier.
    Callers may inject their own query set (e.g. the controversy-seeking
    queries used for overclaim detection)."""
    queries = queries or generate_queries(cfg, claim)
    seen: set[str] = set()
    candidates: list[dict] = []
    dropped: list[dict] = []

    for q in queries:
        try:
            results = search(cfg, q)
        except Exception as e:  # noqa: BLE001 - one query failing is survivable
            dropped.append({"url": f"query:{q}", "reason": f"search-error: {e}"})
            continue
        for r in results:
            url = r.get("url", "")
            if not url or url in seen:
                continue
            seen.add(url)
            candidates.append(r)

    items = []
    for r in candidates:
        url = r["url"]
        try:
            text = fetch_text(url)
        except Exception:  # noqa: BLE001 - fall back to the search snippet
            text = r.get("snippet", "")
            if not text:
                dropped.append({"url": url, "reason": "fetch-error"})
                continue
        text, injected = strip_injection(text)
        if injected and not text:
            dropped.append({"url": url, "reason": "injection"})
            continue
        if is_circular(claim, text):
            dropped.append({"url": url, "reason": "circular"})
            continue
        text, truncated = _truncate_tokens(text, cfg.evidence.max_source_tokens)
        items.append({
            "url": url,
            "title": r.get("title", ""),
            "tier": domain_tier(url, cfg),
            "text": text,
            "sha256_10": hashlib.sha256(text.encode()).hexdigest()[:10],
            "truncated": truncated,
            "injection_stripped": injected,
        })

    items.sort(key=lambda i: _TIER_ORDER[i["tier"]])
    kept, budget = [], cfg.evidence.max_dossier_tokens * 4
    for it in items:
        if budget - len(it["text"]) < 0 and kept:
            dropped.append({"url": it["url"], "reason": "dossier-budget"})
            continue
        budget -= len(it["text"])
        kept.append(it)

    return {
        "claim_id": claim_id,
        "queries": queries,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "backend": cfg.evidence.backend,
        "items": kept,
        "dropped": dropped,
    }


def render_dossier(dossier: dict) -> str:
    """Prompt-facing rendering: numbered, delimited, explicitly untrusted."""
    if not dossier["items"]:
        return "(the evidence dossier is empty)"
    blocks = []
    for i, it in enumerate(dossier["items"]):
        blocks.append(
            f"[{i}] {it['title']} — {it['url']} (source tier {it['tier']})\n"
            f"<<<EVIDENCE {i}>>>\n{it['text']}\n<<<END {i}>>>"
        )
    return "\n\n".join(blocks)
