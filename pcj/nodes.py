"""Graph nodes: propose -> critique -> (revise) -> judge.

Every model call is wrapped so a bad slug, rate limit, or timeout drops that
one candidate/critique instead of killing the whole run.
"""
from __future__ import annotations

import json
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from langchain_core.messages import HumanMessage, SystemMessage

from .config import Config, ModelRef
from .llm import make_llm
from .schemas import Critique, Decision
from .state import State
from .util import parse_json

PROPOSER_SYS = (
    "You are an expert problem solver. Produce the best possible answer to the "
    "user's task: complete, correct, concrete, and well-reasoned. Do not hedge."
)

CRITIC_SYS = (
    "You are a rigorous, INDEPENDENT critic from a different model family than "
    "the author. Hunt for real defects: factual/logic errors, missing "
    "requirements, unsupported claims, weak reasoning, security or edge-case "
    "problems. Do NOT rubber-stamp; if it is genuinely strong, say so briefly. "
    "Respond ONLY with JSON of the form:\n"
    '{"summary": "...", "issues": [{"severity": "critical|major|minor|nit", '
    '"description": "...", "suggested_fix": "..."}], '
    '"verdict": "accept|revise|reject"}'
)

REVISE_SYS = (
    "You are the original author. Revise your answer to fully address the "
    "critique. Keep what was correct, fix what was flagged, and do not "
    "introduce new errors. Output ONLY the improved answer, no preamble."
)

JUDGE_SYS = (
    "You are an impartial judge from a model family distinct from the authors. "
    "Score each candidate 0-10 on correctness, completeness, and how well it "
    "addresses its critique, then pick the single best. Respond ONLY with JSON:\n"
    '{"winner_id": <int>, "rationale": "...", '
    '"scores": [{"candidate_id": <int>, "score": <0-10>, "reason": "..."}]}'
)


def _call(cfg: Config, ref: ModelRef, temperature: float, system: str, human: str, role: str = "unspecified") -> str:
    llm = make_llm(
        ref.model,
        temperature,
        cfg.base_url,
        cfg.settings.request_timeout,
        max_tokens=cfg.settings.max_tokens,
        provider_sort=cfg.settings.provider_sort,
        reasoning_effort=ref.reasoning_effort,
        seed=cfg.settings.seed,
    )
    resp = llm.invoke([SystemMessage(content=system), HumanMessage(content=human)])
    usage = getattr(resp, "usage_metadata", None)
    if usage:  # token accounting for run provenance (see manifest)
        cfg.usage.append({
            "model": ref.model,
            "role": role,
            "input_tokens": usage.get("input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0),
        })
    text = resp.content if isinstance(resp.content, str) else str(resp.content)
    if cfg.settings.trace:  # full audit trail: exact prompts + raw response
        cfg.trace_log.append({
            "model": ref.model,
            "role": role,
            "temperature": temperature,
            "system": system,
            "human": human,
            "response": text,
        })
    return text


JSON_NUDGE = (
    "\n\nREMINDER: your previous reply was not valid JSON. Respond with ONLY "
    "the JSON object — no prose, no code fences, no reasoning text."
)


def _call_json(cfg: Config, ref: ModelRef, temperature: float, system: str, human: str, role: str = "unspecified"):
    """Call a model that must return JSON; on unparseable/empty output, re-ask
    with a strict nudge up to json_retries extra times before raising. Thinking
    models (observed: gemini pro variants) sometimes emit empty content on
    JSON-only tasks — one retry usually recovers the voice instead of dropping it."""
    last_err: Exception | None = None
    prompt = human
    for _ in range(max(0, cfg.settings.json_retries) + 1):
        text = _call(cfg, ref, temperature, system, prompt, role=role)
        try:
            return parse_json(text)
        except Exception as e:  # noqa: BLE001
            last_err = e
            prompt = human + JSON_NUDGE
    raise ValueError(f"no valid JSON after {cfg.settings.json_retries + 1} attempt(s): {last_err}")


def _public_critique(cr: dict) -> dict:
    """Critique as shown to other models: reviewer identity stripped, so
    neither authors nor judges can be swayed by a critic's model name."""
    return {k: v for k, v in cr.items() if k != "critic_model"}


def _pick_critic(candidate_family: str, seed: int, cfg: Config) -> ModelRef:
    """Rotate through the critic pool (seeded by candidate id + revise pass) so
    the whole pool gets used and each pass brings fresh eyes, skipping any
    critic of the same family as the author — same-family review drifts
    together and rubber-stamps. Falls back to the first critic."""
    pool = cfg.critics
    n = len(pool)
    for offset in range(n):
        ref = pool[(seed + offset) % n]
        if ref.family != candidate_family:
            return ref
    return pool[0]


def propose(state: State, cfg: Config) -> dict:
    task = state["task"]

    def run(item: tuple[int, ModelRef]):
        i, ref = item
        try:
            text = _call(cfg, ref, cfg.settings.temperature, PROPOSER_SYS, f"TASK:\n{task}", role="proposer")
            return {"id": i, "model": ref.model, "family": ref.family, "text": text.strip(), "revised": False}
        except Exception as e:  # noqa: BLE001 - resilience is the point
            print(f"[propose] {ref.model} failed: {e}")
            return None

    with ThreadPoolExecutor(max_workers=cfg.settings.max_concurrency) as ex:
        results = list(ex.map(run, list(enumerate(cfg.proposers))))

    candidates = [c for c in results if c]
    if not candidates:
        raise RuntimeError(
            "All proposers failed. Check OPENROUTER_API_KEY and that the model "
            "slugs in config.yaml exist (run: python list_models.py)."
        )
    return {"candidates": candidates}


def critique(state: State, cfg: Config) -> dict:
    task = state["task"]
    cands = state["candidates"]
    # Seed rotation with the revise pass too: a candidate gets a DIFFERENT
    # critic each round instead of the same reviewer re-litigating its list.
    iteration = state.get("iteration", 0)

    def run(c: dict):
        ref = _pick_critic(c["family"], c["id"] + iteration, cfg)
        # Anonymized: the critic never sees which model wrote the draft.
        human = (
            f"TASK:\n{task}\n\n"
            f"CANDIDATE ANSWER (id={c['id']}):\n{c['text']}"
        )
        try:
            data = _call_json(cfg, ref, cfg.settings.critic_temperature, CRITIC_SYS, human, role="critic")
            data["candidate_id"] = c["id"]
            data["critic_model"] = ref.model
            return Critique(**data).model_dump()
        except Exception as e:  # noqa: BLE001
            print(f"[critique] {ref.model} on candidate {c['id']} failed: {e}")
            return {
                "candidate_id": c["id"],
                "critic_model": ref.model,
                "summary": f"(critique unavailable: {e})",
                "issues": [],
                "verdict": "accept",
            }

    with ThreadPoolExecutor(max_workers=cfg.settings.max_concurrency) as ex:
        critiques = list(ex.map(run, cands))
    return {"critiques": critiques}


def revise(state: State, cfg: Config) -> dict:
    task = state["task"]
    crits = {cr["candidate_id"]: cr for cr in state.get("critiques", [])}

    def run(c: dict):
        cr = crits.get(c["id"])
        # Nothing to do if the critic accepted it or found no concrete issues.
        if not cr or cr.get("verdict") == "accept" or not cr.get("issues"):
            return c
        human = (
            f"TASK:\n{task}\n\nYOUR DRAFT:\n{c['text']}\n\n"
            f"CRITIQUE (JSON):\n{json.dumps(_public_critique(cr), indent=2)}"
        )
        try:
            author = ModelRef(model=c["model"], family=c["family"])
            new_text = _call(cfg, author, cfg.settings.temperature, REVISE_SYS, human, role="revise")
            return {**c, "text": new_text.strip(), "revised": True}
        except Exception as e:  # noqa: BLE001
            print(f"[revise] {c['model']} failed: {e}")
            return c

    with ThreadPoolExecutor(max_workers=cfg.settings.max_concurrency) as ex:
        revised = list(ex.map(run, state["candidates"]))
    return {"candidates": revised, "iteration": state.get("iteration", 0) + 1}


def route_after_critique(state: State, cfg: Config) -> str:
    """Conditional edge: run another revise pass, or hand off to the jury.

    Loops while any critique verdict is 'reject' or 'revise', up to
    max_revisions passes; otherwise (converged, or disabled) go to the jury.
    """
    if not cfg.settings.enable_revision:
        return "jury"
    if state.get("iteration", 0) >= cfg.settings.max_revisions:
        return "jury"
    verdicts = [cr.get("verdict", "accept") for cr in state.get("critiques", [])]
    if any(v in ("reject", "revise") for v in verdicts):
        return "revise"
    return "jury"


def _aggregate(ids: list[int], panel: list[dict], method: str) -> tuple[int, dict]:
    """Combine per-judge votes into a single winner.

    majority_vote: most winner votes, ties broken by higher mean score.
    mean_score:    highest mean score across judges (votes break ties).
    """
    votes = Counter(p["winner_id"] for p in panel)
    buckets: dict[int, list[float]] = {i: [] for i in ids}
    for p in panel:
        for s in p["scores"]:
            cid = s.get("candidate_id")
            if cid in buckets and isinstance(s.get("score"), (int, float)):
                buckets[cid].append(float(s["score"]))
    mean_scores = {i: (sum(v) / len(v) if v else 0.0) for i, v in buckets.items()}

    if method == "mean_score":
        winner_id = max(ids, key=lambda i: (mean_scores[i], votes[i]))
    else:  # majority_vote
        top = max(votes[i] for i in ids)
        tied = [i for i in ids if votes[i] == top]
        winner_id = tied[0] if len(tied) == 1 else max(tied, key=lambda i: mean_scores[i])
        method = "majority_vote"

    total_votes = sum(votes[i] for i in ids)
    decision = {
        "winner_id": winner_id,
        "method": method,
        "votes": {i: votes[i] for i in ids},
        "mean_scores": {i: round(mean_scores[i], 2) for i in ids},
        # Inter-judge agreement: fraction of the panel voting for the winner.
        "agreement": round(votes[winner_id] / total_votes, 3) if total_votes else None,
        "panel": panel,
    }
    return winner_id, decision


def jury(state: State, cfg: Config) -> dict:
    task = state["task"]
    cands = state["candidates"]
    crits = {cr["candidate_id"]: cr for cr in state.get("critiques", [])}
    ids = [c["id"] for c in cands]

    # Optional self-family bias control: drop judges that share a family with
    # any candidate. Off by default; toggling it lets you measure the bias.
    judges = list(cfg.judges)
    conflicted: list[str] = []
    if cfg.settings.exclude_conflicted_judges:
        cand_families = {c["family"] for c in cands}
        eligible = [j for j in judges if j.family not in cand_families]
        conflicted = [j.model for j in judges if j.family in cand_families]
        if eligible:
            judges = eligible
        else:
            print("[jury] all judges conflicted; keeping full panel.")
            conflicted = []
    intended = len(judges)

    if len(cands) == 1:
        c = cands[0]
        return {
            "decision": {"winner_id": c["id"], "method": "single-candidate",
                         "votes": {c["id"]: 1}, "mean_scores": {}, "agreement": 1.0,
                         "panel_size": {"intended": intended, "actual": 0}, "panel": []},
            "final": c["text"],
        }

    by_id = {c["id"]: c for c in cands}

    def blocks_for(order: list[int]) -> str:
        """Candidate blocks in a given order — ANONYMIZED: judges never see
        which model authored a draft or which model critiqued it (name bias)."""
        blocks = []
        for cid in order:
            c = by_id[cid]
            cr = _public_critique(crits.get(cid, {}))
            tag = " [revised]" if c.get("revised") else ""
            blocks.append(
                f"### Candidate id={cid}{tag}\n"
                f"ANSWER:\n{c['text']}\n\nCRITIQUE:\n{json.dumps(cr, indent=2)}"
            )
        return "\n\n".join(blocks)

    def run(ref: ModelRef):
        # Position-bias mitigation: each judge sees candidates in its own
        # order. Seeded by judge name -> reproducible across runs, but the
        # panel as a whole doesn't share one ordering.
        order = list(ids)
        random.Random(ref.model).shuffle(order)
        human = f"TASK:\n{task}\n\n" + blocks_for(order)
        try:
            dec = Decision(**_call_json(cfg, ref, cfg.settings.judge_temperature, JUDGE_SYS, human, role="judge"))
            winner = dec.winner_id if dec.winner_id in ids else ids[0]  # coerce invalid pick
            return {
                "judge_model": ref.model,
                "family": ref.family,
                "winner_id": winner,
                "rationale": dec.rationale,
                "scores": [s.model_dump() for s in dec.scores],
                "presentation_order": order,
            }
        except Exception as e:  # noqa: BLE001
            print(f"[jury] {ref.model} failed: {e}")
            return None

    with ThreadPoolExecutor(max_workers=cfg.settings.max_concurrency) as ex:
        panel = [p for p in ex.map(run, judges) if p]

    if not panel:
        print(f"[jury] all judges failed; falling back to candidate {ids[0]}.")
        return {
            "decision": {"winner_id": ids[0], "method": "fallback",
                         "votes": {}, "mean_scores": {}, "agreement": None,
                         "panel_size": {"intended": intended, "actual": 0}, "panel": []},
            "final": cands[0]["text"],
        }

    winner_id, decision = _aggregate(ids, panel, cfg.settings.panel_aggregation)
    # Panel-size consistency: agreement=0.75 means something different at 3/4
    # vs 3/5 of the intended panel — record both so analyses can stratify.
    decision["panel_size"] = {"intended": intended, "actual": len(panel)}
    if conflicted:
        decision["conflicted_excluded"] = conflicted
    final = next(c["text"] for c in cands if c["id"] == winner_id)
    return {"decision": decision, "final": final}
