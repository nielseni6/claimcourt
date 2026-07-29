"""Wire the nodes into a LangGraph StateGraph."""
from __future__ import annotations

import time

from langgraph.graph import END, START, StateGraph

from . import nodes
from .config import Config
from .state import State


def _timed(name: str, fn):
    """Print wall-clock per phase and record it in state (research provenance).
    Phases that run multiple times (critique/revise in the loop) accumulate a
    list of durations."""
    def wrap(s):
        t0 = time.perf_counter()
        out = fn(s)
        dt = round(time.perf_counter() - t0, 1)
        print(f"[timing] {name}: {dt}s")
        timings = {k: list(v) for k, v in s.get("timings", {}).items()}
        timings.setdefault(name, []).append(dt)
        return {**out, "timings": timings}
    return wrap


def build_graph(cfg: Config):
    g = StateGraph(State)

    # Bind cfg into each node (LangGraph nodes take a single state arg).
    g.add_node("propose", _timed("propose", lambda s: nodes.propose(s, cfg)))
    g.add_node("critique", _timed("critique", lambda s: nodes.critique(s, cfg)))
    g.add_node("revise", _timed("revise", lambda s: nodes.revise(s, cfg)))
    g.add_node("jury", _timed("jury", lambda s: nodes.jury(s, cfg)))

    g.add_edge(START, "propose")
    g.add_edge("propose", "critique")
    # critique -> (revise loop | jury). revise loops back to critique until the
    # verdicts converge or max_revisions is hit (see nodes.route_after_critique).
    g.add_conditional_edges(
        "critique",
        lambda s: nodes.route_after_critique(s, cfg),
        {"revise": "revise", "jury": "jury"},
    )
    g.add_edge("revise", "critique")
    g.add_edge("jury", END)

    return g.compile()
