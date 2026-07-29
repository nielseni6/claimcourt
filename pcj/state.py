"""Graph state. Keys are replaced (not accumulated) by each node, so no
custom reducers are needed for this linear pipeline."""
from __future__ import annotations

from typing import Any, TypedDict


class State(TypedDict, total=False):
    task: str
    candidates: list[dict[str, Any]]   # {id, model, family, text, revised}
    critiques: list[dict[str, Any]]    # Critique.model_dump()
    iteration: int                     # completed critique->revise passes
    timings: dict[str, list[float]]    # phase name -> wall seconds per pass
    decision: dict[str, Any]           # aggregated jury result
    final: str
