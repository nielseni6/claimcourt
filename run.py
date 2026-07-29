"""CLI entry point.

    python run.py "Your task or question here"
    python run.py --no-revision "Quick task"
    python run.py --json "Task" > result.json
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from pcj.config import load_config
from pcj.graph import build_graph
from pcj.manifest import build_manifest


def main() -> None:
    # Windows consoles default to cp1252; model output routinely contains arrows,
    # em-dashes, etc. Force UTF-8 so display can never crash the run.
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    p = argparse.ArgumentParser(description="LangGraph proposer -> critic -> judge over OpenRouter")
    p.add_argument("task", nargs="*", help="the task / question to solve")
    p.add_argument("-f", "--file", help="read the task from a UTF-8 text file (for long prompts)")
    p.add_argument("--config", default="config.yaml", help="path to config.yaml")
    p.add_argument("--no-revision", action="store_true", help="skip the revision step")
    p.add_argument("--trace", action="store_true", help="archive exact prompts + responses per call")
    p.add_argument("--json", action="store_true", dest="as_json", help="print the full state as JSON")
    args = p.parse_args()

    if args.file:
        task = Path(args.file).read_text(encoding="utf-8").strip()
    elif args.task:
        task = " ".join(args.task)
    else:
        p.error("provide a task (positional) or --file")

    cfg = load_config(args.config)
    if args.no_revision:
        cfg.settings.enable_revision = False
    if args.trace:
        cfg.settings.trace = True

    app = build_graph(cfg)
    # Each loop pass adds two steps (revise + re-critique); give the graph headroom.
    limit = 2 * cfg.settings.max_revisions + 15
    state = app.invoke({"task": task}, {"recursion_limit": limit})

    # Persist results before printing so a display hiccup can never lose the run.
    # last_* files are the stable pointers; run_<stamp>.json archives history.
    # Top-level keys stay as-is (the Hermes skill reads them); "manifest" adds
    # research provenance: config snapshot, git commit, timings, token usage.
    out_dir = Path(__file__).parent / "outputs"
    out_dir.mkdir(exist_ok=True)
    record = {**state, "manifest": build_manifest(cfg, state, task, args.config)}
    if cfg.trace_log:
        record["trace"] = cfg.trace_log
    payload = json.dumps(record, indent=2, ensure_ascii=False)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    (out_dir / f"run_{stamp}.json").write_text(payload, encoding="utf-8")
    (out_dir / "last_run.json").write_text(payload, encoding="utf-8")
    (out_dir / "last_answer.md").write_text(state.get("final", ""), encoding="utf-8")
    print(f"(saved: outputs\\run_{stamp}.json + last_run.json + last_answer.md)")

    if args.as_json:
        print(payload)
        return

    print(f"\n(revise passes run: {state.get('iteration', 0)})")
    print("\n=== CANDIDATES ===")
    for c in state["candidates"]:
        tag = " [revised]" if c.get("revised") else ""
        print(f"\n[{c['id']}] {c['model']} ({c['family']}){tag}\n{c['text']}")

    print("\n\n=== CRITIQUES ===")
    for cr in state.get("critiques", []):
        print(f"\ncand {cr['candidate_id']} <- {cr['critic_model']}  verdict={cr.get('verdict')}")
        print(f"  {cr.get('summary')}")
        for iss in cr.get("issues", []):
            print(f"   - [{iss.get('severity')}] {iss.get('description')}")

    print("\n\n=== JURY DECISION ===")
    d = state.get("decision", {})
    print(f"winner: candidate {d.get('winner_id')}  (method: {d.get('method')})")
    print(f"votes: {d.get('votes')}")
    print(f"mean scores: {d.get('mean_scores')}")
    for p in d.get("panel", []):
        print(f"   judge {p.get('judge_model')} -> cand {p.get('winner_id')}: {p.get('rationale')}")

    print("\n\n=== FINAL ANSWER ===\n")
    print(state.get("final", ""))


if __name__ == "__main__":
    main()
