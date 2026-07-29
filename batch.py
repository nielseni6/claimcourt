"""Batch runner for research datasets.

    python batch.py tasks.jsonl [--repeat N] [--no-revision] [--config PATH] [--out DIR]

Input: a JSONL file, one task per line:
    {"id": "q1", "task": "Design a rate limiter ..."}
    {"task": "IDs are optional; line number is used if absent"}

For each task x repetition it runs the full pipeline, writes a per-run JSON
(same shape as run.py: state + manifest) and appends a row to summary.csv.
Runs execute sequentially — each run is already concurrent internally, and
serial execution keeps provider rate limits and cost predictable.

Replications matter: LLM output is non-deterministic even at temperature 0
(provider-side batching/hardware), so report jury behavior across --repeat N
runs, not a single sample.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from pcj.config import load_config
from pcj.graph import build_graph
from pcj.manifest import build_manifest

SUMMARY_COLUMNS = [
    "task_id", "rep", "winner_id", "winner_model", "votes", "agreement",
    "panel", "winner_mean_score", "revise_passes", "wall_s",
    "input_tokens", "output_tokens", "out_file",
]


def load_tasks(path: Path) -> list[dict]:
    tasks = []
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "task" not in row:
                sys.exit(f"{path}:{lineno}: each line must have a 'task' field")
            tasks.append({"id": str(row.get("id", lineno)), "task": row["task"]})
    return tasks


def run_one(config_path: str, task: str, no_revision: bool) -> tuple[dict, dict, float]:
    """One pipeline run with a fresh Config (fresh usage accounting)."""
    cfg = load_config(config_path)
    if no_revision:
        cfg.settings.enable_revision = False
    app = build_graph(cfg)
    limit = 2 * cfg.settings.max_revisions + 15
    t0 = time.perf_counter()
    state = app.invoke({"task": task}, {"recursion_limit": limit})
    wall = round(time.perf_counter() - t0, 1)
    manifest = build_manifest(cfg, state, task, config_path)
    return state, manifest, wall


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    p = argparse.ArgumentParser(description="Run the jury pipeline over a JSONL dataset of tasks")
    p.add_argument("tasks", help="JSONL file: one {'id':..., 'task':...} per line")
    p.add_argument("--repeat", type=int, default=1, help="replications per task (default 1)")
    p.add_argument("--no-revision", action="store_true", help="skip the critique->revise loop")
    p.add_argument("--config", default="config.yaml", help="path to config.yaml")
    p.add_argument("--out", default=None, help="output dir (default outputs/batch/<timestamp>)")
    args = p.parse_args()

    tasks = load_tasks(Path(args.tasks))
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out) if args.out else Path(__file__).parent / "outputs" / "batch" / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.csv"

    total = len(tasks) * args.repeat
    done = 0
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        for t in tasks:
            for rep in range(1, args.repeat + 1):
                done += 1
                print(f"\n=== [{done}/{total}] task={t['id']} rep={rep} ===")
                try:
                    state, manifest, wall = run_one(args.config, t["task"], args.no_revision)
                except Exception as e:  # noqa: BLE001 - one bad run must not kill the batch
                    print(f"RUN FAILED: {e}")
                    writer.writerow({"task_id": t["id"], "rep": rep, "out_file": f"FAILED: {e}"})
                    f.flush()
                    continue

                out_file = out_dir / f"{t['id']}_r{rep}.json"
                out_file.write_text(
                    json.dumps({**state, "manifest": manifest}, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                d = state.get("decision", {})
                winner_id = d.get("winner_id")
                winner_model = next(
                    (c["model"] for c in state.get("candidates", []) if c["id"] == winner_id), "")
                usage_totals = manifest["usage"]["totals"]
                ps = d.get("panel_size", {})
                writer.writerow({
                    "task_id": t["id"],
                    "rep": rep,
                    "winner_id": winner_id,
                    "winner_model": winner_model,
                    "votes": json.dumps(d.get("votes", {})),
                    "agreement": d.get("agreement"),
                    "panel": f"{ps.get('actual', '?')}/{ps.get('intended', '?')}",
                    "winner_mean_score": d.get("mean_scores", {}).get(winner_id),
                    "revise_passes": state.get("iteration", 0),
                    "wall_s": wall,
                    "input_tokens": usage_totals["input_tokens"],
                    "output_tokens": usage_totals["output_tokens"],
                    "out_file": out_file.name,
                })
                f.flush()  # summary survives an interrupted batch

    print(f"\nBatch complete: {summary_path}")


if __name__ == "__main__":
    main()
