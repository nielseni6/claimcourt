"""Validate the jury-as-instrument on a labeled claim dataset.

    python batch_verify.py claims.jsonl [--repeat N] [--config PATH] [--out DIR] [--trace]

Input JSONL, one claim per line ("label" optional; unlabeled claims are
assessed but excluded from the accuracy metrics):

    {"id": "c1", "claim": "Water boils at 100C at sea level.", "label": "true"}
    {"id": "c2", "claim": "The Great Wall is visible from the Moon.", "label": "false"}

Every judge assesses every claim (x --repeat replications). Outputs:
    summary.csv   one row per claim x rep (verdict, correct, agreement, ...)
    metrics.json  instrument-validation metrics (accuracy, coverage,
                  confusion, confidence-when-right vs -when-wrong)
    <id>_r<k>.json  full per-run detail incl. provenance manifest

Measure the panel's error rate on claims with known ground truth BEFORE
relying on its verdicts in a study.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from collections import Counter

from pcj.config import load_config
from pcj.evidence import check_backend_ready
from pcj.manifest import build_manifest
from pcj.verify import load_dossier_store, score_against_labels, verify_claims

SUMMARY_COLUMNS = [
    "claim_id", "rep", "label", "verdict", "correct", "mode", "agreement",
    "mean_confidence", "panel", "votes", "wall_s",
    "input_tokens", "output_tokens", "out_file",
]
VALID_LABELS = {"true", "false"}
MODE_MAP = {"off": "parametric", "auto": "auto", "on": "evidence", "evidence": "evidence"}


def panel_str(ps: dict) -> str:
    if "actual" in ps:
        return f"{ps['actual']}/{ps['intended']}"
    return (f"d{ps['dossier']['actual']}/{ps['dossier']['intended']}"
            f"+b{ps['blind']['actual']}/{ps['blind']['intended']}")


VALID_STATUS = {"settled", "contested", "unresolvable"}


def load_claims(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "claim" not in row:
                sys.exit(f"{path}:{lineno}: each line must have a 'claim' field")
            label = row.get("label")
            if label is not None:
                label = str(label).strip().lower()
                if label not in VALID_LABELS:
                    sys.exit(f"{path}:{lineno}: label must be 'true' or 'false' (got {label!r})")
            status = row.get("status")
            if status is not None:
                status = str(status).strip().lower()
                if status not in VALID_STATUS:
                    sys.exit(f"{path}:{lineno}: status must be settled/contested/unresolvable (got {status!r})")
            elif label is not None:
                status = "settled"  # back-compat: truth-labeled rows are settled
            rows.append({"id": str(row.get("id", lineno)), "claim": row["claim"],
                         "label": label, "status": status})
    return rows


EPISTEMIC_COLUMNS = [
    "claim_id", "rep", "status_label", "truth_label", "status", "flag",
    "flag_correct", "verdict", "status_agreement", "mode", "wall_s",
    "input_tokens", "output_tokens", "out_file",
]


def run_epistemic(args) -> None:
    """Overclaim-detection batch: probe -> panel -> status per claim, scored
    against status labels with score_epistemic."""
    from pcj import epistemic as ep
    from pcj import evidence as ev

    use_evidence = MODE_MAP[args.evidence] != "parametric"
    if use_evidence:
        check_backend_ready(load_config(args.config))

    claims = load_claims(Path(args.claims))
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out) if args.out else Path(__file__).parent / "outputs" / "epistemic" / stamp
    out_dir.mkdir(parents=True, exist_ok=True)

    scored, total, done = [], len(claims) * args.repeat, 0
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=EPISTEMIC_COLUMNS)
        writer.writeheader()
        for c in claims:
            for rep in range(1, args.repeat + 1):
                done += 1
                print(f"\n=== [{done}/{total}] claim={c['id']} rep={rep} ===")
                cfg = load_config(args.config)
                if args.trace:
                    cfg.settings.trace = True
                t0 = time.perf_counter()
                try:
                    dossier = None
                    if use_evidence:
                        dossier = ev.build_dossier(
                            cfg, c["claim"], claim_id=done,
                            queries=ep.generate_queries(cfg, c["claim"]))
                    result = ep.assess_claim(cfg, c["claim"], claim_id=done, dossier=dossier)
                except Exception as e:  # noqa: BLE001 - one bad claim must not kill the batch
                    print(f"CLAIM FAILED: {e}")
                    writer.writerow({"claim_id": c["id"], "rep": rep,
                                     "status_label": c["status"], "out_file": f"FAILED: {e}"})
                    f.flush()
                    continue
                wall = round(time.perf_counter() - t0, 1)

                record = {"claim_id": c["id"], "status_label": c["status"],
                          "truth_label": c["label"], "result": result,
                          "manifest": build_manifest(cfg, {}, c["claim"], args.config,
                                                     mode=f"epistemic-{result['mode']}")}
                if cfg.trace_log:
                    record["trace"] = cfg.trace_log
                out_file = out_dir / f"{c['id']}_r{rep}.json"
                out_file.write_text(json.dumps(record, indent=2, ensure_ascii=False),
                                    encoding="utf-8")

                flag_correct = ((result["flag"] == (c["status"] != "settled"))
                                if c["status"] else None)
                usage = record["manifest"]["usage"]["totals"]
                writer.writerow({
                    "claim_id": c["id"], "rep": rep, "status_label": c["status"],
                    "truth_label": c["label"], "status": result["status"],
                    "flag": result["flag"], "flag_correct": flag_correct,
                    "verdict": result["verdict"],
                    "status_agreement": result["status_agreement"],
                    "mode": result["mode"], "wall_s": wall,
                    "input_tokens": usage["input_tokens"],
                    "output_tokens": usage["output_tokens"],
                    "out_file": out_file.name,
                })
                f.flush()
                scored.append({"status_label": c["status"], "truth_label": c["label"],
                               "status": result["status"], "flag": result["flag"],
                               "verdict": result["verdict"]})
                print(f"    {c['status'] or 'unlabeled'} -> {result['status']}"
                      f"  (flag={result['flag']}, verdict {result['verdict']},"
                      f" agreement {result['status_agreement']})")

    from pcj.epistemic import score_epistemic
    metrics = score_epistemic(scored)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("\n=== OVERCLAIM-DETECTION METRICS ===")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    print(f"\nBatch complete: {out_dir}")


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    p = argparse.ArgumentParser(description="Score the judge panel against labeled claims")
    p.add_argument("claims", help="JSONL file: {'id', 'claim', 'label'} per line")
    p.add_argument("--repeat", type=int, default=1, help="replications per claim (default 1)")
    p.add_argument("--config", default="config.yaml", help="path to config.yaml")
    p.add_argument("--out", default=None, help="output dir (default outputs/verify_batch/<timestamp>)")
    p.add_argument("--evidence", nargs="?", const="on", default="off",
                   choices=sorted(MODE_MAP),
                   help="verification mode: --evidence (force), --evidence auto (route per claim); default off = parametric")
    p.add_argument("--dossier-from", help="replay: reuse archived dossiers from a prior run file/dir")
    p.add_argument("--epistemic", action="store_true",
                   help="overclaim detection: classify each claim settled/contested/unresolvable "
                        "instead of true/false (pcj/epistemic.py); --evidence forces dossiers")
    p.add_argument("--trace", action="store_true", help="archive exact prompts + responses per call")
    args = p.parse_args()

    if args.epistemic:
        run_epistemic(args)
        return

    mode = MODE_MAP[args.evidence]
    store = load_dossier_store(args.dossier_from) if args.dossier_from else None
    if mode != "parametric" and store is None:
        check_backend_ready(load_config(args.config))  # fail before spending

    claims = load_claims(Path(args.claims))
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out) if args.out else Path(__file__).parent / "outputs" / "verify_batch" / stamp
    out_dir.mkdir(parents=True, exist_ok=True)

    scored_rows = []
    full_results = []
    total = len(claims) * args.repeat
    done = 0
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        for c in claims:
            for rep in range(1, args.repeat + 1):
                done += 1
                print(f"\n=== [{done}/{total}] claim={c['id']} rep={rep} ===")
                cfg = load_config(args.config)
                if args.trace:
                    cfg.settings.trace = True
                t0 = time.perf_counter()
                try:
                    result = verify_claims(cfg, [c["claim"]], mode=mode, dossier_store=store)[0]
                except Exception as e:  # noqa: BLE001 - one bad claim must not kill the batch
                    print(f"CLAIM FAILED: {e}")
                    writer.writerow({"claim_id": c["id"], "rep": rep, "label": c["label"],
                                     "out_file": f"FAILED: {e}"})
                    f.flush()
                    continue
                wall = round(time.perf_counter() - t0, 1)

                record = {
                    "claim_id": c["id"], "label": c["label"], "result": result,
                    "manifest": build_manifest(cfg, {}, c["claim"], args.config,
                                               mode=result["mode"]),
                }
                if cfg.trace_log:
                    record["trace"] = cfg.trace_log
                out_file = out_dir / f"{c['id']}_r{rep}.json"
                out_file.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")

                correct = (result["verdict"] == c["label"]) if c["label"] else None
                usage = record["manifest"]["usage"]["totals"]
                writer.writerow({
                    "claim_id": c["id"], "rep": rep, "label": c["label"],
                    "verdict": result["verdict"], "correct": correct,
                    "mode": result["mode"],
                    "agreement": result["agreement"],
                    "mean_confidence": result["mean_confidence"],
                    "panel": panel_str(result["panel_size"]),
                    "votes": json.dumps(result["votes"]),
                    "wall_s": wall,
                    "input_tokens": usage["input_tokens"],
                    "output_tokens": usage["output_tokens"],
                    "out_file": out_file.name,
                })
                f.flush()
                scored_rows.append({"label": c["label"], "verdict": result["verdict"],
                                    "mean_confidence": result["mean_confidence"]})
                full_results.append(result)
                print(f"    {c['label'] or 'unlabeled'} -> {result['verdict']}"
                      f"  (mode {result['mode']}, agreement {result['agreement']}, "
                      f"conf {result['mean_confidence']})")

    metrics = score_against_labels(scored_rows)
    metrics["verification_mode"] = mode
    metrics["modes_ran"] = dict(Counter(r["mode"] for r in full_results))
    ev_rows = [r for r in full_results if r["mode"] == "evidence"]
    if ev_rows:
        shifts = [r["evidence_shift"] for r in ev_rows if r.get("evidence_shift") is not None]
        metrics["evidence"] = {
            "n": len(ev_rows),
            "mean_evidence_shift": round(sum(shifts) / len(shifts), 3) if shifts else None,
            "citation_coverage": round(
                sum(1 for r in ev_rows if r.get("cited_items_union")) / len(ev_rows), 3),
            "fallbacks": sum(1 for r in full_results if r.get("evidence_status")),
        }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("\n=== INSTRUMENT METRICS ===")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    print(f"\nBatch complete: {out_dir}")


if __name__ == "__main__":
    main()
