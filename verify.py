"""Claim-level verification CLI.

    python verify.py "The Great Wall is visible from space and was built in one dynasty."
    python verify.py --claims-file claims.txt        # one claim per line, skips decomposition
    python verify.py --json "..." > result.json

Decomposes the statement into atomic claims (skipped with --claims-file),
then has every judge in the pool assess each claim as true/false/uncertain
with a confidence. Majority verdict per claim; ties resolve to uncertain.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from pcj.config import load_config
from pcj.evidence import check_backend_ready
from pcj.manifest import build_manifest
from pcj.verify import decompose, load_dossier_store, verify_claims

MODE_MAP = {"off": "parametric", "auto": "auto", "on": "evidence", "evidence": "evidence"}


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    p = argparse.ArgumentParser(description="Verify a statement claim-by-claim with the judge pool")
    p.add_argument("statement", nargs="*", help="the statement to verify")
    p.add_argument("--claims-file", help="UTF-8 file with one pre-split claim per line (skips decomposition)")
    p.add_argument("--config", default="config.yaml", help="path to config.yaml")
    p.add_argument("--evidence", nargs="?", const="on", default="off",
                   choices=sorted(MODE_MAP),
                   help="verification mode: --evidence (force), --evidence auto (route per claim); default off = parametric")
    p.add_argument("--dossier-from", help="replay: reuse archived dossiers from a prior run file/dir")
    p.add_argument("--trace", action="store_true", help="archive exact prompts + responses per call")
    p.add_argument("--json", action="store_true", dest="as_json", help="print the full result as JSON")
    args = p.parse_args()

    cfg = load_config(args.config)
    if args.trace:
        cfg.settings.trace = True
    mode = MODE_MAP[args.evidence]
    store = load_dossier_store(args.dossier_from) if args.dossier_from else None
    if mode != "parametric" and store is None:
        check_backend_ready(cfg)  # fail at startup, not 30 times per claim

    if args.claims_file:
        claims = [ln.strip() for ln in Path(args.claims_file).read_text(encoding="utf-8").splitlines() if ln.strip()]
        statement = f"(pre-split claims from {args.claims_file})"
        if not claims:
            p.error(f"no claims found in {args.claims_file}")
    elif args.statement:
        statement = " ".join(args.statement)
        claims = decompose(cfg, statement)
        print(f"decomposed into {len(claims)} claim(s)")
    else:
        p.error("provide a statement or --claims-file")

    results = verify_claims(cfg, claims, mode=mode, dossier_store=store)

    record = {
        "statement": statement,
        "claims": results,
        "manifest": build_manifest(cfg, {}, statement, args.config, mode=mode),
    }
    if cfg.trace_log:
        record["trace"] = cfg.trace_log
    out_dir = Path(__file__).parent / "outputs"
    out_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_file = out_dir / f"verify_{stamp}.json"
    out_file.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"(saved: {out_file})")

    if args.as_json:
        print(json.dumps(record, indent=2, ensure_ascii=False))
        return

    print("\n=== CLAIM VERDICTS ===")
    for r in results:
        conf = f"{r['mean_confidence']}%" if r["mean_confidence"] is not None else "n/a"
        ps = r["panel_size"]
        panel_str = (f"{ps['actual']}/{ps['intended']}" if "actual" in ps
                     else f"dossier {ps['dossier']['actual']}/{ps['dossier']['intended']}"
                          f" + blind {ps['blind']['actual']}/{ps['blind']['intended']}")
        print(f"\n[{r['claim_id']}] {r['claim']}")
        print(f"    verdict: {r['verdict'].upper()}  (agreement {r['agreement']}, "
              f"confidence {conf}, panel {panel_str}, votes {r['votes']})")
        extras = [f"mode {r['mode']} (stage {r['mode_decision']['stage']})"]
        if r.get("evidence_shift") is not None:
            extras.append(f"evidence_shift {r['evidence_shift']}")
        if r.get("evidence_status"):
            extras.append(r["evidence_status"])
        print(f"    {' | '.join(extras)}")


if __name__ == "__main__":
    main()
