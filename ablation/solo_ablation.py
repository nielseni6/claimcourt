"""Single-judge ablation from archived panels: score each judge's solo verdicts
as if it were the whole instrument, vs the aggregated panel. No API calls.

A judge with no vote on a claim (dropped call) counts as abstain for that
claim, denominator = all labeled claims, so solo rows are comparable to the
panel row. Run from the repo root.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "outputs" / "verify_batch"

GROUPS = {
    "FEVER v3 (param)":        ["v3_fever_param", "v3_fever_param_b"],
    "CREAK v3 (param)":        ["v3_creak_param"],
    "Climate v3 (param)":      ["v3_climate_param", "v3_climate_param_b", "v3_climate_param_c"],
    "SciFact v3 (param r1)":   ["v3_scifact_param"],
    "Tier3 v3 (param)":        ["v3_tier3_param"],
    "Tier3 v3.1 (evidence)":   ["v31_tier3_evidence"],
    "SciFact v3.1 (evid-auto)": ["v31_scifact_evidence"],
}

COMMIT = ("true", "false")


def score(rows):  # rows: (label, verdict)
    labeled = [(l, v) for l, v in rows if l in COMMIT]
    dec = [(l, v) for l, v in labeled if v in COMMIT]
    cor = sum(1 for l, v in dec if l == v)
    n = len(labeled)
    return {
        "strict": round(cor / n, 3) if n else None,
        "risk": round(1 - cor / len(dec), 3) if dec else 0.0,
        "cover": round(len(dec) / n, 3) if n else None,
        "n": n,
    }


def main() -> None:
    grand_panel, grand_solo = [], defaultdict(list)
    for name, dirs in GROUPS.items():
        panel_rows = []
        solo_rows = defaultdict(list)
        for d in dirs:
            for f in sorted((OUT / d).glob("*_r1.json")):
                o = json.loads(f.read_text(encoding="utf-8"))
                r = o.get("result") or {}
                label = o.get("label")
                if label not in COMMIT:
                    continue
                panel_rows.append((label, r["verdict"]))
                votes = {p["judge_model"]: p["verdict"] for p in r.get("panel", [])}
                judges = set(votes)
                for j in judges:
                    solo_rows[j].append((label, votes[j]))
                # a judge absent from this claim's panel: abstain placeholder
                for j in set(solo_rows) - judges:
                    solo_rows[j].append((label, "uncertain"))
        grand_panel += panel_rows
        for j, rs in solo_rows.items():
            grand_solo[j] += rs

        p = score(panel_rows)
        print(f"\n== {name}  (n={p['n']})")
        print(f"  {'PANEL':<38} strict={p['strict']}  risk={p['risk']}  cover={p['cover']}")
        solos = sorted(((score(rs), j) for j, rs in solo_rows.items()),
                       key=lambda t: -(t[0]["strict"] or 0))
        for s, j in solos:
            print(f"  {j:<38} strict={s['strict']}  risk={s['risk']}  cover={s['cover']}  (votes n={s['n']})")

    print("\n== ALL LABELED CLAIMS POOLED  (weights datasets by n)")
    p = score(grand_panel)
    print(f"  {'PANEL':<38} strict={p['strict']}  risk={p['risk']}  cover={p['cover']}  n={p['n']}")
    for s, j in sorted(((score(rs), j) for j, rs in grand_solo.items()),
                       key=lambda t: -(t[0]["strict"] or 0)):
        print(f"  {j:<38} strict={s['strict']}  risk={s['risk']}  cover={s['cover']}  n={s['n']}")


if __name__ == "__main__":
    main()
