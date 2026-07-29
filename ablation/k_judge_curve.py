"""k-judge curve from archived panels: re-aggregate every k-subset of the
judge roster with the v3 commit gates, score each subset, report the spread.
No API calls. Run from the repo root."""
from __future__ import annotations

import json
from collections import Counter
from itertools import combinations
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "outputs" / "verify_batch"

GROUPS = {
    "FEVER v3":        (["v3_fever_param", "v3_fever_param_b"], 5),
    "CREAK v3":        (["v3_creak_param"], 5),
    "Climate v3":      (["v3_climate_param", "v3_climate_param_b", "v3_climate_param_c"], 5),
    "SciFact v3 r1":   (["v3_scifact_param"], 5),
    "Tier3 v3":        (["v3_tier3_param"], 5),
    "Tier3 v3.1 ev":   (["v31_tier3_evidence"], 4),
    "SciFact v3.1 ev": (["v31_scifact_evidence"], 4),
}
COMMIT = ("true", "false")


def aggregate(votes: list[str], threshold=0.6, veto_min=2) -> str:
    c = Counter(votes)
    if not c:
        return "uncertain"
    nt, nf = c["true"], c["false"]
    if veto_min and nt >= veto_min and nf >= veto_min:
        return "contested"
    top = c.most_common()
    if len(top) > 1 and top[0][1] == top[1][1]:
        return "contested" if c["contested"] > c["uncertain"] else "uncertain"
    v = top[0][0]
    if v in COMMIT and (nt + nf) and c[v] / (nt + nf) < threshold:
        return "uncertain"
    return v


def score(rows):
    labeled = [(l, v) for l, v in rows if l in COMMIT]
    dec = [(l, v) for l, v in labeled if v in COMMIT]
    cor = sum(1 for l, v in dec if l == v)
    n = len(labeled)
    return (round(cor / n, 3) if n else 0,
            round(1 - cor / len(dec), 3) if dec else 0.0,
            round(len(dec) / n, 3) if n else 0)


def main() -> None:
    pooled: dict[int, dict[tuple, list]] = {}
    print(f"{'group':<16} {'k':>2} {'subsets':>7} {'strict mean':>11} {'min..max':>13} "
          f"{'risk mean':>9} {'min..max':>13}")
    for name, (dirs, _) in GROUPS.items():
        claims = []  # per claim: {judge: verdict}, label
        roster: set[str] = set()
        for d in dirs:
            for f in sorted((OUT / d).glob("*_r1.json")):
                o = json.loads(f.read_text(encoding="utf-8"))
                if o.get("label") not in COMMIT:
                    continue
                votes = {p["judge_model"]: p["verdict"]
                         for p in (o["result"].get("panel") or [])}
                roster |= set(votes)
                claims.append((o["label"], votes))
        roster_l = sorted(roster)
        for k in (1, 3, len(roster_l)):
            if k > len(roster_l):
                continue
            stats = []
            for sub in combinations(roster_l, k):
                rows = [(lab, aggregate([v[j] for j in sub if j in v]))
                        for lab, v in claims]
                stats.append((score(rows), sub))
                pooled.setdefault(k, {}).setdefault(sub, []).extend(rows)
            strict = [s[0][0] for s in stats]
            risk = [s[0][1] for s in stats]
            print(f"{name:<16} {k:>2} {len(stats):>7} {sum(strict)/len(strict):>11.3f} "
                  f"{min(strict):>6.3f}..{max(strict):.3f} {sum(risk)/len(risk):>9.3f} "
                  f"{min(risk):>6.3f}..{max(risk):.3f}")
        print()

    print("== POOLED over all groups (subset keyed by roster; k=5 subsets only cover 5-judge groups)")
    for k in sorted(pooled):
        stats = [score(rows) for rows in pooled[k].values()]
        strict = [s[0] for s in stats]; risk = [s[1] for s in stats]
        print(f"  k={k}: subsets={len(stats)}  strict mean={sum(strict)/len(strict):.3f} "
              f"({min(strict):.3f}..{max(strict):.3f})  risk mean={sum(risk)/len(risk):.3f} "
              f"({min(risk):.3f}..{max(risk):.3f})")


if __name__ == "__main__":
    main()
