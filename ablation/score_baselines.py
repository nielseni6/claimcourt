"""Score vanilla and frontier-model baseline JSONLs against dataset labels;
print beside the panel's numbers and write
outputs/baselines/baselines_scored.json. Offline. Run from the repo root."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DS = ROOT / "datasets"
BASE = ROOT / "outputs" / "baselines"

LABELS = {}
UNLABELED = {}
for name, f in {"fever": "fever_100.jsonl", "creak": "creak_100.jsonl",
                "climate": "climate-fever_60.jsonl", "scifact": "scifact_30.jsonl",
                "tier3": "tier3_claims.jsonl"}.items():
    for line in (DS / f).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("label") in ("true", "false"):
                LABELS[str(r["id"])] = r["label"]
            else:
                UNLABELED[str(r["id"])] = name

# panel reference rows (from merged metrics, v3/v3.1)
PANEL = {
    "fever":   (0.900, 0.043, 0.94),
    "creak":   (0.780, 0.049, 0.82),
    "climate": (0.467, 0.263, 0.633),
    "scifact": (0.500, 0.118, 0.567),
    "tier3":   (0.167, 0.000, 0.167),
    "tier3(evidence panel)":   (1.000, 0.000, 1.000),
    "scifact(evidence panel)": (0.867, 0.037, 0.900),
}


def score_file(path: Path):
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    labeled = [(LABELS[str(r["id"])], r["verdict"]) for r in rows if str(r["id"]) in LABELS]
    dec = [(l, v) for l, v in labeled if v in ("true", "false")]
    cor = sum(1 for l, v in dec if l == v)
    n = len(labeled)
    unl = [r for r in rows if str(r["id"]) in UNLABELED]
    unl_abst = sum(1 for r in unl if r["verdict"] not in ("true", "false"))
    errs = sum(1 for r in rows if "error" in r)
    return {
        "strict": round(cor / n, 3) if n else None,
        "risk": round(1 - cor / len(dec), 3) if dec else 0.0,
        "cover": round(len(dec) / n, 3) if n else None,
        "n": n, "errors": errs,
        "unlabeled_abstained": f"{unl_abst}/{len(unl)}" if unl else None,
    }


def main() -> None:
    out = {"panel_reference": {k: {"strict": s, "risk": r, "cover": c}
                               for k, (s, r, c) in PANEL.items()},
           "baselines": {}}
    print(f"{'file':<44} {'strict':>7} {'risk':>6} {'cover':>6} {'n':>4} {'err':>4} {'NEI-abst':>9}")
    for path in sorted(BASE.glob("*.jsonl")):
        if path.name.startswith("claims_"):
            continue
        s = score_file(path)
        out["baselines"][path.name] = s
        print(f"{path.name:<44} {s['strict']!s:>7} {s['risk']!s:>6} {s['cover']!s:>6} "
              f"{s['n']:>4} {s['errors']:>4} {(s['unlabeled_abstained'] or ''):>9}")
    print("\npanel reference (strict / risk / cover):")
    for k, (st, ri, co) in PANEL.items():
        print(f"  {k:<26} {st:.3f} / {ri:.3f} / {co:.3f}")
    (BASE / "baselines_scored.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {BASE / 'baselines_scored.json'}")


if __name__ == "__main__":
    main()
