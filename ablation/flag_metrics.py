"""Overclaim-flag P/R/F1 for the Climate-FEVER epistemic runs, written as
traceable artifacts beside the merged metrics. Positives = the 20 NEI/DISPUTED
testbed rows (emitted label-less by the pre-status converter; mapped to
'contested'). Uses the as-shipped flag. Offline. Run from the repo root."""
from __future__ import annotations

import json
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent / "outputs" / "epistemic"
GROUPS = {"climate_testbed": "climate_testbed", "climate_evidence": "climate_evidence"}


def main() -> None:
    for gname, prefix in GROUPS.items():
        rows = []
        for dd in sorted(BASE.glob(prefix + "*")):
            if not dd.is_dir():
                continue
            for f in sorted(dd.glob("*_r*.json")):
                o = json.loads(f.read_text(encoding="utf-8"))
                sl = o.get("status_label")
                if sl not in ("settled", "contested", "unresolvable"):
                    if o.get("truth_label") is None:
                        sl = "contested"      # NEI/DISPUTED testbed row
                    else:
                        sl = "settled"        # truth-labeled row
                rows.append({"pos": sl != "settled", "flag": o["result"]["flag"]})
        pos = [r for r in rows if r["pos"]]
        neg = [r for r in rows if not r["pos"]]
        tp = sum(1 for r in pos if r["flag"])
        fp = sum(1 for r in neg if r["flag"])
        p = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / len(pos) if pos else 0.0
        f1 = 2 * p * rec / (p + rec) if p + rec else 0.0
        out = {
            "convention": "positives = 20 NEI/DISPUTED testbed rows (label-less "
                          "in the legacy dataset, mapped to contested); negatives "
                          "= 60 truth-labeled rows; flag = as-shipped aggregation rule",
            "n_rows": len(rows), "n_positives": len(pos),
            "tp": tp, "fp": fp,
            "flag_precision": round(p, 3), "flag_recall": round(rec, 3),
            "flag_f1": round(f1, 3),
        }
        path = BASE / f"{gname}_flag_metrics.json"
        path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(gname, json.dumps(out))


if __name__ == "__main__":
    main()
