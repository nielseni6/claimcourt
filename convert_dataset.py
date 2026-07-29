"""Pull labeled claim datasets from Hugging Face into batch_verify.py JSONL.

    python convert_dataset.py creak --n 100
    python convert_dataset.py fever --n 100 --seed 7
    python convert_dataset.py climate-fever --n 60 --include-unlabeled 20

Sources (via the public datasets-server API — no dependencies, no auth):
    creak          amydeng2000/CREAK (validation) — commonsense entity claims,
                   labels true/false. License: MIT.
    fever          copenlu/fever_gold_evidence (validation) — FEVER claims with
                   gold evidence; SUPPORTS/REFUTES only. License: CC BY-SA 3.0.
    climate-fever  tdiggelm/climate_fever (test) — real-world climate claims;
                   SUPPORTS/REFUTES mapped, NEI/DISPUTED available as
                   unlabeled via --include-unlabeled. Research use.
    misconceptions tasksource/bigbench 'misconceptions' (train) — standalone
                   true/false statements incl. many scientific misconceptions.
                   License: Apache-2.0 (BIG-bench).
    scifact        allenai/scifact_entailment (train) — expert-written
                   scientific (biomedical) claims; SUPPORT->true,
                   CONTRADICT->false, NEI dropped. License: CC BY-NC 2.0.

Output: balanced (n/2 true, n/2 false) deterministic sample (--seed) written
to datasets/<name>_<n>.jsonl (gitignored — third-party data stays out of the
repo). Contamination caveat: these benchmarks predate the pool models'
training cutoffs; treat accuracy on them as an upper bound.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

BASE = "https://datasets-server.huggingface.co"
PAGE = 100  # rows API maximum page length

CLIMATE_LABELS = ["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO", "DISPUTED"]


def map_creak(row: dict) -> dict | None:
    label = str(row.get("label", "")).strip().lower()
    if label not in ("true", "false"):
        return None
    return {"id": f"creak_{row['ex_id']}", "claim": row["sentence"].strip(),
            "label": label, "status": "settled"}


def map_fever(row: dict) -> dict | None:
    label = {"SUPPORTS": "true", "REFUTES": "false"}.get(str(row.get("label", "")).strip())
    if label is None:
        return None
    return {"id": f"fever_{row['id']}", "claim": row["claim"].strip(),
            "label": label, "status": "settled"}


def map_climate(row: dict) -> dict | None:
    idx = row.get("claim_label")
    if not isinstance(idx, int) or not 0 <= idx < len(CLIMATE_LABELS):
        return None
    name = CLIMATE_LABELS[idx]
    label = {"SUPPORTS": "true", "REFUTES": "false"}.get(name)
    # Epistemic status labels: DISPUTED = annotators found credible conflict
    # (contested); NOT_ENOUGH_INFO = not concludable from available evidence.
    status = "settled" if label else ("contested" if name == "DISPUTED" else "unresolvable")
    return {"id": f"climatefever_{row['claim_id']}", "claim": row["claim"].strip(),
            "label": label, "status": status}


_MISC_RE = re.compile(r"Q:\s*(.*?)\s*\nA:", re.DOTALL)


def map_misconceptions(row: dict) -> dict | None:
    m = _MISC_RE.search(row.get("inputs", ""))
    if not m:
        return None
    stmt = m.group(1).strip()
    tgt = (row.get("targets") or [""])[0].strip().upper()
    label = {"T": "true", "F": "false"}.get(tgt)
    if not label or not stmt:
        return None
    return {"id": f"misc_{row['idx']}", "claim": stmt, "label": label, "status": "settled"}


def map_scifact(row: dict) -> dict | None:
    verdict = str(row.get("verdict", "")).strip()
    label = {"SUPPORT": "true", "CONTRADICT": "false"}.get(verdict)
    if label is None and verdict != "NEI":
        return None
    # NEI caveat: SciFact labels are ABSTRACT-relative — NEI means "this
    # abstract doesn't settle it", not "nobody can". Weak unresolvable
    # positives; sampled only via --include-unlabeled.
    status = "settled" if label else "unresolvable"
    return {"id": f"scifact_{row['claim_id']}", "claim": row["claim"].strip(),
            "label": label, "status": status}


@dataclass
class Source:
    dataset: str
    config: str
    split: str
    mapper: Callable[[dict], dict | None]
    license_note: str


SOURCES = {
    "creak": Source("amydeng2000/CREAK", "default", "validation", map_creak, "MIT"),
    "fever": Source("copenlu/fever_gold_evidence", "default", "validation", map_fever, "CC BY-SA 3.0"),
    "climate-fever": Source("tdiggelm/climate_fever", "default", "test", map_climate, "research use"),
    "misconceptions": Source("tasksource/bigbench", "misconceptions", "train", map_misconceptions, "Apache-2.0"),
    "scifact": Source("allenai/scifact_entailment", "default", "train", map_scifact, "CC BY-NC 2.0"),
}


def _get(url: str, attempts: int = 4):
    """GET with retries — the datasets-server materializes pages lazily, so
    first hits on a cold shard can be slow or time out."""
    import time
    last: Exception | None = None
    for i in range(attempts):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "pcj-convert/1.0"})
            with urllib.request.urlopen(req, timeout=90) as r:
                return json.load(r)
        except Exception as e:  # noqa: BLE001
            last = e
            wait = 5 * (i + 1)
            print(f"  fetch retry {i + 1}/{attempts - 1} in {wait}s ({e})")
            time.sleep(wait)
    raise RuntimeError(f"datasets-server request failed after {attempts} attempts: {last}")


def split_size(src: Source) -> int:
    data = _get(f"{BASE}/size?dataset={urllib.parse.quote(src.dataset, safe='')}")
    for s in data["size"]["splits"]:
        if s["split"] == src.split and s.get("config", src.config) == src.config:
            return s["num_rows"]
    raise RuntimeError(f"split {src.split} not found for {src.dataset}")


def fetch_page(src: Source, offset: int) -> list[dict]:
    url = (f"{BASE}/rows?dataset={urllib.parse.quote(src.dataset, safe='')}"
           f"&config={src.config}&split={src.split}&offset={offset}&length={PAGE}")
    return [r["row"] for r in _get(url)["rows"]]


def collect(src: Source, n: int, seed: int, include_unlabeled: int) -> list[dict]:
    """Seeded random page order -> deterministic balanced sample."""
    total = split_size(src)
    offsets = list(range(0, total, PAGE))
    rng = random.Random(seed)
    rng.shuffle(offsets)

    want = {"true": n - n // 2, "false": n // 2}
    got: dict = {"true": [], "false": [], None: []}
    seen_ids: set = set()
    for off in offsets:
        if (all(len(got[k]) >= want[k] for k in want)
                and len(got[None]) >= include_unlabeled):
            break
        for row in fetch_page(src, off):
            item = src.mapper(row)
            if item is None:
                continue
            if item["id"] in seen_ids:  # e.g. SciFact repeats a claim per abstract
                continue
            seen_ids.add(item["id"])
            lbl = item["label"]
            if lbl in want and len(got[lbl]) < want[lbl]:
                got[lbl].append(item)
            elif lbl is None and len(got[None]) < include_unlabeled:
                got[None].append(item)

    for k, target in {**want, None: include_unlabeled}.items():
        if len(got[k]) < target:
            print(f"warning: only {len(got[k])}/{target} rows with label={k}")
    rows = got["true"] + got["false"] + got[None]
    rng.shuffle(rows)
    return rows


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    p = argparse.ArgumentParser(description="Convert HF claim datasets to batch_verify JSONL")
    p.add_argument("source", choices=sorted(SOURCES), help="dataset to sample")
    p.add_argument("--n", type=int, default=100, help="labeled sample size, balanced true/false (default 100)")
    p.add_argument("--seed", type=int, default=0, help="sampling seed (default 0)")
    p.add_argument("--include-unlabeled", type=int, default=0,
                   help="also include N unlabeled (NEI/DISPUTED) claims (climate-fever)")
    p.add_argument("--out", default=None, help="output path (default datasets/<source>_<n>.jsonl)")
    args = p.parse_args()

    src = SOURCES[args.source]
    print(f"source: {src.dataset} [{src.split}]  (license: {src.license_note})")
    rows = collect(src, args.n, args.seed, args.include_unlabeled)

    out = Path(args.out) if args.out else Path(__file__).parent / "datasets" / f"{args.source}_{args.n}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_true = sum(1 for r in rows if r["label"] == "true")
    n_false = sum(1 for r in rows if r["label"] == "false")
    n_unlab = sum(1 for r in rows if r["label"] is None)
    print(f"wrote {len(rows)} claims -> {out}  (true={n_true}, false={n_false}, unlabeled={n_unlab})")
    print(f"next: python batch_verify.py {out}")


if __name__ == "__main__":
    main()
