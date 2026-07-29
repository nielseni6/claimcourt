"""Vanilla single-model baseline: one plain fact-check call per claim, no
checkability machinery, no gates, no jury.

Resumable: keeps rows that already succeeded, re-runs only errored/missing
rows. Parse failures get one strict re-ask at a higher token cap (thinking
models truncate at 300); transient API errors retry with backoff. Run from
the repo root."""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from langchain_core.messages import HumanMessage, SystemMessage

from pcj.config import load_config
from pcj.llm import make_llm
from pcj.util import parse_json

MODELS = ["google/gemini-3.5-flash", "anthropic/claude-sonnet-4.5"]
DATASETS = ["fever", "creak", "climate", "scifact", "tier3"]
BASE = Path(__file__).resolve().parent.parent / "outputs" / "baselines"

VANILLA_SYS = (
    "You are a fact-checker. Decide whether the claim is true or false. If you "
    "cannot verify it either way, answer uncertain. Respond ONLY with JSON:\n"
    '{"verdict": "true|false|uncertain", "confidence": <0-100>}'
)
NUDGE = (
    "Respond with ONLY the JSON object on a single line — no prose, no code "
    "fences, no reasoning text."
)


def ask(llm, claim: str, extra: str = ""):
    sys_msg = VANILLA_SYS + ("\n" + extra if extra else "")
    resp = llm.invoke([SystemMessage(content=sys_msg),
                       HumanMessage(content=f"CLAIM:\n{claim}")])
    text = resp.content if isinstance(resp.content, str) else str(resp.content)
    d = parse_json(text)
    v = str(d.get("verdict", "")).strip().lower()
    if v not in ("true", "false", "uncertain"):
        raise ValueError(f"bad verdict: {v!r}")
    return {"verdict": v, "confidence": d.get("confidence")}


def one_row(llm, llm_big, r):
    last = None
    for attempt in range(3):
        try:
            return {"id": r["id"], **ask(llm, r["claim"])}
        except Exception as e:  # noqa: BLE001
            last = e
            msg = str(e)
            # parse/verdict failure -> strict re-ask at a higher cap
            if ("Expecting" in msg or "bad verdict" in msg or "delimiter" in msg
                    or "parse" in msg.lower() or "Invalid" in msg
                    or "Unterminated" in msg):
                try:
                    return {"id": r["id"], **ask(llm_big, r["claim"], NUDGE)}
                except Exception as e2:  # noqa: BLE001
                    last = e2
            time.sleep(4 * (attempt + 1))
    return {"id": r["id"], "verdict": "uncertain", "error": str(last)[:120]}


def main() -> None:
    cfg = load_config(str(Path(__file__).resolve().parent.parent / "config.yaml"))
    grand = 0
    for model in MODELS:
        llm = make_llm(model, 0.0, cfg.base_url, 60, max_tokens=300,
                       provider_sort=cfg.settings.provider_sort)
        llm_big = make_llm(model, 0.0, cfg.base_url, 120, max_tokens=4000,
                           provider_sort=cfg.settings.provider_sort)
        for ds in DATASETS:
            out = BASE / f"vanilla_{model.split('/')[-1]}_{ds}.jsonl"
            rows = [json.loads(l) for l in (BASE / f"claims_{ds}.jsonl")
                    .read_text(encoding="utf-8").splitlines() if l.strip()]
            good: dict[str, dict] = {}
            if out.exists():
                for l in out.read_text(encoding="utf-8").splitlines():
                    if l.strip():
                        rec = json.loads(l)
                        if "error" not in rec:
                            good[str(rec["id"])] = rec
            todo = [r for r in rows if str(r["id"]) not in good]
            if not todo:
                print(f"{out.name}: complete ({len(rows)} rows)", flush=True)
                continue
            with ThreadPoolExecutor(max_workers=6) as ex:
                fixed = list(ex.map(lambda r: one_row(llm, llm_big, r), todo))
            for rec in fixed:
                good[str(rec["id"])] = rec
            merged = [good[str(r["id"])] for r in rows if str(r["id"]) in good]
            out.write_text("\n".join(json.dumps(x) for x in merged) + "\n",
                           encoding="utf-8")
            errs = sum(1 for x in merged if "error" in x)
            grand += len(todo)
            print(f"{out.name}: reran {len(todo)}, now {len(merged)} rows, "
                  f"{errs} errors", flush=True)
    print(f"VANILLA BASELINE COMPLETE ({grand} rows run)", flush=True)


if __name__ == "__main__":
    main()
