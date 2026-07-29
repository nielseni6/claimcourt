"""Print OpenRouter model slugs (optionally filtered) so you can pick valid
IDs for config.yaml. Usage: python list_models.py [substring]"""
from __future__ import annotations

import json
import os
import sys
import urllib.request
from pathlib import Path

from dotenv import load_dotenv


def main() -> None:
    load_dotenv()
    # Same fallback as the pipeline: reuse a Hermes Agent key if no local one.
    for fb in ("AppData/Local/hermes/.env", ".hermes/.env"):
        p = Path.home() / fb
        if p.is_file():
            load_dotenv(p, override=False)
            break
    key = os.environ.get("OPENROUTER_API_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    req = urllib.request.Request("https://openrouter.ai/api/v1/models", headers=headers)
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.load(r)

    q = " ".join(sys.argv[1:]).lower()
    rows = []
    for m in data.get("data", []):
        mid = m.get("id", "")
        if not q or q in mid.lower():
            rows.append((mid, m.get("context_length", "?")))
    for mid, ctx in sorted(rows):
        print(f"{mid}\t(ctx={ctx})")
    print(f"\n{len(rows)} model(s).")


if __name__ == "__main__":
    main()
