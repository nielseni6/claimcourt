"""Tolerant JSON extraction from model text (handles ```json fences and
surrounding prose)."""
from __future__ import annotations

import json
import re
from typing import Any


def parse_json(text: str) -> Any:
    # Prefer a fenced ```json ... ``` block if present.
    m = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", text, re.DOTALL)
    if m:
        return json.loads(m.group(1))
    # Otherwise grab the outermost { ... } span.
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return json.loads(text[start : end + 1])
    # Last resort: parse the whole string.
    return json.loads(text)
