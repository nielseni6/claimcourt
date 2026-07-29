"""Run provenance: everything needed to report and reproduce a run in a
methods section — config snapshot, pipeline version, timings, token usage."""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import Config


def _git_commit(repo_dir: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_dir, capture_output=True, text=True, timeout=5,
        )
        return out.stdout.strip() or None
    except Exception:  # noqa: BLE001 - provenance is best-effort
        return None


def _package_versions() -> dict[str, str]:
    from importlib.metadata import PackageNotFoundError, version
    versions = {}
    for pkg in ("langgraph", "langchain-openai", "langchain-core", "pydantic"):
        try:
            versions[pkg] = version(pkg)
        except PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions


def summarize_usage(usage: list[dict]) -> dict[str, Any]:
    """Aggregate per-call token records into totals and per-(model, role) rows."""
    by: dict[tuple[str, str], dict] = {}
    for u in usage:
        key = (u["model"], u["role"])
        row = by.setdefault(key, {"model": u["model"], "role": u["role"],
                                  "calls": 0, "input_tokens": 0, "output_tokens": 0})
        row["calls"] += 1
        row["input_tokens"] += u.get("input_tokens", 0)
        row["output_tokens"] += u.get("output_tokens", 0)
    return {
        "totals": {
            "calls": len(usage),
            "input_tokens": sum(u.get("input_tokens", 0) for u in usage),
            "output_tokens": sum(u.get("output_tokens", 0) for u in usage),
        },
        "by_model_role": sorted(by.values(), key=lambda r: (r["role"], r["model"])),
    }


def _key_provenance(cfg: Config) -> dict[str, Any]:
    """Which key ran this — source + safe fingerprint. Catches 'wrong account
    billed' surprises without ever exposing the key itself."""
    key = os.environ.get("OPENROUTER_API_KEY", "")
    return {
        "source": cfg.key_source,
        "sha256_10": hashlib.sha256(key.encode()).hexdigest()[:10] if key else None,
    }


def build_manifest(cfg: Config, state: dict, task: str, config_path: str,
                   mode: str | None = None) -> dict[str, Any]:
    repo_dir = Path(__file__).resolve().parent.parent
    return {
        "task": task,
        **({"verification_mode": mode} if mode else {}),
        "api_key": _key_provenance(cfg),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "pipeline_git_commit": _git_commit(repo_dir),
        "config_path": str(Path(config_path).resolve()),
        "models": {
            "proposers": [asdict(r) for r in cfg.proposers],
            "critics": [asdict(r) for r in cfg.critics],
            "judges": [asdict(r) for r in cfg.judges],
        },
        "settings": asdict(cfg.settings),
        "python": sys.version.split()[0],
        "packages": _package_versions(),
        "revise_passes": state.get("iteration", 0),
        "timings_s": state.get("timings", {}),
        "usage": summarize_usage(cfg.usage),
    }
