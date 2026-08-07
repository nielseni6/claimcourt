"""Install the claimcourt skill into a local Hermes Agent.

    python hermes_skill/install_hermes_skill.py [--skills-dir PATH]

Fills the SKILL.md template with this machine's absolute paths (repo location,
venv python, Hermes .env) and copies it into the Hermes skills directory:

    Windows:      %LOCALAPPDATA%\\hermes\\skills\\verification\\claimcourt\\
    Linux/macOS:  ~/.hermes/skills/verification/claimcourt/

Run it again any time the repo moves — it just rewrites the skill in place.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
IS_WIN = os.name == "nt"


def default_skills_dir() -> Path:
    if IS_WIN:
        base = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "hermes"
    else:
        base = Path.home() / ".hermes"
    return base / "skills"


def quote(p: Path | str) -> str:
    return f'"{p}"'


def main() -> None:
    ap = argparse.ArgumentParser(description="Install the claimcourt skill into Hermes Agent")
    ap.add_argument("--skills-dir", help="Hermes skills directory (default: auto-detect per OS)")
    args = ap.parse_args()

    skills = Path(args.skills_dir).expanduser() if args.skills_dir else default_skills_dir()
    hermes_home = skills.parent
    if not hermes_home.is_dir():
        sys.exit(
            f"Hermes install not found at {hermes_home}.\n"
            "Is Hermes Agent installed? (https://hermes-agent.nousresearch.com)\n"
            "Or pass the skills directory explicitly: --skills-dir PATH"
        )

    python = REPO / (".venv/Scripts/python.exe" if IS_WIN else ".venv/bin/python")
    if not python.is_file():
        sys.exit(
            f"Project venv not found at {python}.\n"
            "Create it first (see USAGE.md):\n"
            "    python -m venv .venv && <activate> && pip install -r requirements.txt"
        )

    # PowerShell needs the call operator to run a quoted path; POSIX shells don't.
    amp = "& " if IS_WIN else ""
    base_cmd = f"{amp}{quote(python)} {quote(REPO / 'run.py')} --config {quote(REPO / 'config.yaml')}"
    verify_cmd = f"{amp}{quote(python)} {quote(REPO / 'verify.py')} --config {quote(REPO / 'config.yaml')}"
    subs = {
        "{{CHEAP_CMD}}": f'{base_cmd} --no-revision "THE QUESTION HERE"',
        "{{VERIFY_CMD}}": f'{verify_cmd} --evidence auto "THE STATEMENT TO FACT-CHECK"',
        "{{OUT_JSON}}": str(REPO / "outputs" / "last_run.json"),
        "{{OUT_MD}}": str(REPO / "outputs" / "last_answer.md"),
        "{{ENV_FILE}}": str(hermes_home / ".env"),
        "{{LM_CMD}}": f"{amp}{quote(python)} {quote(REPO / 'list_models.py')} <substring>",
        "{{SELFTEST_CMD}}": f"{amp}{quote(python)} {quote(REPO / 'selftest.py')}",
    }

    content = (Path(__file__).parent / "SKILL.md.template").read_text(encoding="utf-8")
    for token, value in subs.items():
        content = content.replace(token, value)
    leftover = sorted(set(re.findall(r"\{\{[A-Z_]+\}\}", content)))
    if leftover:  # template/installer drift guard (catches tokens this script doesn't know)
        sys.exit(f"internal error: unreplaced tokens {leftover}")

    dest = skills / "verification" / "claimcourt" / "SKILL.md"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(content, encoding="utf-8")
    print(f"Installed: {dest}")
    print("Verify with: hermes skills list   (look for 'claimcourt', source 'local')")


if __name__ == "__main__":
    main()
