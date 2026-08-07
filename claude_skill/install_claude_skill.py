"""Install the claimcourt skill into Claude Code (personal scope).

    python claude_skill/install_claude_skill.py [--skills-dir PATH]

Fills the SKILL.md template with this machine's absolute paths and writes it
to the personal skills directory (all projects):

    ~/.claude/skills/claimcourt/SKILL.md

Use --skills-dir <repo>/.claude/skills for project scope instead. Re-run any
time the repo moves. Claude Code picks up skill edits live; only a brand-new
top-level skills directory requires a session restart.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
IS_WIN = os.name == "nt"


def quote(p: Path | str) -> str:
    return f'"{p}"'


def main() -> None:
    ap = argparse.ArgumentParser(description="Install the claimcourt skill into Claude Code")
    ap.add_argument("--skills-dir", help="skills directory (default: ~/.claude/skills)")
    args = ap.parse_args()

    skills = Path(args.skills_dir).expanduser() if args.skills_dir else Path.home() / ".claude" / "skills"

    python = REPO / (".venv/Scripts/python.exe" if IS_WIN else ".venv/bin/python")
    if not python.is_file():
        sys.exit(
            f"Project venv not found at {python}.\n"
            "Create it first (see USAGE.md):\n"
            "    python -m venv .venv && <activate> && pip install -r requirements.txt"
        )

    base = f"{quote(python)} {quote(REPO / 'run.py')} --config {quote(REPO / 'config.yaml')}"
    verify = f"{quote(python)} {quote(REPO / 'verify.py')} --config {quote(REPO / 'config.yaml')}"
    subs = {
        "{{CHEAP_CMD_PS}}": f'& {base} --no-revision "THE BRIEF HERE"',
        "{{VERIFY_CMD_PS}}": f'& {verify} --evidence auto "THE STATEMENT TO FACT-CHECK"',
        "{{CHEAP_CMD_BASH}}": f'{base} --no-revision "THE BRIEF HERE"',
        "{{OUT_JSON}}": str(REPO / "outputs" / "last_run.json"),
        "{{OUT_MD}}": str(REPO / "outputs" / "last_answer.md"),
        "{{LM_CMD}}": f"& {quote(python)} {quote(REPO / 'list_models.py')} <substring>",
        "{{SELFTEST_CMD}}": f"& {quote(python)} {quote(REPO / 'selftest.py')}",
    }

    content = (Path(__file__).parent / "SKILL.md.template").read_text(encoding="utf-8")
    for token, value in subs.items():
        content = content.replace(token, value)
    leftover = sorted(set(re.findall(r"\{\{[A-Z_]+\}\}", content)))
    if leftover:  # template/installer drift guard (catches tokens this script doesn't know)
        sys.exit(f"internal error: unreplaced tokens {leftover}")

    dest = skills / "claimcourt" / "SKILL.md"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(content, encoding="utf-8")
    print(f"Installed: {dest}")
    print("Verify in Claude Code with /claimcourt or by asking it to 'convene the jury'.")


if __name__ == "__main__":
    main()
