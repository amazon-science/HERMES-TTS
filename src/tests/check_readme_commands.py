"""Every command the README and the tutorials show must name a script that exists and flags it accepts.

The README is the reproduction contract. A flag shown as a positional, a missing required argument or
a renamed flag is invisible to a linter or an import, and fails at the first argparse call.

    src/.venv_unified/bin/python tests/check_readme_commands.py        # from src/

Extracts every `python <script> ...` line from README.md and from the code cells of
tutorials/*.ipynb, asks each script for its `--help` (or
`<subcommand> --help` when the script takes one), and checks that every long flag the README passes is
one the script declares. Exits non-zero if any command fails, listing every failure.

Deliberately NOT executed: these commands train models and call APIs. What is checkable statically is
the interface.
"""

from __future__ import annotations

import functools
import json
import re
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
README = SRC.parent / "README.md"
TUTORIALS = SRC.parent / "tutorials"
PY = SRC / ".venv_unified" / "bin" / "python"

#: Scripts whose --help needs verl, which .venv_unified does not have. Only their existence is checked:
#: Hydra entrypoints take --config-name/--config-path and arbitrary key=value overrides, so there is no
#: argparse surface to query.
HYDRA_ENTRYPOINTS = {"rl/main_curriculum.py", "rl/main_inline_grpo.py"}

#: Flags that are Hydra's, not the script's.
HYDRA_FLAGS = {"--config-name", "--config-path", "--cfg", "--resolve", "--help"}


def commands(text: str) -> list[tuple[int, str]]:
    """(line number, whole command) for every `python <script> ...`, joining backslash continuations."""
    out, lines = [], text.splitlines()
    for i, line in enumerate(lines, start=1):
        if not re.match(r"^\s*python\s+[\w/]+\.py", line):
            continue
        parts, j = [line.strip()], i - 1
        while parts[-1].endswith("\\") and j + 1 < len(lines):
            j += 1
            parts.append(lines[j].strip())
        out.append((i, " ".join(p.rstrip("\\").strip() for p in parts)))
    return out


@functools.lru_cache(maxsize=None)
def help_text(script: str, *args: str) -> str:
    proc = subprocess.run([str(PY), script, *args, "--help"], cwd=SRC, capture_output=True, text=True, timeout=180)
    return proc.stdout + proc.stderr


def declared_flags(script: str, cmd: str) -> set[str] | None:
    """The long flags a script's --help advertises, or None if it could not be asked.

    When the README's first argument is one of the script's argparse subcommands (`{a,b,c}` in its
    usage), the flags are read from that subcommand's own --help.
    """
    text = help_text(script)
    if "usage:" not in text:
        return None
    tokens = cmd.split()
    choices = {c for group in re.findall(r"\{([\w,-]+)\}", text) for c in group.split(",")}
    if len(tokens) > 2 and tokens[2] in choices:
        text = help_text(script, tokens[2])
        if "usage:" not in text:
            return None
    return set(re.findall(r"(--[A-Za-z][\w-]*)", text))


def sources() -> list[tuple[str, str]]:
    """(label, text) for the README and for every tutorial code cell, so each finding names its origin."""
    out = [("README", README.read_text(encoding="utf-8"))]
    for nb in sorted(TUTORIALS.glob("*.ipynb")):
        for i, cell in enumerate(json.loads(nb.read_text(encoding="utf-8"))["cells"], start=1):
            if cell["cell_type"] == "code":
                out.append((f"tutorials/{nb.name} cell {i} line", "".join(cell["source"])))
    return out


def main() -> int:
    problems: list[str] = []
    checked = 0

    for origin, text in sources():
        checked, problems = check(origin, text, checked, problems)

    print(f"checked {checked} README and tutorial command(s)")
    for p in problems:
        print(f"FAIL {p}")
    if problems:
        print(f"\n{len(problems)} command(s) would fail at argparse")
        return 1
    print("every README and tutorial command names a real script and only flags it accepts")
    return 0


def check(origin: str, text: str, checked: int, problems: list[str]) -> tuple[int, list[str]]:
    for lineno, cmd in commands(text):
        script = cmd.split()[1]
        used = {f.split("=")[0] for f in re.findall(r"(--[A-Za-z][\w-]*)", cmd)} - HYDRA_FLAGS
        path = SRC / script

        if not path.is_file():
            problems.append(f"{origin}:{lineno}: {script} does not exist")
            continue
        if script in HYDRA_ENTRYPOINTS:
            checked += 1
            continue

        flags = declared_flags(script, cmd)
        if flags is None:
            problems.append(f"{origin}:{lineno}: {script} --help produced no usage (cannot verify flags)")
            continue
        unknown = sorted(used - flags)
        if unknown:
            problems.append(f"{origin}:{lineno}: {script} does not accept {', '.join(unknown)}")
        checked += 1
    return checked, problems


if __name__ == "__main__":
    raise SystemExit(main())
