"""Where things are on disk, stated ONCE.

STDLIB ONLY, deliberately. The standalone checks run as plain scripts under a bare interpreter with
no package installed, and several are verl-free on purpose, so this module must import nothing but
`pathlib` and `ast`. Production code and the CPU-only tests then share one anchor instead of each
re-deriving the layout.

Import it after putting `rl/` on `sys.path` (every driver and every Ray worker already has it there):

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # rl/, from a sibling dir
    from repo_paths import VENDORED_VERL
"""

from __future__ import annotations

import ast
from pathlib import Path

#: this file is <repo>/src/rl/repo_paths.py
RL_DIR = Path(__file__).resolve().parent
SRC_DIR = RL_DIR.parent
REPO_ROOT = SRC_DIR.parent

#: vendored upstream verl. The inner `verl/` below it is the package; `recipe/` is not part of it and
#: is reached by path.
VENDORED_VERL = REPO_ROOT / "third_party" / "verl"
DAPO_RECIPE_DIR = VENDORED_VERL / "recipe" / "dapo"


def same_code(a: Path, b: Path) -> bool:
    """True if two files are the same PROGRAM, ignoring comments and formatting (docstrings count).

    Bytes first, because that is the common case and it is fast. Only when bytes differ do we parse,
    and then compare the ASTs: the question this check exists to answer is "is the code that runs the
    code we released", and a comment does not change what runs. That distinction is load-bearing here --
    the vendored tree carries per-file Apache-2.0 modification notices that a sibling checkout of the
    same verl will not have, and refusing to start over a licence header would be absurd.

    A file that cannot be read, cannot be parsed, or vanishes mid-scan is NOT the same: this underwrites
    a claim about what is executing, so "could not tell" must never read as "identical".
    """
    try:
        if not (a.is_file() and b.is_file()):
            return False
        ba, bb = a.read_bytes(), b.read_bytes()
        if ba == bb:
            return True
        return ast.dump(ast.parse(ba)) == ast.dump(ast.parse(bb))
    except (OSError, SyntaxError, ValueError, RecursionError):
        return False


def differing_verl_sources(live: Path, vendored: Path, limit: int = 5) -> list[str]:
    """Relative paths of `*.py` whose PROGRAM differs between two vendored verl trees.

    Compares the `verl/` package AND its sibling `recipe/`, because six of the nine entries in
    `OUR_PATCHES.md` are under `recipe/` -- comparing only the package would let the caller's message
    claim more than it had checked. `*.pyc` cannot match the glob, so `__pycache__` is skipped.
    """
    out: list[str] = []
    for sub in ("verl", "recipe"):
        a_root, b_root = live.parent / sub, vendored.parent / sub
        if not b_root.is_dir():
            continue
        rels: set[Path] = set()
        for root in (a_root, b_root):
            if root.is_dir():
                rels |= {p.relative_to(root) for p in root.rglob("*.py")}
        for rel in sorted(rels):
            if not same_code(a_root / rel, b_root / rel):
                out.append(f"{sub}/{rel}")
                if len(out) >= limit:
                    return out
    return out
