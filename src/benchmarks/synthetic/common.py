"""Text helpers shared by the strategy-stress analysis scripts. Stdlib only, no side effects.

Only things that were provably duplicated live here. In particular this module holds NO combining or
gold-computing rule: an independent reimplementation of those is what verifying the set would mean,
so it must keep its own copy and must not import from here or from families.py.
"""

from __future__ import annotations

import re

_BARE_BOXED = re.compile(r"([^\s{}$\\]+)")


def all_boxed(text: str) -> list[str]:
    r"""All ``\boxed{...}`` contents, in order, brace-balanced and escape-aware.

    Escape-awareness is the reason this is a hand-rolled scan rather than a regex: a depth counter
    that does not skip ``\{``/``\}`` mis-slices ``\boxed{a\}b}`` to ``a\``. Contents are returned
    RAW (not stripped) so callers own their own normalisation.
    """
    out: list[str] = []
    if not text:
        return out
    i = 0
    n = len(text)
    while True:
        j = text.find("\\boxed", i)
        if j < 0:
            break
        k = j + 6
        while k < n and text[k] in " \t":
            k += 1
        if k < n and text[k] == "{":
            depth = 0
            m = k
            start = k + 1
            while m < n:
                c = text[m]
                if c == "\\":
                    m += 2
                    continue
                if c == "{":
                    depth += 1
                elif c == "}":
                    depth -= 1
                    if depth == 0:
                        break
                m += 1
            if m < n and depth == 0:
                out.append(text[start:m])
                i = m + 1
            else:
                i = k + 1
        else:
            # `\boxed 42` with no braces: models emit it, and dropping it would score a real answer
            # as unparseable.
            mm = _BARE_BOXED.match(text[k:])
            if mm:
                out.append(mm.group(1))
                i = k + mm.end()
            else:
                i = k + 1
    return out


def last_boxed(text: str) -> str | None:
    """Content of the last balanced ``\\boxed{...}``, or None when there is none."""
    boxes = all_boxed(text)
    return boxes[-1] if boxes else None
