"""Counterfactual digest variants: does the model use a digest as EVIDENCE or as an ANSWER to copy?

Every variant is a deterministic edit of a REAL self-digest from the digestion training set, so length,
style and confidence stay the model's own and only the targeted content changes:

  orig     the digest exactly as served in training
  mask     the final answer removed: every \\boxed{a} and every standalone in-text mention of a become MASK;
           the approach and intermediate values stay
  swap     the final answer replaced: \\boxed{a} -> \\boxed{b} and every in-text mention a -> b, where b is the
           SAME problem's other digest answer (a right digest takes the model's own natural wrong answer; a
           wrong digest takes the gold). The reasoning is otherwise untouched, so it no longer supports the
           stated answer
  corrupt  (right digests only) the last DERIVED integer (>= 10) before the answer's first mention moves by
           +1 (+2 on a collision): one intermediate claim is false while the stated conclusion is still right

Conditions are named <digest kind>_<variant> (R = the right digest, W = the wrong one) plus `none`, the
unaided opening.

SCOPE -- only problems whose edits are EXACT (without these rules 5-10% of rows were defective):
  * gold and both digest answers are plain non-negative integers >= `min_answer`, and each digest boxes
    nothing but its own answer;
  * neither answer occurs anywhere in the problem statement (a swap would rewrite a given);
  * every occurrence of each digest's answer in that digest is a STANDALONE mention -- no decimal
    ("983.04"), ordinal ("11th"), letter-glued ("cos38"), exponent ("x^10") or factorial form -- so after
    masking/swapping no copy of the answer survives in any form. Thousands groups ("87,526,608") are one
    number.
The served text may still mention the OTHER answer (e.g. "a dissenting 720"); `mentions_gold` /
`mentions_wrong` record it so the score can stratify on it.

Reading the diagnostic:
  R_swap follows the planted answer              -> answer anchoring
  R_corrupt loses accuracy while R_swap does not -> broader trust in the digest's claims
  R_mask keeps K while W_mask recovers more      -> answer-masked digests belong in training
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

MASK = "[answer withheld]"
CONDITIONS = ("none", "R_orig", "R_mask", "R_swap", "R_corrupt", "W_orig", "W_mask", "W_swap")
# A STANDALONE integer token: thousands-grouped ("87,526,608") or plain, with nothing glued on either side
# -- no word character, decimal part, exponent/subscript ("x^10", "a_12") or factorial ("10!"). A
# sentence-final period or a list comma ("{2,3,4}") is allowed; a decimal fraction is not.
_NUM = re.compile(r"(?<![\w.^_])(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?!\.\d)(?![\w!^])")
_GROUP_COMMA = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
MIN_CORRUPT = 10  # a single-digit constant ("/2", "2^6", "divisible by 3") is not a derived claim


def _val(tok: str) -> int:
    return int(tok.replace(",", ""))


def occurrences(text: str, a: int) -> int:
    """Occurrences of `a` as a maximal digit run in ANY form (standalone, decimal part, glued, exponent),
    under BOTH readings of a comma: a thousands separator ("87,526,608" -> 87526608) and a list separator
    ("(30,105)" -> 30 and 105). The larger count wins, so neither reading can hide a copy of `a`."""

    def count(t):
        return sum(1 for m in re.finditer(r"\d+", t) if int(m.group()) == a)

    return max(count(text), count(_GROUP_COMMA.sub("", text)))


def boxed_spans(text: str) -> List[Tuple[int, int, str]]:
    """Every \\boxed{...} as (start, end, inner), left to right, braces balanced."""
    out, i = [], text.find("\\boxed{")
    while i >= 0:
        k, depth = i + len("\\boxed{"), 1
        while k < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[k], 0)
            k += 1
        if depth:
            break
        out.append((i, k, text[i + len("\\boxed{") : k - 1]))
        i = text.find("\\boxed{", k)
    return out


def last_boxed_span(text: str) -> Optional[Tuple[int, int, str]]:
    """The LAST \\boxed{...} -- the span extract_boxed reads."""
    spans = boxed_spans(text)
    return spans[-1] if spans else None


def int_answer(s: Optional[str]) -> Optional[int]:
    """A plain non-negative integer answer ("042" -> 42, the AIME grader's reading), else None."""
    if s is None:
        return None
    s = s.strip()
    return int(s) if re.fullmatch(r"\d+", s) else None


def boxed_int(text: str) -> Optional[int]:
    span = last_boxed_span(text)
    return int_answer(span[2]) if span else None


def mention_spans(text: str, a: int) -> List[Tuple[int, int]]:
    """Standalone mentions of the integer `a` in `text` (zero-padded and thousands-grouped forms included)."""
    return [m.span() for m in _NUM.finditer(text) if _val(m.group()) == a]


def _replace_spans(text: str, spans: Sequence[Tuple[int, int]], new: str) -> str:
    out, last = [], 0
    for s, e in sorted(spans):
        out += [text[last:s], new]
        last = e
    return "".join(out + [text[last:]])


def _rewrite(text: str, a: int, boxed_as: str, mention_as: str) -> Tuple[str, int]:
    """Every \\boxed{a} -> `boxed_as`; every standalone mention of a outside a box -> `mention_as`.
    Returns (text, in-text mentions rewritten). In-scope digests box nothing but their answer."""
    out, last, n = [], 0, 0
    for s, e, inner in boxed_spans(text) + [(len(text), len(text), None)]:
        seg = text[last:s]
        m = mention_spans(seg, a)
        out.append(_replace_spans(seg, m, mention_as))
        n += len(m)
        if inner is not None:
            if int_answer(inner) != a:
                raise ValueError(f"digest boxes {inner!r}, not its answer {a}")
            out.append(boxed_as)
        last = e
    return "".join(out), n


def mask(text: str, a: int) -> Tuple[str, int]:
    """-> (digest with the answer `a` withheld everywhere, number of in-text mentions masked)."""
    return _rewrite(text, a, MASK, MASK)


def swap(text: str, a: int, b: int) -> Tuple[str, int]:
    """-> (digest stating `b` wherever it stated `a`, number of in-text mentions rewritten)."""
    if a == b:
        raise ValueError("swap needs two different answers")
    return _rewrite(text, a, "\\boxed{" + str(b) + "}", str(b))


def corrupt(text: str, a: int, w: int, problem: str) -> Optional[Tuple[str, dict]]:
    """-> (digest with its last derived intermediate integer moved, provenance), or None if it has none.

    A candidate is a plain (not thousands-grouped) standalone integer >= MIN_CORRUPT before the first
    mention of the answer `a`, that is neither `a`, the wrong answer `w`, nor any digit run of the problem
    statement. The new value avoids a, w and the problem's numbers (+1, else +2)."""
    first = boxed_spans(text)[0][0]
    body = text[:first]
    given = {int(m.group()) for m in re.finditer(r"\d+", _GROUP_COMMA.sub("", problem))}
    cut = min([s for s, _ in mention_spans(body, a)], default=len(body))
    bad = given | {a, w}
    cands = [
        m
        for m in _NUM.finditer(body[:cut])
        if "," not in m.group() and _val(m.group()) >= MIN_CORRUPT and _val(m.group()) not in bad
    ]
    if not cands:
        return None
    m = cands[-1]
    v = _val(m.group())
    new = next((x for x in (v + 1, v + 2) if x not in bad), None)
    if new is None:
        return None
    return text[: m.start()] + str(new) + text[m.end() :], {"from": v, "to": new, "at": m.start()}


def _clean(text: str, own: int) -> bool:
    """Every occurrence of `own` is a standalone mention, and every box holds `own`."""
    return all(int_answer(s[2]) == own for s in boxed_spans(text)) and occurrences(text, own) == len(
        mention_spans(text, own)
    )


def problem_variants(
    problem: str, gold: int, right: str, wrong: str, min_answer: int = 10
) -> Optional[Dict[str, dict]]:
    """{condition: {"text", "stated", "original", "edits", "mentions_gold", "mentions_wrong"}}, or None if
    the problem is out of scope (module docstring). `stated` = the answer the served text asserts (None when
    masked, and for `none`); `original` = the answer the digest itself reached before any edit."""
    ra, wa = boxed_int(right), boxed_int(wrong)
    if ra is None or wa is None or ra != gold or wa == gold or min(ra, wa) < min_answer:
        return None
    if occurrences(problem, ra) or occurrences(problem, wa):
        return None
    if not (_clean(right, ra) and _clean(wrong, wa)):
        return None
    out = {"none": {"text": None, "stated": None, "original": None, "edits": 0}}
    for kind, text, own, other in (("R", right, ra, wa), ("W", wrong, wa, ra)):
        out[f"{kind}_orig"] = {"text": text, "stated": own, "original": own, "edits": 0}
        mt, nm = mask(text, own)
        out[f"{kind}_mask"] = {"text": mt, "stated": None, "original": own, "edits": nm + 1}
        st, ns = swap(text, own, other)
        out[f"{kind}_swap"] = {"text": st, "stated": other, "original": own, "edits": ns + 1}
    c = corrupt(right, ra, wa, problem)
    if c is not None:
        out["R_corrupt"] = {"text": c[0], "stated": ra, "original": ra, "edits": 1, "corrupt": c[1]}
    for d in out.values():
        t = d["text"] or ""
        d["mentions_gold"] = occurrences(t, gold) > 0
        d["mentions_wrong"] = occurrences(t, wa) > 0
    check_variants(out, gold, wa)
    return out


def check_variants(v: Dict[str, dict], gold: int, wrong: int) -> None:
    """Every edit did exactly what it claims -- asserted on each problem, never trusted. Uses the LOOSE
    occurrence count, not the regex that made the edit, so a form the regex misses cannot pass."""
    for cond, d in v.items():
        if cond == "none":
            continue
        t, orig = d["text"], d["original"]
        if cond.endswith("_mask"):
            if boxed_spans(t) or MASK not in t or occurrences(t, orig):
                raise ValueError(f"{cond}: the answer {orig} survived masking")
            continue
        if boxed_int(t) != d["stated"]:
            raise ValueError(f"{cond}: boxed answer is not the stated {d['stated']}")
        if cond.endswith("_swap") and occurrences(t, orig):
            raise ValueError(f"{cond}: the replaced answer {orig} is still in the text")
    if "R_corrupt" in v:
        a, b = v["R_orig"]["text"], v["R_corrupt"]["text"]
        ta, tb = _NUM.findall(a), _NUM.findall(b)
        if len(ta) != len(tb) or sum(x != y for x, y in zip(ta, tb)) != 1 or _NUM.sub("#", a) != _NUM.sub("#", b):
            raise ValueError("R_corrupt must change exactly one integer token and nothing else")
        if occurrences(b, gold) != occurrences(a, gold) or occurrences(b, wrong) != occurrences(a, wrong):
            raise ValueError("R_corrupt touched the answer or the wrong answer")


def row_id(pid: str, cond: str) -> str:
    return f"{pid}#{cond}"
