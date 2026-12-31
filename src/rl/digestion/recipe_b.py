"""Recipe B training set: counterfactual digest states kept only where the policy's outcome is UNDECIDED.

Input: the digest-trust diagnostic's per-state table at TRAINING sampling (states_before_t1.jsonl, n = 8 =
the GRPO group size), its index and sidecars (rl/digestion/perturb.py).

RECOVERABILITY FILTER (DAPO's zero-variance rule, applied before training): a digest state is eligible iff
its baseline group was MIXED, lo <= correct <= hi of n. An all-0 wrong-digest state has no gradient under
outcome reward and only dilutes the batch with right-digest groups -- recipe A's failure.

PROBLEM GATE: a problem is trained only if
  (a) the model can get it both right and wrong on its own -- its `none` state is mixed, and
  (b) given a WRONG digest it can, at times, still reach the right answer -- a wrong-type state is eligible.

WHAT A GATED PROBLEM SERVES -- stated answers only in balanced pairs:
  stated pair  R_orig + one answer-STATING wrong state (W_orig first -- the natural digests the panel
               measures -- else R_swap), when both are eligible;
  masked       otherwise W_mask (+ R_mask when eligible): no answer is stated, so nothing tilts the stated-
               answer prior;
  dropped      otherwise (its only recoverable wrong state states an answer with no stated-right partner).
Every problem also gets one `scratch` row ("(none provided)"), the from-scratch share of Reasoning Cache and recipe A.
WHY: an unpaired pick served stated answers that were right only 31% of the time (recipe A and the panel:
~50%), which teaches that a stated answer is usually wrong. Pairing makes stated answers exactly 50% correct
by construction.
W_mask texts that still show the GOLD (a W_swap-like cue) are not eligible. W_swap and R_corrupt are never
trained (they reward copying). Problem order is a seeded hash: the same inputs always build the same set.
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

RIGHT_TYPE = ("R_orig", "R_mask")
WRONG_TYPE = ("W_orig", "W_mask", "R_swap")
STATED_WRONG = ("W_orig", "R_swap")  # priority order: natural digests first
NEVER = ("W_swap", "R_corrupt")


def _h(*parts) -> str:
    return hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()


def drop_gold_cued(states: Iterable[dict], index: Dict[str, dict]) -> List[dict]:
    """Remove W_mask states whose masked text still shows the gold -- the gold is then one of the few visible
    numbers, a planted-answer cue like W_swap's."""
    return [s for s in states if not (s["condition"] == "W_mask" and index[s["row_id"]]["mentions_gold"])]


def eligible(
    states: Iterable[dict], allowed: Sequence[str], n: int, lo: int = 1, hi: int = None
) -> Dict[str, Dict[str, dict]]:
    """{pid: {cond: state}} of allowed digest states whose baseline group of `n` was mixed."""
    hi = n - 1 if hi is None else hi
    bad = set(allowed) & set(NEVER)
    if bad:
        raise ValueError(f"{sorted(bad)} must never be trained (they reward copying)")
    out: Dict[str, Dict[str, dict]] = defaultdict(dict)
    for s in states:
        if s["condition"] not in allowed:
            continue
        if int(s["n"]) != n:
            raise ValueError(f"{s['row_id']}: n={s['n']}, expected {n} (a train-sampling n={n} pass)")
        if lo <= int(s["correct"]) <= hi:
            out[s["problem_id"]][s["condition"]] = s
    return dict(out)


def mixed_unaided(states: Iterable[dict], n: int, lo: int = 1, hi: int = None) -> set:
    """Problems whose `none` (unaided) group of `n` was mixed: the model can get them right AND wrong."""
    hi = n - 1 if hi is None else hi
    out = set()
    for s in states:
        if s["condition"] != "none":
            continue
        if int(s["n"]) != n:
            raise ValueError(f"{s['row_id']}: n={s['n']}, expected {n}")
        if lo <= int(s["correct"]) <= hi:
            out.add(s["problem_id"])
    return out


def select(
    elig: Dict[str, Dict[str, dict]], max_problems: int, seed: int, gate: set
) -> List[Tuple[str, str, List[str]]]:
    """-> [(pid, kind, [digest conditions])] for GATED problems (module docstring), stated pairs first."""
    order = sorted(
        (p for p in elig if p in gate and any(c in WRONG_TYPE for c in elig[p])), key=lambda p: _h(seed, "problem", p)
    )
    stated, masked = [], []
    for pid in order:
        e = elig[pid]
        sw = next((c for c in STATED_WRONG if c in e), None)
        if "R_orig" in e and sw:
            stated.append((pid, "stated_pair", ["R_orig", sw]))
        elif "W_mask" in e:
            masked.append((pid, "masked", (["R_mask"] if "R_mask" in e else []) + ["W_mask"]))
    return (stated + masked)[:max_problems]


def balance_report(chosen: Sequence[Tuple[str, str, List[str]]], elig: Dict[str, Dict[str, dict]], n: int) -> dict:
    conds = Counter(c for _, _, cs in chosen for c in cs)
    stated_right = conds["R_orig"]
    stated_wrong = sum(conds[c] for c in STATED_WRONG)
    if stated_right != stated_wrong:
        raise AssertionError(f"stated answers unbalanced: right {stated_right} vs wrong {stated_wrong}")
    mean_q = {c: sum(elig[p][c]["correct"] for p, _, cs in chosen if c in cs) / max(conds[c], 1) / n for c in conds}
    return {
        "problems": len(chosen),
        "kinds": dict(Counter(k for _, k, _ in chosen)),
        "rows_by_condition": dict(conds),
        "stated_right": stated_right,
        "stated_wrong": stated_wrong,
        "right_type": sum(conds[c] for c in RIGHT_TYPE),
        "wrong_type": sum(conds[c] for c in WRONG_TYPE),
        "mean_baseline_success_by_condition": mean_q,
    }
