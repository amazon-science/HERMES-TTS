"""CPU tests for recipe B's training-set selection (rl/digestion/recipe_b.py).

Each test guards a way recipe B could train cleanly and still teach the wrong lesson:
  * an all-0 / all-8 state (no gradient) or a copy-rewarding state (W_swap, R_corrupt) must never enter;
  * a problem enters only if the model can get it both right and wrong unaided AND can, at times,
    recover from a wrong digest (the problem gate);
  * stated answers are served only in right/wrong PAIRS, so a stated answer is correct exactly half the
    time -- an unpaired pick served 31% and would teach "a stated answer is usually wrong";
  * a masked wrong digest that still shows the gold is a planted-answer cue and is not eligible.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_RL = Path(__file__).resolve().parents[1] / "rl"
sys.path.insert(0, str(_RL))

from digestion import recipe_b as RB  # noqa: E402


def _st(pid, cond, correct, n=8):
    return {"row_id": f"{pid}#{cond}", "problem_id": pid, "condition": cond, "n": n, "correct": correct}


def test_eligible_keeps_only_mixed_groups_of_allowed_states():
    states = [
        _st("a", "R_orig", 8),
        _st("a", "W_orig", 0),
        _st("b", "R_orig", 7),
        _st("b", "W_orig", 1),
        _st("c", "R_mask", 4),
        _st("c", "none", 3),
    ]
    e = RB.eligible(states, ["R_orig", "R_mask", "W_orig"], 8)
    assert e == {"b": {"R_orig": states[2], "W_orig": states[3]}, "c": {"R_mask": states[4]}}


def test_copy_rewarding_states_are_refused_and_n_must_match():
    with pytest.raises(ValueError):
        RB.eligible([], ["R_orig", "W_swap"], 8)
    with pytest.raises(ValueError):
        RB.eligible([_st("a", "R_orig", 2, n=16)], ["R_orig"], 8)
    with pytest.raises(ValueError):
        RB.mixed_unaided([_st("a", "none", 2, n=16)], 8)


def test_gold_cued_masked_wrong_digests_are_dropped():
    states = [_st("a", "W_mask", 3), _st("b", "W_mask", 3), _st("a", "R_mask", 3)]
    index = {
        "a#W_mask": {"mentions_gold": True},
        "b#W_mask": {"mentions_gold": False},
        "a#R_mask": {"mentions_gold": True},
    }
    assert [s["row_id"] for s in RB.drop_gold_cued(states, index)] == ["b#W_mask", "a#R_mask"]


def _world():
    states = []
    for i in range(6):  # stated pair via natural W_orig (preferred over R_swap)
        states += [
            _st(f"p{i}", "none", 4),
            _st(f"p{i}", "R_orig", 5),
            _st(f"p{i}", "W_orig", 2),
            _st(f"p{i}", "R_swap", 3),
            _st(f"p{i}", "W_mask", 3),
        ]
    for i in range(3):  # stated pair via R_swap (W_orig all-0)
        states += [
            _st(f"s{i}", "none", 4),
            _st(f"s{i}", "R_orig", 6),
            _st(f"s{i}", "W_orig", 0),
            _st(f"s{i}", "R_swap", 2),
        ]
    for i in range(4):  # masked: right digest all-8, so no stated pair; W_mask (+R_mask) served instead
        states += [
            _st(f"m{i}", "none", 3),
            _st(f"m{i}", "R_orig", 8),
            _st(f"m{i}", "R_mask", 5),
            _st(f"m{i}", "W_orig", 2),
            _st(f"m{i}", "W_mask", 2),
        ]
    for i in range(2):  # dropped: only a stated wrong is recoverable and there is no stated-right partner
        states += [_st(f"d{i}", "none", 3), _st(f"d{i}", "R_orig", 8), _st(f"d{i}", "W_orig", 3)]
    for i in range(2):  # NOT gated: unaided always right
        states += [_st(f"u{i}", "none", 8), _st(f"u{i}", "R_orig", 5), _st(f"u{i}", "W_orig", 3)]
    return states


def test_stated_answers_only_in_balanced_pairs_else_masked_else_dropped():
    states = _world()
    e = RB.eligible(states, list(RB.RIGHT_TYPE + RB.WRONG_TYPE), 8)
    chosen = RB.select(e, max_problems=100, seed=42, gate=RB.mixed_unaided(states, 8))
    got = {p: (k, cs) for p, k, cs in chosen}
    assert set(got) == {f"p{i}" for i in range(6)} | {f"s{i}" for i in range(3)} | {f"m{i}" for i in range(4)}
    assert all(got[f"p{i}"] == ("stated_pair", ["R_orig", "W_orig"]) for i in range(6))
    assert all(got[f"s{i}"] == ("stated_pair", ["R_orig", "R_swap"]) for i in range(3))
    assert all(got[f"m{i}"] == ("masked", ["R_mask", "W_mask"]) for i in range(4))
    rep = RB.balance_report(chosen, e, 8)
    assert rep["stated_right"] == rep["stated_wrong"] == 9
    assert [k for _, k, _ in chosen][:9] == ["stated_pair"] * 9  # stated pairs first
    assert chosen == RB.select(e, max_problems=100, seed=42, gate=RB.mixed_unaided(states, 8))


def test_balance_report_refuses_unbalanced_stated_answers():
    e = {p: {"R_orig": _st(p, "R_orig", 3)} for p in ("a", "b")}
    e["c"] = {"W_orig": _st("c", "W_orig", 3)}
    with pytest.raises(AssertionError):  # two stated-right vs one stated-wrong
        RB.balance_report([("a", "x", ["R_orig"]), ("b", "x", ["R_orig"]), ("c", "x", ["W_orig"])], e, 8)
