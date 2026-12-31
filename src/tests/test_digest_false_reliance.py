"""CPU tests for recipe B1's digest false-reliance penalty.

Each test guards a way the penalty could train cleanly and still be wrong:
  * a penalty on a correct rollout, on a dropped answer, on validation, or with beta = 0 (the baseline must
    stay byte-identical);
  * the probe reading a different turn / grader than the reward (a "hit" that is not the graded answer);
  * the penalty leaking into `reward_binary`, the column DAPO must keep filtering on;
  * a shaped arm starting with a continuous filter metric (preflight must refuse it).
"""

from __future__ import annotations

import ast
import sys
import textwrap
from pathlib import Path

import pytest

_RL = Path(__file__).resolve().parents[1] / "rl"
sys.path.insert(0, str(_RL))
sys.path.insert(0, str(_RL.parent / "harness"))

from curriculum import strategy_shaping as shaping  # noqa: E402


# ---- the pure penalty ----------------------------------------------------------------------------
@pytest.mark.parametrize(
    "hit,beta,reward,dropped,want",
    [
        (1.0, 0.5, 0.0, False, -0.5),  # failed AND adopted the wrong digest's answer -> penalised
        (1.0, 0.25, 0.0, False, -0.25),
        (0.0, 0.5, 0.0, False, 0.0),  # failed some other way -> 0 (ranks above copying)
        (1.0, 0.5, 1.0, False, 0.0),  # correct -> never penalised
        (1.0, 0.5, 0.0, True, 0.0),  # answer dropped from the trained window -> no penalty
        (1.0, 0.0, 0.0, False, 0.0),  # beta 0 = the baseline objective
    ],
)
def test_false_reliance_delta(hit, beta, reward, dropped, want):
    assert shaping.false_reliance_delta(hit, beta=beta, outcome_reward=reward, answer_dropped=dropped) == want


def test_ordering_correct_over_other_wrong_over_copied_wrong():
    for beta in (0.25, 0.5):
        r_correct = 1.0 + shaping.false_reliance_delta(0.0, beta=beta, outcome_reward=1.0, answer_dropped=False)
        r_other = 0.0 + shaping.false_reliance_delta(0.0, beta=beta, outcome_reward=0.0, answer_dropped=False)
        r_copy = 0.0 + shaping.false_reliance_delta(1.0, beta=beta, outcome_reward=0.0, answer_dropped=False)
        assert r_correct > r_other > r_copy


# ---- the probe: same turn selection and grader as the reward ------------------------------------
class _State:
    def __init__(self, final: str, gold: str):
        self._rec = {
            "answer": gold,
            "answer_schema": None,
            "answering_turns": [2, 4],
            "root": {
                "messages": [
                    {"role": "system", "content": "s"},
                    {"role": "user", "content": "p"},
                    {"role": "assistant", "content": "### ANSWER\n\\boxed{15}"},
                    {"role": "user", "content": "r"},
                    {"role": "assistant", "content": final},
                ]
            },
        }

    def to_record(self):
        return self._rec


def test_probe_reads_the_final_answering_turn_by_math_equivalence():
    from reward import digest_answer_hit

    # the FINAL turn adopts 42 (the digest's wrong answer); an earlier turn said 15
    assert digest_answer_hit(_State("### RETURN\nso \\boxed{42}", gold="17"), "42") == 1.0
    assert digest_answer_hit(_State("### RETURN\nso \\boxed{42.0}", gold="17"), "42") == 1.0  # math-equivalent
    assert digest_answer_hit(_State("### RETURN\nso \\boxed{15}", gold="17"), "42") == 0.0  # only A2 said 15
    assert digest_answer_hit(_State("### RETURN\nno box", gold="17"), "42") == 0.0
    assert digest_answer_hit(_State("### RETURN\n\\boxed{42}", gold="17"), "") == 0.0  # no wrong digest
    st = _State("### RETURN\n\\boxed{42}", gold="17")
    digest_answer_hit(st, "42")
    assert st.to_record()["answer"] == "17" and "reward" not in st.to_record()  # record untouched


# ---- wiring: the SHIPPED _apply_shaping, exec'd standalone (no verl) ---------------------------------
def _load_apply_shaping():
    src = (_RL / "curriculum/agent_loop.py").read_text()
    for node in ast.parse(src).body:
        if isinstance(node, ast.ClassDef):
            for fn in node.body:
                if isinstance(fn, ast.FunctionDef) and fn.name == "_apply_shaping":
                    ns = {"__name__": "curriculum.agent_loop", "__package__": "curriculum"}
                    exec("from typing import Any, Dict\n" + textwrap.dedent(ast.get_source_segment(src, fn)), ns)
                    return ns["_apply_shaping"]
    raise AssertionError("_apply_shaping not found")


apply_shaping = _load_apply_shaping()


class _Out:
    def __init__(self, reward, hit, dropped=False):
        self.reward_score = None
        self.extra_fields = {
            "reward": reward,
            "answer_dropped": dropped,
            "hit_digest_wrong": hit,
            "digest_wrong_row": 1.0,
        }


class _Loop:
    def __init__(self, fr_beta):
        self._shaping = {"beta": 0.0, "gamma": 0.0, "quality_gate": True, "false_reliance_beta": fr_beta}


def _run(fr_beta, reward, hit, dropped=False, is_val=False):
    out = _Out(reward, hit, dropped)
    apply_shaping(_Loop(fr_beta), out, {"turn_observations": []}, is_val)
    return out


def test_wiring_penalises_a_copied_wrong_answer_and_keeps_the_filter_column_binary():
    o = _run(0.5, 0.0, 1.0)
    assert o.reward_score == -0.5 and o.extra_fields["reward"] == -0.5
    assert o.extra_fields["reward_binary"] == 0.0  # DAPO keeps filtering on correctness
    assert o.extra_fields["digest_false_reliance_delta"] == -0.5


def test_wiring_leaves_everything_else_byte_identical():
    for kw in (
        {"fr_beta": 0.0, "reward": 0.0, "hit": 1.0},  # baseline: beta 0
        {"fr_beta": 0.5, "reward": 0.0, "hit": 0.0},  # failed another way
        {"fr_beta": 0.5, "reward": 1.0, "hit": 0.0},  # correct
        {"fr_beta": 0.5, "reward": 0.0, "hit": 1.0, "dropped": True},
        {"fr_beta": 0.5, "reward": 0.0, "hit": 1.0, "is_val": True},
    ):
        o = _run(**kw)
        assert o.reward_score is None, kw  # reward slot untouched
        assert o.extra_fields["digest_false_reliance_delta"] == 0.0


def test_wiring_tolerates_a_loop_config_without_the_key():
    out = _Out(0.0, 1.0)
    loop = _Loop(0.0)
    del loop._shaping["false_reliance_beta"]  # an older shaping dict
    apply_shaping(loop, out, {"turn_observations": []}, False)
    assert out.reward_score is None


# ---- preflight: a shaped arm must filter on the unshaped binary reward ---------------------------
def test_preflight_enforces_the_binary_filter_for_the_penalty():
    src = (_RL / "curriculum/agent_loop.py").read_text()
    pre = src[src.index("def preflight(") : src.index("class CurriculumDelegationAgentLoop")]
    assert 'sp["false_reliance_beta"]' in pre and "assert_filter_metric_is_binary(config)" in pre
    from types import SimpleNamespace as NS

    bad = NS(algorithm=NS(filter_groups=NS(enable=True, metric="seq_reward")))
    with pytest.raises(ValueError):
        shaping.assert_filter_metric_is_binary(bad)
    shaping.assert_filter_metric_is_binary(NS(algorithm=NS(filter_groups=NS(enable=True, metric="reward_binary"))))
