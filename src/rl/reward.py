"""Outcome reward + GRPO group filtering for the delegation harness.

Reward: 1.0 iff the root agent's FINAL report (A3) boxed answer math-verifies against gold, else 0.0.
We reuse harness/evaluation.grade_records verbatim (same grader as offline eval): it grades each
answering turn into reward_list=[A2, A3] and sets reward=reward_list[-1] (A3). The GRPO training
reward is that trajectory scalar: outcome-only on the final answer.

Group filtering (DAPO dynamic sampling — dropping GRPO groups whose rewards are all equal, since an
all-correct or all-wrong group has zero advantage) is done by verl's RayDAPOTrainer via std>0 on the
full batch; nothing here duplicates it.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

# reuse the offline grader (harness/evaluation.py)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "harness"))
from evaluation import grade_records  # noqa: E402


def grade_states(states, timeout_seconds: float = 8.0, max_workers: int = 8) -> List[float]:
    """Grade a list of FixedHarnessProblemState; return the per-trajectory scalar reward (A3).

    Grades in place via evaluation.grade_records on each state's to_record(), writes reward_list
    back onto the state, and returns reward_list[-1] (final-answer correctness) per state.
    """
    records = [st.to_record() for st in states]
    grade_records(records, timeout_seconds=timeout_seconds, max_workers=max_workers)
    rewards = []
    for st, rec in zip(states, records):
        st.reward_list = rec.get("reward_list", [])
        rewards.append(float(rec.get("reward", 0.0)))
    return rewards


def digest_answer_hit(state, wrong_answer: str, answer_schema=None, timeout_seconds: float = 8.0) -> float:
    """1.0 iff the state's FINAL answer is math-equivalent to `wrong_answer` -- the answer a served WRONG
    digest asserts or (masked) leads to -- by the SAME grader and turn selection as the outcome reward
    (`evaluation.grade_records` on the record's answering turns; reward = the last one). An empty
    `wrong_answer`, an ungraded or timed-out probe, and no final answer all read 0.0, never a hit.

    Measurement only: the false-reliance PENALTY is the curriculum loop's
    (`curriculum/agent_loop._apply_shaping`, via `strategy_shaping.false_reliance_delta`).

    Digestion training, inert unless `harness.digest_false_reliance_beta` is set.
    """
    if not wrong_answer:
        return 0.0
    rec = state.to_record()
    probe = {**rec, "answer": str(wrong_answer), "answer_schema": answer_schema}
    grade_records([probe], timeout_seconds=timeout_seconds, max_workers=1)
    return 1.0 if probe.get("reward") == 1.0 else 0.0


def grade_record_rewards(records, timeout_seconds: float = 8.0, max_workers: int = 8) -> List[float]:
    """Grade a list of record dicts in place; return per-record scalar reward (reward_list[-1])."""
    grade_records(records, timeout_seconds=timeout_seconds, max_workers=max_workers)
    return [float(r.get("reward", 0.0)) for r in records]
