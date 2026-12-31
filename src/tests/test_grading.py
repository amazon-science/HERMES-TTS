"""The measurement path: a record becomes a reward, and rewards become Avg@k.

Every number the paper reports comes out of `evaluation.grade_records` and `compute_metrics`, over
records built by the harness workers and the inline worker. Two properties are pinned:

  * accuracy is the FINAL answering turn, not the mean of the answering turns;
  * harness and inline records share one schema, so one grader serves both.
"""

from __future__ import annotations

import dataclasses

import pytest

import library
from evaluation import answering_turn_texts, compute_metrics, extract_boxed, grade_records
from runner import MetaHarnessRolloutGenerator
from scripted_model import ScriptedModel

INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."


def inline_record(problem_id, problem, gold, answer):
    """The shape `harness/single_shot.py` writes: a one-turn conversation, no subagents.

    Field names are `fixed.to_record`'s -- notably the gold is `answer`, and `answering_turns`
    indexes the assistant messages the grader scores.
    """
    return {
        "problem_id": problem_id,
        "problem": problem,
        "answer": gold,
        "rollout_id": 0,
        "root": {
            "messages": [
                {"role": "user", "content": f"{problem}\n\n{INSTRUCTION}"},
                {"role": "assistant", "content": f"Working it through, \\boxed{{{answer}}}."},
            ]
        },
        "subagents": [],
        "answering_turns": [1],
        "reward_list": [],
        "parse_failed": False,
    }


def test_extract_boxed_takes_the_last_box():
    """A root turn restates candidates before committing, so the final box is the answer."""
    assert extract_boxed("first \\boxed{7} then \\boxed{42}") == "42"
    assert extract_boxed("no box here") is None


def test_inline_record_grades_through_the_same_path():
    """Tab. 3's Inline column. One grader for both arms, or the columns are not comparable."""
    records = [
        inline_record("t:1", "What is 6 times 7?", "42", "42"),
        inline_record("t:2", "What is 6 times 8?", "48", "47"),
    ]
    grade_records(records)
    assert [r["reward"] for r in records] == [1.0, 0.0]
    assert answering_turn_texts(records[0]) == ["Working it through, \\boxed{42}."]


def test_accuracy_is_the_final_answering_turn(problems, base_config, tokenizer):
    """A 3-step episode boxes an answer at step 2 AND step 3; the reward is step 3's.

    Averaging `reward_list` instead of taking its last element would also score the provisional answers.
    """
    spec = dataclasses.replace(library.SPECS["l1_3step"], declare_strategy=False)
    gen = MetaHarnessRolloutGenerator(spec, ScriptedModel(answer="42"), tokenizer, base_config)
    records = [st.to_record() for st in gen.generate_rollouts(problems)]
    grade_records(records)

    for rec in records:
        assert len(rec["reward_list"]) == 2, f"expected [A2, A3] answering turns, got {rec['reward_list']}"
        assert rec["reward"] == rec["reward_list"][-1]


def test_avg_at_k_is_the_mean_over_rollouts(problems, base_config, tokenizer):
    """Avg@k pools rollouts per problem, then problems. Half-right model -> 0.5."""
    spec = dataclasses.replace(library.SPECS["l1_3step"], declare_strategy=False)
    right = MetaHarnessRolloutGenerator(spec, ScriptedModel(answer="42"), tokenizer, base_config)
    wrong = MetaHarnessRolloutGenerator(spec, ScriptedModel(answer="41"), tokenizer, base_config)
    records = [st.to_record() for st in right.generate_rollouts(problems)]
    records += [st.to_record() for st in wrong.generate_rollouts(problems)]
    for i, rec in enumerate(records):  # distinct rollout ids so nothing is deduped downstream
        rec["rollout_id"] = i
    grade_records(records)

    overall, _per_problem = compute_metrics(records)
    assert overall["avg@k"] == pytest.approx(0.5), f"expected 0.5, got {overall['avg@k']}"


def test_grader_accepts_equivalent_spellings():
    """Math-Verify is the grader, so 042 and 42 are the same integer answer (AIME golds are padded)."""
    records = [inline_record("t:1", "What is 6 times 7?", "042", "42")]
    grade_records(records)
    assert records[0]["reward"] == 1.0, "a zero-padded gold must not read as a wrong answer"
