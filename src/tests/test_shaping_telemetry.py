"""Every rollout must publish the SAME telemetry columns, whatever happened to it.

Each key `shaping_delta` returns becomes a column in that rollout's `non_tensor_batch`, and verl
concatenates a batch with `list_of_dict_to_dict_of_list`: it takes the key set from the FIRST rollout
and asserts every later rollout's keys are already in it. A key only some rollouts carry therefore
kills the optimizer step with a bare `AssertionError` -- intermittently, because it depends on which
rollout happens to be first.

A key set only on the quality-gate-passed path, i.e. only for CORRECT rollouts, crashes any batch whose
first rollout is wrong and a later one right, and GRPO batches mix correct and incorrect rollouts by
construction.
"""

from __future__ import annotations

import strategy_shaping as shaping

#: One delegating turn with two distinct tasks -- enough for every metric to be computable.
OBSERVATIONS = [
    {
        "tasks": ["Solve the whole problem independently.", "Solve it again using a different method."],
        "declared": None,
        "menu": [],
    }
]


def keys_for(*, answer_dropped: bool, outcome_reward: float) -> set:
    """Telemetry columns for one exit path. beta/gamma/quality_gate are fixed at the shipped values."""
    _delta, telemetry = shaping.shaping_delta(
        OBSERVATIONS,
        beta=0.0,
        gamma=0.0,
        answer_dropped=answer_dropped,
        outcome_reward=outcome_reward,
        quality_gate=True,
    )
    return set(telemetry)


def test_declared_columns_are_exactly_the_emitted_columns():
    """`TELEMETRY_COLUMNS` is the single declaration three modules agree on, so it has to be true.

    prefilter_metrics splices it in to decide what reaches wandb. If it drifts from what
    `shaping_delta` actually returns, a metric is either computed and discarded (the declaration is
    missing a key) or named and never populated (the declaration has one too many).
    """
    emitted = keys_for(answer_dropped=False, outcome_reward=1.0)
    declared = set(shaping.TELEMETRY_COLUMNS)
    assert declared == emitted, (
        f"declared but never emitted: {sorted(declared - emitted)}\n"
        f"emitted but not declared: {sorted(emitted - declared)}"
    )
    assert len(shaping.TELEMETRY_COLUMNS) == len(declared), "TELEMETRY_COLUMNS has a duplicate"


def test_every_exit_path_publishes_the_same_columns():
    """The three exits -- answer dropped, gate failed, gate passed -- must agree on their key set."""
    dropped = keys_for(answer_dropped=True, outcome_reward=0.0)
    gate_failed = keys_for(answer_dropped=False, outcome_reward=0.0)
    gate_passed = keys_for(answer_dropped=False, outcome_reward=1.0)

    assert dropped == gate_failed == gate_passed, (
        "telemetry columns differ by exit path, so a batch mixing them will crash DataProto.concat:\n"
        f"  only when answer dropped : {sorted(dropped - gate_passed)}\n"
        f"  only when gate failed    : {sorted(gate_failed - gate_passed)}\n"
        f"  only when gate passed    : {sorted(gate_passed - gate_failed)}"
    )


def test_the_three_outcome_columns_are_always_present():
    """Named explicitly, because these are the columns at risk of being set on only some paths."""
    for outcome, dropped in ((0.0, False), (1.0, False), (0.0, True), (1.0, True)):
        cols = keys_for(answer_dropped=dropped, outcome_reward=outcome)
        for key in ("shaping_gate_passed", "shaping_dup_gated", "shaping_delta"):
            assert key in cols, f"{key} missing at outcome_reward={outcome} answer_dropped={dropped}"


def test_a_mixed_batch_concatenates():
    """The real failure, reproduced at the level verl operates on: one wrong rollout then one right."""
    wrong = shaping.shaping_delta(
        OBSERVATIONS, beta=0.0, gamma=0.0, answer_dropped=False, outcome_reward=0.0, quality_gate=True
    )[1]
    right = shaping.shaping_delta(
        OBSERVATIONS, beta=0.0, gamma=0.0, answer_dropped=False, outcome_reward=1.0, quality_gate=True
    )[1]

    # verl's list_of_dict_to_dict_of_list, wrong rollout first: keys come from the first.
    columns = {k: [] for k in wrong}
    for rollout in (wrong, right):
        for key, value in rollout.items():
            assert key in columns, f"rollout published {key!r}, which the first rollout did not"
            columns[key].append(value)
    assert all(len(v) == 2 for v in columns.values())
