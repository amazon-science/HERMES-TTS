"""Drivers execute a Harness.plan against a TurnEngine.

run_one_async : verl per-sample driver. One rollout (n=1) for one problem, awaiting the engine's
                async primitives. verl spawns N AgentLoop instances per problem (one per rollout),
                so the driver itself does NOT fan out — n_first is 1 here.

The offline generation path is NOT driven from here: it stays frozen on
`harness/fixed.py:generate_rollouts`.

It interprets the plan generator as: yield RootTurn -> run it; yield SubagentPhase -> solve the last
turn's tasks and .send(reports) back so the harness builds the next user prompt.
"""

from __future__ import annotations

import sys
from pathlib import Path

from .base import Harness, HarnessContext
from .plan import RootTurn, SubagentPhase

# ProblemState is the shared record/state (single source of truth) from the offline harness
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "harness"))
from fixed import FixedHarnessProblemState as ProblemState  # noqa: E402


async def run_one_async(
    harness: Harness,
    problem: str,
    problem_id: str,
    label: str,
    engine,
    system_prompt: str = "",
    rollout_id: int = 0,
    model_tag: str = "",
    answer_schema: str | None = None,
    record_metadata: dict | None = None,
) -> ProblemState:
    """Run ONE rollout of `harness` for one problem against a TurnEngine.

    Returns the completed ProblemState (turns accumulated; ungraded — the caller grades the last turn).
    """
    state = ProblemState(
        problem,
        str(problem_id),
        rollout_id,
        label,
        system_prompt=system_prompt,
        model_tag=model_tag,
        answer_schema=answer_schema,
        record_metadata=record_metadata,
    )
    ctx = HarnessContext(problem, state, engine)
    gen = harness.plan(ctx)

    step = next(gen)  # advance to the first yield
    while True:
        try:
            if isinstance(step, RootTurn):
                await engine.arun_root_turn(
                    state, ctx.next_user, step.ttype, step.answering, step.delegates, step.max_tasks
                )
                step = gen.send(None)
            elif isinstance(step, SubagentPhase):
                tasks = state.turns[-1]["tasks"]
                reports, subs = await engine.arun_subagents(tasks)
                for sub in subs:
                    sub["type"] = step.ttype
                    state.turns[-1]["subagents"].append(sub)
                ctx.last_reports = reports
                step = gen.send(reports)
            else:
                raise TypeError(f"unknown Step: {type(step)}")
        except StopIteration:
            break
    return state
