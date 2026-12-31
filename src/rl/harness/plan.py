"""Declarative turn-plan steps for delegation harnesses.

A harness describes its trajectory as a sequence of Steps (see base.Harness.plan). The TurnEngine
executes Steps against an LLM backend under the verl async per-sample driver. A NEW harness only
writes a plan() that yields these Steps — it does not touch the engine, drivers, record schema,
masking, reward, or filtering.

Two step kinds cover the fixed harness and generalise to dynamic N-turn harnesses:
  - RootTurn: one root assistant turn on the accumulated root window. The harness supplies the user
    text via `ctx.next_user`; the engine renders, generates and parses. `answering` marks the turn as
    graded (intent, not outcome). `delegates` + `max_tasks` control TASK-line parsing. There is no
    per-step fan-out: the driver always generates one sample, because verl spawns n AgentLoop
    instances per problem.
  - SubagentPhase: solve+report the LAST root turn's delegated tasks as subagents, attaching results
    to that turn; the reports flow back to the harness to build the next turn's user prompt.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Union


@dataclass(frozen=True)
class RootTurn:
    ttype: str  # bookkeeping label ("search"/"verify"/"report"); write-only metadata
    answering: bool  # graded-turn intent (search False; verify/report True)
    delegates: bool  # parse TASK: lines from the output (search/verify True, report False)
    max_tasks: int = 3  # cap on parsed TASK lines when delegates


@dataclass(frozen=True)
class SubagentPhase:
    ttype: str  # label the spawned subagents ("search"/"verify")


Step = Union[RootTurn, SubagentPhase]
