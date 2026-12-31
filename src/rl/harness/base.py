"""Harness ABC + registry.

A harness is the ONLY thing a new delegation shape must write: a `plan(ctx)` generator that yields
Steps (plan.RootTurn / plan.SubagentPhase) describing the trajectory, plus the user-prompt text for
each root turn. Everything else — generation, budgeting, subagent execution, the record schema,
GRPO assistant-token masking, reward, and DAPO filtering — is shared and harness-agnostic.

The plan is a GENERATOR driven cooperatively by a driver:
  - `yield RootTurn(...)` after setting ctx.next_user — the driver runs the root turn.
  - `yield SubagentPhase(...)` — the driver solves the last turn's tasks; the reports are sent back
    into the generator via .send(reports) so the harness can build the next user prompt.
This keeps the `### SUBAGENT RESULTS` wiring inside the harness while the driver owns execution
order.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Iterator, List, Optional

from .plan import Step


class HarnessContext:
    """Per-rollout context handed to plan(); the harness reads state and sets the next user prompt.

    Fields:
      problem       : the problem text (gold label lives on the ProblemState, not here).
      state         : the ProblemState (turns accumulate here; read state.turns[-1] for last turn).
      next_user     : the harness SETS this before yielding a RootTurn — the user prompt for it.
      last_reports  : reports from the most recent SubagentPhase (list[str]); set by the driver.
      engine        : the TurnEngine (for format_subagent_results and the budget config).
    """

    def __init__(self, problem: str, state, engine):
        self.problem = problem
        self.state = state
        self.engine = engine
        self.next_user: Optional[str] = None
        self.last_reports: List[str] = []

    @property
    def last_turn(self) -> Optional[Dict[str, Any]]:
        return self.state.turns[-1] if self.state.turns else None

    def format_results(self, tasks: List[str], reports: List[str]) -> str:
        return self.engine.format_subagent_results(tasks, reports)


class Harness(ABC):
    """Base class for delegation harnesses. Subclasses implement plan() only."""

    name: str = ""

    @abstractmethod
    def plan(self, ctx: HarnessContext) -> Iterator[Step]:
        """Yield the turn plan. Set ctx.next_user before each RootTurn; read ctx.last_reports after
        each SubagentPhase (delivered via generator.send)."""
        raise NotImplementedError


HARNESS_REGISTRY: Dict[str, type] = {}


def register_harness(name: str):
    def deco(cls):
        cls.name = name
        HARNESS_REGISTRY[name] = cls
        return cls

    return deco
