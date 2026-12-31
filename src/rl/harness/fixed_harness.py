"""FixedHarness: the 3-turn search -> verify -> report delegation plan.

Mirrors the offline harness's (`harness/fixed.py`) generate_rollouts turn plan exactly, but expressed
declaratively as a Step generator so the shared TurnEngine + drivers execute it. The harness owns
only: the three root user prompts (search {problem}, verify/report {subagent_results}) and the plan
order. A dynamic N-turn harness would be the same idiom with a loop over max_steps inspecting
ctx.last_turn.

Turn plan (identical semantics to the offline harness):
  U1 search  -> A1 (answering=False, delegates search tasks)   -> SubagentPhase(search)
  U2 verify  -> A2 (answering=True,  delegates verify tasks)    -> SubagentPhase(verify)
  U3 report  -> A3 (answering=True,  no delegation)
"""

from __future__ import annotations

from typing import Iterator

from .base import Harness, HarnessContext, register_harness
from .plan import RootTurn, Step, SubagentPhase


@register_harness("fixed")
class FixedHarness(Harness):
    def __init__(
        self,
        search_prompt_template: str,
        verification_prompt_template: str,
        report_prompt_template: str,
        max_search_tasks: int = 3,
        max_verify_tasks: int = 3,
        n_first: int = 1,
    ):
        self.search_prompt_template = search_prompt_template
        self.verification_prompt_template = verification_prompt_template
        self.report_prompt_template = report_prompt_template
        self.max_search_tasks = max_search_tasks
        self.max_verify_tasks = max_verify_tasks
        #: Accepted for signature compatibility with every caller/config that passes it; the async
        #: per-sample driver never fans out (verl spawns n AgentLoop instances per problem), so
        #: nothing reads this.
        self.n_first = n_first

    def plan(self, ctx: HarnessContext) -> Iterator[Step]:
        # --- Turn 1: SEARCH (branching turn; not graded; delegates search tasks) ---
        ctx.next_user = self.search_prompt_template.format(problem=ctx.problem)
        yield RootTurn("search", answering=False, delegates=True, max_tasks=self.max_search_tasks)
        yield SubagentPhase("search")  # driver runs A1's tasks, sends reports back
        search_tasks = ctx.last_turn["tasks"]
        search_reports = ctx.last_reports

        # --- Turn 2: VERIFY (graded; synthesises + boxes, then delegates verify tasks) ---
        ctx.next_user = self.verification_prompt_template.format(
            subagent_results=ctx.format_results(search_tasks, search_reports)
        )
        yield RootTurn("verify", answering=True, delegates=True, max_tasks=self.max_verify_tasks)
        yield SubagentPhase("verify")
        verify_tasks = ctx.last_turn["tasks"]
        verify_reports = ctx.last_reports

        # --- Turn 3: REPORT (final graded turn; no delegation) ---
        ctx.next_user = self.report_prompt_template.format(
            subagent_results=ctx.format_results(verify_tasks, verify_reports)
        )
        yield RootTurn("report", answering=True, delegates=False, max_tasks=0)
