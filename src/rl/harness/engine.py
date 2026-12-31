"""TurnEngine: the generation primitives shared by all delegation harnesses.

Lifts the PURE mechanics of the offline harness — chat-template render, per-prompt budget/truncation,
TASK parsing (reused from `harness/fixed.py:parse_tasks`), subagent solve+report, and the per-turn
root/subagent runners — into one class parameterised by an injected async backend
`agenerate(prompt, max_tokens) -> str`, which issues one verl server call per prompt.

The budget/truncation math is identical to the offline harness so offline parity holds. The record
schema and turn state live in `harness/fixed.py:FixedHarnessProblemState` (imported by drivers.py);
this engine never invents a schema.
"""

from __future__ import annotations

import asyncio

# reuse TASK parsing verbatim from the offline harness (single source of truth)
import sys
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "harness"))
from fixed import parse_tasks  # noqa: E402

AsyncGenerate = Callable[[str, int], Awaitable[str]]


class TurnEngine:
    """Executes root/subagent turns against an async LLM backend.

    Config keys read here, all mirroring the offline harness: use_think_tags, root_context_length,
    subagent_context_length, min_new_tokens, eos_reserve, root_gen_cap, subagent_solve_budget. Nothing
    else in `config` is retained -- per-turn task caps in particular are NOT engine config; they live on
    the Harness and arrive per step as `RootTurn.max_tasks`.
    """

    def __init__(
        self,
        tokenizer: Any,
        subagent_solve_prompt_template: str,
        subagent_report_prompt_template: str,
        config: Dict[str, Any],
        agenerate: AsyncGenerate,
    ) -> None:
        self.tokenizer = tokenizer
        self.subagent_solve_prompt_template = subagent_solve_prompt_template
        self.subagent_report_prompt_template = subagent_report_prompt_template
        self._agenerate = agenerate

        self.use_think_tags = config.get("use_think_tags", False)
        self.root_context_length = config.get("root_context_length", 8192)
        self.subagent_context_length = config.get("subagent_context_length", 8192)
        self.min_new_tokens = config.get("min_new_tokens", 16)
        self.eos_reserve = config.get("eos_reserve", 2)
        self.root_gen_cap = config.get("root_gen_cap", 1024)
        self.subagent_solve_budget = config.get("subagent_solve_budget", 7680)

    # ------------------------------------------------------------------ render + budget (pure)
    def render(self, messages: List[Dict[str, str]]) -> str:
        return self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, enable_thinking=self.use_think_tags
        )

    def format_subagent_results(self, tasks: List[str], reports: List[str]) -> str:
        blocks = []
        for i, (task, report) in enumerate(zip(tasks, reports), start=1):
            blocks.append(f"[Subagent {i}]\nTask: {task}\nResult: {report.strip()}")
        return "\n\n".join(blocks)

    def _clamp(self, prompt: str, ceiling: int, max_gen: Optional[int]) -> Tuple[str, int]:
        """Truncate an over-length prompt (keep tail) and compute its max_tokens cap.

        Identical math to the offline harness's _budgeted_generate, per prompt. Returns (prompt, cap).
        """
        max_prompt_len = ceiling - self.min_new_tokens - self.eos_reserve
        ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        if len(ids) > max_prompt_len:
            ids = ids[-max_prompt_len:]  # keep tail: preserves the generation-prompt marker
            prompt = self.tokenizer.decode(ids)
        budget = max(ceiling - len(ids) - self.eos_reserve, self.min_new_tokens)
        if max_gen is not None:
            budget = min(budget, max_gen)
        return prompt, budget

    # ------------------------------------------------------------------ ASYNC primitives (verl)
    async def _async_gen_one(self, prompt: str, ceiling: int, max_gen: Optional[int]) -> str:
        p, cap = self._clamp(prompt, ceiling, max_gen)
        return await self._agenerate(p, cap)

    async def _async_gen(self, prompts: List[str], ceiling: int, max_gen: Optional[int]) -> List[str]:
        return await asyncio.gather(*[self._async_gen_one(p, ceiling, max_gen) for p in prompts])

    # ------------------------------------------------------------------ subagents
    def _subagent_prompts(self, tasks: List[str]) -> Tuple[List[str], List[str]]:
        solve_user = [self.subagent_solve_prompt_template.format(task=t) for t in tasks]
        solve_prompts = [self.render([{"role": "user", "content": u}]) for u in solve_user]
        return solve_user, solve_prompts

    def _subagent_report_prompts(self, solve_user: List[str], solve_out: List[str]) -> List[str]:
        rp = []
        for u, reasoning in zip(solve_user, solve_out):
            rp.append(
                self.render(
                    [
                        {"role": "user", "content": u},
                        {"role": "assistant", "content": reasoning},
                        {"role": "user", "content": self.subagent_report_prompt_template},
                    ]
                )
            )
        return rp

    def _pack_subagents(self, tasks, solve_out, report_out):
        reports, subs = [], []
        for t, reasoning, rep in zip(tasks, solve_out, report_out):
            reports.append(rep)
            subs.append(
                {
                    "task": t,
                    "messages": [
                        {"role": "user", "content": self.subagent_solve_prompt_template.format(task=t)},
                        {"role": "assistant", "content": reasoning},
                        {"role": "user", "content": self.subagent_report_prompt_template},
                        {"role": "assistant", "content": rep},
                    ],
                }
            )
        return reports, subs

    async def arun_subagents(self, tasks: List[str]) -> Tuple[List[str], List[Dict[str, Any]]]:
        if not tasks:
            return [], []
        solve_user, solve_prompts = self._subagent_prompts(tasks)
        solve_out = await self._async_gen(solve_prompts, self.subagent_solve_budget, None)
        report_prompts = self._subagent_report_prompts(solve_user, solve_out)
        report_out = await self._async_gen(report_prompts, self.subagent_context_length, None)
        return self._pack_subagents(tasks, solve_out, report_out)

    # ------------------------------------------------------------------ one root turn (single state)
    def _parse_turn(self, text: str, delegates: bool, max_tasks: int):
        if delegates:
            return parse_tasks(text, max_tasks=max_tasks)
        return [], False

    async def arun_root_turn(
        self, state, user: str, ttype: str, answering: bool, delegates: bool, max_tasks: int
    ) -> None:
        """Async single-state root turn: render accumulated history + user, generate, parse, append."""
        prompt = self.render(state.history_messages() + [{"role": "user", "content": user}])
        text = await self._async_gen_one(prompt, self.root_context_length, self.root_gen_cap)
        tasks, pf = self._parse_turn(text, delegates, max_tasks)
        state.add_turn(ttype, user, text, answering, tasks, pf)
