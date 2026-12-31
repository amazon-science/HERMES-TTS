"""Deterministic spec -> prompts compiler.

`compile_spec(spec)` is a PURE function: no RNG, no I/O, no clock. The same spec always
yields byte-identical prompt templates (unit-tested), so a behavior_id fully identifies the
harness a record was generated with (spec_id does not: it omits two prompt-affecting fields).

Prompt text follows the fixed harness (src/harness/prompts/*.txt) wherever the meaning is the same.

Compiled shape
--------------
Every library spec is scheduled and compiles to one template per turn; the runner formats turn i's
template with that rollout's runtime values ({problem}, {subagent_results}, {previous_attempts}).
The dynamic path (schedule=None) compiles four templates instead — `first`, `after_results`,
`nudge`, `forced_return` — and the runner picks per rollout per turn. No library spec is dynamic.

Subagents: at every level, a depth-1 leaf gets the same two-turn solve -> report shape, byte-
identical to src/harness/fixed.py's subagent prompts. The solve turn only solves (no `### RETURN`
self-terminate) and the forced report turn always follows. At depth>=2 a subagent instead runs a
NESTED EPISODE of the same harness one level down (`derive_subspec`), recursing until depth 1.
Depth changes no prompt text.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple

import adapters as adapters_mod
import strategies as strategies_mod
from spec import HarnessSpec, TurnSpec

RETURN_MARKER = "### RETURN"

# --------------------------------------------------------------------------- helpers


def _fanout_phrase(fanout: Tuple[int, int]) -> str:
    lo, hi = fanout
    return str(lo) if lo == hi else f"{lo}–{hi}"  # en-dash, as in the fixed prompts


def _turn_budget_phrase(max_turns: int) -> str:
    return "at most 1 turn in total" if max_turns == 1 else f"at most {max_turns} turns in total"


def _instruction(sid: str, ad) -> str:
    """A strategy's instruction line with the adapter's task words substituted."""
    return strategies_mod.get(sid)["instruction"].format(**ad.fields())


def _strategy_phases(sid: str) -> set:
    """Phase set for a strategy id, from its `category` field (search|verify)."""
    return {"verify"} if strategies_mod.get(sid).get("category") == "verify" else {"search"}


def _turn_phase(turn: TurnSpec) -> str:
    """Bookkeeping phase label for a scheduled turn (write-only metadata, mirrors fixed.py).

    "search"/"verify" when the offered strategies are all of one phase (L3 single strategy, L2
    scoped menu); "open" when the menu spans both phases (L1 full menu), because the harness does
    not constrain the turn to a phase -- the model picks any strategy. "report" for the return."""
    if turn.action == "return":
        return "report"
    if turn.strategy:
        phases = {p for sid in turn.strategy for p in _strategy_phases(sid)}
        if phases == {"verify"}:
            return "verify"
        if phases == {"search"}:
            return "search"
        if "search" in phases and "verify" in phases:
            return "open"  # L1 full menu: unconstrained phase
    return "verify" if turn.answering else "search"


# --------------------------------------------------------------------------- compiled objects


@dataclass(frozen=True)
class CompiledTurn:
    label: str  # bookkeeping ("search"/"verify"/"report"/"dyn")
    kind: str  # "first" (formats {problem}) | "continue" (formats {subagent_results})
    action: str  # "delegate" | "return" | "free"
    answering: bool
    max_tasks: int
    template: str


@dataclass(frozen=True)
class CompiledHarness:
    spec: HarnessSpec
    spec_id: str
    system_prompt: str
    scheduled_turns: Optional[Tuple[CompiledTurn, ...]]  # None => dynamic
    dyn_templates: Dict[str, str] = field(default_factory=dict)  # first/after_results/nudge/forced_return
    subagent_solve_template: str = ""
    subagent_report_prompt: str = ""
    subagent_parses_return: bool = False  # always False: every subagent takes the forced report turn

    def all_prompt_texts(self) -> Dict[str, str]:
        """Every compiled template keyed by a stable name (for tests / request logging)."""
        out = {
            "system": self.system_prompt,
            "subagent_solve": self.subagent_solve_template,
            "subagent_report": self.subagent_report_prompt,
        }
        if self.scheduled_turns is not None:
            for i, t in enumerate(self.scheduled_turns):
                out[f"turn{i + 1}_{t.label}"] = t.template
        for k, v in self.dyn_templates.items():
            out[f"dyn_{k}"] = v
        return out


# --------------------------------------------------------------------------- system prompts


def _is_single_shot(spec: HarnessSpec) -> bool:
    """depth-0 one-turn return schedule = the inline-reasoning anchor.

    Compiles to the exact single_shot.py baseline (no system prompt; the Qwen model-card
    user instruction) so its numbers are directly comparable to existing runs. A chainable
    depth-0 window (rolling_cache + digest, i.e. a Reasoning-Cache link) is NOT single-shot:
    it resumes from a prior digest and needs a real solver system prompt, so it takes the
    depth-0 solver path below.
    """
    return (
        spec.depth == 0
        and spec.schedule is not None
        and len(spec.schedule) == 1
        and spec.schedule[0].action == "return"
        and spec.start_context.kind != "rolling_cache"
    )


def _category_summary(spec: HarnessSpec) -> dict:
    """The two family summaries for the system prompt, matched to the menu the spec actually offers."""
    if getattr(spec, "declare_strategy", True):
        return strategies_mod.CATEGORY_SUMMARY
    return strategies_mod.CATEGORY_SUMMARY_NO_DECLARE


def _shared_menu_system_prompt(spec: HarnessSpec) -> str:
    """One system prompt shared across L1/L2/L3 (spec.shared_menu_prompt=True).

    Meta-agent intro + the two actions (delegate/return) + a COMPACT high-level summary of the two
    delegation strategy families (search, verify). It does NOT enumerate every strategy or repeat
    "Ask N subagents to ..." per line; the specific strategies available on a step are listed on
    that step's prompt. Shared verbatim across L1/L2/L3, so only the per-step prompt varies."""
    ad = adapters_mod.get(spec.answer_adapter)
    fan = _fanout_phrase(spec.fanout)
    lines = [
        f"You are a meta-agent for solving {ad.role_noun}. You solve by DELEGATING to subagents, "
        "not by deriving solutions inline. You proceed in steps and have two actions:",
        "",
        f'1. Delegate: write one or more lines of the form "TASK: <self-contained task>" '
        f"({fan} per step). Each task is executed by a subagent that sees ONLY that task text "
        "and replies with a short report; subagents cannot see the problem, your conversation, "
        "or each other, so every task must contain everything needed to execute it. The reports "
        "arrive in your next step.",
        f'2. Return: when you are done, write "{RETURN_MARKER}" on its own line, followed by '
        f"your final answer. {ad.answer_format_line} This ends the episode.",
        "",
        "You may compare, select, or briefly combine conclusions explicitly stated by subagents, "
        "but do not derive new solutions yourself. Use subagent results critically; agreement "
        "alone does not establish correctness.",
        ad.provisional_mandate + " Exception: do not guess before delegating. On the first "
        "step you have no subagent results, so delegate without stating an answer; only from "
        "the step after results arrive should you end each step with your current best answer.",
        "",
        "Delegation serves two purposes. "
        + _category_summary(spec)["search"]
        + " "
        + _category_summary(spec)["verify"]
        + " Each step's instruction tells you which specific strategies are available.",
    ]
    return "\n".join(lines)


def _system_prompt(spec: HarnessSpec) -> str:
    ad = adapters_mod.get(spec.answer_adapter)
    fan = _fanout_phrase(spec.fanout)

    if _is_single_shot(spec):
        return ""

    # The shared menu prompt applies only when the harness can delegate. A depth-0
    # window (Reasoning-Cache link) is a solo solver, so it falls through to the depth-0 solver
    # policy below.
    if spec.shared_menu_prompt and spec.depth >= 1:
        return _shared_menu_system_prompt(spec)

    if spec.depth == 0 and spec.schedule is not None:
        # scheduled but no delegation: plain solver policy (the L3 meta-agent prompt
        # mandates delegation, which a depth-0 spec cannot honor)
        return f"You are solving {ad.role_noun}. Reason step by step. {ad.provisional_mandate}"

    # ---- fallback: mechanics-first prompt for specs without shared_menu_prompt (no library spec) ----
    lines = [
        f"You are a meta-agent for solving {ad.role_noun}. You proceed in turns and have two actions:",
        "",
        f'1. Delegate: write one or more lines of the form "TASK: <self-contained task>" '
        f"({fan} per turn). Each task is executed by a subagent that sees ONLY that task "
        "text and replies with a short report; subagents cannot see the problem statement, "
        "your conversation, or each other, so every task must contain everything needed to "
        "execute it. The reports arrive in your next turn.",
        f'2. Return: when you are done, write "{RETURN_MARKER}" on its own line, followed '
        f"by your final answer. {ad.answer_format_line} This ends the episode.",
        "",
        "You may also reason inline in any turn.",
        f"{ad.provisional_mandate} End every turn with it.",
        # Mechanics, not steering: state that boxing is not returning and that RETURN wins over
        # TASK lines in the same turn.
        f'A provisional answer does not end the episode; only "{RETURN_MARKER}" does. '
        f'If a turn contains "{RETURN_MARKER}", the episode ends and any TASK lines in '
        "that turn are ignored.",
        "",
        f"Budget: {_turn_budget_phrase(spec.max_turns)}.",
    ]
    if spec.min_turns_before_return > 1:
        lines.append(f"Do not return before turn {spec.min_turns_before_return}.")
    if spec.level == "L1" and spec.strategy_menu:
        lines += ["", "Ways you might use subagents (your choice, combine freely):"]
        for sid in spec.strategy_menu:
            lines.append(f"- {_instruction(sid, ad)}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- scheduled turn templates


# Strategies dropped from the offered menu when declare_strategy=False. Each is the sole
# single-instance option in its category and overlaps a multi-task neighbour, so removing them leaves
# a stable menu -- 3 search, 3 verification, 6 on an L1 turn -- and removes the two label boundaries
# the classifier ensemble was least able to separate (`altapp` kept only 19.3% of its declarations).
_NO_DECLARE_EXCLUDED = frozenset({"search_alternative_approach", "search_counterexample"})

_TASK_CONTRACT = {
    "search": (
        "Each task must be independently executable and fully self-contained. Include "
        "the complete problem or all relevant context, values, assumptions, and "
        "requested output."
    ),
    "verify": (
        "Each task must be independently executable and fully self-contained. Include "
        "the relevant problem context, values, assumptions, candidate answer, and exact "
        "claim to solve or verify."
    ),
    # "open" (L1 full menu): the task may be a solve or a verify, so the contract spans both.
    "open": (
        "Each task must be independently executable and fully self-contained. Include the "
        "complete problem or all relevant context, values, assumptions, and -- when the task "
        "checks a candidate answer -- that answer and the exact claim to verify."
    ),
}

_OUTPUT_TASKS_SKELETON = (
    '### TASKS\n\nWrite one task per line. Begin each line with "TASK:".\n\nTASK: <self-contained task>'
)


def _first_context_block(spec: HarnessSpec) -> str:
    """### PROBLEM (+ optional prior-work block) — the episode-opening context."""
    block = "### PROBLEM\n{problem}"
    if spec.start_context.kind == "prior_attempts":
        block += "\n\n### PREVIOUS ATTEMPTS\n{previous_attempts}"
    elif spec.start_context.kind == "rolling_cache":
        block += (
            "\n\n### PRIOR WORK SUMMARY\n{previous_attempts}\n\n"
            "If a summary of prior work is shown above, you may build on it, verify it, "
            "or start fresh; otherwise start from the problem."
        )
    return block


def _shared_menu_turn_template(spec: HarnessSpec, turn: TurnSpec, index: int) -> str:
    """Per-step template. The system prompt carries the two actions and the two strategy-family
    summaries; this step template only (a) supplies the step's context, (b) NARROWS the strategy
    choice, and (c) gives the output skeleton. Narrowing width = the level:
      L3: turn.strategy has exactly one id -> "Use this delegation strategy: <instruction>"
      L2: turn.strategy is a category menu  -> "Choose ONE search|verification strategy" + ### STRATEGIES
      L1: turn.strategy is the full menu    -> the same list, scoped "search or verification"
    declare_strategy=False drops the choose-one instruction and the STRATEGY: line.
    Return turns are identical across levels; their output skeleton opens with ### RETURN."""
    ad = adapters_mod.get(spec.answer_adapter)
    fan = _fanout_phrase(turn.fanout or spec.fanout)
    ctx = _first_context_block(spec) if index == 0 else "### SUBAGENT RESULTS\n{subagent_results}"
    instr: List[str] = []
    out: List[str] = []

    if turn.action == "return":
        if index > 0:
            instr.append(
                "Update the current best answer using the conversation and subagent "
                "results. Compare, select, or briefly combine findings stated by "
                "subagents."
            )
            if turn.synthesis_license:
                instr.append(
                    "You may perform the simple calculations needed to combine the "
                    "subagent results into the final answer."
                )
        if spec.depth >= 1:  # a depth-0 solo solver (RC) was never told it could delegate
            instr.append("Do not delegate additional tasks.")
        instr.append(
            f'Begin your reply with "{RETURN_MARKER}" on its own line '
            f"(write the marker literally, even when you are confident), then at most "
            f"two concise lines and your final answer. {ad.answer_format_line}"
        )
        out += [RETURN_MARKER, "", "<at most two concise lines>", "", ad.answer_placeholder]
        parts = [ctx, "", "### INSTRUCTIONS"] + instr + ["", "### OUTPUT", ""] + out
        return "\n".join(parts) + "\n"

    # delegating step
    if index == 0:
        instr.append(
            "Delegate the work for this step; do not solve it inline. You have no "
            f"subagent results yet, so do not state a {ad.answer_noun} on this step."
        )
    else:
        if turn.answering:
            instr.append(ad.provisional_mandate)
        instr.append("Use at most two concise lines to justify the current answer.")
    # Strategy narrowing. This step's strategies are listed on the step itself, not referred back to
    # the system prompt: one prescribed inline at L3, a choose-one bullet menu at L1/L2. Instruction
    # order mirrors the ### OUTPUT skeleton below so the two never disagree.
    instr.append("Write one concise first-person sentence explaining why the selected tasks are useful.")
    ids = list(turn.strategy or ())
    declare = getattr(spec, "declare_strategy", True)
    if not declare:
        # Drop the two strategies that overlap others, so every turn shows a stable set: 3 search
        # options on an L2 search turn, 3 verification options on an L2 verify turn, 6 on an L1 turn.
        ids = [s for s in ids if s not in _NO_DECLARE_EXCLUDED]
    strat_block: List[str] = []
    if len(ids) == 1:
        if declare:
            instr.append(
                f'Use this delegation strategy: {_instruction(ids[0], ad)} State it on a line "STRATEGY: {ids[0]}".'
            )
        else:
            instr.append(f"Use this delegation strategy: {_instruction(ids[0], ad)}")
        strat_ref = "the strategy above"
    elif len(ids) > 1:
        cats = {strategies_mod.category_of(s) for s in ids}
        scope = "search" if cats == {"search"} else "verification" if cats == {"verify"} else "search or verification"
        if declare:
            instr.append(f'Choose ONE {scope} strategy from the list below and state it on a line "STRATEGY: <name>".')
        # Without declaration there is no choose-one instruction at all: the agent may combine
        # strategies, the canonical id prefix is dropped (the menu text is self-describing), and the
        # bullets are joined with "; or" so the list reads as a disjunction.
        # The "Ask <fan> subagents to:" lead is shared by all bullets and takes its count from the
        # same `fan` phrase as the "Generate <fan> tasks" line, so the two can never disagree.
        if declare:
            bullets = [f"- {sid}: {strategies_mod.get(sid)['menu']}" for sid in ids]
        else:
            bullets = []
            for i, sid in enumerate(ids):
                tail = "." if i == len(ids) - 1 else "; or"
                bullets.append(f"- {strategies_mod.get(sid)['menu']}{tail}")
        strat_block = ["", "### STRATEGIES", f"Ask {fan} subagents to:"] + bullets
        strat_ref = "your chosen strategy"
    else:
        strat_ref = "your chosen strategy"
    task_contract = _TASK_CONTRACT[_turn_phase(turn)]
    if turn.answering:
        task_contract += " State candidate answers inside tasks in plain text; never use \\boxed{} inside a task."
    if declare or not strat_block:
        instr.append(f"Generate {fan} tasks, based on {strat_ref}. {task_contract}")
    else:
        # No declaration and a menu is shown: the agent may use one or more of the listed strategies,
        # so the task line points at the block instead of a single "chosen strategy".
        instr.append(f"Generate {fan} tasks using one or more strategies from ### STRATEGIES. {task_contract}")

    if turn.answering:
        out += [
            "### ANSWER",
            "",
            "<at most two concise lines>",
            "",
            ad.answer_placeholder.replace("<final answer>", "<current best answer>"),
            "",
            "<one concise first-person sentence>",
            "",
        ]
    else:
        out += ["<one concise first-person sentence>", ""]
    if ids and declare:
        out += ["STRATEGY: <name from the list>" if len(ids) > 1 else f"STRATEGY: {ids[0]}", ""]
    out.append(_OUTPUT_TASKS_SKELETON)

    parts = [ctx, "", "### INSTRUCTIONS"] + instr + strat_block + ["", "### OUTPUT", ""] + out
    return "\n".join(parts) + "\n"


# --------------------------------------------------------------------------- dynamic templates


def _dyn_templates(spec: HarnessSpec) -> Dict[str, str]:
    ad = adapters_mod.get(spec.answer_adapter)
    # Per-turn boxing reminder on every mid-episode user message: a mandate stated only in the
    # system prompt stops binding as context accumulates.
    remind = (
        "Update your current best answer and end this turn with it in \\boxed{}."
        if spec.answer_adapter == "math_boxed"
        else ad.provisional_mandate
    )
    if spec.depth == 0:
        nudge = f'Continue. When you are done, finish with "{RETURN_MARKER}" and your final answer.\n'
        forced = (
            f"You have reached the turn limit.\n"
            f'Write "{RETURN_MARKER}" followed by your final answer. '
            f"{ad.answer_format_line}\n"
        )
    else:
        nudge = (
            f'Continue. Either delegate with "TASK: ..." lines or finish with '
            f'"{RETURN_MARKER}" and your final answer. {remind}\n'
        )
        forced = (
            f"You have reached the turn limit. Do not delegate additional tasks.\n"
            f'Write "{RETURN_MARKER}" followed by your final answer. '
            f"{ad.answer_format_line}\n"
        )
    return {
        "first": _first_context_block(spec) + "\n",
        "after_results": f"### SUBAGENT RESULTS\n{{subagent_results}}\n\n{remind}\n",
        "nudge": nudge,
        "forced_return": forced,
    }


# --------------------------------------------------------------------------- digest templates

# The digester is a PRIVILEGED post-episode pass (fresh context, sees the full transcript,
# gen_cap 2048 > root_gen_cap): the stitching primitive. Two hard constraints are load-bearing
# (from RC): retain prior-digest info (recursive, anti-forgetting) and add NO new reasoning.
DIGEST_TEMPLATES: Dict[str, Dict[str, str]] = {
    "digest_v1": {
        "system": (
            "You summarize problem-solving work so that a fresh solver can continue from your "
            "summary alone. Write at most two paragraphs, in the first person, as the solver.\n"
            "Cover: (1) the approaches attempted and their status (completed, incomplete and "
            "where they stopped, or failed and why); (2) key intermediate results with their "
            "verification status (derived equations, lemmas, computed quantities, checks that "
            "passed or failed); (3) the current best answer, confidence, and what remains to "
            "be verified.\n"
            "Hard constraints: retain any important information contained in the existing "
            "summary; summarize only — do not add new reasoning or new derivations. These "
            "constraints take priority over length: if retaining prior information needs "
            "more space, exceed two paragraphs rather than drop information, but compress "
            "aggressively (merge duplicate findings)."
        ),
        "user": (
            "### PROBLEM\n{problem}\n\n"
            "### PREVIOUS SUMMARY\n{previous_digest}\n\n"
            "### EPISODE TRANSCRIPT\n{transcript}\n\n"
            "Write the updated summary now."
        ),
    },
}


# --------------------------------------------------------------------------- subagent prompts


def _subagent_solve_template(spec: HarnessSpec) -> str:
    # Uniform across ALL levels (L1/L2/L3): the subagent solve turn only solves; it never
    # self-terminates with a return marker. Every subagent then takes the forced report turn
    # (_SUBAGENT_REPORT_PROMPT), giving the same two-step solve -> report structure everywhere
    # (two user messages: solve, report). subagent_parses_return is False for all levels to match.
    return (
        "### TASK\n{task}\n\n### INSTRUCTIONS\n"
        "Solve the task carefully, reasoning step by step. Use the information provided in "
        "the task. If essential information is missing, state what is missing instead of "
        "guessing. Check the result before reporting it.\n"
    )


_SUBAGENT_REPORT_PROMPT = (
    "Report the result of the task you just solved. Keep the report self-contained and "
    "concise. Include only the decisive findings, not the full derivation.\n"
    "\n"
    "### OUTPUT\n"
    "\n"
    "### RESULT\n"
    "Scope: <briefly identify what was solved or checked, including essential context>\n"
    "\n"
    "Finding: <one or two concise sentences with the conclusion and decisive justification>\n"
    "\n"
    "Answer: {answer_placeholder}\n"
)


# --------------------------------------------------------------------------- public API


def compile_spec(spec: HarnessSpec) -> CompiledHarness:
    """Pure spec -> prompts compilation (see module docstring)."""
    if spec.strategy_menu:
        strategies_mod.validate_ids(spec.strategy_menu)
    if spec.schedule:
        for t in spec.schedule:
            if t.strategy:
                strategies_mod.validate_ids(t.strategy)

    ad = adapters_mod.get(spec.answer_adapter)
    scheduled = None
    dyn: Dict[str, str] = {}
    if spec.schedule is not None:
        scheduled = tuple(
            CompiledTurn(
                label=_turn_phase(t),
                kind="first" if i == 0 else "continue",
                action=t.action,
                answering=t.answering,
                max_tasks=(t.fanout or spec.fanout)[1] if t.action == "delegate" else 0,
                template=_shared_menu_turn_template(spec, t, i),
            )
            for i, t in enumerate(spec.schedule)
        )
    else:
        dyn = _dyn_templates(spec)

    return CompiledHarness(
        spec=spec,
        spec_id=spec.spec_id(),
        system_prompt=_system_prompt(spec),
        scheduled_turns=scheduled,
        dyn_templates=dyn,
        subagent_solve_template=_subagent_solve_template(spec),
        subagent_report_prompt=_SUBAGENT_REPORT_PROMPT.replace(
            "{answer_placeholder}", ad.answer_placeholder.replace("<final answer>", "<answer>")
        ),
        subagent_parses_return=False,  # uniform: every subagent takes the forced report turn
    )


def derive_subspec(spec: HarnessSpec) -> HarnessSpec:
    """Sub-spec a depth>=2 subagent runs: THE SAME HARNESS, one level of delegation less.

    Inherits every prompt-affecting field and changes only:

      depth               -1, so the recursion bottoms out at the depth-1 solve -> report leaves.
      root_context_length the nested episode IS a subagent, so it runs in the subagent window.
      digest              disabled: only the root's windows are bridged by digests.

    The nested agent therefore compiles BYTE-IDENTICAL prompts to its parent (asserted by
    tests/test_depth_scaling.py) -- depth moves where the recursion stops, not one byte of any prompt.

    `start_context` is inherited rather than cleared on purpose: a nested agent with no prior work
    renders runner.NO_PRIOR_WORK, the exact string every collected trajectory and RL rollout has
    shown a model in that slot. Clearing it would open the episode on text no checkpoint has seen.
    """
    assert spec.depth >= 2
    return replace(
        spec,
        name=f"{spec.name}__d{spec.depth - 1}",
        depth=spec.depth - 1,
        root_context_length=spec.subagent_context_length,
        digest=replace(spec.digest, enabled=False),
        notes=f"auto-derived depth-{spec.depth - 1} sub-spec of {spec.name}",
    )
