"""Fixed 3-turn delegation harness — engine-agnostic, shared by inference and RL.

The root runs a fixed 3-turn conversation that teaches three sub-skills under explicit
instruction: delegate good SEARCH tasks, synthesise+box an answer then delegate good VERIFY tasks,
refine+box a final answer. The ROOT conversation ACCUMULATES in one window, and the ROOT itself
writes the boxed answer on every answering turn — subagents only search/verify, and never box.

  system                                 (system_prompt.txt, invariant policy)
  U1 search       root_search_prompt      -> ### PROBLEM {problem}; delegate search
  A1              root emits TASK: lines (no answer)                   -> SEARCH subagents
  U2 verify       root_verification_prompt-> ### SUBAGENT RESULTS {subagent_results}; synthesise
                                             + \\boxed{}; then delegate verify
  A2 (GRADED)     brief reasoning + \\boxed{answer} + TASK: lines      -> VERIFY subagents
  U3 report       root_report_prompt      -> ### SUBAGENT RESULTS {subagent_results}; refine
                                             + \\boxed{}; stop
  A3 (GRADED)     brief reasoning + \\boxed{final answer}, no tasks

A2 and A3 are both answering turns, graded into `reward_list` in turn order; trajectory
correctness is `reward_list[-1]` (A3), which also lets us read search-only (A2) against
after-verification (A3) accuracy. Subagents run their own short-lived two-turn conversations:
subagent_solve_prompt (### TASK) then subagent_report_prompt (### RESULT:).

The only backend coupling is the injected `generate_fn`:
    generate_fn(prompts, n, max_tokens_per_prompt) -> flat list[str] of len(prompts)*n,
ordered [p0_s0..p0_s(n-1), p1_s0..]. `n` independent rollouts per problem branch at the FIRST
search turn (A1, the only n>1 call); every later turn runs n=1 per rollout on its OWN accumulated
context. Each rollout serialises (`to_record`) to the unified per-rollout schema.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Tuple

# generate_fn signature: (prompts, n, max_tokens_per_prompt) -> flat list of texts.
GenerateFn = Callable[[List[str], int, List[int]], List[str]]

# Search and verify turns both emit plain ``TASK:`` lines — the KIND is conveyed by the per-turn
# prompt guidance, not by a tag, and subagents solve any task the same way. So a subagent's
# search/verify label comes from the turn that spawned it (`_run_turn_subagents`), never the text.
TASK_LINE_RE = re.compile(r"^\s*TASK\s*:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)


def parse_tasks(text: str, max_tasks: int) -> Tuple[List[str], bool]:
    """Extract ``TASK: ...`` lines. Returns ``(tasks, no_tasks)``.

    If no TASK lines are found, returns ``([], True)`` — the turn delegated nothing, so NO subagent
    is spawned and the next turn's ### SUBAGENT RESULTS block is empty (we do NOT manufacture a
    fallback task from the problem, which would masquerade as a real delegation). `no_tasks`
    (stored as the turn's `parse_failed`) flags that a delegating turn produced no parseable TASK —
    anomalous for the fixed harness (search/verify turns are instructed to delegate) and useful for
    curation filtering.
    """
    tasks = [m.group(1).strip() for m in TASK_LINE_RE.finditer(text or "") if m.group(1).strip()]
    if not tasks:
        return [], True
    return tasks[:max_tasks], False


class FixedHarnessProblemState:
    """State for one independent (problem, rollout) trajectory.

    The trajectory is a UNIFIED list of turn records, `self.turns`, the single source of truth.
    Each turn is::

        {"type": str|None,          # bookkeeping label ("search"/"verify"/"report"); the loop
                                     #   NEVER branches on it — write-only metadata
         "user": str, "assistant": str,   # this turn's root U / A
         "answering": bool,         # INTENT: this turn asked for a boxed answer -> it is graded.
                                     #   Set from the plan BEFORE generation; NOT from whether the
                                     #   assistant actually boxed. An answering turn that fails to
                                     #   box still gets graded (and scores 0), so box-collapse is
                                     #   visible rather than hidden.
         "tasks": [str],            # tasks delegated this turn (empty if the turn does not delegate)
         "subagents": [{"task","type","messages":[U1,A1,U2,A2]}],  # spawned this turn
         "parse_failed": bool}      # a delegating turn produced NO parseable TASK (spawned nothing)

    The same shape holds any number of turns, so extending to a dynamic >3-turn harness only
    changes how the turn plan is produced, not this state or the output record.
    """

    def __init__(
        self,
        problem: str,
        problem_id: str,
        rollout_id: int,
        label: str,
        system_prompt: str = "",
        model_tag: str = "",
        answer_schema: str | None = None,
        record_metadata: dict[str, Any] | None = None,
    ):
        self.problem = problem
        self.problem_id = problem_id
        self.rollout_id = rollout_id
        self.label = label
        self.answer_schema = answer_schema
        self.record_metadata = dict(record_metadata or {})
        self.system_prompt = system_prompt
        self.model_tag = model_tag  # which model produced this rollout (for multi-model datasets)

        self.turns: List[Dict[str, Any]] = []  # unified per-turn records (source of truth)
        # per-answering-turn rewards, in turn order; trajectory correctness is the last
        # (reward_list[-1]). Generalises to N answering turns. Filled by evaluation.grade_records.
        self.reward_list: List[float] = []

    def add_turn(self, ttype, user, assistant, answering, tasks, parse_failed):
        """Append a turn (subagents filled afterward by the generator if the turn delegates)."""
        self.turns.append(
            {
                "type": ttype,
                "user": user,
                "assistant": assistant,
                "answering": answering,
                "tasks": list(tasks),
                "subagents": [],
                "parse_failed": parse_failed,
            }
        )

    def history_messages(self) -> List[Dict[str, str]]:
        """The accumulated root conversation so far: [system?] + flatten(turns' U/A).

        Used both to render the next turn's prompt (accumulating context) and, at the end, as the
        record's `root.messages`.
        """
        msgs: List[Dict[str, str]] = []
        if self.system_prompt.strip():
            msgs.append({"role": "system", "content": self.system_prompt})
        for t in self.turns:
            msgs.append({"role": "user", "content": t["user"]})
            msgs.append({"role": "assistant", "content": t["assistant"]})
        return msgs

    @property
    def parse_failed(self) -> bool:
        return any(t["parse_failed"] for t in self.turns)

    def to_record(self) -> Dict[str, Any]:
        """Serialise to the unified per-rollout record.

        `root.messages` = [system?] + flatten(turns). `answering_turns` = the message indices of
        the assistant turns whose `answering` intent is True (in order); evaluation grades each
        into `reward_list` (same order), and trajectory correctness is `reward_list[-1]`.
        `subagents` is the flat concatenation of every turn's subagents (each tagged with its
        turn `type`); `n_search_subagents` = the first turn's subagent count (viewer split hint).
        """
        msgs: List[Dict[str, str]] = []
        if self.system_prompt.strip():
            msgs.append({"role": "system", "content": self.system_prompt})
        answering_turns: List[int] = []
        subagents: List[Dict[str, Any]] = []
        for t in self.turns:
            msgs.append({"role": "user", "content": t["user"]})
            msgs.append({"role": "assistant", "content": t["assistant"]})
            if t["answering"]:
                answering_turns.append(len(msgs) - 1)  # index of the assistant msg just added
            subagents.extend(t["subagents"])
        rec = {
            "problem_id": self.problem_id,
            "problem": self.problem,
            "answer": self.label,
            "rollout_id": self.rollout_id,
            "root": {"messages": msgs},
            "subagents": subagents,
            "n_search_subagents": len(self.turns[0]["subagents"]) if self.turns else 0,
            "answering_turns": answering_turns,
            "reward_list": self.reward_list,
            "parse_failed": self.parse_failed,
        }
        if self.model_tag:
            rec["model"] = self.model_tag  # tag for multi-model datasets; unique key = (problem_id, model, rollout_id)
        if self.answer_schema is not None:
            rec["answer_schema"] = self.answer_schema
        rec.update(self.record_metadata)
        return rec

    def __repr__(self) -> str:
        return (
            f"FixedHarnessProblemState(problem_id={self.problem_id}, "
            f"rollout_id={self.rollout_id}, num_turns={len(self.turns)})"
        )


class FixedHarnessRolloutGenerator:
    """Runs the fixed 3-turn delegation harness over a batch of problems.

    Backend-agnostic: the constructor takes a `generate_fn`, a `tokenizer`, the six prompt
    templates (system + three root turns + two subagent turns), and a `config` dict.

    config keys (all optional, with defaults):
        n, max_search_tasks, max_verify_tasks, use_think_tags,
        root_context_length, subagent_context_length, min_new_tokens, eos_reserve,
        root_gen_cap, subagent_solve_budget
    """

    def __init__(
        self,
        generate_fn: GenerateFn,
        tokenizer: Any,
        system_prompt: str,  # system_prompt.txt (invariant policy)
        search_prompt_template: str,  # root_search_prompt.txt        {problem}
        verification_prompt_template: str,  # root_verification_prompt.txt  {subagent_results}
        report_prompt_template: str,  # root_report_prompt.txt        {subagent_results}
        subagent_solve_prompt_template: str,  # subagent_solve_prompt.txt     {task}
        subagent_report_prompt_template: str,  # subagent_report_prompt.txt    (no placeholder)
        config: Dict[str, Any],
    ) -> None:
        self.generate_fn = generate_fn
        self.tokenizer = tokenizer
        self.system_prompt = system_prompt
        self.search_prompt_template = search_prompt_template
        self.verification_prompt_template = verification_prompt_template
        self.report_prompt_template = report_prompt_template
        self.subagent_solve_prompt_template = subagent_solve_prompt_template
        self.subagent_report_prompt_template = subagent_report_prompt_template
        self.config = config

        self.n_samples_per_problem = config.get("n", 4)
        self.max_search_tasks = config.get("max_search_tasks", config.get("max_goals", 3))
        self.max_verify_tasks = config.get("max_verify_tasks", config.get("max_goals", 3))
        self.use_think_tags = config.get("use_think_tags", False)

        # multi-model dataset support: tag each record with the producing model, and offset
        # rollout_ids so different model/collection groups don't collide (unique key =
        # (problem_id, model, rollout_id)). Both default to no-op.
        self.model_tag = config.get("model_tag", "")
        self.rollout_id_offset = config.get("rollout_id_offset", 0)

        # per-agent context ceilings (prompt + generation must fit)
        self.root_context_length = config.get("root_context_length", 8192)
        self.subagent_context_length = config.get("subagent_context_length", 8192)
        self.min_new_tokens = config.get("min_new_tokens", 16)
        # tokens held back for the assistant closing marker (Qwen <|im_end|>\n = 2), so the
        # SERIALISED turn (prompt+gen+closing) still fits ceiling.
        self.eos_reserve = config.get("eos_reserve", 2)

        # The ROOT accumulates: its conversation grows toward root_context_length across the 3
        # turns while each root turn generates at most root_gen_cap tokens (the root only delegates
        # short TASK lines + brief boxed reasoning). Subagents do NOT accumulate (fresh two-turn
        # conversation each), so they keep a turn-1 sub-budget: solve (U1+A1) bounded so the report
        # (U2+A2) still fits the subagent window.
        self.root_gen_cap = config.get("root_gen_cap", 1024)
        self.subagent_solve_budget = config.get("subagent_solve_budget", 7680)

        # optional hook: logger(phase, prompts, caps, n) with the EXACT strings sent to the engine.
        self.request_logger = None

        # Optional SECOND backend for subagents only, for a subagent model different from the root's:
        # when set, subagent solve/report calls route here while root turns keep self.generate_fn.
        # Defaults to None -> subagents use the same generate_fn as the root.
        self.subagent_generate_fn: GenerateFn | None = None

    # ------------------------------------------------------------------ helpers
    def prompt_token_len(self, prompt: str) -> int:
        return len(self.tokenizer(prompt, add_special_tokens=False)["input_ids"])

    def render(self, messages: List[Dict[str, str]]) -> str:
        """Chat-template a message list (already including the system turn) for generation."""
        return self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, enable_thinking=self.use_think_tags
        )

    def format_subagent_results(self, tasks: List[str], reports: List[str]) -> str:
        blocks = []
        for i, (task, report) in enumerate(zip(tasks, reports), start=1):
            blocks.append(f"[Subagent {i}]\nTask: {task}\nResult: {report.strip()}")
        return "\n\n".join(blocks)

    def _budgeted_generate(
        self,
        prompts: List[str],
        n: int,
        ceiling: int,
        phase: str = "",
        max_gen: int | None = None,
        gen_fn: GenerateFn | None = None,
    ) -> List[str]:
        """Generate with ``prompt_len + generated (+ eos) <= ceiling``; never overflow the engine.

        Per-prompt window cap ``ceiling - prompt_len - eos_reserve`` floored at min_new_tokens;
        over-length prompts are truncated (tail kept, preserving the generation-prompt marker) so a
        single prompt can never crash the engine. `max_gen` optionally clamps generation to a small
        per-turn cap ON TOP of the window cap: the accumulating ROOT uses it so its prompt can grow
        toward `ceiling` while each turn only emits a bounded amount. Subagents pass max_gen=None.
        `gen_fn` selects the backend (defaults to self.generate_fn); subagent phases pass
        self.subagent_generate_fn. Budgets are always computed with self.tokenizer (exact for Qwen,
        an estimate for Bedrock models).
        """
        max_prompt_len = ceiling - self.min_new_tokens - self.eos_reserve
        out_prompts: List[str] = []
        caps: List[int] = []
        num_truncated = 0
        for prompt in prompts:
            ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
            if len(ids) > max_prompt_len:
                num_truncated += 1
                ids = ids[-max_prompt_len:]  # keep tail: preserves the generation-prompt marker
                prompt = self.tokenizer.decode(ids)
            budget = max(ceiling - len(ids) - self.eos_reserve, self.min_new_tokens)
            if max_gen is not None:
                budget = min(budget, max_gen)
            out_prompts.append(prompt)
            caps.append(budget)
        if num_truncated:
            print(
                f"[{phase}] WARNING: {num_truncated}/{len(prompts)} prompts exceeded "
                f"ceiling={ceiling}; truncated to fit (kept tail)."
            )
        if self.request_logger is not None:
            self.request_logger(phase, out_prompts, caps, n)
        return (gen_fn or self.generate_fn)(out_prompts, n, caps)

    def _run_subagents(self, tasks: List[str], phase: str) -> Tuple[List[str], List[Dict[str, Any]]]:
        """Solve+report a flat list of subagent tasks (n=1 each). Returns (reports, subagent dicts).

        Two turns per subagent: solve (U1 subagent_solve, A1 reasoning) then report (U2
        subagent_report, A2 the ### RESULT:). Same prompts for search & verify subagents; the
        caller tags each dict with its type.
        """
        if not tasks:
            return [], []
        sub_fn = self.subagent_generate_fn  # None -> _budgeted_generate falls back to self.generate_fn
        solve_user = [self.subagent_solve_prompt_template.format(task=t) for t in tasks]
        solve_prompts = [self.render([{"role": "user", "content": u}]) for u in solve_user]
        solve_out = self._budgeted_generate(
            solve_prompts, 1, self.subagent_solve_budget, f"{phase}_solve", gen_fn=sub_fn
        )

        report_user = self.subagent_report_prompt_template
        report_prompts = []
        for u, reasoning in zip(solve_user, solve_out):
            msgs = [
                {"role": "user", "content": u},
                {"role": "assistant", "content": reasoning},
                {"role": "user", "content": report_user},
            ]
            report_prompts.append(self.render(msgs))
        report_out = self._budgeted_generate(
            report_prompts, 1, self.subagent_context_length, f"{phase}_report", gen_fn=sub_fn
        )

        reports, subs = [], []
        # `solve_user` is the string we SENT, so record it rather than re-formatting the template:
        # one source of truth for "the prompt this subagent saw".
        for t, u, reasoning, rep in zip(tasks, solve_user, solve_out, report_out):
            reports.append(rep)
            subs.append(
                {
                    "task": t,
                    "messages": [
                        {"role": "user", "content": u},
                        {"role": "assistant", "content": reasoning},
                        {"role": "user", "content": report_user},
                        {"role": "assistant", "content": rep},
                    ],
                }
            )
        return reports, subs

    def _run_turn_subagents(self, rollouts, phase, typ):
        """Solve+report the tasks of each rollout's LAST turn, attaching results to that turn.

        Runs the current (just-added) turn's delegated tasks as subagents, flattened across all
        rollouts for one batched solve+report, then regroups: each turn gets its `subagents`
        populated and returns its subagents' reports (reports are consumed only to build the next
        turn's ### SUBAGENT RESULTS block). `typ` labels the subagents by the spawning turn.
        """
        cur = [st.turns[-1] for st in rollouts]
        flat = [(ri, t) for ri, turn in enumerate(cur) for t in turn["tasks"]]
        reports, subs = self._run_subagents([t for _, t in flat], phase)
        grp_reports: List[List[str]] = [[] for _ in rollouts]
        for (ri, _), rep, sub in zip(flat, reports, subs):
            sub["type"] = typ
            cur[ri]["subagents"].append(sub)
            grp_reports[ri].append(rep)
        return grp_reports

    def _run_root_turn(self, rollouts, users, ttype, answering, delegates, max_tasks, n, phase):
        """Run ONE root turn across all rollouts, appending it to each rollout's `self.turns`.

        `users[i]` is the already-formatted user prompt for rollout i (the caller builds it from
        that rollout's accumulated context, e.g. embedding the previous turn's subagent results).
        Each prompt is rendered on top of the rollout's accumulated history (so the root context
        accumulates) and generated with the per-turn root_gen_cap. If `delegates`, the turn's tasks
        are parsed (up to `max_tasks`); otherwise the turn is terminal (tasks=[], no parse, so a
        report turn with no TASK lines is NOT a parse failure). `n` is the sampling fan-out (>1
        only for the first turn). `answering` is the INTENT flag stored on the turn — set here from
        the plan, never from the generated text.
        """
        prompts = [
            self.render(st.history_messages() + [{"role": "user", "content": u}]) for st, u in zip(rollouts, users)
        ]
        outs = self._budgeted_generate(prompts, n, self.root_context_length, phase, max_gen=self.root_gen_cap)
        # outs is flat [r0_s0..r0_s(n-1), r1_s0..]; for n==1 it's one per rollout in order.
        for i, st in enumerate(rollouts):
            text = outs[i * n] if n > 1 else outs[i]
            if delegates:
                tasks, pf = parse_tasks(text, max_tasks=max_tasks)
            else:
                tasks, pf = [], False
            st.add_turn(ttype, users[i], text, answering, tasks, pf)

    # ------------------------------------------------------------------- rollout
    def generate_rollouts(self, prompts_batch: List[Dict[str, Any]]) -> List[FixedHarnessProblemState]:
        """Run the fixed delegation harness for `n` rollouts per problem.

        prompts_batch: dicts with keys `problem`, `problem_id`, `label`, and an
        optional `answer_schema`.

        Driven by a fixed 3-turn PLAN (search -> verify -> report). The same machinery — accumulate
        history, run a root turn, run its subagents — generalises to a dynamic >3-turn harness by
        producing the plan at runtime instead; only this method's turn plan would change.

        Turn 1 (search) is the only n>1 call, branching into the n rollouts; later turns run n=1
        per rollout on its own accumulated context.
        """
        problems = [d["problem"] for d in prompts_batch]
        problem_ids = [d["problem_id"] for d in prompts_batch]
        labels = [d["label"] for d in prompts_batch]
        answer_schemas = [d.get("answer_schema") for d in prompts_batch]
        record_metadata = [
            {field: d[field] for field in ("source", "split", "topic") if field in d} for d in prompts_batch
        ]
        n = self.n_samples_per_problem

        # Branch every problem into its n rollouts up front (turn 1 samples n per problem, later
        # turns advance each rollout independently at n=1).
        rollouts: List[FixedHarnessProblemState] = []
        for qi, p in enumerate(problems):
            for s in range(n):
                rollouts.append(
                    FixedHarnessProblemState(
                        p,
                        str(problem_ids[qi]),
                        self.rollout_id_offset + s,
                        labels[qi],
                        system_prompt=self.system_prompt,
                        model_tag=self.model_tag,
                        answer_schema=answer_schemas[qi],
                        record_metadata=record_metadata[qi],
                    )
                )

        # --- Turn 1: SEARCH. Only n>1 call: one prompt per PROBLEM, n samples each, mapped onto
        #     that problem's n rollouts (which currently share identical empty histories). ---
        u1_by_problem = [self.search_prompt_template.format(problem=p) for p in problems]
        prompts0 = [
            self.render(rollouts[qi * n].history_messages() + [{"role": "user", "content": u1_by_problem[qi]}])
            for qi in range(len(problems))
        ]
        a1 = self._budgeted_generate(prompts0, n, self.root_context_length, "search", max_gen=self.root_gen_cap)
        for qi, p in enumerate(problems):
            for s in range(n):
                st = rollouts[qi * n + s]
                text = a1[qi * n + s]
                tasks, pf = parse_tasks(text, max_tasks=self.max_search_tasks)
                st.add_turn("search", u1_by_problem[qi], text, answering=False, tasks=tasks, parse_failed=pf)
        search_reports = self._run_turn_subagents(rollouts, "search", "search")

        # --- Turn 2: VERIFY (answering turn; delegates verify tasks) ---
        u2 = [
            self.verification_prompt_template.format(
                subagent_results=self.format_subagent_results(st.turns[-1]["tasks"], reps)
            )
            for st, reps in zip(rollouts, search_reports)
        ]
        self._run_root_turn(
            rollouts, u2, "verify", answering=True, delegates=True, max_tasks=self.max_verify_tasks, n=1, phase="verify"
        )
        verify_reports = self._run_turn_subagents(rollouts, "verify", "verify")

        # --- Turn 3: REPORT (final answering turn; no delegation) ---
        u3 = [
            self.report_prompt_template.format(
                subagent_results=self.format_subagent_results(st.turns[-1]["tasks"], reps)
            )
            for st, reps in zip(rollouts, verify_reports)
        ]
        self._run_root_turn(rollouts, u3, "report", answering=True, delegates=False, max_tasks=0, n=1, phase="report")
        return rollouts
