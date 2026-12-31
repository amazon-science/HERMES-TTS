"""MetaHarnessRolloutGenerator: runs any compiled HarnessSpec over a batch of problems.

Generalizes src/harness/fixed.py (same generate_fn contract, budgeting and record shape) to:

  - arbitrary fixed schedules (any turn count / action / strategy / answering pattern),
  - dynamic episodes (model terminates via ### RETURN; "Continue." nudge; forced return at
    the max_turns ceiling),
  - arbitrary delegation depth (depth-1 subagents are the two-turn solve/report leaves; a depth>=2
    subagent runs a nested episode of the same harness one level down via derive_subspec),
  - start-context seeding ({previous_attempts} block from a sidecar map).

The backend contract is exactly `generate_fn(prompts, n, caps) -> flat list[str]`, so the vLLM
wrapper and BedrockGenerator are reused unchanged. Dynamic rollouts advance in lockstep waves (one
generate_fn call per wave for all active rollouts, then one for all spawned subagents).
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any, Callable, Dict, List, Optional, Tuple

from compiler import CompiledHarness, compile_spec, derive_subspec
from spec import HarnessSpec

GenerateFn = Callable[[List[str], int, List[int]], List[str]]

SUBAGENT_REPORT_CONTEXT_POLICIES = ("none", "truncate_solve_tail")
_SOLVE_TRUNCATION_MARKER = "[earlier solve reasoning truncated to fit the context budget]\n"


class ContextOverflowError(RuntimeError):
    """A prompt exceeded its configured context ceiling under fail-closed collection."""


TASK_LINE_RE = re.compile(r"^\s*TASK\s*:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)
STRATEGY_LINE_RE = re.compile(r"^\s*STRATEGY\s*:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)


_PLACEHOLDER_RE = re.compile(r"^<[^<>]*>$")  # a verbatim skeleton echo like "<self-contained task>"

# The rendered `### PRIOR WORK SUMMARY` body when there is no prior work. THE ONE canonical string:
# it is what every collected trajectory and every RL rollout has ever shown a model in that slot
# (verified: 5466/5466 rows of the mh4 RFT training data and 64/64 rollouts of the reference eval
# wave). chain.py once used a different phrasing for link 0, which put window 1 of a chained run on
# an opening no checkpoint had ever seen; both paths now import this.
NO_PRIOR_WORK = "(none provided)"

# Marker must START a line ("on its own line" per the prompts); trailing content on the same
# line is tolerated (models write "### RETURN \boxed{4}"), but a mid-sentence QUOTE of the
# marker (e.g. restating the instructions) stays inert.
RETURN_LINE_RE = re.compile(r"^[ \t]*### RETURN\b[ \t]*(.*)$", re.MULTILINE)


def parse_tasks(text: str, max_tasks: int) -> Tuple[List[str], bool]:
    """Extract ``TASK: ...`` lines -> (tasks, none_found). Mirrors fixed.py.parse_tasks.

    Tasks that are a verbatim skeleton echo (``TASK: <self-contained task>``) are dropped:
    they would spawn a maximally vague subagent while masking what is really a
    parse failure.
    """
    tasks = [m.group(1).strip() for m in TASK_LINE_RE.finditer(text or "") if m.group(1).strip()]
    tasks = [t for t in tasks if not _PLACEHOLDER_RE.match(t)]
    if not tasks:
        return [], True
    return tasks[:max_tasks], False


def strip_return_markers(text: str) -> str:
    """Drop every line-anchored ``### RETURN`` marker line, keeping the text around it.

    `parse_return` anchors on the FIRST marker and returns everything after it, so a reply that emits
    the marker twice leaves one behind. Used where an episode's own text is replayed as ordinary
    assistant content, which a leaf never marks up.
    """
    return RETURN_LINE_RE.sub(lambda m: m.group(1), text or "").strip()


def parse_return(text: str) -> Optional[str]:
    """If the text contains a line-anchored ### RETURN marker, return everything after it.

    A model QUOTING the marker mid-sentence while reasoning about its protocol must not end
    the episode — hence line-anchored, not substring find.
    """
    m = RETURN_LINE_RE.search(text or "")
    if not m:
        return None
    return (m.group(1) + text[m.end() :]).strip()


def fill(template: str, **kwargs) -> str:
    """Substitute {name} placeholders literally, leaving all other braces alone.

    Templates legitimately contain literal braces (\\boxed{}), so str.format would
    require escaping; plain replace of the known placeholders is safer and deterministic.
    """
    out = template
    for k, v in kwargs.items():
        out = out.replace("{" + k + "}", v)
    return out


class MetaRolloutState:
    """State for one (problem, rollout) trajectory. Superset of FixedHarnessProblemState.

    `turns` entries: {type, user, assistant, answering, tasks, subagents, parse_failed,
                      strategy_choice, returned}
    """

    def __init__(
        self,
        problem: str,
        problem_id: str,
        rollout_id: int,
        label: str,
        compiled: CompiledHarness,
        system_prompt: str,
        model_tag: str = "",
        previous_attempts: str = "",
        context_overflow_policy: str = "tail",
        subagent_report_context_policy: str = "none",
        answer_schema=None,
    ):
        self.problem = problem
        self.problem_id = problem_id
        self.rollout_id = rollout_id
        self.label = label
        # the grader (evaluation.grade_records) reads answer_schema off the record; carry it from
        # the dataset row so schema-typed problems are graded correctly (not via the math_verify default).
        self.answer_schema = answer_schema
        self.compiled = compiled
        self.system_prompt = system_prompt
        self.model_tag = model_tag
        self.previous_attempts = previous_attempts
        self.context_overflow_policy = context_overflow_policy
        self.subagent_report_context_policy = subagent_report_context_policy

        self.turns: List[Dict[str, Any]] = []
        self.reward_list: List[float] = []
        self.done = False
        self.terminated_by = ""  # "return" | "schedule" | "ceiling"
        self.mixed_action = False  # a turn contained both TASK lines and ### RETURN

    # ------------------------------------------------------------------ conversation
    def history_messages(self) -> List[Dict[str, str]]:
        msgs: List[Dict[str, str]] = []
        if self.system_prompt.strip():
            msgs.append({"role": "system", "content": self.system_prompt})
        for t in self.turns:
            msgs.append({"role": "user", "content": t["user"]})
            msgs.append({"role": "assistant", "content": t["assistant"]})
        return msgs

    def add_turn(self, ttype, user, assistant, answering, tasks, parse_failed, strategy_choice=None, returned=False):
        self.turns.append(
            {
                "type": ttype,
                "user": user,
                "assistant": assistant,
                "answering": answering,
                "tasks": list(tasks),
                "subagents": [],
                "parse_failed": parse_failed,
                "strategy_choice": strategy_choice,
                "returned": returned,
            }
        )

    @property
    def parse_failed(self) -> bool:
        return any(t["parse_failed"] for t in self.turns)

    # ------------------------------------------------------------------ record
    def _depth_profile(self, subagents: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Per-episode compute accounting: agents per depth, leaf solves, total LLM calls.

        A depth result is only readable against its compute — a depth-2 episode buys its accuracy
        with several times the calls of a depth-1 one — and re-deriving that by walking transcripts
        at scoring time is slow and easy to get subtly wrong. One assistant message is one generate
        call, so counting assistant messages over the whole tree is exact, not an estimate.

        Two things it deliberately does NOT count. Generated SEQUENCES attributable to this rollout,
        not backend requests: the branching first turn is one batched request sampled n times. And
        chain-mode digester calls, which happen outside `to_record` (chain.py), so this must not be
        used as a cost denominator when comparing runs with different window counts.
        """
        by_depth: Dict[str, int] = {}
        leaf_solves = 0
        calls = len(self.turns)  # one root assistant turn == one call

        def walk(subs):
            nonlocal leaf_solves, calls
            for s in subs:
                d = int(s.get("depth", 1) or 1)
                by_depth[str(d)] = by_depth.get(str(d), 0) + 1
                nested = s.get("nested_episode")
                if nested:
                    # Its own root turns plus exactly ONE report call. `messages[1]` is a COPY of the
                    # episode's final turn, so counting `messages` here would double-count it.
                    calls += 1 + sum(1 for m in nested.get("messages") or [] if m.get("role") == "assistant")
                else:
                    leaf_solves += 1
                    calls += sum(1 for m in s.get("messages") or [] if m.get("role") == "assistant")
                walk(s.get("nested_subagents") or [])

        walk(subagents)
        return {
            "spec_depth": self.compiled.spec.depth,
            "agents_by_depth": by_depth,
            "n_leaf_solves": leaf_solves,
            "n_llm_calls": calls,
        }

    def to_record(self) -> Dict[str, Any]:
        """Unified per-rollout record: fixed-harness keys + additive Hermes keys."""
        msgs: List[Dict[str, str]] = []
        if self.system_prompt.strip():
            msgs.append({"role": "system", "content": self.system_prompt})
        answering_turns: List[int] = []
        subagents: List[Dict[str, Any]] = []
        for ti, t in enumerate(self.turns):
            msgs.append({"role": "user", "content": t["user"]})
            msgs.append({"role": "assistant", "content": t["assistant"]})
            if t["answering"]:
                answering_turns.append(len(msgs) - 1)
            for s in t["subagents"]:
                s["spawn_turn"] = ti + 1  # 1-indexed turn that spawned this subagent
            subagents.extend(t["subagents"])
        truncation_events = []
        for subagent_index, subagent in enumerate(subagents):
            report_context = subagent.get("report_context") or {}
            if not report_context.get("solve_truncated"):
                continue
            truncation_events.append(
                {
                    "kind": "subagent_report_solve_tail",
                    "policy": report_context["policy"],
                    "subagent_index": subagent_index,
                    "spawn_turn": subagent.get("spawn_turn"),
                    "budget": report_context["budget"],
                    "u1_plus_solve_tokens_before": report_context["u1_plus_solve_tokens_before"],
                    "u1_plus_solve_tokens_after": report_context["u1_plus_solve_tokens_after"],
                    "solve_tokens_before": report_context["solve_tokens_before"],
                    "solve_tokens_after": report_context["solve_tokens_after"],
                }
            )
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
            # ---- additive Hermes keys ----
            "harness": {
                "spec_id": self.compiled.spec_id,
                "behavior_id": self.compiled.spec.behavior_id(),
                "name": self.compiled.spec.name,
                "level": self.compiled.spec.level,
                "spec": self.compiled.spec.to_dict(),
            },
            "n_turns": len(self.turns),
            "terminated_by": self.terminated_by,
            "mixed_action": self.mixed_action,
            "turn_types": [t["type"] for t in self.turns],
            "strategy_choices": [t["strategy_choice"] for t in self.turns],
        }
        # Compute accounting, emitted ONLY when the harness actually recurses. finalize_meta's
        # `_content_hash` hashes every non-volatile record key, so stamping a new key unconditionally
        # would make a shard dir that straddles this commit hash two different values for one rollout
        # identity and hard-fail dedup ("refusing to grade or publish"). Gating on depth >= 2 keeps the
        # record byte-identical for every depth-0/1 run, published or in flight. Depth-1 compute is
        # derivable from the record anyway by counting model calls per rollout, which is what
        # the scorer uses so both arms are measured the same way.
        if self.compiled.spec.depth >= 2:
            rec["depth_profile"] = self._depth_profile(subagents)
        if self.answer_schema is not None:
            rec["answer_schema"] = self.answer_schema
        if self.model_tag:
            rec["model"] = self.model_tag
        if self.context_overflow_policy == "error":
            # Root and ordinary turn overflows still fail before a backend request. The only
            # permitted truncation is the explicit, message-aware subagent solve-tail policy.
            rec["context_truncated"] = bool(truncation_events)
            rec["truncation_events"] = truncation_events
        return rec


class MetaHarnessRolloutGenerator:
    """Runs one compiled HarnessSpec over a batch of problems (n rollouts per problem)."""

    def __init__(
        self,
        spec: HarnessSpec,
        generate_fn: GenerateFn,
        tokenizer: Any,
        config: Dict[str, Any],
        start_context_map: Optional[Dict[str, str]] = None,
        _compiled: Optional[CompiledHarness] = None,
        subagent_generate_fn: Optional[GenerateFn] = None,
        subagent_tokenizer: Any = None,
    ):
        self.spec = spec
        self.compiled = _compiled or compile_spec(spec)
        self.generate_fn = generate_fn
        self.tokenizer = tokenizer
        self.config = config
        # problem_id -> formatted "### PREVIOUS ATTEMPTS" body, from a caller-supplied sidecar map
        self.start_context_map = start_context_map or {}

        # Per-role models: the root turns and the subagent solve and report turns can be generated by
        # different models, e.g. a teacher root delegating to a different subagent model.
        # When no subagent model is given, subagents reuse the root model.
        # The two models run in one process, so they must use the same backend:
        # two Bedrock models, or two vLLM models on separate GPUs.
        # vLLM and boto3 live in different venvs, so one process cannot mix a vLLM model
        # with a Bedrock model.
        self.subagent_generate_fn = subagent_generate_fn or generate_fn
        self.subagent_tokenizer = subagent_tokenizer if subagent_tokenizer is not None else tokenizer
        # role -> (generate_fn, tokenizer); render/_budgeted_generate select by role.
        self._fn_by_role = {"root": generate_fn, "subagent": self.subagent_generate_fn}
        self._tok_by_role = {"root": tokenizer, "subagent": self.subagent_tokenizer}

        self.n_samples_per_problem = config.get("n", 4)
        self.use_think_tags = config.get("use_think_tags", False)
        self.model_tag = config.get("model_tag", "")
        # subagent model tag: stamps `model` on subagent records when a per-role subagent model
        # is used; empty for single-model runs (records stay byte-compatible with existing data).
        self.subagent_model_tag = config.get("subagent_model_tag") or ""
        self.rollout_id_offset = config.get("rollout_id_offset", 0)

        # Budgets come from the SPEC (compute parity is part of harness identity); config
        # may override for engine-level experiments only.
        self.root_context_length = config.get("root_context_length") or spec.root_context_length
        self.subagent_context_length = config.get("subagent_context_length") or spec.subagent_context_length
        self.root_gen_cap = config.get("root_gen_cap") or spec.root_gen_cap
        self.subagent_solve_budget = config.get("subagent_solve_budget") or spec.subagent_solve_budget
        self.min_new_tokens = config.get("min_new_tokens", 16)
        self.eos_reserve = config.get("eos_reserve", 2)
        self.context_overflow_policy = config.get("context_overflow_policy", "tail")
        if self.context_overflow_policy not in ("tail", "error"):
            raise ValueError(f"unsupported context_overflow_policy={self.context_overflow_policy!r}")
        self.subagent_report_context_policy = config.get("subagent_report_context_policy", "none")
        if self.subagent_report_context_policy not in SUBAGENT_REPORT_CONTEXT_POLICIES:
            raise ValueError(f"unsupported subagent_report_context_policy={self.subagent_report_context_policy!r}")
        if self.subagent_report_context_policy != "none":
            if config.get("backend") != "bedrock":
                raise ValueError("subagent report-context truncation is restricted to Bedrock runs")
            if self.context_overflow_policy != "error":
                raise ValueError("subagent report-context truncation requires context_overflow_policy='error'")

        self.request_logger = None  # optional hook(phase, prompts, caps, n)

    # ------------------------------------------------------------------ low-level (from fixed.py)
    def render(self, messages: List[Dict[str, str]], role: str = "root") -> str:
        tok = self._tok_by_role[role]
        return tok.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, enable_thinking=self.use_think_tags
        )

    def format_subagent_results(self, tasks: List[str], reports: List[str]) -> str:
        # Byte-identical to harness/fixed.py:format_subagent_results and
        # rl/harness/engine.py:format_subagent_results. The empty case (a delegate turn that parsed
        # zero tasks) renders "" — NOT a "(no subagent results)" sentinel — so the offline eval feeds
        # the model exactly what the RL training runtime (engine.py) and the fixed harness
        # (fixed.py) feed it. Diverging here would score the model, on parse-failure turns, on a
        # prompt it never trained on.
        blocks = []
        for i, (task, report) in enumerate(zip(tasks, reports), start=1):
            blocks.append(f"[Subagent {i}]\nTask: {task}\nResult: {report.strip()}")
        return "\n\n".join(blocks)

    def _fit_solve_for_report(
        self, solve_user: str, reasoning: str, phase: str
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        """Keep U1 intact and tail-truncate only the solve when its Qwen replay exceeds 7,680."""
        if self.subagent_report_context_policy == "none":
            return reasoning, None

        tok = self._tok_by_role["subagent"]
        solve_prompt = self.render([{"role": "user", "content": solve_user}], role="subagent")

        def token_len(text: str) -> int:
            return len(tok(text, add_special_tokens=False)["input_ids"])

        original_context_tokens = token_len(solve_prompt + reasoning)
        if original_context_tokens <= self.subagent_solve_budget:
            return reasoning, None

        empty_context_tokens = token_len(solve_prompt + _SOLVE_TRUNCATION_MARKER)
        if empty_context_tokens > self.subagent_solve_budget:
            raise ContextOverflowError(
                f"{phase}_report U1 alone leaves no room for a truncated solve under "
                f"subagent_solve_budget={self.subagent_solve_budget}"
            )

        original_ids = tok(reasoning, add_special_tokens=False)["input_ids"]
        lo, hi = 0, len(original_ids)
        best = _SOLVE_TRUNCATION_MARKER
        while lo <= hi:
            keep = (lo + hi) // 2
            tail = tok.decode(original_ids[-keep:]) if keep else ""
            candidate = _SOLVE_TRUNCATION_MARKER + tail
            if token_len(solve_prompt + candidate) <= self.subagent_solve_budget:
                best = candidate
                lo = keep + 1
            else:
                hi = keep - 1

        fitted_context_tokens = token_len(solve_prompt + best)
        if fitted_context_tokens > self.subagent_solve_budget:
            raise AssertionError("solve-tail truncation failed to satisfy its token budget")
        fitted_solve_tokens = token_len(best)
        metadata = {
            "policy": self.subagent_report_context_policy,
            "solve_truncated": True,
            "budget": self.subagent_solve_budget,
            "u1_plus_solve_tokens_before": original_context_tokens,
            "u1_plus_solve_tokens_after": fitted_context_tokens,
            "solve_tokens_before": token_len(reasoning),
            "solve_tokens_after": fitted_solve_tokens,
            "solve_visible_to_report": best,
        }
        print(
            f"[{phase}_report] truncated solve tail: U1+solve "
            f"{original_context_tokens}->{fitted_context_tokens} tokens",
            flush=True,
        )
        return best, metadata

    def _budgeted_generate(
        self,
        prompts: List[str],
        n: int,
        ceiling: int,
        phase: str = "",
        max_gen: Optional[int] = None,
        role: str = "root",
    ) -> List[str]:
        """prompt_len + generated (+eos) <= ceiling; identical policy to fixed.py.

        role selects the model+tokenizer: "root" (meta-agent turns) or "subagent" (solve/report
        turns). Single-model runs pass role="root" for everything (subagent_* alias the root's).
        """
        gen_fn = self._fn_by_role[role]
        tok = self._tok_by_role[role]
        max_prompt_len = ceiling - self.min_new_tokens - self.eos_reserve
        out_prompts: List[str] = []
        caps: List[int] = []
        num_truncated = 0
        for prompt in prompts:
            ids = tok(prompt, add_special_tokens=False)["input_ids"]
            if len(ids) > max_prompt_len:
                if self.context_overflow_policy == "error":
                    raise ContextOverflowError(
                        f"{phase or role} prompt has {len(ids)} tokens, exceeding "
                        f"max_prompt_len={max_prompt_len} under ceiling={ceiling}; "
                        "no backend request was made"
                    )
                num_truncated += 1
                ids = ids[-max_prompt_len:]
                prompt = tok.decode(ids)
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
        return gen_fn(out_prompts, n, caps)

    # ------------------------------------------------------------------ subagents
    def _run_leaf_subagents(self, tasks: List[str], phase: str):
        """Two-turn solve -> report leaf subagents; mirrors fixed.py._run_subagents.

        Uniform at every level: the solve turn only solves, and every subagent then takes the
        forced report turn. `### RETURN` is the root's finish marker, never a subagent's, so
        `subagent_parses_return` is False for every compiled harness.
        """
        if not tasks:
            return [], []
        solve_user = [fill(self.compiled.subagent_solve_template, task=t) for t in tasks]
        solve_prompts = [self.render([{"role": "user", "content": u}], role="subagent") for u in solve_user]
        solve_out = self._budgeted_generate(
            solve_prompts, 1, self.subagent_solve_budget, f"{phase}_solve", role="subagent"
        )

        report_prompts = []
        report_contexts: List[Optional[Dict[str, Any]]] = [None] * len(tasks)
        for i, (u, reasoning) in enumerate(zip(solve_user, solve_out)):
            visible_reasoning, report_context = self._fit_solve_for_report(u, reasoning, phase)
            msgs = [
                {"role": "user", "content": u},
                {"role": "assistant", "content": visible_reasoning},
                {"role": "user", "content": self.compiled.subagent_report_prompt},
            ]
            report_prompts.append(self.render(msgs, role="subagent"))
            report_contexts[i] = report_context
        report_out = self._budgeted_generate(
            report_prompts, 1, self.subagent_context_length, f"{phase}_report", role="subagent"
        )

        reports, subs = [], []
        for i, (t, reasoning) in enumerate(zip(tasks, solve_out)):
            reports.append(report_out[i])
            visible_reasoning = reasoning
            extra = None
            if report_contexts[i] is not None:
                visible_reasoning = report_contexts[i]["solve_visible_to_report"]
                extra = {
                    "report_context": report_contexts[i],
                    "raw_solve_output": reasoning,
                }
            subs.append(
                self._sub_record(
                    t,
                    [
                        {"role": "user", "content": solve_user[i]},
                        {"role": "assistant", "content": visible_reasoning},
                        {"role": "user", "content": self.compiled.subagent_report_prompt},
                        {"role": "assistant", "content": report_out[i]},
                    ],
                    returned=False,
                    extra=extra,
                )
            )
        return reports, subs

    def _sub_record(
        self,
        task: str,
        messages: List[Dict[str, str]],
        returned: bool,
        depth: int = 1,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Build a subagent dict, stamping the subagent model tag when a per-role subagent model
        is used (single-model runs omit it, byte-compatible). `extra` carries per-call keys
        (nested_subagents / nested_episode for depth>=2).

        `depth` is the spec depth of the agent that SPAWNED this subagent, equivalently
        1 + (levels of delegation this subagent can still do). A leaf stamps 1 (it delegates to
        nobody); a nested agent whose own children are leaves stamps 2; so the number counts up
        from the inline level and decreases as the tree descends. Leaf 1 and nested 2 match records
        written before recursion existed; deriving the value is what makes depth>=3 stamp correctly."""
        rec: Dict[str, Any] = {"task": task, "depth": depth, "messages": messages, "returned": returned}
        if extra:
            rec.update(extra)
        if self.subagent_model_tag:
            rec["model"] = self.subagent_model_tag
        return rec

    def _nested_report_messages(self, st: "MetaRolloutState", report_prompt: str):
        """The nested agent's OWN conversation, trimmed from the front, ending in a report request.

        Returns (messages, rendered_prompt, dropped_turns).

        A report turn is a COMPRESSION of work the model can see, so a nested agent must report over
        its own episode (the findings it received plus the turns it wrote), not over its short
        post-`### RETURN` block -- that would force it to expand a stub it cannot justify.

        Trimmed because the episode is budgeted to fill its own window, so appending a report request
        overflows and `_budgeted_generate` would tail-truncate it, silently dropping the system
        prompt. Instead the system prompt and the LAST turn (the final evidence and conclusion) are
        always kept and the oldest turns are dropped until it fits, so what remains is a real
        subsequence rather than a synthesized one. `dropped_turns` records how much went.
        """
        tok = self._tok_by_role["subagent"]
        head = [{"role": "system", "content": st.system_prompt}] if st.system_prompt.strip() else []
        tail = [{"role": "user", "content": report_prompt}]

        def build(kept):
            msgs = (
                head
                + [
                    m
                    for t in kept
                    for m in ({"role": "user", "content": t["user"]}, {"role": "assistant", "content": t["assistant"]})
                ]
                + tail
            )
            return msgs, self.render(msgs, role="subagent")

        if not st.turns:  # degenerate episode: nothing to report on
            msgs, rendered = head + tail, self.render(head + tail, role="subagent")
            return msgs, rendered, 0
        # leave room for the report generation itself; mirrors _budgeted_generate's arithmetic
        room = self.subagent_context_length - self.min_new_tokens - self.eos_reserve
        for drop in range(len(st.turns)):
            msgs, rendered = build(st.turns[drop:])
            if len(tok(rendered, add_special_tokens=False)["input_ids"]) <= room:
                return msgs, rendered, drop
        # even the final turn alone does not fit; hand it over and let _budgeted_generate clamp
        msgs, rendered = build(st.turns[-1:])
        return msgs, rendered, len(st.turns) - 1

    def _run_nested_subagents(self, tasks: List[str], phase: str):
        """depth>=2: each task runs a NESTED EPISODE OF THE SAME HARNESS, one depth less.

        Recursive delegation (RAO-style; Gandhi et al., arXiv:2605.06639): a subagent is not a
        different kind of thing from the agent that spawned it — it is the same agent (same system
        prompt, same schedule, same fan-out; see compiler.derive_subspec) working on its task as if
        that task were the problem. Its own
        subagents sit one depth lower, and the recursion bottoms out at depth 1 in the ordinary
        two-turn solve -> report leaves, which are untouched.

        The nested agent then takes ONE report turn on the SAME prompt the leaves use, inside its own
        conversation (see `_nested_report_messages`). That keeps the parent's `### SUBAGENT RESULTS`
        block the same SHAPE at every depth: without it the parent reads a `### RESULT` block at
        depth 1 and a bare `### RETURN` block at depth 2, and the comparison confounds "my subagents
        got better" with "my context changed format". Reporting inside its own conversation also
        keeps the report a COMPRESSION of work the model can see, which is what a leaf's report turn is.
        """
        if not tasks:
            return [], []
        sub_spec = derive_subspec(self.spec)
        # Carry the parent's ACTUAL subagent prompt bytes down. compile_spec regenerates the
        # compiler defaults, so a run using the training-prompt splice (every published eval
        # does) would otherwise send spliced prompts to the root's leaves and unspliced ones to the
        # nested leaves — two prompt families inside one cell.
        sub_compiled = replace(
            compile_spec(sub_spec),
            subagent_solve_template=self.compiled.subagent_solve_template,
            subagent_report_prompt=self.compiled.subagent_report_prompt,
        )
        # Budgets are pinned from THIS runner's RESOLVED values, never from the sub-spec's own fields:
        # a nested episode IS a subagent, so its root window is this runner's subagent window.
        # Inheriting config["root_context_length"] would give it the root window instead, and reading
        # sub_spec (built from SPEC fields) would discard every CLI budget override for the whole
        # nested subtree -- vLLM would then be sized for one budget and prompted against another.
        nested_config = {
            **self.config,
            "n": 1,
            "model_tag": self.subagent_model_tag or self.model_tag,
            "root_context_length": self.subagent_context_length,
            "subagent_context_length": self.subagent_context_length,
            "root_gen_cap": self.root_gen_cap,
            "subagent_solve_budget": self.subagent_solve_budget,
        }
        # A nested episode is a SUBAGENT from this agent's view, so it runs entirely on the subagent
        # model (its own root turns AND its leaves). Single-model runs: subagent_* alias the root.
        nested = MetaHarnessRolloutGenerator(
            sub_spec,
            self.subagent_generate_fn,
            self.subagent_tokenizer,
            nested_config,
            _compiled=sub_compiled,
            subagent_generate_fn=self.subagent_generate_fn,
            subagent_tokenizer=self.subagent_tokenizer,
        )
        nested.request_logger = self.request_logger  # nested prompts stay auditable too
        tag = f"d{sub_spec.depth}"
        batch = [{"problem": t, "problem_id": f"sub{i}", "label": ""} for i, t in enumerate(tasks)]
        states = nested.generate_rollouts(batch, phase_prefix=f"{phase}_{tag}_")

        # ---- the report turn: one batched call, inside each agent's own conversation --------------
        report_prompt = self.compiled.subagent_report_prompt
        built = [self._nested_report_messages(st, report_prompt) for st in states]
        reports = self._budgeted_generate(
            [b[1] for b in built], 1, self.subagent_context_length, f"{phase}_{tag}_report", role="subagent"
        )

        subs = []
        for i, (t, st) in enumerate(zip(tasks, states)):
            msgs, _, dropped = built[i]
            # `messages` is the conversation that ACTUALLY produced the report: the agent's own
            # episode (trimmed from the front if it did not fit) ending in the report exchange. It is
            # therefore NOT the 4-message leaf shape — a nested agent is not a leaf, and pretending
            # otherwise would hand every downstream script a plausible-looking fake solve trace.
            # Consumers tell them apart by `depth` / the presence of `nested_episode`, which carries
            # the full untrimmed episode.
            subs.append(
                self._sub_record(
                    t,
                    msgs + [{"role": "assistant", "content": reports[i]}],
                    # NOT `terminated_by == "return"`. For a leaf, returned=True means "self-terminated
                    # during solve, 2 messages, no report turn" — finalize_meta checks exactly that
                    # assistant-message count. A nested agent always takes the report turn, so it is
                    # False here; how its episode ended is recorded under nested_episode.terminated_by.
                    returned=False,
                    depth=self.spec.depth,
                    extra={
                        "nested_subagents": [s for turn in st.turns for s in turn["subagents"]],
                        "nested_episode": {
                            "spec_depth": sub_spec.depth,
                            "messages": st.history_messages(),
                            "n_turns": len(st.turns),
                            "terminated_by": st.terminated_by,
                            "parse_failed": st.parse_failed,
                            # how many of the OLDEST turns the report call could not fit; >0 means the
                            # reporter saw a suffix of its episode, so trimming stays measurable
                            "report_dropped_turns": dropped,
                        },
                    },
                )
            )
        return list(reports), subs

    def _run_turn_subagents(self, rollouts: List[MetaRolloutState], phase: str):
        """Run each rollout's LAST turn's tasks; attach subagent dicts; return grouped reports."""
        cur = [st.turns[-1] for st in rollouts]
        flat = [(ri, t) for ri, turn in enumerate(cur) for t in turn["tasks"]]
        flat_tasks = [t for _, t in flat]
        if self.spec.depth >= 2:
            reports, subs = self._run_nested_subagents(flat_tasks, phase)
        else:
            reports, subs = self._run_leaf_subagents(flat_tasks, phase)
        grp: List[List[str]] = [[] for _ in rollouts]
        for (ri, _), rep, sub in zip(flat, reports, subs):
            sub["type"] = cur[ri]["type"]
            cur[ri]["subagents"].append(sub)
            grp[ri].append(rep)
        return grp

    # ------------------------------------------------------------------ turn drivers
    def _first_user(self, problem: str, problem_id: str, template: str) -> str:
        kwargs = {"problem": problem}
        if "{previous_attempts}" in template:
            kwargs["previous_attempts"] = self.start_context_map.get(str(problem_id), NO_PRIOR_WORK)
        return fill(template, **kwargs)

    # ---------------- scheduled (every library spec) ----------------
    def _run_scheduled(
        self, rollouts: List[MetaRolloutState], problems, problem_ids, n: int, phase_prefix: str
    ) -> None:
        turns = self.compiled.scheduled_turns
        for ti, ct in enumerate(turns):
            phase = f"{phase_prefix}{ct.label}{ti + 1}"
            if ti == 0:
                # one prompt per PROBLEM, n samples -> branch onto the n rollouts
                users = [self._first_user(p, pid, ct.template) for p, pid in zip(problems, problem_ids)]
                prompts = [
                    self.render(rollouts[qi * n].history_messages() + [{"role": "user", "content": users[qi]}])
                    for qi in range(len(problems))
                ]
                outs = self._budgeted_generate(prompts, n, self.root_context_length, phase, max_gen=self.root_gen_cap)
                for qi in range(len(problems)):
                    for s in range(n):
                        st = rollouts[qi * n + s]
                        text = outs[qi * n + s]
                        self._ingest_scheduled_turn(st, ct, users[qi], text)
            else:
                users = []
                for st in rollouts:
                    prev = st.turns[-1]
                    results = self.format_subagent_results(prev["tasks"], prev["_reports"])
                    users.append(fill(ct.template, subagent_results=results))
                prompts = [
                    self.render(st.history_messages() + [{"role": "user", "content": u}])
                    for st, u in zip(rollouts, users)
                ]
                outs = self._budgeted_generate(prompts, 1, self.root_context_length, phase, max_gen=self.root_gen_cap)
                for st, u, text in zip(rollouts, users, outs):
                    self._ingest_scheduled_turn(st, ct, u, text)
            # subagents for this turn (delegating turns only)
            if ct.action == "delegate":
                grp = self._run_turn_subagents(rollouts, phase)
                for st, reps in zip(rollouts, grp):
                    st.turns[-1]["_reports"] = reps
            else:
                for st in rollouts:
                    st.turns[-1]["_reports"] = []
        # Termination: the schedule guarantees the last turn is a return turn, but we record
        # HOW it ended. Return-everywhere specs steer the model to emit ### RETURN on that turn;
        # when it does, that is a genuine return action (record "return"). Any run where the model
        # failed to emit the marker ends by "schedule".
        last_ct = turns[-1]
        for st in rollouts:
            st.done = True
            emitted_return = last_ct.action == "return" and parse_return(st.turns[-1]["assistant"]) is not None
            st.terminated_by = "return" if emitted_return else "schedule"
            if emitted_return:
                st.turns[-1]["returned"] = True
            for t in st.turns:
                t.pop("_reports", None)

    def _ingest_scheduled_turn(self, st: MetaRolloutState, ct, user: str, text: str) -> None:
        if ct.action == "delegate":
            tasks, pf = parse_tasks(text, max_tasks=ct.max_tasks)
        else:
            tasks, pf = [], False
        m = STRATEGY_LINE_RE.search(text or "")
        choice = m.group(1).strip() if m else None
        if choice and _PLACEHOLDER_RE.match(choice):
            choice = None  # skeleton echo, not a real declaration
        st.add_turn(ct.label, user, text, ct.answering, tasks, pf, strategy_choice=choice)

    # ---------------- dynamic (schedule=None; no library spec) ----------------
    def _run_dynamic(self, rollouts: List[MetaRolloutState], problems, problem_ids, n: int, phase_prefix: str) -> None:
        dyn = self.compiled.dyn_templates
        spec = self.spec
        max_turns = spec.max_turns

        # ---- turn 1 (branch n rollouts per problem) ----
        users = [self._first_user(p, pid, dyn["first"]) for p, pid in zip(problems, problem_ids)]
        prompts = [
            self.render(rollouts[qi * n].history_messages() + [{"role": "user", "content": users[qi]}])
            for qi in range(len(problems))
        ]
        outs = self._budgeted_generate(
            prompts, n, self.root_context_length, f"{phase_prefix}dyn1", max_gen=self.root_gen_cap
        )
        for qi in range(len(problems)):
            for s in range(n):
                st = rollouts[qi * n + s]
                self._ingest_dynamic_turn(st, users[qi], outs[qi * n + s], turn_index=1)

        # subagents for wave 1
        active = [st for st in rollouts if not st.done]
        self._dynamic_wave_subagents(active, f"{phase_prefix}dyn1")

        # ---- turns 2..max_turns ----
        for ti in range(2, max_turns + 1):
            active = [st for st in rollouts if not st.done]
            if not active:
                break
            forced = ti == max_turns
            users_w, gen_states = [], []
            for st in active:
                prev = st.turns[-1]
                if forced:
                    base = self.format_subagent_results(prev["tasks"], prev["_reports"]) if prev["tasks"] else ""
                    u = ("### SUBAGENT RESULTS\n" + base + "\n\n") if base else ""
                    u += dyn["forced_return"]
                elif prev["tasks"]:
                    u = fill(
                        dyn["after_results"],
                        subagent_results=self.format_subagent_results(prev["tasks"], prev["_reports"]),
                    )
                else:
                    u = dyn["nudge"]
                users_w.append(u)
                gen_states.append(st)
            prompts = [
                self.render(st.history_messages() + [{"role": "user", "content": u}])
                for st, u in zip(gen_states, users_w)
            ]
            outs = self._budgeted_generate(
                prompts, 1, self.root_context_length, f"{phase_prefix}dyn{ti}", max_gen=self.root_gen_cap
            )
            for st, u, text in zip(gen_states, users_w, outs):
                self._ingest_dynamic_turn(st, u, text, turn_index=ti, forced=forced)
            self._dynamic_wave_subagents([st for st in gen_states if not st.done], f"{phase_prefix}dyn{ti}")

        for st in rollouts:
            if not st.done:  # only when max_turns == 1: turn 1 is never the forced turn
                st.done = True
                st.terminated_by = "ceiling"
            for t in st.turns:
                t.pop("_reports", None)

    def _dynamic_wave_subagents(self, active: List[MetaRolloutState], phase: str) -> None:
        delegating = [st for st in active if st.turns[-1]["tasks"]]
        if delegating:
            grp = self._run_turn_subagents(delegating, phase)
            for st, reps in zip(delegating, grp):
                st.turns[-1]["_reports"] = reps
        for st in active:
            st.turns[-1].setdefault("_reports", [])

    def _ingest_dynamic_turn(
        self, st: MetaRolloutState, user: str, text: str, turn_index: int, forced: bool = False
    ) -> None:
        spec = self.spec
        ret = parse_return(text)
        if spec.depth == 0:
            tasks: List[str] = []  # no delegation available; TASK lines are inert text
        else:
            tasks, _ = parse_tasks(text, max_tasks=spec.fanout[1])
        mixed = ret is not None and bool(tasks)
        if mixed:
            st.mixed_action = True
            tasks = []  # RETURN wins (commit semantics)
        honor_return = ret is not None and (turn_index >= spec.min_turns_before_return or forced)
        if ret is not None and not honor_return:
            # early return before the floor: treat as a plain reasoning turn (recorded)
            tasks = []
        # every dynamic turn is an answering turn: the provisional mandate applies per turn,
        # and grading uses answering_turns generically (last one = final).
        st.add_turn("dyn", user, text, answering=True, tasks=tasks, parse_failed=False, returned=honor_return)
        if honor_return:
            st.done = True
            st.terminated_by = "return" if not forced else ("return" if ret is not None else "ceiling")
        elif forced:
            st.done = True
            st.terminated_by = "ceiling"

    # ------------------------------------------------------------------ entry point
    def generate_rollouts(self, prompts_batch: List[Dict[str, Any]], phase_prefix: str = "") -> List[MetaRolloutState]:
        problems = [d["problem"] for d in prompts_batch]
        problem_ids = [str(d["problem_id"]) for d in prompts_batch]
        labels = [d["label"] for d in prompts_batch]
        answer_schemas = [d.get("answer_schema") for d in prompts_batch]
        n = self.n_samples_per_problem

        rollouts: List[MetaRolloutState] = []
        for qi, p in enumerate(problems):
            for s in range(n):
                rollouts.append(
                    MetaRolloutState(
                        p,
                        problem_ids[qi],
                        self.rollout_id_offset + s,
                        labels[qi],
                        self.compiled,
                        system_prompt=self.compiled.system_prompt,
                        model_tag=self.model_tag,
                        context_overflow_policy=self.context_overflow_policy,
                        subagent_report_context_policy=self.subagent_report_context_policy,
                        answer_schema=answer_schemas[qi],
                    )
                )

        if self.compiled.scheduled_turns is not None:
            self._run_scheduled(rollouts, problems, problem_ids, n, phase_prefix)
        else:
            self._run_dynamic(rollouts, problems, problem_ids, n, phase_prefix)
        return rollouts
