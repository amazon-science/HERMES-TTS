"""A deterministic stand-in for the policy, so every harness mechanism can be run on a CPU.

The backend contract is the whole seam: `generate_fn(prompts, n, caps) -> list[str]` of length
`len(prompts) * n`, prompt-major. That is all a vLLM engine or a Bedrock client provides, so a
scripted model that honours the same contract exercises the real harness code — turn scheduling,
delegation, digesting, budgeting, record building and grading — with no GPU and no API key.

It replies by looking for the instruction text the compiler emits, which means it also acts as a
check on the prompts themselves: if a template stops asking for `TASK:` lines, the scripted model
stops producing them and the mechanism tests fail rather than silently passing.
"""

from __future__ import annotations

import re

#: Markers that identify what a rendered prompt is asking for. Keyed to the compiled templates
#: (meta_harness/compiler.py) and the shared subagent prompts (harness/prompts/*.txt).
_DELEGATE = 'Begin each line with "TASK:"'
_RETURN = 'Begin your reply with "### RETURN"'
_SUBAGENT_REPORT = "Report the result of the task you just solved"
_SUBAGENT_SOLVE = "Solve the task carefully"
_DIGEST = "Write the updated summary now"
_INLINE = "Please reason step by step"


class ScriptedModel:
    """Protocol-correct replies for every prompt kind the harness can send.

    answer          what every boxed answer will be; set it to a problem's gold to drive reward 1.
    tasks_per_turn  how many `TASK:` lines a delegating turn emits, which is what the fan-out cap
                    clamps, so a value above the cap is how you test that the cap is enforced.
    """

    def __init__(self, answer: str = "42", tasks_per_turn: int = 3):
        self.answer = answer
        self.tasks_per_turn = tasks_per_turn
        #: every prompt seen, in order, so a test can assert on what the harness actually sent
        self.seen: list[str] = []

    # -- the backend contract ---------------------------------------------------------------------
    def __call__(self, prompts, n, caps, **_kwargs):
        assert len(caps) == len(prompts), f"caps/prompts length mismatch: {len(caps)} vs {len(prompts)}"
        self.seen.extend(prompts)
        return [self.reply(p) for p in prompts for _ in range(n)]

    # -- one reply per prompt kind ----------------------------------------------------------------
    def reply(self, prompt: str) -> str:
        if _DIGEST in prompt:
            return self._digest(prompt)
        if _SUBAGENT_REPORT in prompt:
            return self._report()
        if _SUBAGENT_SOLVE in prompt:
            return "I work the task step by step and reach a value I then double-check."
        if _RETURN in prompt:
            return f"### RETURN\nThe subagents agree.\n\\boxed{{{self.answer}}}"
        if _DELEGATE in prompt:
            return self._delegate(prompt)
        if _INLINE in prompt:
            return f"Step by step, the value is \\boxed{{{self.answer}}}."
        raise AssertionError(f"scripted model does not recognise this prompt:\n{prompt[-600:]}")

    def _delegate(self, prompt: str) -> str:
        lines = ["I delegate independent attempts so I can cross-check them."]
        # A delegating turn carries a provisional boxed answer from step 2 on; the template asks for
        # it with this instruction, so keying off the text keeps the reply valid for either step.
        if "Always provide the best provisional answer" in prompt:
            lines = ["### ANSWER", "Two subagents agree.", f"\\boxed{{{self.answer}}}"] + lines
        lines.append("### TASKS")
        lines += [f"TASK: Solve the whole problem independently, attempt {i + 1}." for i in range(self.tasks_per_turn)]
        return "\n".join(lines)

    def _report(self) -> str:
        return (
            "### RESULT\n"
            "Scope: solved the delegated task in full.\n"
            "Finding: the computation is consistent on a second pass.\n"
            f"Answer: \\boxed{{{self.answer}}}"
        )

    def _digest(self, prompt: str) -> str:
        # Echo whether a previous digest was visible, so a chained run can be shown to carry state.
        prior = "building on my previous summary" if "### PREVIOUS SUMMARY" in prompt else "starting fresh"
        return (
            f"I have been solving this problem, {prior}. I delegated independent attempts and they "
            f"agreed.\n\nMy current best answer is {self.answer}; what remains is an independent check "
            f"of the final arithmetic."
        )


def count_tasks(text: str) -> int:
    """How many TASK: lines a turn emitted -- the same parse the runtime uses."""
    return len(re.findall(r"^\s*TASK\s*:\s*\S", text, re.IGNORECASE | re.MULTILINE))
