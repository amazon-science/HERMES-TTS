"""Task adapters: the task-specific answer contract, factored out of the harness.

The harness prompts are task-agnostic; an adapter supplies every task-specific string:
  - role_noun:            what kind of problems ("math problems", "coding problems")
  - answer_format_line:   how a final/provisional answer must be formatted
  - answer_placeholder:   rendered inside output skeletons (L3/L2)
  - provisional_mandate:  the per-answering-turn line (LOAD-BEARING: softening the boxing
                          mandate collapsed the 4B — see EXPERIMENT journal lesson L1)
  - domain_word:          adjective for "reasoning"/"work" ("mathematical", "coding")

Grading stays with the adapter's downstream: math_boxed keeps records compatible with
inference/evaluation.py (last \\boxed{} + math_verify) unchanged. A future livecodebench
adapter swaps in a code-block contract + test-based grading without touching harness text.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AnswerAdapter:
    name: str
    role_noun: str  # "math problems"
    domain_word: str  # "mathematical"
    answer_noun: str  # how a committed answer is referred to ("boxed answer")
    answer_format_line: str  # one sentence stating the required answer format
    answer_placeholder: str  # skeleton placeholder for the final answer
    provisional_mandate: str  # per-answering-turn mandate (invariant across the ladder)

    def fields(self) -> dict:
        """Placeholder map for formatting strategy/prompt text ({answer_noun} etc.)."""
        return {"answer_noun": self.answer_noun, "domain_word": self.domain_word, "role_noun": self.role_noun}


MATH_BOXED = AnswerAdapter(
    name="math_boxed",
    role_noun="math problems",
    domain_word="mathematical",
    answer_noun="boxed answer",
    answer_format_line="Put the answer in \\boxed{}.",
    answer_placeholder="\\boxed{<final answer>}",
    provisional_mandate=("Always provide the best provisional answer. Put it in \\boxed{}."),
)

ADAPTERS = {a.name: a for a in (MATH_BOXED,)}


def get(name: str) -> AnswerAdapter:
    return ADAPTERS[name]
