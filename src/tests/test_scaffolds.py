"""RSA and the DeepSeekMath agent -- the two foreign harnesses of Tab. 6.

Both workers build their vLLM engine inline, so the loop itself needs a GPU (see
`tests/smoke_gpu.sh`). What is checkable on a CPU is the part that decides what those loops
DO: the published prompt shapes, and the scoring and extraction that drive selection. A silent
change to any of them would move the Tab. 6 numbers without failing anything else.
"""

from __future__ import annotations

import scaffold_common as sc

CANDIDATES = [
    "By direct expansion the value is \\boxed{42}.",
    "Using symmetry instead, I also get \\boxed{42}.",
    "A counting argument gives \\boxed{41}.",
]


def test_rsa_aggregate_shows_every_candidate():
    """RSA replaces each member while looking at k others, so all k must reach the prompt."""
    prompt = sc.rsa_aggregate_prompt("What is 6 times 7?", CANDIDATES)
    assert "What is 6 times 7?" in prompt
    for cand in CANDIDATES:
        assert cand in prompt, "a candidate was dropped from the aggregation prompt"


def test_rsa_summarize_prompt_is_the_compaction_step():
    """The paper uses RSA's own summarizer to compact candidates before aggregating."""
    prompt = sc.rsa_summarize_prompt()
    assert prompt.strip(), "the summarizer prompt is empty"


def test_dsm_prompts_carry_their_inputs():
    """Generate -> verify -> refine. Each stage must actually see what it is judging."""
    problem = "What is 6 times 7?"
    solution = CANDIDATES[0]
    assert problem in sc.dsm_generation_prompt(problem)

    verify = sc.dsm_verify_prompt(problem, solution)
    assert problem in verify and solution in verify

    block = sc.dsm_candidates_block(solution, ["The expansion step is wrong."])
    assert solution in block and "expansion step is wrong" in block
    assert block in sc.dsm_refine_prompt(problem, block)


def test_answers_agree_is_value_equality_not_string_equality():
    """Selection depends on this: 042 and 42 are one answer, 41 is not."""
    assert sc.answers_agree("42", "042")
    assert sc.answers_agree("42", "42")
    assert not sc.answers_agree("41", "42")


def test_extract_solution_and_self_eval():
    """DSM reads a verdict out of the verifier's own text; an unreadable one must not score."""
    assert "42" in sc.extract_solution(CANDIDATES[0])
    assert sc.extract_self_eval("nothing structured here") is None


def test_harness_agreement_score_ranks_agreement_above_disagreement():
    """The score is what promotes a member, so it has to move with agreement."""
    agree = sc.harness_agreement_score(CANDIDATES[0], "42")
    disagree = sc.harness_agreement_score(CANDIDATES[2], "42")
    if agree is None or disagree is None:
        # The scorer is allowed to abstain; it must then abstain on both, not score one silently.
        assert agree is None and disagree is None
    else:
        assert agree > disagree, f"agreement scored {agree} vs disagreement {disagree}"
