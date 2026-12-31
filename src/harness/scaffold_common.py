"""Shared pieces for the RSA and DSM-Agent scaffolds.

Two published test-time scaffolds, used here as cross-harness generalization probes in the manner
of Reasoning Cache Sec. 7.4 (arXiv:2602.03773v2):

  RSA        Recursive Self-Aggregation, arXiv:2509.26626
  DSM Agent  DeepSeekMath-v2 style verify-and-refine, arXiv:2511.22570

Hermes is deliberately NOT part of either one: no subagents, no digest, no strategy menu,
no rolling cache. Every scaffold call is a plain single-turn conversation and the scaffold's state
lives in Python.

Two rules shaped this file. NOTHING IS INVENTED -- every prompt here is the published one, and the
only values we chose are token caps, which are caps rather than mechanisms. And EVERYTHING FITS
8192, the window the checkpoints were trained and saved at: a candidate is either shown in full or
replaced by a model-written summary, never truncated mid-text. Each worker's `preflight()` proves
that arithmetic per arm before the run starts, and in the summarise arm the binding constraint is
the COMPRESSION call rather than the aggregation call, because it must hold the aggregation prompt
AND the whole solution AND the summary.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from dataset_io import OPTIONAL_RECORD_FIELDS
from evaluation import extract_boxed

# Slack reserved for the rendered chat template plus each prompt's own section headers, so a
# prompt we computed as fitting cannot overrun. Measured with the Qwen3-4B-Instruct-2507 tokenizer,
# the wrapped boilerplate is: RSA aggregate 114 (k=2) / 126 (k=4), DSM refine 109, DSM verify 262,
# the compression call 181 (summarise) / 211 (report). 320 covers the worst of those.
TEMPLATE_SLACK = 320

# Same instruction as single_shot.py, so a scaffold's initial population comes from exactly the
# same distribution as the inline baseline it gets compared against.
INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."


class BudgetError(RuntimeError):
    """A prompt plus its generation does not fit the context window."""


def fit_budget(context_length: int, prompt_tokens: int, gen_cap: int, min_new_tokens: int = 256) -> int:
    """Return the generation cap that actually fits, shrinking gen_cap if the prompt ran long.

    Fail-closed: if not even min_new_tokens fits, the caller's budget is wrong and the run should
    stop rather than paper over it. (Contrast `fixed._budgeted_generate`, which fails OPEN --
    it truncates the prompt and warns. They are not interchangeable.)

    vLLM does not drop an over-long request: it raises only when the prompt ALONE reaches
    max_model_len, and otherwise caps generation and reports finish_reason="length". So the real
    exposure is UNLOGGED TRUNCATION, which is why both workers count finish_reason=="length".
    """
    room = context_length - prompt_tokens
    if room < min_new_tokens:
        raise BudgetError(
            f"prompt of {prompt_tokens} tokens leaves {room} < min_new_tokens={min_new_tokens} "
            f"in a {context_length}-token window; lower the generation cap"
        )
    return min(gen_cap, room)


def request_seed(base_seed: int, *parts) -> int:
    """A distinct, reproducible per-request sampling seed.

    vLLM's `SamplingParams.seed` is PER REQUEST, so same prompt + same seed returns the same text.
    RSA issues one n=1 request per population member and with M=8, k=2 there are only 28 candidate
    pairs, so members frequently draw the same pair and come back identical: the population
    collapses and nothing logs it. Seeding from position in the experiment rather than a global
    counter also keeps every draw reproducible across resumes and across a different worker count.
    """
    h = hashlib.sha256((":".join([str(base_seed), *map(str, parts)])).encode()).digest()
    # vLLM validates the seed fits a signed 64-bit int; 2**31 is comfortably inside that and
    # leaves no doubt about platform-dependent overflow.
    return int.from_bytes(h[:4], "big") % (2**31)


def render_user(content: str, tokenizer, use_think: bool = False) -> str:
    """Wrap one user message in the model's chat template.

    Every scaffold call is a fresh single-turn conversation. No scaffold state is carried in the
    message history; that is what keeps these harnesses separate from Hermes.
    """
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=use_think,
    )


def render_conversation(messages: list[dict], tokenizer, use_think: bool = False) -> str:
    """Wrap a multi-message conversation in the chat template, ready for generation.

    Needed for the subagent-style arm, where the report call has to see the solve it is
    reporting on, exactly as it does inside our harness.
    """
    return tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False, enable_thinking=use_think
    )


def solve_prompt(problem: str) -> str:
    """Initial-population prompt: byte-identical to the inline single-shot baseline."""
    return f"{problem}\n\n{INSTRUCTION}"


# ---------------------------------------------------------------------------------------------
# Our own subagent prompts, for the subagent-style arm
# ---------------------------------------------------------------------------------------------
# Read from disk rather than retyped ON PURPOSE, so this arm sends exactly what the training and
# eval paths send; tests/test_subagent_prompt_parity.py holds the compiler's copies equal to these files.
_PROMPT_DIR = Path(__file__).resolve().parent / "prompts"


def subagent_solve_prompt(task: str) -> str:
    """Our trained subagent solve prompt, with the problem as the task."""
    template = (_PROMPT_DIR / "subagent_solve_prompt.txt").read_text()
    return template.replace("{task}", task.strip())


def subagent_report_prompt() -> str:
    """Our trained subagent report prompt: asks for a short self-contained RESULT block."""
    return (_PROMPT_DIR / "subagent_report_prompt.txt").read_text()


# RSA's OWN candidate-summarisation prompt, from the released implementation
# (github.com/rsa-llm/RSA, `summarize_candidates_inplace`, enabled by `--summarize-cot`).
#
# Using RSA's prompt rather than one of ours keeps the arm RSA, and keeps it fair to the base model,
# which never saw our `### TASK ` / `### RESULT ` scaffolding. Note what it asks to PRESERVE -- the
# approach, key steps, intermediate results and the dead ends -- against our report prompt's
# "Include only the decisive findings, not the full derivation." That difference is exactly what the
# summarize-vs-report pair measures.
def rsa_summarize_prompt() -> str:
    return (
        "Summarize the solution into a concise chain-of-thought style outline that preserves all "
        "important information required to continue refinement later: the main approach(es), key "
        "steps/equations, useful intermediate results, and any mistakes or dead ends. Compress it "
        "while keeping the essential structure. If the candidate included a final answer, retain "
        "it at the end in \\boxed{ }."
    )


# ---------------------------------------------------------------------------------------------
# RSA aggregation prompt
# ---------------------------------------------------------------------------------------------
# From RSA Appendix G (arXiv:2509.26626, CC BY 4.0; Jain et al.), math branch, following the released
# implementation at github.com/rsa-llm/RSA. Three things a reader will otherwise trip on:
#   * the paper's TYPESET listing omits the f-prefix in the k==1 branch, so `{format_hint}` would
#     render as a literal placeholder. We substitute, matching the released code, not the typo.
#   * RSA's `aggregate_prompt(query, ...)` takes the ORIGINAL QUERY, which upstream's own comment
#     says "also contains the formatting instructions" -- so the boxing instruction rides inside the
#     `Problem:` block every round. Callers MUST pass `solve_prompt(problem)`, not the bare problem.
#   * ⚠️ ONE KNOWN DEVIATION, left in deliberately: the k>1 branch below is missing the space before
#     "End with the final result", so it renders `...attempt a different strategy.End with...`. The
#     k==1 branch has it, so this is ours, not upstream's. It is NOT fixed here because every RSA
#     number in the paper was measured with this string and prompt text is behaviour -- changing it
#     would make the shipped code disagree with the published comparators. Fix it only together with
#     a re-measurement of the RSA arms.
_FORMAT_HINT = "\\boxed{}"


def rsa_aggregate_prompt(problem: str, candidates: list[str]) -> str:
    """RSA's aggregation prompt (k > 1), or its self-refinement prompt (k == 1)."""
    parts: list[str] = []
    if len(candidates) == 1:
        parts.append(
            "You are given a math problem and a candidate solution. "
            "The candidate may be incomplete or contain errors. "
            "Refine this trajectory and produce an improved, higher-quality solution. "
            "If it is entirely wrong, attempt a new strategy. "
            f"End with the final result in {_FORMAT_HINT}.\n"
        )
    else:
        parts.append(
            "You are given a math problem and several candidate solutions. "
            "Some candidates may be incorrect or contain errors. "
            "Aggregate the useful ideas and produce a single, high-quality solution. "
            "Reason carefully; if candidates disagree, choose the correct path. "
            "If all are incorrect, then attempt a different strategy."
            f"End with the final result in {_FORMAT_HINT}.\n"
        )
    parts.append("Problem:\n")
    parts.append(problem.strip() + "\n")
    if len(candidates) == 1:
        parts.append("Candidate solution (may contain mistakes):\n")
        parts.append(f"---- Candidate ----\n{(candidates[0] or '').strip()}\n")
        parts.append(
            "Now refine the candidate into an improved solution. "
            f"Provide clear reasoning and end with the final answer in {_FORMAT_HINT}."
        )
    else:
        parts.append("Candidate solutions (may contain mistakes):\n")
        for i, cand in enumerate(candidates, 1):
            parts.append(f"---- Solution {i} ----\n{(cand or '').strip()}\n")
        parts.append(
            "Now write a single improved solution. Provide clear reasoning and end with the "
            f"final answer in {_FORMAT_HINT}."
        )
    return "\n".join(parts)


# ---------------------------------------------------------------------------------------------
# DSM-Agent verify / refine prompts
# ---------------------------------------------------------------------------------------------
# Built to DeepSeekMath-v2's Appendix A structure (arXiv:2511.22570). Every literal header and
# framing phrase below is the paper's, not ours, and the verifier's output is a SCORE in
# {0, 0.5, 1} -- what the paper specifies and what its "top-average-scoring proofs" rule needs.
#
# ONE HAZARD worth knowing. A.1 has the model emit `## Solution` and then `## Self Evaluation`
# ending in a BOXED self-assigned score, but we grade answer-based AIME/HMMT, where the graded
# channel is the LAST \boxed{} in the response. `extract_solution` therefore splits on the
# `## Self Evaluation` header before anything is graded or verified, so the self-score can never be
# mistaken for the model's answer.
_DSM_RUBRIC = (
    "- If the solution is completely correct, with all steps executed properly and clearly "
    "demonstrated, then the score is 1\n"
    "- If the solution is generally correct, but with some details omitted or minor errors, then "
    "the score is 0.5\n"
    "- If the solution does not actually address the required problem, contains fatal errors, or "
    "has severe omissions, then the score is 0\n"
    # Keep this bullet WHOLE. "and definitely not with a score of 1" is the rubric's only explicit
    # downward-calibration lever, and an inflated score both ends the search early (a member scoring
    # 1.0 trips the ceiling stop) and wins selection.
    "- Additionally, referencing anything from any paper does not save the need to prove the "
    "reference. It's okay IF AND ONLY IF the solution also presents a valid proof of the reference "
    "argument(s); otherwise, if the solution omits the proof or if the proof provided is not "
    "completely correct, the solution should be scored according to the criteria above, and "
    "definitely not with a score of 1"
)

DSM_EVAL_OPENER = "Here is my evaluation of the solution:"
# The released code spells this "overal"; the paper's appendix spells it "overall". We emit the
# paper's spelling and accept both when parsing, so a model echoing either is understood.
DSM_SCORE_LEAD = "Based on my evaluation, the final overall score should be:"
_DSM_SCORE_LEAD_ALT = "Based on my evaluation, the final overal score should be:"

DSM_SOLUTION_HEADER = "## Solution"
DSM_SELF_EVAL_HEADER = "## Self Evaluation"


def dsm_generation_prompt(problem: str) -> str:
    """DeepSeekMath-V2 A.1: solve, then self-evaluate against the same rubric the verifier uses.

    The `## Solution` / `## Self Evaluation` structure is the load-bearing part. Upstream splits on
    those headers (utils.extract_solution), so the verifier grades a clean write-up rather than an
    exploratory chain of thought, and the boxed self-score never reaches the grader.
    """
    return (
        "## Instruction\n"
        "You will be given a problem to solve. The problem may ask for a proof of a statement, or "
        "ask for an answer; if it asks for an answer, your final solution should also be a rigorous "
        "proof of that answer being valid.\n\n"
        "Your solution will be rated according to the following evaluation instruction:\n\n"
        "```txt\n"
        f"{_DSM_RUBRIC}\n"
        "```\n\n"
        "You are expected to reason carefully about how to solve the given problem, evaluate your "
        "method according to the instruction, and refine your solution by fixing issues identified "
        "until you can make no further progress.\n\n"
        "To give a good final response, you should try your best to locate potential issues in your "
        "own (partial) solution according to the evaluation instruction above, and fix them as many "
        "as you can. Only when you fail to locate any issues in your solution should you score it "
        "with 1. If issues remain that you could not resolve, report them and score accordingly. "
        "The worst final response would provide a wrong solution but claim that it is correct. "
        "Remember! You CAN'T cheat! If you cheat, we will know, and you will be penalized!\n\n"
        "Your response should be in the following format:\n\n"
        f"{DSM_SOLUTION_HEADER}\n"
        "... // Your final solution here.\n\n"
        f"{DSM_SELF_EVAL_HEADER}\n"
        f"{DSM_EVAL_OPENER}\n"
        "... // Your evaluation of your own solution above.\n\n"
        f"{DSM_SCORE_LEAD}\n"
        "\\boxed{...} // where ... should be the final overall score (0, 0.5, or 1, and nothing "
        "else) based on the above criteria\n\n"
        "---\n\n"
        "Here is your task input:\n\n"
        "## Problem\n"
        f"{problem.strip()}\n"
    )


def harness_agreement_score(text: str, candidate_answer: str | None) -> float | None:
    """Score a candidate by whether an independent harness rollout reached the same answer.

    Hermes cannot be DSM's A.2 verifier, and not for want of prompt plumbing: asked to
    grade a solution 0 / 0.5 / 1, the root ignores the grading task and re-solves the problem. Its
    system prompt opens "You are a meta-agent for solving math problems", its subagents execute
    solve tasks, and its final turn asks for a boxed answer -- delegation does not turn a solver
    into a judge.

    So we score what it does produce: 1 when an independent rollout's answer matches the candidate,
    0 when it does not, which over n_v draws is the fraction of independent attempts backing the
    candidate. That is NOT A.2 and must never be reported as though it were -- A.2 grades the rigour
    of a written proof; this asks only whether an independent attempt lands in the same place.
    """
    got = extract_boxed(text)
    if got is None or candidate_answer is None:
        return None
    return 1.0 if answers_agree(got, candidate_answer) else 0.0


def answers_agree(got: str, want: str) -> bool:
    """Do two boxed answers name the same value? Deliberately narrower than the grader.

    Extraction is the grader's own brace-balanced `extract_boxed`, so both sides are parsed by the
    same code -- a private regex matching one level of nesting silently discards depth-2 answers like
    `\\boxed{-\\dfrac{3\\sqrt{3}}{14}}`. Comparison falls back to `int()` because a zero-padded gold
    (`073` against a candidate's `73`) is a real agreement, and 24 of the 238 pooled golds are padded.

    We deliberately do NOT call `math_verify` here: `evaluation.py` disables its internal timeouts
    because Pebble owns them there, so an inline call can run unboundedly on degenerate output, and
    this runs inside the generation loop where a hang costs the whole cell. Symbolic-only agreements
    therefore score 0 -- a false negative that under-credits the verifier rather than over-crediting
    it, and the resample loop absorbs part of it.
    """
    a, b = got.strip(), str(want).strip()
    if a == b:
        return True
    try:
        return int(a) == int(b)
    except (TypeError, ValueError):
        return False


def dsm_verify_prompt(problem: str, solution: str) -> str:
    """DeepSeekMath-V2 A.2, proof verification, with the literal response-format template.

    The template is load-bearing: a model with no format training follows surface structure. Given
    a four-line skeleton it produces a skeleton and reaches the boxed score; given prose it writes
    an open-ended essay and, at a verification cap barely larger than the object it must restate,
    never gets there.
    """
    return (
        "## Instruction\n"
        "Your task is to evaluate the quality of a solution to a problem. The problem may ask for a "
        "proof of statement, or ask for an answer. If finding an answer is required, the solution "
        "should present the answer, and it should also be a rigorous proof of that answer being "
        "valid.\n\n"
        "Please evaluate the solution and score it according to the following criteria:\n"
        f"{_DSM_RUBRIC}\n\n"
        "Please carefully reason out and analyze the quality of the solution below, and in your "
        "final response present a detailed evaluation of the solution's quality followed by your "
        "score. Therefore, your response should be in the following format:\n\n"
        f"{DSM_EVAL_OPENER}\n"
        "... // Your evaluation here. You are required to present in detail the key steps of the "
        "solution or the steps for which you had doubts regarding their correctness, and explicitly "
        "analyze whether each step is accurate: for correct steps, explain why you initially doubted "
        "their correctness and why they are indeed correct; for erroneous steps, explain the reason "
        "for the error and the impact of that error on the solution.\n\n"
        f"{DSM_SCORE_LEAD}\n"
        "\\boxed{...} // where ... should be the final overall score (0, 0.5, or 1, and nothing "
        "else) based on the above criteria\n\n"
        "---\n\n"
        "Here is your task input:\n\n"
        "## Problem\n"
        f"{problem.strip()}\n\n"
        "## Solution\n"
        f"{(solution or '').strip()}\n"
    )


def dsm_refine_prompt(problem: str, candidates_block: str) -> str:
    """DeepSeekMath-V2 A.4: the FULL generation prompt, then the candidates and their analyses.

    A.4 literally begins with `{proof_generation_prompt}`. A one-line solve prompt in its place
    would hide the rubric the refiner is scored against. That is the point of A.4 embedding A.1:
    generator and verifier share one rubric.
    """
    return (
        f"{dsm_generation_prompt(problem)}\n\n"
        "## Candidate Solution(s) to Refine\n"
        "Here are some solution sample(s) along with their correctness evaluation(s). You should "
        "provide a better solution by solving issues mentioned in the evaluation(s), or by "
        "re-using promising ideas mentioned in the solution sample(s), or by doing both.\n\n"
        f"{candidates_block}\n\n"
        "## Final Instruction\n"
        "Your final response should follow the format above, including a `## Solution` section "
        "followed by a `## Self Evaluation` section.\n"
    )


def dsm_candidates_block(solution: str, analyses: list[str]) -> str:
    """Upstream's labelled candidate block (main.py builds exactly these labels).

    The labels mark where the candidate ends and each critique begins; without them a 4B model has
    no such marker.
    """
    parts = [f"--- Solution 0 ---\n{(solution or '').strip()}"]
    for i, a in enumerate(analyses):
        parts.append(f"=== Evaluation {i} of Solution 0 ===\n{(a or '').strip()}")
    return "\n\n".join(parts)


def _normalize_prover_output(text: str) -> str:
    """Canonicalise bolded section headers to markdown, as upstream's helper does.

    A model that writes **Solution** instead of ## Solution would otherwise fail the split and lose
    its whole response.
    """
    out = (text or "").strip()
    out = re.sub(r"(^|\n)\s*\*\*\s*Solution\s*\*\*\s*\n", r"\n## Solution\n", out)
    out = re.sub(r"(^|\n)\s*\*\*\s*Self\s+Evaluation\s*\*\*\s*\n", "\n## Self Evaluation\n", out)
    out = re.sub(r"(^|\n)##\s*Solution\s*\n", r"\n## Solution\n", out)
    out = re.sub(r"(^|\n)##\s*Self\s+Evaluation\s*\n", "\n## Self Evaluation\n", out)
    return out.strip()


def extract_solution(text: str) -> str:
    """The `## Solution` section only, i.e. what upstream verifies and grades.

    Falls back to the whole text when the headers are absent, rather than raising the way upstream
    does. Upstream can afford to discard a non-compliant sample because it generates 128 per round;
    at our budget discarding would silently shrink the pool, and a degraded sample is still better
    scored than dropped. `dsm_format_ok` records which happened.
    """
    norm = _normalize_prover_output(text)
    if DSM_SELF_EVAL_HEADER in norm:
        norm = norm.split(DSM_SELF_EVAL_HEADER)[0]
    if DSM_SOLUTION_HEADER in norm:
        return norm.split(DSM_SOLUTION_HEADER, 1)[1].strip()
    return norm.strip()


def extract_self_eval(text: str) -> str | None:
    """The `## Self Evaluation` section, or None when the model did not emit one."""
    norm = _normalize_prover_output(text)
    if DSM_SELF_EVAL_HEADER not in norm:
        return None
    return norm.split(DSM_SELF_EVAL_HEADER, 1)[1].strip()


def dsm_format_ok(text: str) -> bool:
    """Did the generation actually follow A.1's two-section format?

    Reported per cell, because format compliance differs across our checkpoints and would otherwise
    be an invisible confound in any comparison.
    """
    norm = _normalize_prover_output(text)
    return DSM_SOLUTION_HEADER in norm and DSM_SELF_EVAL_HEADER in norm


def parse_dsm_score(text: str) -> float | None:
    """The LAST boxed value after the score lead-in, as upstream (main.py) reads it, else None.

    Anchoring on the lead-in matters, and returning None without it is a deliberately asymmetric
    choice. Scanning the whole text for any in-rubric value reads a verifier that restates the
    candidate's own `\\boxed{1}` as a score of 1, and AIME answers include 0 and 1 -- a false
    positive trips the ceiling stop and picks that answer, whereas a false negative merely drops one
    analysis, which the resample-until-parseable loop covers.
    """
    body = None
    for lead in (DSM_SCORE_LEAD, _DSM_SCORE_LEAD_ALT):
        pos = (text or "").rfind(lead)
        if pos >= 0:
            body = text[pos:]
            break
    if body is None:
        return None

    matches = re.findall(r"\\boxed\{([^{}]*)\}", body)
    if not matches:
        return None
    token = matches[-1].strip().rstrip(".")
    if token in ("1/2", "\\frac{1}{2}"):
        return 0.5
    try:
        value = float(token)
    except ValueError:
        return None
    return value if value in (0.0, 0.5, 1.0) else None


def to_record(item: dict, rollout_id: int, prompt_text: str, response: str, extra: dict | None = None) -> dict:
    """One gradeable rollout, schema-identical to single_shot.py's records.

    finalize.py dedups on (problem_id, rollout_id) and evaluation.py grades the last assistant
    turn, so emitting the final population this way needs no grading changes, and the per-source
    slices in compute_metrics give the AIME/HMMT split for free.
    """
    rec = {
        "problem_id": item["problem_id"],
        "problem": item["problem"],
        "answer": item["label"],
        **{f: item[f] for f in OPTIONAL_RECORD_FIELDS if f in item},
        "rollout_id": rollout_id,
        "root": {
            "messages": [
                {"role": "user", "content": prompt_text},
                {"role": "assistant", "content": response},
            ]
        },
        "subagents": [],
        "reward": None,
        "parse_failed": False,
    }
    if extra:
        rec.update(extra)
    return rec
