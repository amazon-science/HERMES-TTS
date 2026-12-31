"""Re-digest the frozen panel windows with a different digest WRITER or PROMPT (inference-only experiments).

The frozen-digest crossover serves every model the SAME digest text per (problem, chain): the untrained
baseline's digest of that chain's first window. A digest VARIANT keeps everything else fixed -- the same
window (the baseline's first-window root trajectory), the same rows, the same eval condition -- and changes
only how the digest text is written:

  v2_local   the same writer model (the baseline) with `digest_v2`, a short structured prompt, fed the root
             trajectory WITHOUT the root system prompt (whose `### RETURN` layout the 4B writer copies: 98% of
             `digest_v1` digests are a RETURN turn restated);
  v2_teacher a stronger writer (Sonnet 5) on the identical `digest_v2` input -- an upper bound on what a better
             writer can put in a short digest from the same window;
  v3_local   the baseline writer with `digest_v3` (a stronger prompt: an explicit Confidence line and a worked
             format example), fed a transcript with the harness's RETURN scaffolding also stripped.

All are asked for <= 100 words (v3s: <= 80) and gated at 120. Every digest must end on a \\boxed{} answer so
the scorer can label it right/wrong; a variant must not change the window's answer (the writer summarizes, it
does not re-solve), which `variant_stats` measures against the v1 digest.
"""

from __future__ import annotations

import copy
import hashlib
import re
from typing import Any, Callable, Dict, List, Optional

DIGEST_V2 = {
    "system": (
        "You write a SHORT progress note so that a fresh solver can continue this problem from your note "
        "alone. Use at most 100 words, as exactly these four labeled lines:\n"
        "Approaches: each approach that was tried and its status (completed, stopped where, or failed why).\n"
        "Verified: the key intermediate results (equations, values, lemmas) and whether each was checked.\n"
        "Doubts: what is unverified, contradictory, or still open.\n"
        "Answer: \\boxed{the solver's current best answer, exactly as the work states it} "
        "(confidence: high, medium or low).\n"
        "Summarize only: do not add new reasoning, do not re-solve, and do not change the answer."
    ),
    "user": (
        "### PROBLEM\n{problem}\n\n"
        "### PREVIOUS SUMMARY\n{previous_digest}\n\n"
        "### EPISODE TRANSCRIPT\n{transcript}\n\n"
        "Write the progress note now."
    ),
}
# digest_v3: v2's structure plus an explicit Confidence line and one short worked example (an invented recurrence
# problem; none of 2, 4, 10, 28, 82 is a gold answer on either served panel), fed a transcript stripped of the
# harness's RETURN scaffolding (strip_return_scaffold): the 4B writer copied that layout in 29-37% of v2s_local
# digests.
DIGEST_V3 = {
    "system": (
        "You write a SHORT progress note so that a fresh solver can continue this problem from your note "
        "alone. Use at most 100 words, as exactly these five labeled lines:\n"
        "Approaches: each approach that was tried and its status (completed, stopped where, or failed why).\n"
        "Verified: the key intermediate results (equations, values, lemmas) and whether each was checked.\n"
        "Doubts: what is unverified, contradictory, or still open.\n"
        "Confidence: high, medium or low -- how likely the current best answer is correct, judged only from the "
        "work above (for example, low if solvers disagreed or a check failed).\n"
        "Answer: \\boxed{the solver's current best answer, exactly as the work states it}\n"
        "Summarize only: do not add new reasoning, do not re-solve, and do not change the answer.\n\n"
        "Example of the format (for a different problem):\n"
        "Approaches: two solvers unrolled the recurrence a_n = 3a_(n-1) - 2 from a_1 = 2; both completed.\n"
        "Verified: a_2 = 4, a_3 = 10, a_4 = 28, a_5 = 82, each checked by substitution.\n"
        "Doubts: a closed form was proposed by one solver but not checked against a_5.\n"
        "Confidence: high\n"
        "Answer: \\boxed{82}"
    ),
    "user": DIGEST_V2["user"],
}
# digest_v3s: v3 with an 80-word target and nothing else changed, the single retry after v3_local failed only the
# length gate (AIME: 20% of digests over 120 words, gate <= 10%).
DIGEST_V3S = {
    "system": DIGEST_V3["system"].replace("Use at most 100 words", "Use at most 80 words"),
    "user": DIGEST_V3["user"],
}
if DIGEST_V3S["system"].count("at most 80 words") != 1 or "100" in DIGEST_V3S["system"]:
    raise RuntimeError("digest_v3s must differ from digest_v3 only in its word target")
TEMPLATES = {"v2": DIGEST_V2, "v3": DIGEST_V3, "v3s": DIGEST_V3S}
NO_PRIOR_WORK = "(none provided)"  # == chain.py's NO_PRIOR_WORK: first-window digests never have a prior digest
# WORD_CAP is the gate's length threshold (<= 10% of digests may exceed it; v3s's 80-word target leaves it at 120).
# The v2/v3 prompts ask for 100 words because, asked for 120, Sonnet 5 wrote a median of 118-122 words with 45-52%
# over 120 (variant v2_teacher: gate FAIL, never read by any model).
WORD_CAP = 120
GEN_CAP = 512  # tokens; ~2.1 tokens/word on these digests, so 120 words ~ 255 tokens


def without_system(record: Dict[str, Any]) -> Dict[str, Any]:
    """A copy of a chain record whose root conversation drops the system message(s)."""
    rec = copy.deepcopy(record)
    rec["root"]["messages"] = [m for m in rec["root"]["messages"] if m.get("role") != "system"]
    return rec


RETURN_MARKER = "### RETURN"  # == meta_harness/compiler.py RETURN_MARKER


def strip_return_scaffold(record: Dict[str, Any]) -> Dict[str, Any]:
    """without_system + the harness's own instruction scaffolding removed from the root conversation, keeping its
    CONTENT: each user turn is cut at its (last) `### INSTRUCTIONS` header (compiler.py puts every runtime field --
    PROBLEM, PRIOR WORK SUMMARY, SUBAGENT RESULTS -- first, then the static INSTRUCTIONS / STRATEGIES / OUTPUT
    skeleton), any remaining user line naming the RETURN marker is dropped (dynamic-path nudges; the scheduled
    3-turn episodes served here have none), and a root reply's `### RETURN` marker line is relabelled
    `(final report)`. No RETURN marker survives (asserted)."""
    rec = without_system(record)
    out = []
    for m in rec["root"]["messages"]:
        c = m["content"]
        if m["role"] == "user":
            cut = c.rfind("\n\n### INSTRUCTIONS")
            if cut >= 0:
                c = c[:cut].rstrip()
            c = "\n".join(ln for ln in c.split("\n") if RETURN_MARKER not in ln)
        elif m["role"] == "assistant":
            c = "\n".join("(final report)" if ln.strip() == RETURN_MARKER else ln for ln in c.split("\n"))
        if RETURN_MARKER in c:
            raise ValueError(f"RETURN marker survived the scaffold strip in a {m['role']} turn")
        out.append({**m, "content": c})
    rec["root"]["messages"] = out
    return rec


TRANSFORMS = {"v2": without_system, "v3": strip_return_scaffold, "v3s": strip_return_scaffold}


def render_messages(
    problem: str, transcript: str, previous_digest: str = "", template: str = "v2"
) -> List[Dict[str, str]]:
    tpl = TEMPLATES[template]
    user = (
        tpl["user"]
        .replace("{problem}", problem)
        .replace("{previous_digest}", previous_digest or NO_PRIOR_WORK)
        .replace("{transcript}", transcript)
    )
    return [{"role": "system", "content": tpl["system"]}, {"role": "user", "content": user}]


def build_input(
    record: Dict[str, Any], tokenizer: Any, pack_transcript: Callable, input_context_budget: int, template: str = "v2"
) -> Dict[str, Any]:
    """The digest writer input for one first-window record: same budget rule as chain.run_digest (the WHOLE prompt fits
    input_context_budget); the root trajectory packed after TRANSFORMS[template] (v2: no system prompt; v3: also no
    RETURN scaffolding)."""

    def token_len(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    def render(transcript_block: str) -> str:
        return tokenizer.apply_chat_template(
            render_messages(record["problem"], transcript_block, template=template),
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=False,
        )

    overhead = token_len(render(""))
    budget = max(input_context_budget - overhead, 0)
    transcript = pack_transcript(TRANSFORMS[template](record), token_len, budget)
    msgs = render_messages(record["problem"], transcript, template=template)
    prompt = render(transcript)
    return {
        "messages": msgs,
        "prompt": prompt,
        "prompt_tokens": token_len(prompt),
        "truncated_input": "[transcript truncated" in transcript,
    }


def request_seed(key: str, base: int = 42) -> int:
    """A stable per-row sampling seed (vLLM per-request seed), independent of batch composition."""
    return base + int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) % 1_000_000


_BOX = re.compile(r"\\boxed\{")


def variant_stats(
    texts: Dict[str, str],
    v1: Dict[str, str],
    extract_boxed: Callable[[str], Optional[str]],
    tokenizer: Any = None,
    template: str = "v2",
) -> Dict[str, Any]:
    """Length, format and answer-preservation statistics of a digest variant against the v1 digests. `labeled` (the
    gated check) uses the template's labels (LABELS_BY_TEMPLATE). Descriptive only: `labeled_strict` (each label
    starts a line), `copied_layout` (opens with harness/transcript layout instead of a note), `confidence_stated`
    and the share stating each level (`confidence_<level>`) -- an all-"high" writer passes the gate but says nothing."""
    labels = LABELS_BY_TEMPLATE[template]
    conf = [m.group(1).lower() if (m := _CONF.search(t)) else None for t in texts.values()]
    words = sorted(len(t.split()) for t in texts.values())
    q = lambda xs, p: xs[min(len(xs) - 1, int(p * len(xs)))] if xs else None  # noqa: E731
    out: Dict[str, Any] = {
        "n": len(texts),
        "words_p10": q(words, 0.1),
        "words_p50": q(words, 0.5),
        "words_p90": q(words, 0.9),
        "over_word_cap": sum(w > WORD_CAP for w in words) / max(len(words), 1),
    }
    if tokenizer is not None:
        toks = sorted(len(tokenizer(t, add_special_tokens=False)["input_ids"]) for t in texts.values())
        out.update(tokens_p10=q(toks, 0.1), tokens_p50=q(toks, 0.5), tokens_p90=q(toks, 0.9))
    boxed = {k: extract_boxed(t) for k, t in texts.items()}
    v1_box = {k: extract_boxed(v1[k]) for k in texts}
    same = [boxed[k] == v1_box[k] for k in texts if boxed[k] is not None and v1_box[k] is not None]
    n = max(len(texts), 1)
    out.update(
        boxed=sum(b is not None for b in boxed.values()) / n,
        return_format=sum(t.lstrip().startswith("### RETURN") for t in texts.values()) / n,
        labeled=sum(all(f"{lab}:" in t for lab in labels) for t in texts.values()) / n,
        labeled_strict=sum(all(re.search(rf"^{lab}:", t, re.M) for lab in labels) for t in texts.values()) / n,
        copied_layout=sum(t.lstrip().startswith(_LAYOUT) for t in texts.values()) / n,
        confidence_stated=sum(c is not None for c in conf) / n,
        **{f"confidence_{lev}": conf.count(lev) / n for lev in ("high", "medium", "low")},
        answer_same_as_v1_string=(sum(same) / len(same)) if same else None,  # descriptive; compare() uses math-equiv
        n_answer_compared=len(same),
    )
    return out


LABELS = ("Approaches", "Verified", "Doubts", "Answer")
LABELS_V3 = ("Approaches", "Verified", "Doubts", "Confidence", "Answer")
LABELS_BY_TEMPLATE = {"v2": LABELS, "v3": LABELS_V3, "v3s": LABELS_V3}
_CONF = re.compile(r"confidence:?\s*\(?\s*(high|medium|low)\b", re.I)
_LAYOUT = ("#", "(final report)", "[USER]", "[ROOT TURN", "[SYSTEM]")  # harness markers / pack_transcript labels
# Manipulation-check gate (pre-registered before any variant digest was read): a variant whose text is not the
# intended short structured digest is not evaluated, since its null would say nothing.
GATE = {"boxed": 0.98, "labeled": 0.90, "truncated_gen_max": 0.02, "over_word_cap_max": 0.10}


def gate(stats: Dict[str, Any]) -> Dict[str, Any]:
    checks = {
        "boxed": stats["boxed"] >= GATE["boxed"],
        "labeled": stats["labeled"] >= GATE["labeled"],
        "truncated_gen": stats.get("truncated_gen", 0.0) <= GATE["truncated_gen_max"],
        "over_word_cap": stats["over_word_cap"] <= GATE["over_word_cap_max"],
    }
    return {"pass": all(checks.values()), "checks": checks, "thresholds": GATE}
