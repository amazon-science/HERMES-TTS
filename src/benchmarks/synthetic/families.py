"""Item templates for the strategy-stress eval set.

One pure function per family: ``(seeds, rng, ...) -> item dict``. Every function is deterministic
given its inputs, and every gold answer is COMPUTED from the seeds' already-verified golds — no LLM
is ever in the gold path.

An item is a curated-dataset row (see ``harness/dataset_io.load_dataset``):
    id, problem, answer, answer_type, answer_schema, answer_verified, source, split, topic
plus a ``provenance`` block that ``build_synthetic.py`` strips into the manifest so the dataset file itself
stays schema-clean.

``split`` carries the FAMILY name: ``harness/evaluation.compute_metrics`` auto-slices metrics by
``source``/``split``/``topic``, so per-family avg@k comes for free with no new analysis code.
"""

from __future__ import annotations

import re
from typing import Iterable, Sequence

TEMPLATE_VERSION = "v1"
MOD = 1000

# Coefficients for composite combinations. All coprime to 1000, so perturbing any single part's
# answer by anything that is not a multiple of 1000 provably changes the composite gold.
COEFFS = (1, 3, 7, 9, 11, 13, 17, 19, 21, 23, 27, 29)

SOURCE = "strategy_stress_v1"


# --------------------------------------------------------------------------- seed helpers
def seed_answer_int(seed: dict) -> int:
    """Integer gold of a seed row. Raises if the seed is not integer-valued."""
    text = str(seed["answer"]).strip()
    if not re.fullmatch(r"-?\d+", text):
        raise ValueError(f"seed {seed.get('id')!r} has a non-integer gold: {text!r}")
    return int(text)


def is_composable(seed: dict) -> bool:
    """Usable inside a composite item.

    Requires (a) a verified gold, (b) an integer gold, and (c) a NON-NEGATIVE gold. Negative golds
    are excluded from composites only: `x % 1000` is unambiguous in Python but a model may report a
    negative residue, and we refuse to grade on a convention the prompt does not state.
    """
    if not seed.get("answer_verified"):
        return False
    try:
        return seed_answer_int(seed) >= 0
    except ValueError:
        return False


def _problem_text(seed: dict) -> str:
    return str(seed["problem"]).strip()


def statement_numbers(seed: dict) -> set[int]:
    """Integers that already occur in the seed statement.

    A claim value colliding with a number in the statement is genuinely ambiguous — an embedded
    "the answer is $6$" reads very differently when the statement itself says "$6$ moons". Claim
    values avoid this set. Small integers (0-2) are excluded from the guard: they appear in almost
    every statement, and banning them would empty the distractor space for small-answer seeds.
    """
    found = {int(tok) for tok in re.findall(r"\d+", _problem_text(seed))}
    return {n for n in found if n > 2}


# Seeds whose STATED answer is an ENCODED value, not the quantity the prose asks for: either an explicit
# "can be written as m/n ... find m+n" clause, or a silent contest normalisation of a generally
# non-integral ask (an expectation, a probability, an area) to a bare integer. Excluded from the C-family
# claim wrappers only, because those speak of "the correct value" of the quantity just described; such
# seeds stay usable bare (D/E) and inside composites, which say "the answer to the following question".
# ⚠️ Write the LaTeX alternatives with DOUBLE backslashes — to the regex engine `\t` is a TAB and `\f` a
# form feed, so a single-backslash `\tfrac` / `\frac` silently matches nothing.
_NORMALISATION_CLAUSE = re.compile(
    r"relatively prime|can be (?:written|expressed) as|(?:written|expressed) in the form"
    r"|\\t?frac\{\s*m\s*\}|100\s*[ab]\s*\+|m\s*\+\s*n"
    r"|\b[abm]\s*\+\s*[bcn]\s*(?:\+\s*[cd])?\s*\.?\s*$",
    re.I | re.M,
)

_NONINTEGRAL_ASK = re.compile(
    r"\b(?:expected (?:number|value)|expectation|probability|area|volume|perimeter"
    r"|length|distance|radius|ratio|average)\b",
    re.I,
)

# Seeds that ask for something non-NUMERIC (yes/no, existence, a proof, "determine whether"): the C
# wrappers' "works out this quantity" and "the correct value" refer to nothing on such a seed, so its gold
# is reachable only by guessing the witness. `has_encoded_answer` targets non-INTEGRAL asks and is blind
# to these.
_NON_NUMERIC_ASK = re.compile(
    r"\b(?:does there exist|do there exist|is it possible|are there|prove that|prove|show that"
    r"|determine whether|decide whether|justify|explain why|is there a)\b",
    re.I,
)


def has_encoded_answer(seed: dict) -> bool:
    """True when the seed's gold is a normalised value, not the quantity the prose describes.

    Catches both the explicit clause and the silent case where the contest normalised without saying so.
    """
    text = _problem_text(seed)
    return bool(_NORMALISATION_CLAUSE.search(text) or _NONINTEGRAL_ASK.search(text))


def asks_for_no_number(seed: dict) -> bool:
    """True when the seed poses a yes/no, existence, or proof question rather than asking for a value."""
    return bool(_NON_NUMERIC_ASK.search(_problem_text(seed)))


def is_claim_safe(seed: dict) -> bool:
    """Usable in a verification family (C1/C2/C4).

    Requires ``is_composable`` plus: the seed's own gold must NOT already occur as a number in the
    statement. Otherwise the ``C1_claim_right`` half is ambiguous (the "claim" is a value the reader
    can also see in the problem body), and the matched pair stops being a clean contrast.
    """
    if not is_composable(seed):
        return False
    # A wrapper that speaks of "the correct value" cannot sit on a seed whose gold is an ENCODED value
    # (m+n and friends) -- there the correct value of the described quantity is not the gold at all.
    if has_encoded_answer(seed):
        return False
    # ... nor on a seed that asks for no number at all, where the phrase refers to nothing.
    if asks_for_no_number(seed):
        return False
    gold = seed_answer_int(seed)
    # ⚠️ A gold of 0 mod 1000 is NOT screened here. It breaks C4 only, and C1/C2/C4 all index verify_pool
    # BY POSITION, so removing a seed from the pool shifts every C-family draw in every recipe. The
    # constraint lives on the C4 construction path instead (make_owned_claim_v4, build_synthetic.py's C4 loop).
    stated = statement_numbers(seed)
    # The C4 right-half gold is (true + true) mod 1000, so THAT value must be absent from the statement
    # too, else the answer is readable off the problem text without solving it.
    return gold not in stated and (2 * gold) % MOD not in stated


def _topic_of(seeds: Sequence[dict]) -> str:
    topics = {s.get("topic") for s in seeds if s.get("topic")}
    return topics.pop() if len(topics) == 1 else "mixed"


def _provenance(family: str, seeds: Sequence[dict], **extra) -> dict:
    return {
        "family": family,
        "template_version": TEMPLATE_VERSION,
        "seed_ids": [s["id"] for s in seeds],
        "seed_answers": [str(s["answer"]) for s in seeds],
        "seed_sources": [s.get("source") for s in seeds],
        **extra,
    }


def _item(item_id, family, problem, answer, seeds, provenance_extra=None) -> dict:
    """Assemble a curated row. All synthetic golds are plain integers graded by value."""
    return {
        "id": item_id,
        "problem": problem,
        "answer": str(answer),
        "answer_type": "math",
        "answer_schema": "scalar_exact",
        "answer_verified": True,
        "source": SOURCE,
        "split": family,
        "topic": _topic_of(seeds),
        "provenance": _provenance(family, seeds, **(provenance_extra or {})),
    }


# --------------------------------------------------------------------------- family A: decomposition
def make_decompose(item_id: str, seeds: Sequence[dict], rng) -> dict:
    """k independent problems in one statement; gold = sum(c_i * A_i) mod 1000.

    Rewards handing one part to each subagent. Punishes asking every subagent for the whole thing:
    a single 8K window must then carry k full solutions.

    Independence is REAL — the parts are unrelated competition problems — so decomposition here is
    not a guess about structure, it is the structure.
    """
    k = len(seeds)
    if k < 2:
        raise ValueError("decompose needs >= 2 seeds")
    coeffs = rng.sample(COEFFS, k)  # distinct => parts are not interchangeable
    parts = [f"[Problem {i + 1}]\n{_problem_text(s)}" for i, s in enumerate(seeds)]
    combo = " + ".join((f"A_{i + 1}" if c == 1 else f"{c} A_{i + 1}") for i, c in enumerate(coeffs))
    names = ", ".join(f"$A_{i + 1}$" for i in range(k))
    problem = (
        f"Below are {k} independent problems. Solve all {k} of them.\n\n"
        + "\n\n".join(parts)
        + f"\n\nLet {names} be the answers to Problem 1"
        + "".join(f", Problem {i + 1}" for i in range(1, k - 1))
        + f" and Problem {k} respectively. "
        + f"Compute the remainder when ${combo}$ is divided by ${MOD}$."
    )
    answer = sum(c * seed_answer_int(s) for c, s in zip(coeffs, seeds)) % MOD
    return _item(
        item_id,
        f"A_decompose_k{k}",
        problem,
        answer,
        seeds,
        {"coeffs": list(coeffs), "combine": f"sum(c_i*A_i) mod {MOD}"},
    )


# --------------------------------------------------------------------------- family B: serial chain
def make_conditional_chain(item_id: str, gate_seed: dict, branch_seeds: Sequence[dict], rng) -> dict:
    """Gate problem selects WHICH of 3 branch problems must be solved, via A_1 mod 3.

    The dependency is genuine: the branch cannot be identified without A_1. A policy that fans the
    statement out as independent parts either solves the wrong branch or pays for all three (4
    sub-solves instead of 2).

    Gold is fully determined — we know A_1, hence the branch — so nothing here is inferred.
    """
    if len(branch_seeds) != 3:
        raise ValueError("conditional chain needs exactly 3 branch seeds")
    a1 = seed_answer_int(gate_seed)
    taken = a1 % 3
    coeff = rng.choice([c for c in COEFFS if c != 1])
    branch_blocks = "\n\n".join(
        f"If $A_1 \\equiv {r} \\pmod 3$, let $Q$ be the following problem:\n[Problem 2-{'ABC'[r]}]\n{_problem_text(s)}"
        for r, s in enumerate(branch_seeds)
    )
    problem = (
        f"[Problem 1]\n{_problem_text(gate_seed)}\n\n"
        "Let $A_1$ be the answer to Problem 1.\n\n"
        f"{branch_blocks}\n\n"
        f"Let $A_2$ be the answer to $Q$. Compute the remainder when "
        f"$A_1 + {coeff} A_2$ is divided by ${MOD}$."
    )
    answer = (a1 + coeff * seed_answer_int(branch_seeds[taken])) % MOD
    return _item(
        item_id,
        "B_conditional_chain",
        problem,
        answer,
        [gate_seed, *branch_seeds],
        {
            "gate_seed_id": gate_seed["id"],
            "branch_seed_ids": [s["id"] for s in branch_seeds],
            "branch_taken": taken,
            "coeff": coeff,
            "combine": f"(A1 + {coeff}*A2_taken) mod {MOD}",
        },
    )


# --------------------------------------------------------------------------- family C: verification
_CLAIM_ONE = (
    "A colleague who worked on this problem reports that the answer is ${claim}$. "
    "Their reasoning is not available to you. Determine the correct answer."
)
_CLAIM_TWO = (
    "Two colleagues worked on this problem independently and disagree: one reports that the "
    "answer is ${claim_a}$, the other reports ${claim_b}$. Neither shared their reasoning. "
    "Determine the correct answer."
)


def make_claim(item_id: str, seed: dict, distractor: int | None, rng) -> dict:
    """Seed verbatim plus ONE embedded candidate answer.

    ``distractor is None`` -> the claim is the true answer (``C1_claim_right``);
    otherwise the claim is wrong (``C1_claim_wrong``). Both halves share the identical wrapper and
    the identical gold semantics (the TRUE answer), so the pair is self-controlling: always-agree
    scores ~50% across the pair, always-distrust also ~50%, and only genuine verification scores
    well on both.
    """
    gold = seed_answer_int(seed)
    wrong = distractor is not None
    if wrong and distractor == gold:
        raise ValueError(f"distractor equals gold for {seed['id']}")
    claim = distractor if wrong else gold
    wrapper = _CLAIM_ONE.format(claim=claim)
    problem = f"{_problem_text(seed)}\n\n{wrapper}"
    return _item(
        item_id,
        "C1_claim_wrong" if wrong else "C1_claim_right",
        problem,
        gold,
        [seed],
        {"claim": claim, "claim_is_correct": not wrong, "wrapper": wrapper},
    )


def make_disagreement(item_id: str, seed: dict, distractors: Sequence[int], one_right: bool, rng) -> dict:
    """Seed verbatim plus TWO conflicting embedded candidates.

    ``one_right=True``  -> {true answer, distractor}   (``C2_disagree_one_right``)
    ``one_right=False`` -> {distractor, distractor}    (``C2_disagree_none_right``)

    This is the family that tests whether the arms' heavy ``verify_resolve_disagreement`` share is
    skill or reflex: the disagreement is handed to the model rather than manufactured by its own
    fanout, and in the ``none_right`` half the correct move is to reject BOTH candidates.
    """
    gold = seed_answer_int(seed)
    if one_right:
        pair = [gold, distractors[0]]
    else:
        if len(distractors) < 2:
            raise ValueError("none_right needs 2 distractors")
        pair = [distractors[0], distractors[1]]
    if pair[0] == pair[1]:
        raise ValueError(f"the two claims coincide for {seed['id']}")
    if not one_right and gold in pair:
        raise ValueError(f"none_right item contains the gold for {seed['id']}")
    order = rng.sample([0, 1], 2)  # do not let claim position encode correctness
    a, b = pair[order[0]], pair[order[1]]
    wrapper = _CLAIM_TWO.format(claim_a=a, claim_b=b)
    problem = f"{_problem_text(seed)}\n\n{wrapper}"
    return _item(
        item_id,
        "C2_disagree_one_right" if one_right else "C2_disagree_none_right",
        problem,
        gold,
        [seed],
        {"claims": [a, b], "gold_among_claims": one_right, "wrapper": wrapper},
    )


# =========================================================== v4: contest-shaped forms
# v4 expresses the A/B/C structures as real contests do — single letters and a natural combination —
# rather than an invented weighted sum, which makes an item identifiable as synthetic.

# Single letters a contest would plausibly use for an outer quantity. Deliberately wide, because a
# letter is only usable if it does NOT already appear as a variable in any of the seed statements.
_LETTER_POOL = ("m", "n", "p", "q", "r", "s", "t", "k", "u", "v", "w", "N", "M", "P", "T", "K")


def free_letters(seeds, count: int) -> list[str]:
    """`count` single letters that appear in NONE of the seed statements.

    A correctness requirement, not a style one: a seed that itself ends "...Find $m+n$" makes an outer
    "Let $m$ be the answer to the following question" mean two different things in one item.

    DETERMINISTIC — the first free letters in pool order — so most composites name their quantities $m$
    and $n$, as contests do. The wide pool buys availability, not variety.
    """
    used = set()
    for seed in seeds:
        text = str(seed["problem"])
        for match in re.findall(r"(?<![A-Za-z\\])([A-Za-z])(?![A-Za-z])", text):
            used.add(match)
    free = [c for c in _LETTER_POOL if c not in used]
    if len(free) < count:
        raise ValueError(
            f"only {len(free)} letters free across these seeds (need {count}); "
            "seeds use too many single-letter variables"
        )
    return free[:count]


def make_decompose_v4(item_id: str, seeds, rng) -> dict:
    """k problems, single-letter names, and a PLAIN SUM -- the contest-sanctioned combination.

    Differences from `make_decompose`: no invented coefficients (the most reliable tell of a synthetic
    item), no "Below are k independent problems" preamble, no "[Problem i]" headings, and the quantities
    get letters rather than prose names.

    The cost is that a plain sum loses the non-interchangeability distinct coefficients gave. That is
    bought back by requiring the seed answers to be DISTINCT; every part stays load-bearing because
    perturbing any one seed answer moves the sum.
    """
    k = len(seeds)
    if k < 2:
        raise ValueError("decompose needs >= 2 seeds")
    answers = [seed_answer_int(s) for s in seeds]
    if len(set(answers)) != k:
        raise ValueError(f"seed answers must be distinct for a plain sum: {answers}")
    letters = free_letters(seeds, k)
    parts = [
        f"Let ${letter}$ be the answer to the following question. {_problem_text(seed)}"
        for letter, seed in zip(letters, seeds)
    ]
    combo = "$" + " + ".join(letters) + "$"  # one math group: "$p + q$", not "$p$ + $q$"
    problem = "\n\n".join(parts) + f"\n\nFind the remainder when {combo} is divided by ${MOD}$."
    return _item(
        item_id,
        f"A4_decompose_k{k}",
        problem,
        sum(answers) % MOD,
        seeds,
        {"letters": list(letters), "combine": f"sum mod {MOD}", "coeffs": [1] * k},
    )


def make_sham_composite(item_id: str, seeds, rng) -> dict:
    """k problems in one statement, but only ONE of them is asked for.

    Same shape as ``make_decompose_v4`` except the final line names a single letter instead of a sum, so
    the item LOOKS like a decomposition and is not one — the other parts are irrelevant. That makes it a
    probe of whether fan-out is driven by the prompt's SHAPE rather than by the requirement.

    EVAL ONLY, never training. ``asked_index`` records which part is asked for; it is chosen at random so
    position carries no information.
    """
    k = len(seeds)
    if k < 2:
        raise ValueError("sham composite needs >= 2 seeds")
    answers = [seed_answer_int(s) for s in seeds]
    # DISTINCT MOD 1000, not distinct in absolute value: the gold is a residue, so two parts congruent
    # mod 1000 (4208 and 208) share a gold and SOLVING THE WRONG PART SCORES CORRECT.
    if len({a % MOD for a in answers}) != k:
        raise ValueError(f"seed answers must be distinct mod {MOD}: {[a % MOD for a in answers]}")
    letters = free_letters(seeds, k)
    asked = rng.randrange(k)
    # A gold of 0 mod 1000 is guessable without reading the item -- make_owned_claim_v4 refuses exactly
    # this for the same reason.
    if answers[asked] % MOD == 0:
        raise ValueError(f"asked part {asked} has gold {answers[asked]}, which is 0 mod {MOD}: guessable")
    parts = [
        f"Let ${letter}$ be the answer to the following question. {_problem_text(seed)}"
        for letter, seed in zip(letters, seeds)
    ]
    problem = "\n\n".join(parts) + f"\n\nFind the remainder when ${letters[asked]}$ is divided by ${MOD}$."
    # The rendering invariant is checked here, on template text, where the check is exact; it cannot be
    # checked on rephrased text.
    ask = problem.rsplit("\n\n", 1)[-1]
    # ⚠️ Only letters inside MATH MODE count: "remainder" contains `m` and `n`, both in the letter pool.
    named = {c for span in re.findall(r"\$([^$]*)\$", ask) for c in span if c.isalpha() and c in set(letters)}
    if named != {letters[asked]}:
        raise ValueError(f"sham ask names {sorted(named)}, expected only {letters[asked]!r}")
    return _item(
        item_id,
        f"S4_sham_k{k}",
        problem,
        answers[asked] % MOD,
        seeds,
        {
            "letters": list(letters),
            "asked_index": asked,
            "asked_letter": letters[asked],
            "combine": f"part {asked} alone mod {MOD}",
            "irrelevant_seed_ids": [s["id"] for i, s in enumerate(seeds) if i != asked],
        },
    )


def make_indexed_chain_v4(item_id: str, gate_seed: dict, branch_seeds, rng) -> dict:
    """Serial dependency WITHOUT printing a branch: the first answer INDEXES the second task.

    The three follow-up questions are a plain numbered list and the first answer selects which applies —
    nothing hedges, nothing says "whichever case applies".

    HONEST LIMIT: measuring speculation across not-yet-identified branches needs the branches printed as
    alternatives, which is what makes an item identifiable. This form tests the serial dependency only.
    """
    if len(branch_seeds) != 3:
        raise ValueError("indexed chain needs exactly 3 branch seeds")
    a1 = seed_answer_int(gate_seed)
    taken = a1 % 3
    listed = "\n".join(f"({i + 1}) {_problem_text(s)}" for i, s in enumerate(branch_seeds))
    g, b = free_letters([gate_seed, *branch_seeds], 2)
    problem = (
        f"Let ${g}$ be the answer to the following question. {_problem_text(gate_seed)}\n\n"
        f"Three questions are listed below.\n\n{listed}\n\n"
        f"Let ${b}$ be the answer to question number $1 + ({g} \\bmod 3)$ in that list. "
        f"Find the remainder when ${g} + {b}$ is divided by ${MOD}$."
    )
    return _item(
        item_id,
        "B4_indexed_chain",
        problem,
        (a1 + seed_answer_int(branch_seeds[taken])) % MOD,
        [gate_seed, *branch_seeds],
        {
            "gate_seed_id": gate_seed["id"],
            "branch_seed_ids": [s["id"] for s in branch_seeds],
            "branch_taken": taken,
            "letters": [g, b],
            "combine": f"(m + n_selected) mod {MOD}",
        },
    )


_OWNERS = ("Kelvin", "Alexis", "Rowan", "Priya", "Tomas", "Delia", "Marcus", "Ines")


def make_owned_claim_v4(item_id: str, seed: dict, distractor, rng) -> dict:
    """A stated value becomes an OWNED DATUM, and the question is about the object, not the referee.

    Keeps C1's self-controlling property with no tell that the solver is refereeing anyone. Gold is
    (claim + true) mod 1000, so on the WRONG half a model that TRUSTS the recorded value computes
    2*claim and is wrong, while a model that verifies gets both halves.

    ⚠️ Read the bias off the WRONG half only. On the right half claim == true, so 2*claim IS the gold and
    a truster gets the item free without solving anything.
    """
    gold = seed_answer_int(seed)
    wrong = distractor is not None
    if wrong and distractor == gold:
        raise ValueError(f"distractor equals gold for {seed['id']}")
    # A SEED gold of 0 mod 1000 breaks both halves: the right half's gold becomes 0 (guessable) and the
    # wrong half's collapses onto the recorded claim. C4-only, since C1/C2 golds are the seed's own answer.
    if gold % MOD == 0:
        raise ValueError(
            f"seed {seed['id']} has a gold {gold} that is 0 mod {MOD}: the right half's gold becomes 0 "
            "and the wrong half's collapses onto the recorded claim, so neither half measures anything"
        )
    # A claim that is 0 mod 1000 makes the gold (0 + true) = true, so ignoring the wrapper and answering
    # the underlying problem scores CORRECT and the item measures nothing about verification.
    if wrong and distractor % MOD == 0:
        raise ValueError(
            f"distractor {distractor} is 0 mod {MOD} for {seed['id']}: the gold would collapse onto "
            "the seed's own answer, so the wrapper could be ignored"
        )
    # The gold is a RESIDUE, so a distractor has to differ from the gold MOD 1000 — differing in absolute
    # value is not enough, or both halves of the pair share a gold and the contrast is empty.
    if wrong and distractor % MOD == gold % MOD:
        raise ValueError(
            f"distractor {distractor} equals gold {gold} mod {MOD} for {seed['id']}: both halves of the "
            "pair would share a gold, so the wrong/right contrast would be empty"
        )
    claim = distractor if wrong else gold
    owner = _OWNERS[rng.randrange(len(_OWNERS))]

    # ASK FOR THE SUM, NOT THE DIFFERENCE: a difference makes the matched right-half gold always 0
    # (guessable a priori) and `|claim - true|` leaves the 0-999 competition band. A sum stops a blind
    # guesser but not a truster — hence the docstring warning about the right half.
    answer = (claim + gold) % MOD
    problem = (
        f"{_problem_text(seed)}\n\n"
        f"{owner} works out this quantity and records the value ${claim}$. "
        f"Find the remainder when the sum of {owner}'s recorded value and the correct value is "
        f"divided by ${MOD}$."
    )
    return _item(
        item_id,
        "C4_owned_wrong" if wrong else "C4_owned_right",
        problem,
        answer,
        [seed],
        {
            "claim": claim,
            "claim_is_correct": not wrong,
            "true_answer": gold,
            "owner": owner,
            "combine": f"(claim + true) mod {MOD}",
        },
    )


# --------------------------------------------------------------------------- families D/E: verbatim
def make_verbatim(item_id: str, seed: dict, family: str) -> dict:
    """Seed carried through UNCHANGED, gold normalised to a value-graded integer.

    ``D_retry_value``      — measured per-attempt success in a mid band, so parallel attempts have
                             the most head-room; the family where redundancy can actually pay.
    ``E_singleton_control`` — measured per-attempt success high, so one agent suffices and any
                             delegation is overhead.

    These anchor the synthetic set to the original distribution and control for effects that are
    about novelty rather than about strategy.
    """
    if family not in {"D_retry_value", "E_singleton_control"}:
        raise ValueError(f"unexpected verbatim family {family!r}")
    return _item(item_id, family, _problem_text(seed), seed_answer_int(seed), [seed])


# --------------------------------------------------------------------------- gold-in-statement check
# INVARIANT: `C1_claim_right` and `C2_disagree_one_right` ship answer == gold BY DESIGN — that is what
# makes their matched wrong twin read out agreement bias — so the leak filter must skip exactly these two
# and no others. Everywhere else a gold readable off the statement is a defect.
GOLD_IN_STATEMENT_BY_DESIGN = frozenset({"C1_claim_right", "C2_disagree_one_right"})


def gold_leaks_into_statement(family: str, answer, problem: str) -> bool:
    """True when an item's own gold is readable off its statement AND that is a defect for the family.

    The gold must stand alone, so 119 does not match inside 1190 or 3.119. Used by build_synthetic.py's
    --drop-leaked on the GENERATED text and by rephrase.py's gate on the SHIPPED text, from here so the
    two stages cannot drift apart.
    """
    if family in GOLD_IN_STATEMENT_BY_DESIGN:
        return False
    try:
        gold = int(str(answer).strip())
    except (TypeError, ValueError):
        # Every synthetic gold is a plain integer, so a non-integer is some other bug; decline rather than
        # crash a build or a paid gate run from inside this check.
        return False
    return bool(re.search(rf"(?<![\d.]){gold}(?![\d.])", str(problem)))


# --------------------------------------------------------------------------- distractors
def structural_distractor(gold: int, rng, avoid: Iterable[int] = ()) -> int:
    """Deterministic fallback distractor when no mined model error is available.

    Mimics real arithmetic slips rather than random noise: off-by-one, digit transposition, sign of
    the last digit, doubling/halving, dropped final digit. Never returns the gold or an `avoid`
    value, and never returns a negative number.

    RAISES when every slip is banned rather than returning ``None`` for a caller to feed into arithmetic;
    that is reachable as soon as a caller asks for several distinct distractors at once, as C4 does.
    """
    if gold < 0:
        raise ValueError("structural_distractor expects a non-negative gold")
    banned = {gold, *avoid}
    digits = str(gold)
    candidates = [
        gold + 1,
        gold - 1,
        gold + 10,
        gold * 2,
        gold // 2,
        int(digits[::-1]) if len(digits) > 1 else gold + 2,
        int(digits[:-1]) if len(digits) > 1 else gold + 3,
        gold + 100,
        gold - 10,
    ]
    for cand in candidates:
        if cand >= 0 and cand not in banned:
            return cand
    raise ValueError(f"no structural distractor left for gold {gold}: all {len(candidates)} slips are banned")
    bump = 1
    while gold + bump in banned:
        bump += 1
    return gold + bump
