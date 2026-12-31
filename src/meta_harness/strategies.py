"""Strategy library: the versioned vocabulary of per-turn steering instructions.

⚠️ 6 of the 8 ids reproduce the fixed harness's steering instructions byte for byte, but
`search_independent_diverse` and `search_independent_identical` were deliberately rewritten -- do
not treat these strings as a verbatim copy of anything. The fixed harness's 9th id,
`stop_delegation`, has no entry here: ending an episode is harness mechanics, not a menu choice.

Each CANON entry:
    id:          stable identifier referenced by HarnessSpec / TurnSpec
    category:    functional role, "search" or "verify" (seeds the L2 scoped menus)
    min_step:    earliest 1-indexed step at which an L2/L3 category menu may offer it (2 for the two
                 that reference prior work); L1 ignores min_step and offers all 8 at every step
    task_count:  human-readable fanout hint
    instruction: one imperative line, shown to the model
    subsumes:    provenance note, not rendered

FULL_MENU_V3 is the deduplicated menu that every L1 step offers; L2 and L3 steps narrow it. The
shared system prompt lists no strategies, only the two family summaries (CATEGORY_SUMMARY).
"""

from __future__ import annotations

from typing import Dict

# --------------------------------------------------------------------------- canonical vocabulary
# `instruction` = the standalone imperative, used at L3 where one strategy is prescribed inline.
# `menu` = the same strategy phrased to complete the shared lead line "Ask 1-3 subagents to: ___",
# used in the per-step bullet menu so that clause is said once rather than in every bullet.
CANON: Dict[str, dict] = {
    "search_decompose_parallel": {
        "category": "search",
        "min_step": 1,
        "task_count": "1-3",
        "instruction": "Break the problem into 1–3 independent subproblems that can be solved in parallel.",
        "menu": "solve independent subproblems obtained by decomposing the original problem",
        "subsumes": "RAO (divide & conquer); cited in library.py's L3 header",
    },
    "search_independent_diverse": {
        "category": "search",
        "min_step": 1,
        "task_count": 2,
        "instruction": "Ask two subagents to solve the full problem independently. Name a different specific approach for each subagent.",
        "menu": "solve the full problem independently using different named approaches",
        "subsumes": "",
    },
    "search_independent_identical": {
        "category": "search",
        "min_step": 1,
        "task_count": 3,
        "instruction": "Ask three subagents to solve the full problem independently using the same task and no prescribed approach.",
        "menu": "solve the full problem independently using the same task and no prescribed approach",
        "subsumes": "SPIRAL (parallel identical attempts); cited in library.py's L3 header",
    },
    "search_alternative_approach": {
        "category": "search",
        "min_step": 2,
        "task_count": 1,
        "instruction": "Ask one subagent to solve the full problem using an approach different from those already attempted.",
        "menu": "solve the full problem using an approach different from those already attempted",
        "subsumes": "",
    },
    "verify_answer_targeted": {
        "category": "verify",
        "min_step": 1,
        "task_count": "1-3",
        "instruction": "Ask 1–3 subagents to verify the current boxed answer using independent targeted checks.",
        "menu": "verify the current boxed answer using independent targeted checks",
        "subsumes": "",
    },
    "verify_supporting_steps": {
        "category": "verify",
        "min_step": 1,
        "task_count": "1-3",
        "instruction": "Ask 1–3 subagents to independently verify the assumptions and intermediate steps supporting the current boxed answer.",
        "menu": "independently verify the assumptions and intermediate steps supporting the current boxed answer",
        "subsumes": "",
    },
    "verify_resolve_disagreement": {
        "category": "verify",
        "min_step": 1,
        "task_count": "1-3",
        "instruction": "Ask 1–3 subagents to resolve the disagreement between the candidate answers and identify the source of the discrepancy.",
        "menu": "resolve the disagreement between the candidate answers and identify the source of the discrepancy",
        "subsumes": "",
    },
    "search_counterexample": {
        "category": "verify",
        "min_step": 2,
        "task_count": "1-3",
        "instruction": "Ask 1–3 subagents to search for another solution or a counterexample to the current boxed answer.",
        "menu": "search for another solution or a counterexample to the current boxed answer",
        "subsumes": "falsification",
    },
}
STRATEGIES: Dict[str, dict] = CANON

# Functional categories for the L2 scoped menus (order is the rendered menu order).
SEARCH_CATEGORY = tuple(k for k, v in CANON.items() if v["category"] == "search")
VERIFY_CATEGORY = tuple(k for k, v in CANON.items() if v["category"] == "verify")
# The deduplicated FULL menu offered at every L1 step: search then verify.
FULL_MENU_V3 = SEARCH_CATEGORY + VERIFY_CATEGORY

# Compact, high-level category summaries for the SYSTEM prompt. The system prompt gives the model
# a general idea of what delegation is for (two families), WITHOUT enumerating every strategy or
# repeating "Ask N subagents to ..." per line. The specific strategies are listed on the per-step
# prompt instead. One short line per family.
CATEGORY_SUMMARY = {
    "search": "Search: make progress on the problem (decompose it into subproblems, or have "
    "subagents solve it independently in parallel, or try a different approach).",
    "verify": "Verify: check the current answer (recheck it or its supporting steps, reconcile "
    "disagreeing candidates, or look for a counterexample).",
}

# Same two families, but describing only the strategies that declare_strategy=False actually offers.
# The default summaries name "try a different approach" and "look for a counterexample", which are
# exactly the two strategies that variant removes from every menu, so reusing them would advertise
# options the per-step block no longer lists.
CATEGORY_SUMMARY_NO_DECLARE = {
    # The two independent-solve phrasings must track the `menu` text of
    # search_independent_diverse / search_independent_identical. This summary is the FIRST thing the
    # model reads, so a stale paraphrase here contradicts the per-step menu.
    "search": "Search: make progress on the problem (decompose it into subproblems, or have "
    "subagents solve the full problem independently using either different named "
    "approaches or no prescribed approach).",
    "verify": "Verify: check the current answer (recheck it with targeted checks, verify the "
    "assumptions and intermediate steps supporting it, or reconcile disagreeing "
    "candidates).",
}


def category_of(strategy_id: str) -> str:
    return STRATEGIES[strategy_id]["category"]


def get(strategy_id: str) -> dict:
    return STRATEGIES[strategy_id]


def validate_ids(strategy_ids) -> None:
    unknown = [s for s in strategy_ids if s not in STRATEGIES]
    assert not unknown, f"unknown strategy ids: {unknown}"
