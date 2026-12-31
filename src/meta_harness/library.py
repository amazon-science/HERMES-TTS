"""The named spec library: the deterministic sampling surface of Hermes.

`SPECS` maps name -> HarnessSpec. "Sampling a harness" = choosing values for the HarnessSpec
knobs (level, step count, per-step goal, depth, fanout, windows); compilation is pure, so the
same name always denotes the same harness (behavior_id pins it; spec_id omits two prompt-affecting fields).

The harness has three levels that are ONE mechanism at three per-step menu widths, sharing one
system prompt (meta-agent role, the two actions, the two strategy-family summaries):
  L3 = exactly one strategy prescribed per step;
  L2 = one prescribed category (search|verify) per step, model picks one strategy and declares it;
  L1 = the full menu each step, model picks any strategy.
Strategies are the canonical ids in strategies.CANON. The two that reference prior work
(search_alternative_approach, search_counterexample) are gated to step >= 2 in L2/L3 category
menus; L1 offers all 8 at every step. Every spec is chainable, so a run is one window
(chain_links=1) or several bridged by digests. depth=1 for the sampled runs; depth>1 goes through
derive_subspec.
"""

from __future__ import annotations

import strategies as _strat
from spec import DigestSpec, HarnessSpec, StartContextSpec, TurnSpec

_SEARCH = _strat.SEARCH_CATEGORY
_VERIFY = _strat.VERIFY_CATEGORY
_FULL = _strat.FULL_MENU_V3


def _turn(strategy_tuple, answering=False, synth=False, action="delegate"):
    return TurnSpec(
        action=action,
        strategy=tuple(strategy_tuple) if strategy_tuple else None,
        answering=answering,
        synthesis_license=synth,
    )


def _rolling():
    return StartContextSpec(kind="rolling_cache", k=1, source="chain")


def _make_harness(name, level, step_kinds, depth=1, fanout=(1, 3), notes=""):
    """Build a level-x-steps harness from a list of per-step goals.

    step_kinds: one entry per DELEGATING step, each "search" or "verify"; a final return step is
    appended automatically. Each delegating step's offered strategy tuple is set by the level:
      L3 -> a single strategy (the first eligible of that goal's category);
      L2 -> that category's menu (step-2-gated items dropped on step 1);
      L1 -> the full 8-strategy menu at every step (no step-1 gate; fully unconstrained).
    answering=True from step 2 on (the first search step carries no provisional answer, later
    steps do). synthesis_license on the return step (decompose-style search needs arithmetic to
    combine sub-results). Every spec carries rolling_cache + digest so it runs as 1 or W windows.
    depth/fanout default to the sampled-grid values (1, (1,3)); depth2 overrides them to build
    the recursive-delegation point directly.
    """

    def offered(cat, step):  # step is 1-indexed
        pool = _SEARCH if cat == "search" else _VERIFY
        if step == 1:
            pool = tuple(s for s in pool if _strat.get(s)["min_step"] == 1)
        if level == "L3":
            return (pool[0],)
        if level == "L2":
            return pool
        # L1: the full 8-strategy menu at EVERY step, including step 1 (no min_step gate). L1 is
        # fully unconstrained: the prior-work strategies (alternative_approach, counterexample) are
        # offered on step 1 too, since step 1 already shows the verify strategies with no answer yet.
        return _FULL

    turns = [_turn(offered(cat, i), answering=(i >= 2)) for i, cat in enumerate(step_kinds, start=1)]
    turns.append(_turn(None, answering=True, synth=True, action="return"))
    return HarnessSpec(
        name=name,
        level=level,
        schedule=tuple(turns),
        max_turns=len(turns),
        depth=depth,
        fanout=fanout,
        shared_menu_prompt=True,
        start_context=_rolling(),
        digest=DigestSpec(enabled=True),
        notes=notes,
    )


SPECS: dict = {}
_D = DigestSpec(enabled=True)


# ===== L3: instantiations of prior methods (SPIRAL, Reasoning Cache, RAO x2) ==================
# L3 prescribes exactly one strategy per delegating step. The three prior methods these
# instantiate, with the citations the paper uses:
#   SPIRAL -- Hamid et al., "SPIRAL: Learning to search and aggregate", 2026, arXiv:2606.23595.
#             Set-level credit assignment for parallel generation and aggregation.
#   RAO    -- Gandhi et al., "Recursive agent optimization", 2026, arXiv:2605.06639. Recursive
#             delegation into fresh contexts, learning when and how to invoke them.
#   RC     -- Reasoning Cache, Wu et al., 2026. Repeatedly compresses prior reasoning and
#             continues from the summary in a fresh context.
# These are reimplementations against our harness interface, not the authors' code.
SPECS["spiral"] = HarnessSpec(
    name="spiral",
    level="L3",
    schedule=(_turn(("search_independent_identical",)), _turn(None, answering=True, synth=True, action="return")),
    max_turns=2,
    depth=1,
    fanout=(3, 3),
    shared_menu_prompt=True,
    start_context=_rolling(),
    digest=_D,
    notes="SPIRAL: three identical independent solves, then aggregate and return",
)

SPECS["rc"] = HarnessSpec(
    name="rc",
    level="L3",
    schedule=(_turn(None, answering=True, action="return"),),
    max_turns=1,
    depth=0,
    fanout=(1, 1),
    shared_menu_prompt=True,
    start_context=_rolling(),
    digest=_D,
    root_gen_cap=8192,
    notes="Reasoning Cache: depth-0 single-answer window; a chain of these windows is RC",
)

# RAO: every delegating step is a decomposition, last step returns (3-step and 4-step).
SPECS["rao_3step"] = HarnessSpec(
    name="rao_3step",
    level="L3",
    schedule=(
        _turn(("search_decompose_parallel",)),
        _turn(("search_decompose_parallel",), answering=True),
        _turn(None, answering=True, synth=True, action="return"),
    ),
    max_turns=3,
    depth=1,
    fanout=(1, 3),
    shared_menu_prompt=True,
    start_context=_rolling(),
    digest=_D,
    notes="RAO 3-step: decompose, decompose, then synthesize and return",
)

SPECS["rao_4step"] = HarnessSpec(
    name="rao_4step",
    level="L3",
    schedule=(
        _turn(("search_decompose_parallel",)),
        _turn(("search_decompose_parallel",), answering=True),
        _turn(("search_decompose_parallel",), answering=True),
        _turn(None, answering=True, synth=True, action="return"),
    ),
    max_turns=4,
    depth=1,
    fanout=(1, 3),
    shared_menu_prompt=True,
    start_context=_rolling(),
    digest=_D,
    notes="RAO 4-step: three decompositions, then synthesize and return",
)

# ===== L2: fixed schedule, per-step CATEGORY menu (model picks a strategy within the category) =
# Two 3-step (search then {search|verify}) and four 4-step (search then each of SS/SV/VS/VV).
# _make_harness renders a category menu per delegating step at level L2.
SPECS["l2_3step_sv"] = _make_harness(
    "l2_3step_sv",
    "L2",
    ["search", "verify"],
    notes="L2 3-step: search, verify, return (the current fixed harness shape)",
)
SPECS["l2_3step_ss"] = _make_harness(
    "l2_3step_ss", "L2", ["search", "search"], notes="L2 3-step: search, search, return"
)
for _mid in ("SS", "SV", "VS", "VV"):
    _kinds = ["search"] + [{"S": "search", "V": "verify"}[c] for c in _mid]
    _nm = f"l2_4step_{_mid.lower()}"
    SPECS[_nm] = _make_harness(_nm, "L2", _kinds, notes=f"L2 4-step: search, {_mid[0]}/{_mid[1]}, return")

# ===== L1: fixed schedule, FULL menu each step (model picks any strategy) =====================
SPECS["l1_3step"] = _make_harness("l1_3step", "L1", ["search", "verify"], notes="L1 3-step: full menu each step")
SPECS["l1_4step"] = _make_harness(
    "l1_4step", "L1", ["search", "verify", "verify"], notes="L1 4-step: full menu each step"
)

# ---- groupings -------------------------------------------------------------------------------
L3_SPECS = ["spiral", "rc", "rao_3step", "rao_4step"]
L2_SPECS = ["l2_3step_sv", "l2_3step_ss", "l2_4step_ss", "l2_4step_sv", "l2_4step_vs", "l2_4step_vv"]
L1_SPECS = ["l1_3step", "l1_4step"]
LADDER = L3_SPECS + L2_SPECS + L1_SPECS  # the 12 sampled instantiations

# The current fixed 3-step harness (search -> verify -> return) is l2_3step_sv; RAO/SPIRAL/RC are
# the L3 instantiations above. These four are the prior-method anchors.
ANCHORS = ["l2_3step_sv", "rao_3step", "spiral", "rc"]

# depth>1 support point (recursive delegation): the L2 3-step SV harness at depth 2. Not in the
# sampled ladder; kept in SPECS so depth>1 stays exercised by the tests.
SPECS["depth2"] = _make_harness(
    "depth2",
    "L2",
    ["search", "verify"],
    depth=2,
    fanout=(1, 2),
    notes="depth-2 variant of the L2 3-step harness (recursive delegation)",
)


def get(name: str) -> HarnessSpec:
    return SPECS[name]
