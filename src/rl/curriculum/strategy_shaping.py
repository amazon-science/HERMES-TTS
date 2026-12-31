"""Strategy-faithfulness reward shaping and proactive steering for the Hermes curriculum.

Two interventions against a measured collapse: the root agent stops emitting a usable `STRATEGY:`
label, the label stops describing the emitted tasks, and the task set collapses to one string repeated
up to the fanout cap.

    REACTIVE  (`shaping_delta`)  -- price label<->behavior disagreement and redundant calls.
    PROACTIVE (`steering_line`)  -- name one menu strategy in the turn-0 user message.

Everything here is pure: no I/O, no RNG, no clock, no `meta_harness` import (the artifact design
forbids importing it at rollout time), so the reward can be replayed offline against stored rollouts,
a hard precondition for changing it.

Why both terms. `consistency` alone is satisfied by honest collapse: a collapsed policy declares
`search_independent_identical`, emits identical tasks, and scores 1.0. `redundancy` alone is a
string-only penalty: it misses lost method diversity behind distinct strings and overstates distinct
strings that recover no method.

Deliberately not rewarded:
1. The label's content. `consistency` pays only for label<->behavior agreement, symmetric across all
   eight IDs, so "always declare the easy one" gains nothing. Measured, the label carries almost no
   mutual information with the executed behavior and predicts reward backwards.
2. `search_independent_identical` is not prohibited. Parallel identical sampling is a legitimate search
   strategy (self-consistency; SPIRAL) and earns full consistency credit when declared; only its
   compute is priced, because the compute is real either way.
3. Task count vs the declared strategy: nothing tells the model that a strategy implies a count.
4. Semantic method diversity via a keyword detector: lexical difference is gameable by paraphrase, and
   the detectors are precision-oriented lower bounds whose false positives a reward would inherit.
   Distinctness is measured structurally instead (max pairwise token Jaccard), and verification
   targeting exactly (does the task cite a candidate answer from a prior report?).

Quality gating: shaping is active only on rollouts that solved the problem (`QUALITY_GATE_THRESHOLD`);
`shaping_delta` gives the reasons.

Both terms are per rollout, which is load-bearing: GRPO's advantage `A_i = r_i - mean(r)` removes any
component constant across a group, so a group-level diversity score would be a silent no-op. A
set-level measure must enter as each rollout's leave-one-out contribution.

Reward-hack surfaces and what closes each:
* Trash the search to farm shaping -> the quality gate: an incorrect rollout scores 0.0.
* Declare `identical`, emit one task, collect a vacuous bonus -> multiplicity strategies need
  >= MIN_MULTIPLICITY tasks.
* Trivially perturbed near-duplicates -> partly closed: token-set Jaccard, not byte equality, so
  punctuation and word order buy nothing. A determined paraphrase still passes; hence the small cap.
* Redundancy cost teaching the policy to stop delegating on hard problems -> the quality gate: a
  failing rollout pays no cost.
* Shaping paid on truncated-out tokens -> 0.0 when `answer_dropped`.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# --------------------------------------------------------------------------- canonical vocabulary

#: The eight canonical strategy IDs, exactly as meta_harness defines them.
#: Mirrored (not imported) because `meta_harness` is not importable in Ray workers. Nothing now
#: re-derives this from the compiler, so an id renamed there would go unnoticed here.
CANON_IDS: Tuple[str, ...] = (
    "search_decompose_parallel",
    "search_independent_diverse",
    "search_independent_identical",
    "search_alternative_approach",
    "verify_answer_targeted",
    "verify_supporting_steps",
    "verify_resolve_disagreement",
    "search_counterexample",
)

#: Strategies whose meaning presupposes SEVERAL tasks, and the task-set shape each one claims.
#: NOTE `search_counterexample` has category "verify" in the compiler despite its `search_` prefix --
#: never bucket these by name prefix.
_REQUIRES_IDENTICAL = frozenset({"search_independent_identical"})
#: PUBLIC alias. The steering deal excludes these ids: instructing the attractor spends the steering
#: budget on the very behaviour the project exists to prevent, and measurably backfired. Still fully
#: AVAILABLE and fully REWARDED when the model chooses it -- only never prescribed.
REQUIRES_IDENTICAL = _REQUIRES_IDENTICAL
_REQUIRES_DISTINCT = frozenset(
    {
        "search_decompose_parallel",
        "search_independent_diverse",
    }
)
#: Strategies that must cite the candidate answer they are acting on. The teacher omits the candidate
#: in about half its `verify_supporting_steps` tasks, which teaches "verify" tasks that are really
#: another full solve.
_REQUIRES_CANDIDATE = frozenset(
    {
        "verify_answer_targeted",
        "verify_supporting_steps",
        "verify_resolve_disagreement",
        "search_counterexample",
    }
)
#: `search_alternative_approach` claims novelty vs what was already tried: distinct from prior tasks.
_REQUIRES_NOVELTY = frozenset({"search_alternative_approach"})

# --------------------------------------------------------------------------- tunables

#: Max pairwise token-set Jaccard below which a task set counts as DISTINCT. 1.0 would accept a
#: single added comma; 0.8 rejects re-orderings and light paraphrase while accepting genuinely
#: different instructions that share the problem's own vocabulary.
#:
#: ⚠️ CALIBRATION WARNING. The turn-0 prompt MANDATES that each task be "fully self-contained", which
#: forces a high shared-token floor between honest tasks -- so a measurable share of genuinely
#: non-collapsed task sets score above this threshold and earn NOTHING, while `[<real task>, "x"]`
#: scores Jaccard 0.000. Raw Jaccard alone therefore rewards junk padding over prompt compliance, which
#: is why `MIN_TASK_TOKENS` and `_is_contentful` exist and why distinctness is counted over CONTENTFUL
#: tasks only.
DISTINCT_JACCARD_MAX: float = 0.8
#: Minimum tasks for a multiplicity claim to be meaningful (closes the fanout-1 vacuous-credit hack).
MIN_MULTIPLICITY: int = 2
#: A task must carry at least this many word tokens to count as real work. Measured mean is 43.6
#: tokens/task, so 8 is far below any honest instruction while rejecting `TASK: 2`, `TASK: a`,
#: `TASK: x`, punctuation-only, LaTeX-only and non-ASCII-only strings -- all of which otherwise score
#: as maximally "distinct" because their token sets are empty or singleton.
MIN_TASK_TOKENS: int = 8
#: Minimum length of a boxed candidate for the verification-citation check to be meaningful. Measured:
#: 245 candidate payloads are a SINGLE character and 726/1,058 are <= 3 chars. With a 1-char candidate
#: "does the task mention the candidate" is near-vacuous -- `cand='1'` matches any task containing a
#: "1", and `cand='n'` matches "angle"/"number"/"integer". Below this length the citation check cannot
#: be trusted, so credit is withheld rather than granted on a coin flip.
MIN_CANDIDATE_LEN: int = 2
#: Default weights. Both small by construction: see `assert_correctness_dominates`.
DEFAULT_BETA: float = 0.05  # consistency bonus, per rollout, in [0, beta]
DEFAULT_GAMMA: float = 0.02  # cost per REDUNDANT call (an executed call adding no distinct task)
#: The DAPO filter column: the `non_tensor_batch` key holding the unshaped binary outcome reward, kept
#: separate from `extra_fields["reward"]` (the shaped total once shaping is enabled).
#:
#: `algorithm.filter_groups.metric` must be set to this key on every shaped arm. verl's DAPO loop
#: special-cases only "seq_final_reward" and "seq_reward" and otherwise looks up
#: `non_tensor_batch[metric_name]`, so naming this column binds the filter to correctness with no verl
#: edit. DAPO keeps a group iff `std > 0`; filtering on the shaped sum gives most unanimous groups a
#: non-zero std, so the shaped arm would keep a different group population than its baseline.
BINARY_REWARD_KEY: str = "reward_binary"

#: Every column `shaping_delta` returns, declared once because three places must agree on it:
#:
#:   1. `shaping_delta` must emit the same set on every exit path: verl's batch collation takes its
#:      column set from the first rollout and asserts every later rollout's keys are in it, so a key
#:      only some rollouts carry crashes the step.
#:   2. `curriculum/prefilter_metrics.py` publishes these names to wandb.
#:   3. `curriculum/agent_loop.py` copies them into `extra_fields`, which makes them columns.
#:
#: Add a key here and to the telemetry dict, and all three follow. `tests/test_shaping_telemetry.py`
#: asserts this tuple and the emitted set are identical, on every exit path.
TELEMETRY_COLUMNS: Tuple[str, ...] = (
    # per-strategy one-hots over the turn-0 declaration; averaged over a step these become shares
    *(f"decl_{sid}" for sid in CANON_IDS),
    "decl_is_identical",  # the documented collapse attractor, called out for a direct read
    "decl_is_verify",  # verify-category share; search_counterexample IS verify-category
    # the four measurement columns, kept separate on purpose: a declaration is not a behaviour, so
    # label presence, menu validity and task shape never collapse into one number
    "shaping_label_present",
    "shaping_label_on_menu",
    "shaping_all_identical",
    "shaping_max_jaccard",
    "shaping_consistency",
    "shaping_redundant_calls",
    "shaping_first_turn_fanout",  # turn 0 only
    "shaping_n_tasks",  # across ALL turns -- a different quantity from first_turn_fanout
    "shaping_distinct_tasks",
    # the three outcome columns, seeded on every exit path
    "shaping_gate_passed",
    "shaping_dup_gated",  # the duplication gate's firing rate; its reward effect is below noise
    "shaping_delta",
)

#: Outcome reward at/above which the shaping term activates. The outcome reward is binary {0,1}, so
#: 1.0 means "only successful rollouts are shaped". Kept as a named threshold rather than `== 1.0`
#: because a future partial-credit grader would otherwise silently gate everything off.
QUALITY_GATE_THRESHOLD: float = 1.0

# --------------------------------------------------------------------------- parsing primitives

#: Byte-mirror of the offline Hermes runner's pattern (`meta_harness/runner.py`). Same flags, same capture.
_STRATEGY_LINE_RE = re.compile(r"^\s*STRATEGY\s*:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)
#: Byte-mirror of the runner's echo filter: drops a verbatim echo of the output skeleton.
_PLACEHOLDER_RE = re.compile(r"^<[^<>]*>$")
#: A rendered `### STRATEGIES` bullet: "- <id>: <menu text>".
_MENU_BULLET_RE = re.compile(r"^-\s+([a-z_]+)\s*:", re.MULTILINE)
#: L3 states its single strategy inline instead of rendering bullets.
_INLINE_STRATEGY_RE = re.compile(r"Use this delegation strategy.*?\"STRATEGY:\s*([a-z_]+)\"", re.S)
_WORD_RE = re.compile(r"[a-z0-9]+")


def parse_strategy(assistant_text: str) -> Optional[str]:
    """Return the FIRST declared `STRATEGY:` value, or None if absent/echoed.

    Byte-mirrors the offline Hermes runner, which takes the first match and then drops a literal echo
    of the `<name>` skeleton placeholder.

    First, not last, and this is load-bearing. Taking the last match lets a policy emit a compliant
    label, then non-compliant tasks, then a second label, so the offline record (first) and the reward
    (last) disagree and the reward paid during training cannot be reproduced by offline replay.

    Like the runner, a placeholder echo as the first match drops the declaration entirely; it does not
    fall through to a later line.

    The value is NOT validated against the menu here -- `consistency` does that, because validity is
    turn-relative and the runtime executes tasks regardless (the label is a nudge, not enforcement).
    """
    match = _STRATEGY_LINE_RE.search(assistant_text or "")
    if not match:
        return None
    value = match.group(1).strip()
    if not value or _PLACEHOLDER_RE.match(value):
        return None
    return value


def parse_menu(template: str) -> Tuple[str, ...]:
    """Return the strategy IDs actually OFFERED by a compiled turn template.

    Reads the rendered `### STRATEGIES` bullets, so it reports what the model was really shown rather
    than what the spec intended. Falls back to L3's inline single-strategy sentence. Returns () for a
    turn that offers no menu (e.g. the report turn).
    """
    ids = tuple(m for m in _MENU_BULLET_RE.findall(template or "") if m in CANON_IDS)
    if ids:
        return ids
    inline = _INLINE_STRATEGY_RE.search(template or "")
    if inline and inline.group(1) in CANON_IDS:
        return (inline.group(1),)
    return ()


def boxed_answers(text: str) -> Tuple[str, ...]:
    r"""Extract every `\boxed{...}` payload, honouring nested braces.

    Used to build the set of candidate answers a verification task could legitimately cite. A regex
    with `[^}]*` would truncate `\boxed{\frac{1}{2}}`, so this counts brace depth.
    """
    out: List[str] = []
    for match in re.finditer(r"\\boxed\s*\{", text or ""):
        depth, start = 1, match.end()
        i = start
        while i < len(text) and depth:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        if not depth:
            payload = text[start : i - 1].strip()
            if payload:
                out.append(payload)
    return tuple(out)


def _tokens(task: str) -> frozenset:
    return frozenset(_WORD_RE.findall((task or "").lower()))


def _cites_candidate(task: str, candidate: str) -> bool:
    r"""True iff `task` cites `candidate` as a delimited token, not as an incidental substring.

    A bare `candidate in task` test is trivially exploitable: 726/1,058 real candidates are 1-3 chars,
    so `TASK: 2` or "solve it again in 12 steps" would earn verification credit, and `cand='n'` would
    match "angle"/"number"/"integer".

    Requires the match to be bounded by a non-alphanumeric character on both sides, so `25` matches
    "is 25 correct?" and "answer=25." but NOT "125" or "250". Candidates are compared case-sensitively
    because mathematical answers are case-significant (`N` vs `n`), and LaTeX payloads such as
    `\frac{1}{2}` are matched literally -- regex-escaped, so no payload can inject a pattern.
    """
    if not candidate or not task:
        return False
    pattern = r"(?<![0-9A-Za-z])" + re.escape(candidate) + r"(?![0-9A-Za-z])"
    return re.search(pattern, task) is not None


def _is_contentful(task: str) -> bool:
    """True iff the task carries at least `MIN_TASK_TOKENS` distinct word tokens.

    Rejects content-free calls such as `TASK: 2`, `TASK: a`, `"?"`, `"!!!"`, `"$$"`, `"\\(\\)"` and
    non-ASCII-only strings. Their token sets are empty or singleton, so without this check a subagent
    call that conveys no task could read as maximally distinct and earn the consistency bonus.

    Counting distinct tokens (not raw length) means a repeated single word cannot pad its way in.
    """
    return len(_tokens(task)) >= MIN_TASK_TOKENS


def contentful_tasks(tasks: Sequence[str]) -> List[str]:
    """Stripped tasks that carry real content. This is the population every credit decision uses."""
    return [t.strip() for t in tasks if t and t.strip() and _is_contentful(t)]


def max_pairwise_jaccard(tasks: Sequence[str]) -> float:
    """Max over all task pairs of |A n B| / |A u B| on token sets. 1.0 == some pair is a token-set
    duplicate; 0.0 == no pair shares a word. Returns 0.0 for fewer than two tasks (no pair exists).

    Token sets rather than byte equality: this is what makes word-order and punctuation edits
    worthless as a way to look distinct. It is still only a LEXICAL measure -- see the module
    docstring on why that is accepted here and why the term stays small.
    """
    sets = [_tokens(t) for t in tasks]
    worst = 0.0
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            # An empty token set is content-free, not maximally distinct: either side empty counts the
            # pair as a duplicate, so emptiness can never buy diversity.
            if not sets[i] or not sets[j]:
                worst = 1.0
                continue
            union = sets[i] | sets[j]
            worst = max(worst, len(sets[i] & sets[j]) / len(union))
    return worst


def distinct_task_count(tasks: Sequence[str]) -> int:
    """Number of distinct tasks under trim-only normalization.

    Trim-only is the audited headline convention; a whitespace-collapsing variant was measured to
    agree with it on every flagged rollout, so the choice is not load-bearing.
    """
    return len({(t or "").strip() for t in tasks})


# --------------------------------------------------------------------------- the consistency term


def turn_consistency(
    declared: Optional[str],
    tasks: Sequence[str],
    menu: Sequence[str],
    candidates: Iterable[str] = (),
    prior_tasks: Sequence[str] = (),
    *,
    jaccard_max: float = DISTINCT_JACCARD_MAX,
) -> float:
    """1.0 if the emitted tasks honour the declared strategy on THIS turn, else 0.0.

    Binary rather than graded: a partial-credit surface is a bigger hacking target than a cliff, and
    a per-turn cliff still averages to a graded per-rollout signal across turns.

    Scores 0.0 for a missing label and for an off-menu label -- the two interface failures the run
    must not tolerate, both of which have been measured at near-total rates on real arms. A canonical
    ID offered on a DIFFERENT turn still counts as off-menu here, because `menu` is the turn's own
    rendered bullet list.
    """
    if not declared or declared not in CANON_IDS or declared not in set(menu):
        return 0.0

    # EVERY branch below judges only CONTENTFUL tasks. A content-free string ("2", "a", "?", "$$")
    # is not a task, so it can neither earn credit nor manufacture apparent diversity.
    real = contentful_tasks(tasks)

    if declared in _REQUIRES_IDENTICAL:
        # Honest self-consistency sampling: full credit. Requires real multiplicity, else "identical"
        # is vacuous and would be free.
        if len(real) < MIN_MULTIPLICITY:
            return 0.0
        return 1.0 if distinct_task_count(real) == 1 else 0.0

    if declared in _REQUIRES_DISTINCT:
        if len(real) < MIN_MULTIPLICITY:
            return 0.0
        if distinct_task_count(real) != len(real):
            return 0.0
        return 1.0 if max_pairwise_jaccard(real) < jaccard_max else 0.0

    if declared in _REQUIRES_NOVELTY:
        # Claims an approach unlike those already attempted, so compare each task against each prior
        # task individually. `max_pairwise_jaccard([task, *prior])` would also score prior-vs-prior
        # pairs and pin the max at 1.0 whenever the previous turn had collapsed (68.9% of real turn-0s).
        if len(real) < MIN_MULTIPLICITY and not prior_tasks:
            # first turn with no prior work to be novel against: require real multiplicity like the
            # other search strategies, so a single one-token task cannot collect the bonus.
            return 0.0
        if not real:
            return 0.0
        prior = contentful_tasks(prior_tasks)
        if not prior:
            # nothing to differ from: fall back to the distinctness requirement
            if len(real) < MIN_MULTIPLICITY:
                return 0.0
            return 1.0 if max_pairwise_jaccard(real) < jaccard_max else 0.0
        for task in real:
            for previous in prior:
                if max_pairwise_jaccard([task, previous]) >= jaccard_max:
                    return 0.0
        return 1.0

    if declared in _REQUIRES_CANDIDATE:
        # Does the task cite an answer a prior report actually produced? Grounded in real evidence, so
        # there is no detector -- but the citation must be a delimited token match (`_cites_candidate`),
        # and candidates shorter than MIN_CANDIDATE_LEN are ignored.
        cands = [c.strip() for c in candidates if c and c.strip() and len(c.strip()) >= MIN_CANDIDATE_LEN]
        if not cands or not real:
            return 0.0
        return 1.0 if any(_cites_candidate(t, c) for t in real for c in cands) else 0.0

    return 0.0  # unreachable while CANON_IDS is fully partitioned; fail closed if it is not


def delegating_turns(turn_observations: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep only turns that actually delegate, i.e. that offered a strategy menu.

    A report turn offers no menu (`parse_menu` returns `()` for it) and emits no tasks, so including
    it would score a guaranteed 0.0 and divide the effective bonus: a 3-step harness would cap at
    2/3*beta and a 4-step at 3/4*beta, and the two would no longer be comparable.
    """
    return [obs for obs in turn_observations if obs.get("menu")]


def rollout_consistency(turn_observations: Sequence[Dict[str, Any]]) -> float:
    """Mean `turn_consistency` over the rollout's DELEGATING turns; 0.0 if there are none.

    Averaging (not summing) keeps the term in [0, 1] regardless of harness depth, so beta is the
    exact maximum bonus and the 3-step and 4-step harnesses stay comparable. Non-delegating turns are
    dropped by `delegating_turns` rather than scored as zeros.
    """
    scores = [
        turn_consistency(
            obs.get("declared"),
            obs.get("tasks") or (),
            obs.get("menu") or (),
            obs.get("candidates") or (),
            obs.get("prior_tasks") or (),
        )
        for obs in delegating_turns(turn_observations)
    ]
    return sum(scores) / len(scores) if scores else 0.0


# --------------------------------------------------------------------------- the redundancy term


def effective_distinct_count(tasks: Sequence[str]) -> int:
    """Number of tasks that contribute genuinely NEW instruction, under the SAME notion of "same"
    that `turn_consistency` uses for distinctness.

    Greedy: walk the tasks and keep one only if its token-set Jaccard against every already-kept task
    is below `DISTINCT_JACCARD_MAX`. Content-free tasks never count as new.

    Not byte equality: under it `[P, P+".", P+".."]` would count as three distinct tasks, so one
    trailing character would exempt three identical generations from the redundancy cost. Both terms
    use the same token-set notion.
    """
    kept: List[str] = []
    for task in contentful_tasks(tasks):
        if all(max_pairwise_jaccard([task, k]) < DISTINCT_JACCARD_MAX for k in kept):
            kept.append(task)
    return len(kept)


def redundant_call_count(turn_observations: Sequence[Dict[str, Any]]) -> int:
    """Executed calls that added no distinct instruction, summed over delegating turns.

    Per turn: `len(executed tasks) - effective_distinct_count(tasks)`. Fanout-3-with-3-genuinely-
    distinct-tasks is FREE; three copies (or near-copies, or two copies plus a junk stub) of one
    instruction costs 2. This prices only the redundancy, never delegation itself -- a flat per-call
    cost near gamma would swamp delegation's small measured marginal value and could suppress the
    harness outright.

    Counts EMITTED tasks, which the runtime executes one-for-one, so this is real backend work. A
    content-free task still COSTS a call while contributing no distinct instruction, so padding with
    junk stubs is charged rather than rewarded.
    """
    total = 0
    for obs in delegating_turns(turn_observations):
        executed = [(t or "").strip() for t in (obs.get("tasks") or ()) if (t or "").strip()]
        if len(executed) > 1:
            total += max(0, len(executed) - effective_distinct_count(executed))
    return total


def max_redundant_for_spec(spec: Dict[str, Any]) -> int:
    """Worst-case redundant-call count for a compiled spec: sum over delegating turns of
    `max_tasks - 1`.

    Use this to parameterise `assert_correctness_dominates` instead of a literal. A hardcoded 6 is
    EXACT (zero slack) for the 4-step specs -- 3 delegating turns x max_tasks 3 -> 3*(3-1) = 6 -- and
    would silently certify a false bound for any deeper or wider harness.
    """
    total = 0
    for turn in spec.get("turns", ()) or ():
        if turn.get("action") == "delegate":
            total += max(0, int(turn.get("max_tasks", 0)) - 1)
    return total


# --------------------------------------------------------------------------- the shaped total


def shaping_delta(
    turn_observations: Sequence[Dict[str, Any]],
    *,
    beta: float = DEFAULT_BETA,
    gamma: float = DEFAULT_GAMMA,
    answer_dropped: bool = False,
    outcome_reward: Optional[float] = None,
    quality_gate: bool = True,
    dup_gate: bool = False,
) -> Tuple[float, Dict[str, float]]:
    """Return `(delta, telemetry)`; the caller adds `delta` to the outcome reward.

        delta = 1[outcome_reward >= QUALITY_GATE_THRESHOLD] * (beta*consistency - gamma*redundant)
                * 1[NOT (dup_gate AND all first-turn tasks identical)]

    `dup_gate` (default OFF) withholds the ENTIRE bonus from a fully-duplicated rollout rather than
    subtracting a little more; see the gate block below for why raising `gamma` cannot work.

    QUALITY GATING (on by default) is the SMERL principle -- a behavioral bonus is active only on
    trajectories that achieved the task -- and it is strictly better than paying unconditionally:

    1. it removes the "trash the search to farm shaping" exploit outright: an incorrect rollout gets
       exactly 0.0 however well-formed its declarations are;
    2. correctness dominance becomes STRUCTURAL rather than a tuned inequality (incorrect == 0.0,
       correct >= 1 - gamma*max_redundant), so mis-sizing beta cannot break it;
    3. it removes the delegation-suppression risk: a failing rollout pays no redundancy cost, so the
       policy is never taught "stop delegating when the problem looks hard".

    So the interpretation is *among the strategies that work, prefer keeping distinct ones alive*, and
    never punish exploration that failed.

    Returns exactly 0.0 when `answer_dropped`, mirroring the reward-alignment gate: if truncation
    removed the graded answer from the trained window the outcome reward is zeroed, and paying a bonus
    there would credit tokens that are not in the optimized sequence.

    `outcome_reward=None` with `quality_gate=True` fails CLOSED (delta 0.0): a caller that forgot to
    pass the reward must not silently get ungated shaping.

    The telemetry dict is emitted whether or not shaping is ENABLED and whether or not the gate
    passes, so the baseline arm is measured by the same code that shapes the treatments.
    """
    consistency = rollout_consistency(turn_observations)
    redundant = redundant_call_count(turn_observations)
    n_tasks = sum(len(obs.get("tasks") or ()) for obs in turn_observations)
    distinct = sum(distinct_task_count(obs.get("tasks") or ()) for obs in turn_observations)

    first = turn_observations[0] if turn_observations else {}
    first_tasks = [(t or "").strip() for t in (first.get("tasks") or ()) if (t or "").strip()]
    first_declared = first.get("declared")

    declared_id = first_declared if first_declared in CANON_IDS else None

    telemetry: Dict[str, float] = {
        "shaping_consistency": float(consistency),
        "shaping_redundant_calls": float(redundant),
        "shaping_n_tasks": float(n_tasks),
        "shaping_distinct_tasks": float(distinct),
        # the four measurement columns, kept separate: a declaration is not a behavior, so label
        # presence, menu validity and task shape never collapse into one number.
        "shaping_label_present": float(bool(first_declared)),
        "shaping_label_on_menu": float(bool(first_declared) and first_declared in set(first.get("menu") or ())),
        # the audited headline duplicate metric: fanout >= 2 with all task strings identical.
        "shaping_all_identical": float(len(first_tasks) >= MIN_MULTIPLICITY and distinct_task_count(first_tasks) == 1),
        "shaping_first_turn_fanout": float(len(first_tasks)),
        "shaping_max_jaccard": float(max_pairwise_jaccard(first_tasks)),
        # The three outcome columns are seeded here, not only on the paths that compute them. Every key
        # becomes a `non_tensor_batch` column, and verl's `list_of_dict_to_dict_of_list` takes its key
        # set from the first rollout and asserts every later rollout's keys are present, so a key only
        # some rollouts carry crashes the step. The branches below overwrite the values they own.
        "shaping_gate_passed": 0.0,
        "shaping_dup_gated": 0.0,
        "shaping_delta": 0.0,
    }

    # Which strategy turn 0 declared: a one-hot over the 8 canonical IDs, plus two aggregates; averaged
    # over a step's rollouts, each becomes that ID's share. Label-present / label-on-menu cannot show
    # the search/verify balance: declaring `search_independent_identical` on every first turn scores
    # 1.0 on both, and that concentration is the collapse signature.
    for sid in CANON_IDS:
        telemetry[f"decl_{sid}"] = 1.0 if declared_id == sid else 0.0
    # the licensed shortcut, called out separately: it is the documented collapse attractor
    telemetry["decl_is_identical"] = 1.0 if declared_id == "search_independent_identical" else 0.0
    # verify-category share. `search_counterexample` is VERIFY-category despite its `search_` prefix,
    # so bucket by the curated set and NEVER by string prefix.
    telemetry["decl_is_verify"] = 1.0 if declared_id in _REQUIRES_CANDIDATE else 0.0

    if answer_dropped:  # seeded zeros above are already correct
        return 0.0, telemetry

    # QUALITY GATE (SMERL principle). Fails CLOSED on a missing outcome_reward.
    if quality_gate:
        gate_passed = outcome_reward is not None and float(outcome_reward) >= QUALITY_GATE_THRESHOLD
    else:
        gate_passed = True
    telemetry["shaping_gate_passed"] = float(bool(gate_passed))

    if not gate_passed:  # seeded zero above is already correct
        return 0.0, telemetry

    delta = beta * consistency - gamma * float(redundant)

    # Duplication gate (`dup_gate`, default off). A gamma small enough to pass
    # `assert_correctness_dominates` is orders of magnitude too small to price duplication (gamma had
    # no measurable effect on three independent estimators), so on a rollout whose first-turn tasks are
    # all identical the entire bonus is withheld instead. It only removes bonus (|delta| <= beta), is
    # quality-gated, still requires MIN_MULTIPLICITY tasks, and prices the attractor rather than
    # fanout, so varied parallel sampling keeps full credit.
    if dup_gate and telemetry["shaping_all_identical"] >= 1.0:
        telemetry["shaping_dup_gated"] = 1.0
        delta = 0.0

    telemetry["shaping_delta"] = float(delta)
    return float(delta), telemetry


def false_reliance_delta(hit_digest_wrong: float, *, beta: float, outcome_reward: float, answer_dropped: bool) -> float:
    """The DIGEST FALSE-RELIANCE penalty: -beta on a FAILED rollout whose final answer adopted the wrong
    answer its served digest asserts or leads to.

    Under outcome reward alone, "copied the wrong digest" and "failed some other way" both score 0, so a
    wrong-digest group carries no signal against copying unless some rollout fully recovers, while a
    right-digest group rewards copying directly -- the asymmetry that showed up as rising anchoring
    without this term. With 0 <= beta < 1: correct (1) > other wrong (0) > copied wrong (-beta).

    Zero when beta == 0 (the default, so the objective is byte-identical to the paper's), on a correct
    rollout (it cannot be the wrong answer), and when truncation dropped the graded answer from the
    trained window (the base loop already zeroed that reward; a penalty would land on tokens that were
    not optimized).

    This is the digestion-training penalty (tutorials/04_reasoning_from_digests.ipynb).
    """
    if not beta or answer_dropped or outcome_reward != 0.0 or hit_digest_wrong != 1.0:
        return 0.0
    return -float(beta)


def task_signature(turn_observations: Sequence[Dict[str, Any]]) -> str:
    """A short, order-insensitive fingerprint of the rollout's FIRST-TURN task set.

    Two rollouts share a signature iff they asked for the same set of things, ignoring task order,
    whitespace, punctuation and duplicate words. Counting distinct signatures among a problem's
    correct rollouts gives the per-step multiplicity metric (`mult_correct` in prefilter_metrics.py).

    Deliberately uses the same token normalisation as the reward (`_tokens`), so "the same task" means
    one thing everywhere. NOTE this is exact-set equality after normalisation, NOT the Jaccard
    threshold -- it is a hash, and near-duplicates therefore land in different buckets. That makes
    `mult_correct` an UPPER bound on approach diversity; read it alongside `shaping_max_jaccard`, which
    is what catches paraphrase.
    """
    import hashlib

    norm = (
        sorted(" ".join(sorted(_tokens(t))) for t in contentful_tasks(turn_observations[0].get("tasks") or ()))
        if turn_observations
        else []
    )
    if not norm:
        return ""
    return hashlib.sha1("|".join(norm).encode("utf-8", "surrogatepass")).hexdigest()[:16]


def assert_filter_metric_is_binary(config) -> None:
    """Raise unless DAPO's degenerate-group filter reads the UNSHAPED binary reward.

    Call on the DRIVER before `init_workers()`, so a misconfigured shaped arm dies in seconds instead
    of training a different algorithm than its baseline for 12 hours. See `BINARY_REWARD_KEY` for the
    measured consequence of getting this wrong.

    A no-op when shaping is disabled: with beta == gamma == 0 the shaped total equals the binary
    reward, so `seq_reward` remains a faithful filter metric and the baseline arm needs no change.
    """
    algo = getattr(config, "algorithm", None)
    fg = getattr(algo, "filter_groups", None) if algo is not None else None
    if fg is None or not bool(getattr(fg, "enable", False)):
        return  # no dynamic sampling: nothing to bind

    metric = str(getattr(fg, "metric", "") or "")
    if metric != BINARY_REWARD_KEY:
        raise ValueError(
            f"algorithm.filter_groups.metric is {metric!r}, but a shaped arm MUST filter on the "
            f"unshaped binary reward column {BINARY_REWARD_KEY!r}. With a continuous shaped metric, "
            f"~82% of unanimous groups acquire non-zero std and survive DAPO's std>0 filter, so this "
            f"arm would retain a different group population than its baseline -- a different "
            f"algorithm, not a different treatment (the D2 defect). "
            f"Set algorithm.filter_groups.metric={BINARY_REWARD_KEY}."
        )


def assert_correctness_dominates(
    *,
    beta: float = DEFAULT_BETA,
    gamma: float = DEFAULT_GAMMA,
    max_redundant: int = 6,
    quality_gate: bool = True,
) -> None:
    """Raise unless every correct rollout outranks every incorrect one under (beta, gamma).

    Against an outcome-only reward the measured optimal policy was to copy turn-0, so any shaping
    large enough to trade against correctness WILL be found.

    With `quality_gate=True` an incorrect rollout scores EXACTLY 0.0 (no shaping is applied at all),
    so the only remaining requirement is that a correct rollout cannot be driven to or below zero by
    the redundancy cost: `1 - gamma*max_redundant > 0`. Dominance is then structural rather than a
    tuned inequality, and beta is unconstrained by this guard.

    With `quality_gate=False` the ungated bound applies: best incorrect is `0 + beta` and worst
    correct is `1 - gamma*max_redundant`, so beta must be small.

    `max_redundant` must bound the redundant-call count for the harness in use. For a 3-step L2
    harness with fanout <= 3 and two delegating turns the true maximum is 2 per turn = 4; the default
    6 is deliberately loose. It is a REQUIREMENT on the caller, not a discovered fact: a harness with
    more delegating turns or a higher fanout cap raises it, and passing a stale value would certify a
    bound that does not hold.

    Called at driver start-up (fail fast, before any GPU work) and from the offline replay.
    """
    if beta < 0 or gamma < 0:
        raise ValueError(f"beta and gamma must be non-negative; got {beta=}, {gamma=}")
    if max_redundant < 0:
        raise ValueError(f"max_redundant must be non-negative; got {max_redundant}")

    worst_correct = 1.0 - gamma * float(max_redundant)
    best_incorrect = 0.0 if quality_gate else (0.0 + beta)

    if not worst_correct > best_incorrect:
        detail = (
            "the redundancy cost can drive a CORRECT rollout to or below an incorrect one's score"
            if quality_gate
            else "an INCORRECT rollout plus its consistency bonus can outrank a correct one"
        )
        raise ValueError(
            f"shaping breaks correctness dominance ({detail}): worst correct = "
            f"1 - {gamma}*{max_redundant} = {worst_correct:.4f} is not > best incorrect = "
            f"{best_incorrect:.4f}. Lower gamma"
            f"{'' if quality_gate else '/beta'}."
        )


# --------------------------------------------------------------------------- proactive steering

#: Appended to the turn-0 user message. Names ONE offered strategy without describing how to do it --
#: the menu already carries the description, and restating it would change the prompt's information
#: content rather than only its emphasis.
STEERING_TEMPLATE = "\n\nFor this attempt, use the {strategy} strategy."


def steering_line(strategy: str) -> str:
    """Render the steering sentence for one strategy ID. Empty string for an unknown ID (fail soft:
    a steering miss must degrade to the unsteered condition, never to a malformed prompt)."""
    if strategy not in CANON_IDS:
        return ""
    return STEERING_TEMPLATE.format(strategy=strategy)


def choose_steering(menu: Sequence[str], draw: float) -> Optional[str]:
    """Pick one strategy from the turn's OWN rendered menu, from a uniform `draw` in [0, 1).

    Drawing from the rendered menu (not from CANON_IDS) is what keeps steering legal: naming a
    strategy the turn never offered would contradict the prompt and make menu-validity telemetry
    meaningless. Returns None for an empty menu.

    `draw` is supplied by the caller so this stays pure and the arm's assignment is reproducible from
    (seed, step, problem[, ordinal]) alone.
    """
    offered = [s for s in menu if s in CANON_IDS]
    if not offered:
        return None
    idx = int(draw * len(offered))
    return offered[min(idx, len(offered) - 1)]
