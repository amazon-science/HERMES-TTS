"""PRE-FILTER reward + behavior telemetry for the DAPO curriculum loop.

WHY IT EXISTS. verl's own `compute_data_metrics` runs on the POST-filter batch -- only the groups that
survived DAPO's `std > 0` rule and made the `train_batch_size` cut. That rule drops every group where
all `n` rollouts agree, all-correct and all-wrong alike, so `critic/score/mean` is conditioned on
WITHIN-GROUP DISAGREEMENT: it is pulled mechanically toward 0.5 and is a biased estimate of accuracy.
Two consequences: the post-filter reward trajectory must not be read as model performance; and a
reward-shaping arm changes WHICH groups have nonzero variance, hence the surviving population, so
comparing a shaped arm to a baseline on a post-filter metric compares two different problem
populations. Pre-filter telemetry is a PRECONDITION for the arms to be comparable.

THE SEAM. DAPO calls `compute_reward` on the FULL generated batch, before the filter branch, and
resolves it as a module global -- so rebinding that module's attribute intercepts it with no verl edit.

⚠️ DAPO's OTHER `compute_reward` call site is REMAX-only and unreachable under `adv_estimator: grpo`.
It is not otherwise guarded: under `remax` that greedy-decode baseline pass would be pooled
indistinguishably into these numbers. Re-check this module if the estimator ever changes.

WHAT IT PUBLISHES (all prefixed `prefilter/`)
    shaped_score_mean       mean of whatever rides the reward slot over ALL generated rollouts (on a
                            shaped arm this is the SHAPED mean, not the solve rate)
    reward_pretrunc_mean    the UNSHAPED binary solve rate -- the honest accuracy number
    n_rollouts / n_groups   how many rollouts that mean is over; distinct uids seen
    frac_groups_allsame     fraction of groups DAPO DROPS (std == 0), i.e. generation thrown away
    frac_groups_allcorrect / frac_groups_allwrong    the two halves of that
    group_reward_std_mean   mean within-group std, pre-filter
    group_metric_is_binary  1.0 iff the group block used a true binary column
    gen_batches_this_step   refill rounds contributing to this step
    telemetry_ok            0.0 on any step where an observation or publish failed

Plus `<key>_mean` for every present key in `BEHAVIOR_KEYS`. The base agent loop emits the
`_LIVE_KEYS` except `digest_false_reliance_delta`; the curriculum loop's shaping hook adds that one
and the `shaping_*` / `steering_*` keys. Absent keys are skipped silently.

A step may call `compute_reward` several times (DAPO regenerates when too few groups survive). The
wrapper accumulates and the publish hook resets, so each published value covers exactly the rollouts
generated for that optimizer step.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, List

from . import strategy_shaping as shaping

PREFIX = "prefilter"

#: `non_tensor_batch` column holding the UNSHAPED binary outcome reward, if the arm publishes one.
#: A shaped arm must also set `algorithm.filter_groups.metric` to this name.
BINARY_COLUMN = shaping.BINARY_REWARD_KEY

#: Per-rollout behavioral keys to summarise pre-filter, from the agent loop's `extra_fields`.
#: Absent keys are skipped silently, so this list may name keys an arm does not emit.
#:
#: Live on every arm (emitted by the base delegation agent loop, except
#: `digest_false_reliance_delta`, which the curriculum loop adds):
_LIVE_KEYS = (
    # the outcome reward BEFORE the truncation gate zeroed it -- pre-filter, so it is the cleanest
    # available estimate of the raw solve rate, and the preferred binary column for group structure
    "reward_pretrunc",
    "answer_dropped",
    "parse_failed",
    "n_subagents",
    # Digest false-reliance probe (digestion training; delegation_agent_loop.py). 0.0 on rows that serve no wrong
    # digest, so the PRE-filter false-reliance rate is hit_digest_wrong_mean / digest_wrong_row_mean --
    # and pre-filter is the one that answers the question. DAPO drops all-wrong groups, which is exactly
    # where copying a wrong digest concentrates, so the post-filter rate in main_curriculum's reduction
    # is a biased estimator of it.
    "digest_wrong_row",
    "hit_digest_wrong",
    "digest_false_reliance_delta",
    "digest_probe_error",  # probes that raised (read as no hit, never a crash); should stay 0
)
#: Emitted by the curriculum loop's shaping and steering hooks. Absent keys are skipped silently, so
#: naming one an arm does not emit is harmless.
#:
#: The shaping columns are spliced in from `strategy_shaping.TELEMETRY_COLUMNS` rather than re-listed,
#: so a key added there reaches wandb without an edit here.
_FORWARD_KEYS = (
    BINARY_COLUMN,
    *shaping.TELEMETRY_COLUMNS,
    "steering_applied",
    # TURN-0 steering flag. `steering_applied` is the OR across delegating turns, which under
    # `balanced` leaves some groups with no unsteered rollout and therefore NO usable pair. The turn-0
    # deal holds a fixed steered/unsteered split in every group, so the paired contrast keys on this.
    "steering_applied_t0",
    # compliance among STEERED rollouts only (NaN on unsteered, and summarise() drops non-finite
    # values, so the mean is the rate among the steered subset rather than a diluted average)
    "steering_complied",
    # per-TURN steering rate (the knob's own units); steering_applied is the ROLLOUT-level
    # dose and is HIGHER whenever a spec has >1 delegating turn (0.75 vs 0.50 for l2_3step_sv)
    "steering_turn_rate",
)
BEHAVIOR_KEYS = _LIVE_KEYS + _FORWARD_KEYS

#: STRING-valued per-rollout columns, collected verbatim and never averaged. `task_signature` is an
#: order-insensitive hash of the first-turn task set; grouping it by problem gives the per-step
#: solution multiplicity that governs whether a diversity intervention has anything to act on.
STRING_KEYS = ("task_signature",)


class _StepAccumulator:
    """Pools rollouts across ONE published optimizer step's refill rounds.

    ⚠️ RESET IS DRIVEN BY THE PUBLISH SIDE, not by a step number. `meta_info["global_steps"]` is NEVER
    set on the DAPO training path -- the base trainer's `fit()` sets it but DAPO's does not, and the
    batch reaching `compute_reward` carries only `reward_extra_keys`. Keying reset on that value makes
    it never advance and never reset, so every metric silently becomes a run-to-date cumulative average
    (a shaping arm's trajectory would look FLAT) and `summarise()` slows by orders of magnitude.

    Reset-after-read is correct by construction: `compute_data_metrics` is called exactly once per
    PUBLISHED step and the refill path skips it, so everything accumulated between two publishes is
    exactly one step's generations, including all of its refill rounds.
    """

    def __init__(self) -> None:
        self.calls: int = 0
        self.scores: List[float] = []
        self.uids: List[str] = []
        self.behavior: Dict[str, List[float]] = {}
        #: set when an observation had to be dropped, so absence is visible rather than silent
        self.degraded: bool = False

    def reset(self) -> None:
        self.calls = 0
        self.scores = []
        self.uids = []
        self.behavior = {}
        self.degraded = False


#: One module-scope accumulator, closed over by both patches. It is not reached through an attribute
#: on `compute_reward`: a later wrapper of that function would not carry the attribute, and every
#: `prefilter/*` key would vanish.
_ACC = _StepAccumulator()


def summarise(scores: List[float], uids: List[str], behavior: Dict[str, List[float]], calls: int) -> Dict[str, float]:
    """Build the metric dict from pooled pre-filter observations. Pure, so it is unit-testable.

    `scores` is the row sum of the reward tensor, i.e. whatever rides the reward slot -- the SHAPED
    total on a shaped arm. The GROUP-STRUCTURE block therefore prefers the binary correctness column
    from `behavior` when it is available, because "how many groups are unanimous" is a statement about
    CORRECTNESS. Computing it from a continuous shaped score would drive `frac_groups_allsame` toward
    0 exactly on the arm that most needs the diagnostic.
    """
    import numpy as np

    out: Dict[str, float] = {}
    if not scores:
        return out

    arr = np.asarray(scores, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return out

    # NOTE the name: on a shaped arm this is the SHAPED mean, not the solve rate. The unshaped solve
    # rate is published as prefilter/reward_pretrunc_mean from the behavior block below.
    out[f"{PREFIX}/shaped_score_mean"] = float(arr.mean())
    out[f"{PREFIX}/n_rollouts"] = float(arr.size)
    out[f"{PREFIX}/gen_batches_this_step"] = float(calls)

    # ---- group structure: what DAPO's filter acts on, hence what biases the post-filter metric ----
    # Prefer an explicit binary correctness column; fall back to the reward row sum (correct when
    # shaping is off, i.e. on the baseline arm).
    binary = None
    for key in (BINARY_COLUMN, "reward_pretrunc"):
        vals = behavior.get(key)
        if vals is not None and len(vals) == len(scores):
            binary = [float(v) for v in vals]
            out[f"{PREFIX}/group_metric_is_binary"] = 1.0
            break
    if binary is None:
        binary = [float(s) for s in scores]
        out[f"{PREFIX}/group_metric_is_binary"] = 0.0

    if uids and len(uids) == len(binary):
        groups: Dict[str, List[float]] = {}
        for uid, value in zip(uids, binary):
            if value == value:  # drop NaN
                groups.setdefault(str(uid), []).append(float(value))
        if groups:
            stds, all_same, all_correct, all_wrong = [], 0, 0, 0
            for vals in groups.values():
                # population std (ddof=0), matching DAPO's own np.std in the keep rule
                stds.append(float(np.std(vals)))
                if len(set(vals)) == 1:
                    all_same += 1
                    # binary outcome reward: a unanimous group is all-1 or all-0
                    if vals[0] > 0.5:
                        all_correct += 1
                    else:
                        all_wrong += 1
            n = float(len(groups))
            out[f"{PREFIX}/n_groups"] = n
            out[f"{PREFIX}/group_reward_std_mean"] = float(np.mean(stds))
            # the fraction DAPO DISCARDS -- directly explains the post-filter metric's bias, and how
            # much generation is being thrown away each step
            out[f"{PREFIX}/frac_groups_allsame"] = all_same / n
            out[f"{PREFIX}/frac_groups_allcorrect"] = all_correct / n
            out[f"{PREFIX}/frac_groups_allwrong"] = all_wrong / n

    for key, vals in behavior.items():
        if key in STRING_KEYS:
            continue  # string columns are grouped, never averaged
        try:
            varr = np.asarray(vals, dtype=float)
        except (TypeError, ValueError):
            continue
        varr = varr[np.isfinite(varr)]
        if varr.size:
            out[f"{PREFIX}/{key}_mean"] = float(varr.mean())

    # ---- SOLUTION MULTIPLICITY, per step (the gate quantity; it moves 8x over a run) --------------
    out.update(_multiplicity(uids, binary, behavior.get("task_signature")))
    # ---- STRATEGY CONCENTRATION: is the repertoire collapsing, whichever ID it collapses to? ------
    out.update(_strategy_concentration(behavior))
    # ---- DEPLOYMENT-CONDITION BLOCK: the UNSTEERED subpopulation only ------------------------------
    # `balanced` leaves 4 of 8 rollouts per group unsteered, and eval is always unsteered, so those
    # rollouts are prompted exactly like eval. Their per-step trend asks whether the trained policy
    # behaves better without the steering line, which the paired contrast cannot answer (it measures
    # the effect of the line inside a steered run). At gen_batch_size 48 that is 192 rollouts per
    # generation round, directly comparable to a steering-off control, whose batches are unsteered.
    out.update(_unsteered_only(behavior, binary))
    # ---- WITHIN-GROUP PAIRED CONTRAST (steered vs unsteered, same problem/step/weights) -----------
    # Problem difficulty and seed effects cancel inside the pair, so its MDE (0.018 at 82 steps, 0.033
    # at 24) is below the effects being measured; between-arm tests needed 8 seeds to reach 0.041.
    # Emits nothing when steering is off, so the unsteered arms are unaffected.
    out.update(_paired_steering_contrast(uids, behavior, binary))
    return out


def _strategy_concentration(behavior: Dict[str, List[float]]) -> Dict[str, float]:
    """Normalised entropy + top-share over the declared turn-0 strategy distribution.

    The per-ID shares (`decl_<id>_mean`) already say which strategies are used; a collapse needs one
    number that is agnostic to which ID won, since different arms collapse onto different IDs.

        strategy_top_share  : share of the single most-declared ID.  1.0 == fully collapsed.
        strategy_entropy    : Shannon entropy over the offered IDs, normalised to [0,1] by log(k) where
                              k = number of IDs actually seen this step. 0.0 == fully collapsed.

    Normalising by the observed k (not by 8) matters for a turn that offers only 3 IDs: the
    l2_3step_sv search menu has 3 bullets, so log(8) would cap the metric near 0.53 and look like
    permanent collapse.
    """
    import math

    shares: Dict[str, float] = {}
    for key, vals in behavior.items():
        if not key.startswith("decl_") or key in ("decl_is_identical", "decl_is_verify"):
            continue
        finite = [v for v in vals if v == v]
        if finite:
            shares[key] = sum(finite) / len(finite)

    total = sum(shares.values())
    if total <= 0:
        return {}
    probs = [v / total for v in shares.values() if v > 0]
    if not probs:
        return {}
    out = {f"{PREFIX}/strategy_top_share": max(probs)}
    k = len(probs)
    if k > 1:
        ent = -sum(p * math.log(p) for p in probs)
        out[f"{PREFIX}/strategy_entropy"] = ent / math.log(k)
    else:
        out[f"{PREFIX}/strategy_entropy"] = 0.0  # one ID only == fully collapsed
    out[f"{PREFIX}/strategy_n_distinct"] = float(k)
    return out


def _unsteered_only(behavior: Dict[str, List[float]], binary: List[float]) -> Dict[str, float]:
    """Behaviour of the UNSTEERED rollouts only -- the deployment condition, on-policy.

    Eval never steers, so an intervention that improves behaviour only while the steering line is
    present has not improved the deployed policy. The unsteered rollouts in a balanced batch carry the
    eval prompt exactly, so their per-step trend shows whether training moved the policy itself.

    Comparable across arms, unlike the paired contrast: a steering-off control's batch is fully
    unsteered, so its `unsteered/*` is its whole-batch behaviour, measured on the same prompt condition
    as a steered arm's `unsteered/*`.

    Emits nothing when no rollout is unsteered (e.g. steering_fraction=1.0), rather than silently
    reporting a whole-batch number under an `unsteered/` name.
    """
    steer = behavior.get("steering_applied_t0") or behavior.get("steering_applied")
    if not steer:
        return {}
    idx = [i for i, v in enumerate(steer) if v == v and v <= 0.5]
    if not idx:
        return {}
    out: Dict[str, float] = {"unsteered/n": float(len(idx))}
    targets = {
        "all_identical": behavior.get("shaping_all_identical"),
        "redundant": behavior.get("shaping_redundant_calls"),
        "decl_is_identical": behavior.get("decl_is_identical"),
        "distinct_tasks": behavior.get("shaping_distinct_tasks"),
        "consistency": behavior.get("shaping_consistency"),
        "label_present": behavior.get("shaping_label_present"),
        "correct": binary if binary else None,
    }
    for name, col in targets.items():
        if not col:
            continue
        vals = [float(col[i]) for i in idx if i < len(col) and col[i] == col[i]]
        if vals:
            out[f"unsteered/{name}"] = sum(vals) / len(vals)
    return out


def _paired_steering_contrast(
    uids: List[str], behavior: Dict[str, List[float]], binary: List[float]
) -> Dict[str, float]:
    """WITHIN-GROUP paired contrast: steered vs unsteered rollouts OF THE SAME PROBLEM.

    A between-arm test is swamped by run-to-run seed variation: even at eight seeds the minimum
    detectable effect stays above the effects being measured, and a pure control "won" most steps in
    held-out calibration. `steering_mode=balanced` guarantees both a steered and an unsteered
    subpopulation in every group, so each group yields one difference at fixed problem, step and policy
    weights. Problem difficulty and seed effects cancel inside the pair, leaving rollout-level noise,
    and pooling pairs over a few dozen steps drops the MDE below the effect size with no extra
    rollouts and no extra arm.

    Published per step (all `paired/`): the mean difference, its standard error over groups, and the
    number of usable pairs. `paired/*_t` is diff/SE, so |t| > 2 is the quick read; a test across steps
    is done offline.

    Only groups containing BOTH conditions contribute. Under `balanced` that is every group; under the
    hash draw a small tail of groups is all-steered or all-unsteered, so the count is published and a
    silently shrinking denominator cannot be mistaken for a stable estimate.
    """
    import numpy as np

    # Pair on the turn-0 flag, not the rollout-level OR. The OR is True whenever any delegating turn was
    # steered, so under `balanced` a sizeable fraction of groups have no unsteered member at all and
    # pairing on it would drop them. The turn-0 deal holds a fixed split in every group. Falls back to
    # the OR when the t0 column is absent.
    steer = behavior.get("steering_applied_t0") or behavior.get("steering_applied")
    if not steer or not uids:
        return {}
    n = min(len(uids), len(steer))
    if n < 2:
        return {}

    # the metrics worth pairing: the collapse symptom, its components, and correctness
    targets = {
        "all_identical": behavior.get("shaping_all_identical"),
        "redundant": behavior.get("shaping_redundant_calls"),
        "distinct_tasks": behavior.get("shaping_distinct_tasks"),
        "decl_is_identical": behavior.get("decl_is_identical"),
        "fanout": behavior.get("shaping_first_turn_fanout"),
        "correct": binary if binary else None,
        # The faithfulness terms. `shaping_consistency` is 1.0 iff the emitted tasks honour the
        # declared label (1.0 for faithful-identical and faithful-diverse, 0.0 for both unfaithful
        # directions and for a missing label). Pairing it says whether an intervention makes the label
        # more honest without an LLM judge.
        "consistency": behavior.get("shaping_consistency"),
        "label_present": behavior.get("shaping_label_present"),
    }

    by_group: Dict[str, List[int]] = defaultdict(list)
    for i in range(n):
        by_group[str(uids[i])].append(i)

    out: Dict[str, float] = {}
    n_pairs_any = 0
    for name, col in targets.items():
        if not col:
            continue
        diffs = []
        for _g, idxs in by_group.items():
            s_vals, u_vals = [], []
            for i in idxs:
                if i >= len(col) or i >= len(steer):
                    continue
                v, sf = col[i], steer[i]
                if v != v or sf != sf:  # NaN in either -> unusable row
                    continue
                (s_vals if sf > 0.5 else u_vals).append(float(v))
            if s_vals and u_vals:  # BOTH conditions present in this group
                diffs.append(sum(s_vals) / len(s_vals) - sum(u_vals) / len(u_vals))
        if len(diffs) < 2:
            continue
        d = np.asarray(diffs, dtype=float)
        mean = float(d.mean())
        se = float(d.std(ddof=1) / math.sqrt(d.size))
        out[f"paired/{name}_diff"] = mean
        out[f"paired/{name}_se"] = se
        out[f"paired/{name}_t"] = (mean / se) if se > 0 else 0.0
        n_pairs_any = max(n_pairs_any, int(d.size))
    if n_pairs_any:
        out["paired/n_pairs"] = float(n_pairs_any)
        out["paired/pair_coverage"] = float(n_pairs_any) / max(len(by_group), 1)

    # The faithfulness gap: how much more often the declared label says "identical" than the emitted
    # tasks are identical. Published as a paired difference-of-differences and as a batch-level
    # absolute level; the latter is comparable across arms that have no steering at all.
    d_lab = out.get("paired/decl_is_identical_diff")
    d_beh = out.get("paired/all_identical_diff")
    if d_lab is not None and d_beh is not None:
        # named `_diff` so a reader of `paired/{key}_diff` treats it like every other metric, with its
        # SE computed over steps (a derived quantity has no within-step SE)
        out["paired/faithfulness_gap_diff"] = d_lab - d_beh
    lab = behavior.get("decl_is_identical")
    beh = behavior.get("shaping_all_identical")
    if lab and beh:
        fl = [v for v in lab if v == v]
        fb = [v for v in beh if v == v]
        if fl and fb:
            # absolute level: how much MORE often the label says identical than the behaviour is
            out[f"{PREFIX}/faithfulness_gap_abs"] = (sum(fl) / len(fl)) - (sum(fb) / len(fb))
    return out


def _multiplicity(uids: List[str], binary: List[float], signatures) -> Dict[str, float]:
    """Distinct task-set signatures among the CORRECT rollouts of each problem, averaged.

    Measured offline it fell from ~9 to ~1.2 over 164 steps of pure L2-SV training, so a single
    pre-launch reading cannot govern a run; it has to be watched per step.

    Cost: signatures are hashed in the agent loop (~12 ms per 384-rollout step, 0.003% of a step), and
    this function is one group-by; the reward already exists, so nothing is re-graded.

    `mult_all` uses every rollout (no correctness conditioning) so it is still defined on a step where
    nothing was solved.
    """
    out: Dict[str, float] = {}
    if signatures is None or not uids:
        return out
    sigs = list(signatures)
    if not (len(sigs) == len(uids) == len(binary)):
        return out

    by_problem: Dict[str, Dict[str, list]] = {}
    for uid, sig, corr in zip(uids, sigs, binary):
        slot = by_problem.setdefault(str(uid), {"all": [], "correct": []})
        slot["all"].append(sig)
        if corr == corr and corr > 0.5:
            slot["correct"].append(sig)

    m_all, m_corr, at_one = [], [], []
    for slot in by_problem.values():
        m_all.append(len(set(slot["all"])))
        if len(slot["correct"]) >= 2:  # multiplicity is trivially 1 below this
            n = len(set(slot["correct"]))
            m_corr.append(n)
            at_one.append(1.0 if n == 1 else 0.0)
    if m_all:
        out[f"{PREFIX}/mult_all"] = sum(m_all) / len(m_all)
    if m_corr:
        # THE headline behavioural metric: distinct winning approaches per problem
        out[f"{PREFIX}/mult_correct"] = sum(m_corr) / len(m_corr)
        out[f"{PREFIX}/mult_correct_frac_at_1"] = sum(at_one) / len(at_one)
        out[f"{PREFIX}/mult_n_problems"] = float(len(m_corr))
    return out


_WARNED: set = set()


def _warn_once(message: str) -> None:
    """Print a diagnostic at most once. Telemetry must never break training, but it must never
    disappear SILENTLY either -- a bare `except: pass` is what lets a validity gate vanish unnoticed."""
    if message not in _WARNED:
        _WARNED.add(message)
        print(f"[prefilter] {message}")


def install_prefilter_metrics_patch() -> None:
    """Wrap `dapo_ray_trainer.compute_reward` to OBSERVE the pre-filter batch.

    Must be called INSIDE the Ray `TaskRunner` actor that runs `fit()` (see `main_curriculum.py`),
    after `sys.path` gains `verl/recipe/dapo`. A patch installed in the driver process would be a
    silent no-op, because `fit()` executes in a different process.

    Rebinds the DAPO module's own by-name binding: patching `verl.trainer.ppo.reward.compute_reward`
    alone would do nothing, because the DAPO module already bound the function object and both of its
    call sites resolve it as a module global.
    """
    import dapo_ray_trainer as _dapo

    if getattr(_dapo.compute_reward, "_prefilter_wrapped", False):
        return

    _orig = _dapo.compute_reward

    def _compute_reward_with_prefilter(data, reward_fn):
        reward_tensor, extra = _orig(data, reward_fn)
        try:
            _observe(_ACC, data, reward_tensor)
        except Exception as exc:  # telemetry must never break training
            _ACC.degraded = True
            _warn_once(f"observation failed ({exc!r}); {PREFIX}/telemetry_ok will be 0")
        return reward_tensor, extra

    _compute_reward_with_prefilter._prefilter_wrapped = True
    _dapo.compute_reward = _compute_reward_with_prefilter
    print("[prefilter] installed pre-filter reward observation on dapo_ray_trainer.compute_reward")


def _observe(acc: "_StepAccumulator", data, reward_tensor) -> None:
    """Pool one `compute_reward` call's rollouts into the current step's accumulator.

    No step number is read or needed -- see `_StepAccumulator` for why reset is publish-driven.
    """
    import numpy as np

    ntb = getattr(data, "non_tensor_batch", {}) or {}
    acc.calls += 1

    # per-sequence score = row sum of the token-level reward tensor (one nonzero per sequence)
    try:
        scores = reward_tensor.sum(dim=-1).detach().cpu().numpy().astype(float).tolist()
    except Exception:
        scores = np.asarray(reward_tensor, dtype=float).sum(axis=-1).tolist()
    acc.scores.extend(scores)

    uids = ntb.get("uid")
    if uids is not None and len(uids) == len(scores):
        acc.uids.extend([str(u) for u in np.asarray(uids, dtype=object).tolist()])

    for key in BEHAVIOR_KEYS:
        if key not in ntb:
            continue
        try:
            vals = np.asarray(ntb[key], dtype=float).tolist()
        except (TypeError, ValueError):
            continue
        if len(vals) == len(scores):
            acc.behavior.setdefault(key, []).extend(vals)

    # STRING columns, collected verbatim (never cast to float). `task_signature` is grouped by problem
    # to give per-step solution multiplicity.
    for key in STRING_KEYS:
        if key not in ntb:
            continue
        try:
            vals = [str(v) for v in np.asarray(ntb[key], dtype=object).tolist()]
        except (TypeError, ValueError):
            continue
        if len(vals) == len(scores):
            acc.behavior.setdefault(key, []).extend(vals)


def _chain_has(fn, marker: str) -> bool:
    """True if `fn` or anything it wraps carries `marker`.

    Checking only the outermost binding is not enough: `_install_metrics_patch` cannot know about our
    marker, so a curriculum wrapper installed AFTER ours would hide it and we would double-wrap
    without bound (running `summarise()` twice per step).
    """
    seen = set()
    while fn is not None and id(fn) not in seen:
        seen.add(id(fn))
        if getattr(fn, marker, False):
            return True
        fn = getattr(fn, "_prefilter_inner", None)
    return False


def install_prefilter_publish_patch(*, require_curriculum_wrapper: bool = True) -> None:
    """Publish the accumulated pre-filter metrics, then RESET the accumulator.

    Hooks `compute_data_metrics`, which DAPO calls exactly once per published optimizer step and skips
    on refill rounds. So publish-then-reset yields correct per-step pooling across refill rounds by
    construction, with no step number.

    Must be installed after `main_curriculum._install_metrics_patch()`, so the curriculum keys are
    computed by the inner wrapper and ours are merged on top. The ordering is asserted: a reversed
    wiring fails at install time.
    """
    import sys as _sys

    import verl.trainer.ppo.metric_utils as _mu

    if _chain_has(_mu.compute_data_metrics, "_prefilter_publish_wrapped"):
        return

    _orig = _mu.compute_data_metrics

    if require_curriculum_wrapper and not getattr(_orig, "_curriculum_wrapped", False):
        raise RuntimeError(
            "install_prefilter_publish_patch() must run AFTER _install_metrics_patch(): "
            "compute_data_metrics does not carry _curriculum_wrapped, so installing here would "
            "either lose the curriculum metrics or double-wrap. Fix the call order in "
            "main_curriculum.TaskRunner.run."
        )

    def _compute_data_metrics_with_prefilter(batch, use_critic=True):
        metrics = _orig(batch=batch, use_critic=use_critic)
        try:
            metrics.update(summarise(_ACC.scores, _ACC.uids, _ACC.behavior, _ACC.calls))
            metrics[f"{PREFIX}/telemetry_ok"] = 0.0 if _ACC.degraded else 1.0
            # STRATIFIED-BASELINE telemetry, when that patch is installed. Published here because
            # this is the one hook that fires exactly once per optimizer step. Without it there is no
            # way to tell a working correction from an inert one: `strat/rollouts_corrected` = 0
            # means the stratum column never arrived, and -1 means the correction itself raised.
            try:
                from curriculum.stratified_advantage import pop_telemetry as _strat_pop

                metrics.update(_strat_pop())
            except ImportError:
                pass
        except Exception as exc:
            # never break training -- but make the failure VISIBLE on every affected step
            try:
                metrics[f"{PREFIX}/telemetry_ok"] = 0.0
            except Exception:
                pass
            _warn_once(f"publish failed ({exc!r}); {PREFIX}/telemetry_ok=0 on affected steps")
        finally:
            # ALWAYS reset, even if publishing raised: a partial step must not leak into the next.
            _ACC.reset()
        return metrics

    _compute_data_metrics_with_prefilter._prefilter_publish_wrapped = True
    _compute_data_metrics_with_prefilter._prefilter_inner = _orig
    # Preserve the curriculum marker so a re-entrant _install_metrics_patch() (Ray actor module
    # re-import) still skips instead of stacking a second curriculum wrapper.
    _compute_data_metrics_with_prefilter._curriculum_wrapped = getattr(_orig, "_curriculum_wrapped", False)

    _mu.compute_data_metrics = _compute_data_metrics_with_prefilter
    for _name, _mod in list(_sys.modules.items()):
        if _mod is None or _name.startswith("verl.trainer.ppo.metric_utils"):
            continue
        try:
            if getattr(_mod, "compute_data_metrics", None) is _orig:
                _mod.compute_data_metrics = _compute_data_metrics_with_prefilter
        except Exception:
            continue  # a lazy-module __getattr__ must not abort the sweep
    print(
        f"[prefilter] {PREFIX}/* will be published alongside critic/* each step "
        f"(post-filter critic/score/* is conditioned on within-group disagreement and is NOT the "
        f"policy's accuracy)"
    )
