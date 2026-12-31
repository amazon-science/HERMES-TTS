"""Stratified-baseline advantage for within-group steering (Stratified GRPO, arXiv:2510.06214).

`steering_mode=rollout` injects a different prescribed strategy into different rollouts of the same
prompt group, so the group is a mixture over conditionings and plain GRPO's group mean is a baseline
over a mixture. Stratified GRPO Prop. 1:

    A_global(tau) = A_stratified(tau) + (mean_k - mean_global)

The second term is a deterministic offset added to every rollout in stratum k: it reflects how hard
the stratum is, not whether the rollout was good. Measured on the shipped draw it is monotone in steer
difficulty and many standard errors from zero, so uncorrected, the arm partly learns "pick the easiest
steer" rather than "pick the better strategy". (Measure it signed and per stratum; an absolute-value
version conflates mean-zero sampling noise with the persistent offset.)

Pure stratification (alpha=1) gives a stratum of size 1 `r - mean_k == 0` identically and discards its
gradient. Hence the paper's blend (their Def. 2):

    A = alpha * (r - mean_k) + (1 - alpha) * (r - mean_global)

The stratum label is the turn-0 steer only (meta_curriculum guards it with `if int(i) == 0`).
Labelling on the first steered turn would split n rollouts over (search ids + verify ids + unsteered)
strata, leaving most strata without a usable mean; turn 0 roughly halves the singleton and zeroed
rates and is the search-side decision where duplication collapse happens. The true conditioning is the
pair (turn-0 steer, turn-1 steer), so part of the turn-1 mis-credit stays uncorrected.

Default alpha=0.5 removes half the measured spread while keeping half the gradient on singleton strata.
alpha=1.0 is available for ablation, but alpha is confounded with the effective learning rate:
`loss_agg_mode: seq-mean-token-sum-norm` divides by a constant, so zeroing rows lowers the step's
gradient magnitude uncompensated. `strat/mean_abs_adv` vs `strat/mean_abs_adv_uncorrected` report the
retained mass.

Hard constraints:
1. `norm_adv_by_std_in_grpo` must stay false. Dividing by `std_k` reinstates the per-stratum
   difficulty weighting Dr.GRPO removed. Asserted.
2. Rollouts whose stratum is a singleton keep `(1-alpha)` of the global-baseline signal.
   `strat/singleton_frac` reports how often this happens.

The `strat/` telemetry makes the removed bias visible, so "the correction mattered" is measurable.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict

DEFAULT_ALPHA = 0.5

# published telemetry keys (kept in one place so tests and the reports agree)
K_ALPHA = "strat/alpha"
K_SINGLETON = "strat/singleton_frac"
K_N_STRATA = "strat/mean_strata_per_group"
K_BIAS_ABS = "strat/mean_abs_offset"
K_BIAS_MAX = "strat/max_abs_offset"
K_CORRECTED = "strat/rollouts_corrected"
K_GROUPS = "strat/groups"
#: fraction of groups that are internally heterogeneous in the stratum label; the launch gate. A
#: batch can hold many distinct labels while every group is internally constant (labels varying by
#: problem, not by rollout), in which case the correction is an exact no-op, and no other telemetry
#: value distinguishes that state from a missing column.
K_HETERO = "strat/hetero_group_frac"

# module-level stash for the last step's `strat/*` telemetry: the wrapped `compute_advantage` writes
# it and the metrics publisher drains it with `pop_telemetry`.
_STASH: Dict[str, Any] = {}


def _stratum_keys(non_tensor_batch: Dict[str, Any], bsz: int) -> list:
    """Per-rollout stratum label: the PRESCRIBED steer, or "" for unsteered rollouts.

    "" is a legitimate stratum, not a missing value: unsteered rollouts share a conditioning (no
    instruction) and their mean is exactly as much a per-stratum mean as any other. Folding them
    into an arbitrary neighbour would re-create the bias.

    If the column is absent (any arm with steering off) every rollout lands in one stratum, the
    stratified and global baselines coincide, and this module is an exact no-op -- correct behaviour.
    """
    col = non_tensor_batch.get("steering_strategy")
    if col is None:
        return [""] * bsz
    # Refuse a short or misaligned column instead of absorbing it: folding missing rows into the
    # unsteered stratum would corrupt every advantage in the affected groups while the telemetry
    # still looked healthy.
    try:
        n_col = len(col)
    except Exception:
        n_col = -1
    if n_col != bsz:
        raise ValueError(
            f"steering_strategy column length {n_col} != batch size {bsz}; refusing to guess the "
            "alignment (a short column would silently join rows to the unsteered stratum)"
        )
    out = []
    for i in range(bsz):
        v = col[i]
        # numpy object arrays hand back np.str_/None/nan depending on how the column was built;
        # normalise to a plain str so grouping cannot split on dtype alone.
        if v is None or (isinstance(v, float) and v != v):
            v = ""
        out.append(str(v))
    return out


def stratified_scores(scores, group_index, stratum, alpha: float = DEFAULT_ALPHA):
    """Return (centred scores, telemetry).

    Pure function over plain Python lists so it is unit-testable without torch or a live batch.
    `A = alpha*(r - mean_k) + (1-alpha)*(r - mean_global)`, where k is (group, stratum).
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha!r}")
    n = len(scores)
    if not (len(group_index) == len(stratum) == n):
        raise ValueError("scores, group_index and stratum must be the same length")

    by_group = defaultdict(list)
    for i, g in enumerate(group_index):
        by_group[g].append(i)

    out = list(scores)
    n_singleton = 0
    n_strata_tot = 0
    offsets = []
    n_corrected = 0

    for g, idxs in by_group.items():
        gmean = sum(scores[i] for i in idxs) / len(idxs)
        by_stratum = defaultdict(list)
        for i in idxs:
            by_stratum[stratum[i]].append(i)
        n_strata_tot += len(by_stratum)
        for _k, kidx in by_stratum.items():
            kmean = sum(scores[i] for i in kidx) / len(kidx)
            offsets.append(kmean - gmean)
            if len(kidx) == 1:
                n_singleton += 1
            for i in kidx:
                out[i] = alpha * (scores[i] - kmean) + (1.0 - alpha) * (scores[i] - gmean)
        if len(by_stratum) > 1:
            n_corrected += len(idxs)

    tel = {
        K_ALPHA: float(alpha),
        K_GROUPS: float(len(by_group)),
        K_SINGLETON: (float(n_singleton) / n_strata_tot) if n_strata_tot else 0.0,
        K_N_STRATA: (float(n_strata_tot) / len(by_group)) if by_group else 0.0,
        K_BIAS_ABS: (sum(abs(o) for o in offsets) / len(offsets)) if offsets else 0.0,
        K_BIAS_MAX: max((abs(o) for o in offsets), default=0.0),
        K_CORRECTED: float(n_corrected),
    }
    return out, tel


def install_stratified_advantage_patch(alpha: float = DEFAULT_ALPHA, *, require_no_std_norm: bool = True) -> None:
    """Wrap `dapo_ray_trainer.compute_advantage` to re-centre the advantage per stratum.

    WHY WRAP `compute_advantage` AND NOT `compute_grpo_outcome_advantage`:
    the inner GRPO function receives only tensors plus `index`, so the stratum column would have to
    be smuggled in through module state -- fragile, and invisible at the call site. `compute_advantage`
    receives the whole `DataProto`, so the stratum labels and the advantage tensor are in scope
    TOGETHER. We therefore let verl compute its normal advantage, then apply the exact algebraic
    correction implied by Prop. 1:

        A_stratified = A_global - (mean_k - mean_global)

    and blend with alpha. This is mathematically identical to recomputing from scratch, but it cannot
    drift from verl's own scaling conventions, because it starts from verl's own output.

    Must run INSIDE the Ray `TaskRunner` actor (same constraint as the prefilter patches): the driver
    process does not execute `fit()`, so a patch installed there is a silent no-op. Idempotent.
    """
    import dapo_ray_trainer as _dapo
    import torch

    # validate HERE too: `stratified_scores` range-checks alpha, but the patch does not call it, so
    # an out-of-range alpha reached training silently.
    if not (0.0 <= float(alpha) <= 1.0):
        raise ValueError(f"stratified alpha must be in [0, 1], got {alpha!r}")

    if getattr(_dapo.compute_advantage, "_stratified_wrapped", False):
        return

    _orig = _dapo.compute_advantage

    def _compute_advantage_stratified(data, *a, **kw):
        # CONSTRAINT 1: std-normalisation reinstates the per-stratum difficulty weighting that
        # Dr.GRPO removes -- the same bias family this patch exists to delete. Refuse rather than
        # silently compute something whose sign we cannot defend.
        # `norm_adv_by_std_in_grpo` is read from BOTH kwargs and positional args: DAPO passes it by
        # keyword today, but a positional call would slip past a kwargs-only check, and this guard
        # must not be defeatable by call style.
        _std_norm = kw.get("norm_adv_by_std_in_grpo", None)
        if _std_norm is None:
            _std_norm = any(x is True for x in a)
        if require_no_std_norm and _std_norm:
            raise RuntimeError(
                "stratified advantage requires norm_adv_by_std_in_grpo=false (Dr.GRPO); "
                "dividing by std_k reinstates the per-stratum difficulty bias this corrects"
            )
        data = _orig(data, *a, **kw)
        try:
            ntb = getattr(data, "non_tensor_batch", {}) or {}
            adv = data.batch["advantages"]
            bsz = adv.shape[0]
            strata = _stratum_keys(ntb, bsz)
            uid = ntb.get("uid")
            if uid is None:
                # Pooling the whole batch into one group would apply a LARGE batch-wide correction
                # rather than doing nothing -- silently wrong, not a safe fallback. verl always
                # indexes uid itself, so this is unreachable in practice.
                raise ValueError(
                    "stratified advantage requires the `uid` group column; refusing "
                    "to pool the whole batch into a single group"
                )
            groups = list(uid[:bsz])
            # ⛔ MEASURE HETEROGENEITY WITHIN GROUPS, not across the batch. A batch can carry many
            # distinct stratum labels while every GROUP is internally constant -- exactly what happens
            # when labels vary by problem but not by rollout. In that state mean_k(A_global) == 0 for
            # every stratum, the correction writes delta=0, and the arm is a bit-for-bit rerun of the
            # uncorrected one. `len(set(strata)) <= 1` does NOT detect it, so this is the gate.
            _by_g = defaultdict(set)
            for _i, _g in enumerate(groups):
                _by_g[_g].add(strata[_i])
            n_hetero = sum(1 for _s in _by_g.values() if len(_s) > 1)
            if n_hetero == 0:
                # Every group internally constant -> stratified == global exactly. Leave the tensor
                # untouched AND say so distinctly, so this cannot be misread as "no column".
                _STASH["telemetry"] = {
                    K_ALPHA: float(alpha),
                    K_CORRECTED: 0.0,
                    K_GROUPS: float(len(_by_g)),
                    K_HETERO: 0.0,
                    K_N_STRATA: 1.0,
                }
                return data
            mask = data.batch.get("response_mask")
            with torch.no_grad():
                # per-sequence scalar advantage: every token of a sequence carries the same value
                # under GRPO, so the mean over the masked row recovers it without assuming a length.
                if mask is not None:
                    per_seq = (adv * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1)
                else:
                    per_seq = adv.mean(dim=-1)
                vals = per_seq.detach().cpu().float().tolist()
                # A_strat = A_global - (mean_k - mean_global); with A_global already centred on
                # mean_global, subtracting the within-group stratum mean OF THE ADVANTAGE is the
                # same quantity and needs no access to the raw reward.
                by_group = defaultdict(list)
                for i, g in enumerate(groups):
                    by_group[g].append(i)
                offsets = []
                n_singleton = n_strata_tot = n_corrected = 0
                delta = [0.0] * bsz
                for g, idxs in by_group.items():
                    by_stratum = defaultdict(list)
                    for i in idxs:
                        by_stratum[strata[i]].append(i)
                    n_strata_tot += len(by_stratum)
                    for _k, kidx in by_stratum.items():
                        kmean = sum(vals[i] for i in kidx) / len(kidx)
                        offsets.append(kmean)
                        if len(kidx) == 1:
                            n_singleton += 1
                        for i in kidx:
                            delta[i] = -alpha * kmean
                    if len(by_stratum) > 1:
                        n_corrected += len(idxs)
                d = torch.tensor(delta, dtype=adv.dtype, device=adv.device).unsqueeze(-1)
                if mask is not None:
                    data.batch["advantages"] = adv + d * mask
                else:
                    data.batch["advantages"] = adv + d
            _STASH["telemetry"] = {
                K_ALPHA: float(alpha),
                K_GROUPS: float(len(by_group)),
                K_HETERO: (float(n_hetero) / len(by_group)) if by_group else 0.0,
                K_SINGLETON: (float(n_singleton) / n_strata_tot) if n_strata_tot else 0.0,
                K_N_STRATA: (float(n_strata_tot) / len(by_group)) if by_group else 0.0,
                K_BIAS_ABS: (sum(abs(o) for o in offsets) / len(offsets)) if offsets else 0.0,
                K_BIAS_MAX: max((abs(o) for o in offsets), default=0.0),
                K_CORRECTED: float(n_corrected),
                # RETAINED GRADIENT MASS. At alpha=1 a rollout is zeroed whenever its stratum is
                # internally UNANIMOUS (not merely a singleton), and `loss_agg_mode`
                # seq-mean-token-sum-norm divides by a CONSTANT (loss_scale_factor = mask.shape[-1]),
                # with no renormalisation by live-sequence count. So zeroing rows is an effective
                # LEARNING-RATE cut, and alpha is confounded with lr unless this is reported.
                "strat/mean_abs_adv": (sum(abs(v + delta[i]) for i, v in enumerate(vals)) / bsz) if bsz else 0.0,
                "strat/mean_abs_adv_uncorrected": (sum(abs(v) for v in vals) / bsz) if bsz else 0.0,
            }
        except Exception as exc:
            # A correction that breaks training is worse than one that is absent, but an arm whose
            # correction silently vanished must NOT be reported as corrected -- so record the
            # failure in telemetry rather than swallowing it.
            _STASH["telemetry"] = {K_ALPHA: float(alpha), K_CORRECTED: -1.0}
            print(f"[stratified] ⚠️ correction FAILED ({exc!r}); advantage left uncorrected")
        return data

    _compute_advantage_stratified._stratified_wrapped = True
    _dapo.compute_advantage = _compute_advantage_stratified
    print(f"[stratified] installed stratified-baseline advantage on dapo_ray_trainer.compute_advantage (alpha={alpha})")


def pop_telemetry() -> Dict[str, float]:
    """Drain the last step's `strat/*` telemetry (the publisher clears it after logging)."""
    return dict(_STASH.pop("telemetry", {}) or {})
