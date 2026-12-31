"""MetaCurriculumHarness: a staged, explicitly weighted mixture over compiled Hermes specs for GRPO.

The schedule is a list of `stages`, each carrying an explicit probability distribution over compiled
harness specs. No ordering (L3->L2->L1, accumulate, shift-window, reverse) is hard-coded; it is all
weights.

    curriculum:
      seed: 1234
      stages:
        - until_step: 60                                  # steps 1..60   INCLUSIVE
          weights: {rl_l2_3step_sv: 1.0}
        - until_step: 140                                 # steps 61..140
          weights: {rl_l2_3step_sv: 0.7, rl_l1_3step: 0.3}
        - until_step: 400                                 # steps 141..400
          weights: {rl_l2_3step_sv: 0.2, rl_l1_3step: 0.5, rl_l1_4step: 0.3}
      eval_weights: {rl_l2_3step_sv: 1.0}                 # the FIXED measuring stick

A weight key may name a level (`L2: 0.7`) instead of a spec; `expand_weights` splits that mass
uniformly over the level's specs at load time, and the expanded distribution is what is stored, logged
and sampled.

The step axis is verl's 1-based `global_steps`, and stages are inclusive: stage i covers
[prev_until_step + 1, until_step], so `until_step: 40` is exactly 40 steps. `until_step` must be >= 1
for the first stage and strictly increasing after it, so no stage is empty. The last stage is
open-ended: later steps keep using it, because raising per rollout mid-run is worse than continuing on
the final mixture. The driver preflight compares `final_until_step` with the step budget.

Validation selects from `eval_weights` under a constant step key, so the eval mixture never moves with
the training step. A rollout counts as validation if `_IS_VALIDATION` says so or the step is < 1
(unavailable); both fail safe onto the fixed distribution, and validation never injects prior work.

`weights: {X: 1.0}` selects X at every step structurally: `_draw()` short-circuits a single-non-zero
distribution without constructing the RNG, so a single-harness curriculum run needs no second code
path. The prompt text still differs from `harness: fixed` (compiled vs canonical templates), which is
the thing being measured.

DAPO drops whole groups by reward variance after sampling, with no per-rung quota, so these weights
are the mixture requested from the sampler, not the trained one. `dose_metrics()` measures the gap,
taking the requested side from `requested_dist()`, the same `dist` object `select()` draws from. Never
re-derive it from the YAML: that compares raw level shorthands with per-spec realisations.

All N rollouts of a problem within a step must share one spec, or the GRPO group compares rollouts
run under different harnesses. Selection is seeded on (seed, step_key, problem_text) via `hashlib`,
not the process-salted builtin `hash()`, which differs across Ray worker processes. The problem text
is identical across the N rollouts, so they agree with no per-row index plumbing.

`start_context_map` (the prior-work sidecar) is keyed on a globally unique namespaced problem key,
never the bare dataset `index`, which collides across datasets. There is no bare-index fallback, and a
missing key yields "(none provided)" rather than a dangling `{previous_attempts}`.

Compiled templates contain literal `\\boxed{}`, so substitution uses `fill()` (`str.replace`), never
`str.format`, which would raise on the literal braces. `plan()` loops over the compiled turns because
turn counts vary.

Prompts are pre-compiled offline into a static JSON artifact, so this harness never imports
`meta_harness` at rollout time (Ray-worker safe). The shared system prompt reaches the model via the
agent loop; this harness owns only the per-turn user prompts, and the subagent solve/report templates
belong to the TurnEngine.
"""

from __future__ import annotations

import contextvars
import hashlib
import math
import random
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

# rl/ is on sys.path (curriculum/__init__.py inserts it), so the shared harness core is imported
# ABSOLUTELY -- the curriculum package is a sibling of harness/, not a subpackage of it, and nothing
# in harness/ is edited.
from harness.base import Harness, HarnessContext, register_harness
from harness.plan import RootTurn, Step, SubagentPhase

from . import strategy_shaping as shaping

__all__ = [
    "MetaCurriculumHarness",
    "fill",
    "NO_PRIOR_WORK",
    "EVAL_STEP_KEY",
    "expand_weights",
    "normalise_weights",
    "DOSE_METRIC_PREFIX",
    "_CURRICULUM_STEP",
    "_IS_VALIDATION",
    "_PROBLEM_KEY",
    "_SELECTION_SINK",
]

# The per-rollout seam. These ContextVars live here rather than in agent_loop.py so this module and its
# tests stay importable without verl; agent_loop.py re-exports them (agent_loop -> meta_curriculum,
# never the reverse). verl runs rollouts concurrently as tasks in one event loop, each with its own
# context copy, so one rollout's value cannot leak into another's; and the harness is constructed
# inside the unedited base-class run(), which a ContextVar reaches without a base-class change.

#: verl's 1-based `global_steps` for this rollout. -1 = unavailable -> eval distribution (fail-safe).
_CURRICULUM_STEP: contextvars.ContextVar[int] = contextvars.ContextVar("curriculum_step", default=-1)
#: True when this rollout belongs to a VALIDATION generation batch. Independent of the step, because
#: validation can legitimately run at a real training step (test_freq > 0).
_IS_VALIDATION: contextvars.ContextVar[bool] = contextvars.ContextVar("curriculum_is_validation", default=False)
#: globally-unique, namespaced problem key for the prior-work sidecar ("" = none resolvable).
_PROBLEM_KEY: contextvars.ContextVar[str] = contextvars.ContextVar("curriculum_problem_key", default="")
#: MUTABLE dict the agent loop installs before calling super().run(); plan() writes its selection
#: bookkeeping into it. Mutation (not .set()) is used deliberately: mutating a shared object is
#: visible to the caller no matter how contexts were copied, whereas a .set() inside a child Task
#: would not propagate outward.
_SELECTION_SINK: contextvars.ContextVar[Optional[Dict[str, Any]]] = contextvars.ContextVar(
    "curriculum_selection_sink", default=None
)
#: This rollout's index WITHIN its GRPO group (0..n-1); -1 = unavailable.
#:
#: Needed ONLY by the within-group heterogeneous steering arm. Every other draw is deliberately
#: group-COHERENT and must not read this. ⚠️ Do not substitute verl's own tracing-only rollout index:
#: it run-length-decodes the `index` column, which is all-zero for a dataset carrying no `extra_info`,
#: so it degenerates to a monotonic counter over the batch instead of 0..n-1 repeating per group.
#: Stamp this one fresh instead, post-repeat and pre-chunk.
_ROLLOUT_ORDINAL: contextvars.ContextVar[int] = contextvars.ContextVar("curriculum_rollout_ordinal", default=-1)

#: numeric codes for wandb metric logging (batch mean of curriculum_level == average guidedness).
_LEVEL_NUM = {"L1": 1, "L2": 2, "L3": 3}

#: what a digest turn-0 renders when no prior work is available. Never a dangling placeholder.
NO_PRIOR_WORK = "(none provided)"

#: the CONSTANT step key used for validation selection, so the eval mixture cannot drift with the
#: training step even when eval_weights has more than one non-zero entry.
EVAL_STEP_KEY = "eval"

#: one-shot log dedup: {schedule_fingerprint} already printed in THIS process. The harness is
#: constructed once per ROLLOUT (verl instantiates a fresh agent loop per sample), so an unguarded
#: print would emit thousands of identical lines per step.
_LOGGED_SCHEDULES: set = set()

#: the wandb/console namespace the driver's dose telemetry publishes under. Defined HERE, next to the
#: scheduler that owns the distribution, so the metric names and the distribution cannot be defined
#: by two different files.
DOSE_METRIC_PREFIX = "curriculum_dose"


def fill(template: str, **kwargs: str) -> str:
    """Substitute `{name}` placeholders literally, leaving all other braces (e.g. `\\boxed{}`) alone.

    Mirrors `meta_harness/runner.py:fill`. The compiled templates contain literal braces, so
    `str.format` would raise KeyError/IndexError on them.
    """
    out = template
    for k, v in kwargs.items():
        out = out.replace("{" + k + "}", v)
    return out


def normalise_weights(weights: Dict[str, float]) -> Tuple[Dict[str, float], bool]:
    """Drop zero weights and scale the rest to sum 1.0. Returns (dist, was_renormalised).

    Any positive scale is accepted (`{a: 7, b: 3}` == `{a: 0.7, b: 0.3}`); the caller logs when a
    renormalisation actually happened so a config that does not sum to 1 is not silently reinterpreted.
    """
    for name, w in weights.items():
        if not isinstance(w, (int, float)) or isinstance(w, bool):
            raise ValueError(f"curriculum weight for {name!r} must be a number, got {w!r}")
        # NaN/Inf slip past BOTH the `w < 0` and the `total <= 0` guards below (nan < 0 is False,
        # nan <= 0 is False, and inf makes `total` inf so the sum guard passes), leaving an invalid
        # distribution: random.choices() raises deep in the RNG on a NaN weight, and an Inf weight
        # silently monopolises the draw. Reject non-finite weights up front, naming the key.
        if not math.isfinite(float(w)):
            raise ValueError(f"curriculum weight for {name!r} is non-finite ({w}); weights must be finite (no NaN/Inf)")
        if w < 0:
            raise ValueError(f"curriculum weight for {name!r} is negative ({w}); weights must be >= 0")
    total = float(sum(float(w) for w in weights.values()))
    if total <= 0.0:
        raise ValueError(
            f"curriculum weights sum to {total} (all zero/empty); at least one weight must be positive. got {weights!r}"
        )
    dist = {n: float(w) / total for n, w in weights.items() if float(w) > 0.0}
    return dist, abs(total - 1.0) > 1e-9


def expand_weights(
    raw: Dict[str, Any], spec_names: Sequence[str], level_index: Dict[str, List[str]], where: str
) -> Dict[str, float]:
    """Expand a raw weights mapping (spec names and/or LEVEL shorthands) to per-spec weights.

    A key that names a level (`L2`) has its mass split UNIFORMLY over that level's specs. A key that
    names a spec keeps its mass. Mass accumulates if a spec is reachable both directly and via its
    level. Nothing is left implicit: the returned mapping is per-spec and is what gets logged.

    An unknown key raises with the full list of available spec and level names, since a typo'd spec
    name is the commonest misconfiguration here.
    """
    spec_set = set(spec_names)
    out: Dict[str, float] = {}
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"{where}: weights must be a non-empty mapping, got {raw!r}")
    for key, w in raw.items():
        key = str(key)
        # Reject non-finite weights at the shorthand entry point too: naming the RAW key (possibly a
        # level shorthand like 'L2') is clearer than the per-spec keys normalise_weights would see
        # after expansion, and an Inf level weight would otherwise split into Inf per-spec shares.
        if not math.isfinite(float(w)):
            raise ValueError(
                f"{where}: curriculum weight for {key!r} is non-finite ({w!r}); weights must be finite (no NaN/Inf)"
            )
        if key in spec_set:
            out[key] = out.get(key, 0.0) + float(w)
            continue
        if key in level_index and level_index[key]:
            members = list(level_index[key])
            share = float(w) / len(members)
            for m in members:
                out[m] = out.get(m, 0.0) + share
            continue
        raise KeyError(
            f"{where}: unknown curriculum weight key {key!r}. "
            f"It is neither a spec name nor a level shorthand.\n"
            f"  available spec names ({len(spec_names)}): {sorted(spec_set)}\n"
            f"  available level shorthands: "
            f"{ {lv: sorted(ns) for lv, ns in sorted(level_index.items())} }"
        )
    return out


@register_harness("meta_curriculum")
class MetaCurriculumHarness(Harness):
    """Samples one compiled Hermes spec per rollout from a staged, weighted schedule.

    Constructor arguments (all supplied by CurriculumDelegationAgentLoop):
      artifact          : the parsed prompt artifact (see rl/curriculum/build_artifact.py).
      schedule          : `{seed, stages: [{until_step, weights}], eval_weights?}`.
      start_context_map : {namespaced_problem_key -> prior-work block text}; optional.

    The per-rollout inputs (training step, validation-ness, problem key) arrive through the module
    ContextVars, so the shared `DelegationAgentLoop.run()` that constructs this object needs no
    change. They may be passed explicitly instead (tests, offline tools).
    """

    # Informational only: NO shared/live code reads this. It exists so a driver preflight or a test
    # can assert "this harness wants a per-rollout step" without importing verl.
    consumes_curriculum_step = True

    def __init__(
        self,
        artifact: Dict[str, Any],
        schedule: Dict[str, Any],
        start_context_map: Optional[Dict[str, str]] = None,
        *,
        curriculum_step: Optional[int] = None,
        is_validation: Optional[bool] = None,
        problem_key: Optional[str] = None,
        rollout_ordinal: Optional[int] = None,
        steering_mode: str = "",
        steering_fraction: float = 0.5,
        rollout_n: int = 0,
        steering_exclude_identical: bool = True,
        quiet: bool = False,
    ):
        self.artifact = artifact
        try:
            self.specs: Dict[str, Any] = artifact["specs"]
        except (TypeError, KeyError) as err:
            raise ValueError(
                "curriculum artifact must be a mapping with a 'specs' key "
                f"(got keys {sorted(artifact) if isinstance(artifact, dict) else type(artifact)})"
            ) from err
        if not self.specs:
            raise ValueError("curriculum artifact has no specs")
        self.start_context_map: Dict[str, str] = dict(start_context_map or {})

        # explicit overrides win over the ContextVars (tests / offline tools); None = read the seam.
        self._step_override = curriculum_step
        self._validation_override = is_validation
        self._problem_key_override = problem_key
        self._rollout_ordinal_override = rollout_ordinal

        # ---- proactive steering (training-only scaffold; "" == OFF, the default) -----------------
        # "group"   : one strategy per (problem, step) -> all n rollouts steered alike. Coherent
        #             group, unbiased GRPO baseline; keeps the whole repertoire receiving gradient.
        # "rollout" : strategy varies WITHIN the group -> the advantage ranks strategies on THIS
        #             problem. Richer signal, but the group baseline becomes a mixture over strategies.
        # "balanced": strategy varies within the group like "rollout", but the composition is DEALT
        #             round-robin instead of drawn independently, so every group holds every offered
        #             strategy with >=2 rollouts and an unsteered share. Removes the 35% singleton
        #             strata and the 11.6% of groups the independent coin leaves with almost no
        #             contrast. `steering_fraction` is IGNORED in this mode -- the unsteered share is
        #             implied by the slot arithmetic (n // (len(menu)+1) per strategy).
        mode = str(steering_mode or "").strip().lower()
        if mode not in ("", "group", "rollout", "balanced"):
            raise ValueError(f"steering_mode must be '' (off), 'group', 'rollout' or 'balanced'; got {steering_mode!r}")
        self.steering_mode = mode
        frac = float(steering_fraction)
        if not 0.0 <= frac <= 1.0:
            raise ValueError(f"steering_fraction must be in [0, 1]; got {steering_fraction!r}")
        # Fraction of groups/rollouts that receive a steering line. The complement is left CLEAN so
        # the unsteered condition matches the eval prompt, which is never steered.
        self.steering_fraction = frac
        #: rollout.n -- REQUIRED by "balanced", which deals n slots. Refuse rather than guess: a
        #: wrong n silently changes the group composition, i.e. the treatment itself.
        self.rollout_n = int(rollout_n or 0)
        #: Never PRESCRIBE the duplication attractor. Default True because dealing it measurably
        #: backfired: steered rollouts duplicated MORE than unsteered ones. Set False only to
        #: reproduce that arm.
        self.steering_exclude_identical = bool(steering_exclude_identical)
        if mode == "balanced" and self.rollout_n < 2:
            raise ValueError(
                f"steering_mode='balanced' requires rollout_n >= 2 (got {rollout_n!r}); it deals n "
                "slots across the offered strategies and cannot infer n"
            )
        #: memoised `### STRATEGIES` bullet lists, keyed by template TEXT (never by id(); see
        #: _menu_for). At most 28 specs x <=4 turns, so the cache is bounded and tiny.
        self._menu_cache: Dict[str, Tuple[str, ...]] = {}

        # ---- level index for the shorthand -----------------------------------------------------
        # Prefer the artifact's curated `by_level` (which deliberately lists only the no-digest
        # variants, so `L2: 1.0` does not silently pull in prior-work specs). Fall back to deriving
        # it from each spec's `level` field for artifacts that predate/omit the index.
        by_level = artifact.get("by_level") or {}
        if by_level:
            self.level_index: Dict[str, List[str]] = {
                lv: sorted(n for n in names if n in self.specs) for lv, names in by_level.items()
            }
            self._level_index_source = "artifact.by_level"
        else:
            derived: Dict[str, List[str]] = {}
            for name, spec in self.specs.items():
                derived.setdefault(str(spec.get("level", "?")), []).append(name)
            self.level_index = {lv: sorted(ns) for lv, ns in derived.items()}
            self._level_index_source = "derived from specs[*].level (artifact has no by_level)"
        self.level_index = {lv: ns for lv, ns in self.level_index.items() if ns}

        # ---- schedule ---------------------------------------------------------------------------
        if not isinstance(schedule, dict):
            raise ValueError(f"curriculum schedule must be a mapping, got {type(schedule)}")
        unknown = set(schedule) - {"seed", "stages", "eval_weights"}
        if unknown:
            raise ValueError(
                f"unknown curriculum schedule key(s) {sorted(unknown)}. This schedule takes only "
                f"'seed', 'stages' and 'eval_weights'. The old 'phases'/'levels'/'mixing'/"
                f"'step_shapes'/'digest'/'default_on_missing_step' keys are DELETED -- express the "
                f"mixture as explicit per-stage `weights` (a level shorthand like `L2: 0.7` is "
                f"accepted and expanded per-spec), and select a prior-work variant by naming its "
                f"spec (e.g. `..._digest`) directly."
            )
        self.seed = int(schedule.get("seed", 0))

        raw_stages = list(schedule.get("stages") or [])
        if not raw_stages:
            raise ValueError(
                "curriculum schedule must define at least one stage under 'stages' "
                "(a single-harness run is ONE stage with ONE weight of 1.0)"
            )

        self.stages: List[Dict[str, Any]] = []
        renormalised: List[str] = []
        prev_until = 0
        for i, st in enumerate(raw_stages):
            where = f"curriculum.stages[{i}]"
            if not isinstance(st, dict) or "until_step" not in st or "weights" not in st:
                raise ValueError(f"{where} must be a mapping with 'until_step' and 'weights', got {st!r}")
            until = int(st["until_step"])
            # The axis is verl's 1-BASED global_steps and stages are INCLUSIVE, so stage i covers
            # [prev_until+1, until]. until <= prev_until would make the stage empty; for the first
            # stage prev_until == 0, so until must be >= 1 or the stage is unreachable.
            if until <= prev_until:
                if i == 0:
                    raise ValueError(
                        f"{where}: until_step={until} makes the FIRST stage unreachable. The axis is "
                        f"verl's 1-based global_steps and stages are INCLUSIVE, so the first stage "
                        f"covers steps 1..until_step and needs until_step >= 1."
                    )
                raise ValueError(
                    f"{where}: until_step must be strictly increasing (got {until} after "
                    f"{prev_until}); stage {i} would cover zero steps "
                    f"[{prev_until + 1}, {until}]."
                )
            expanded = expand_weights(st["weights"], list(self.specs), self.level_index, where)
            dist, was_renorm = normalise_weights(expanded)
            if was_renorm:
                renormalised.append(where)
            self.stages.append(
                {
                    "index": i,
                    "start_step": prev_until + 1,  # INCLUSIVE
                    "until_step": until,  # INCLUSIVE
                    "dist": dist,
                    "names": sorted(dist),
                    "weights": [dist[n] for n in sorted(dist)],
                }
            )
            prev_until = until

        #: the declared horizon. The last stage is open-ended (steps beyond this keep using it); the
        #: driver preflight prints a note when the configured step budget exceeds this value.
        self.final_until_step = prev_until

        # ---- eval distribution: the FIXED measuring stick ----------------------------------------
        raw_eval = schedule.get("eval_weights")
        if raw_eval:
            eval_expanded = expand_weights(raw_eval, list(self.specs), self.level_index, "curriculum.eval_weights")
            self.eval_dist, was_renorm = normalise_weights(eval_expanded)
            self._eval_source = "curriculum.eval_weights"
            if was_renorm:
                renormalised.append("curriculum.eval_weights")
        else:
            self.eval_dist = dict(self.stages[0]["dist"])
            self._eval_source = "defaulted to stages[0].weights (no eval_weights configured)"
        self.eval_names = sorted(self.eval_dist)
        self.eval_weights_list = [self.eval_dist[n] for n in self.eval_names]

        #: last selection, for the agent loop's per-rollout metrics.
        self.last_selected: Optional[Dict[str, Any]] = None

        if not quiet:
            self._log_once(renormalised)

    # ------------------------------------------------------------------ logging
    def _fingerprint(self) -> str:
        parts = [str(self.seed), self._eval_source]
        for st in self.stages:
            parts.append(
                f"{st['start_step']}-{st['until_step']}:" + ",".join(f"{n}={st['dist'][n]:.6f}" for n in st["names"])
            )
        parts.append("eval:" + ",".join(f"{n}={self.eval_dist[n]:.6f}" for n in self.eval_names))
        return hashlib.sha256("|".join(parts).encode()).hexdigest()[:12]

    def _log_once(self, renormalised: List[str]) -> None:
        """Print the FULLY-EXPANDED per-spec distribution once per process.

        Constructed once per ROLLOUT, so this must be deduped or it floods the log.
        """
        fp = self._fingerprint()
        if fp in _LOGGED_SCHEDULES:
            return
        _LOGGED_SCHEDULES.add(fp)
        print(
            f"[curriculum] schedule {fp}: seed={self.seed} "
            f"stages={len(self.stages)} axis=verl 1-based global_steps (stages INCLUSIVE) "
            f"level_index={self._level_index_source}"
        )
        for st in self.stages:
            tail = " (open-ended: later steps keep this stage)" if st is self.stages[-1] else ""
            print(
                f"[curriculum]   stage {st['index']} steps {st['start_step']}..{st['until_step']}"
                f"{tail}: " + ", ".join(f"{n}={st['dist'][n]:.4f}" for n in st["names"])
            )
        print(
            f"[curriculum]   EVAL (constant, step-independent; {self._eval_source}): "
            + ", ".join(f"{n}={self.eval_dist[n]:.4f}" for n in self.eval_names)
        )
        if renormalised:
            print(f"[curriculum]   NOTE: renormalised to sum 1.0: {renormalised}")
        print(
            f"[curriculum]   prior-work sidecar entries: {len(self.start_context_map)} "
            f"(namespaced keys; never injected during validation)"
        )
        print(
            "[curriculum]   NOTE: DAPO drops groups by reward variance AFTER sampling, so these "
            "weights are the REQUESTED mixture, not the trained one (known P1)."
        )

    # ------------------------------------------------------------------ per-rollout inputs
    def _resolve_step(self) -> int:
        if self._step_override is not None:
            raw = self._step_override
        else:
            raw = _CURRICULUM_STEP.get()
        try:
            return int(raw)
        except (TypeError, ValueError):
            return -1

    def _resolve_is_validation(self) -> bool:
        if self._validation_override is not None:
            return bool(self._validation_override)
        return bool(_IS_VALIDATION.get())

    def _resolve_problem_key(self) -> str:
        if self._problem_key_override is not None:
            return str(self._problem_key_override)
        return str(_PROBLEM_KEY.get() or "")

    def _resolve_rollout_ordinal(self) -> int:
        """This rollout's index within its GRPO group; -1 when unavailable.

        Read ONLY by within-group heterogeneous steering. When it is -1 that mode degrades to a
        group-coherent draw (all n rollouts steered alike) rather than to non-determinism -- a missing
        ordinal must never make the assignment unreproducible.
        """
        if self._rollout_ordinal_override is not None:
            raw = self._rollout_ordinal_override
        else:
            raw = _ROLLOUT_ORDINAL.get()
        try:
            return int(raw)
        except (TypeError, ValueError):
            return -1

    # ------------------------------------------------------------------ schedule logic
    def stage_for_step(self, step: int) -> Dict[str, Any]:
        """Return the stage covering verl's 1-based `step`. Stages are INCLUSIVE.

        The final stage is open-ended, so a step past `final_until_step` returns it rather than
        raising: a per-rollout exception mid-run is worse than continuing on the final mixture. The
        driver preflight reports an over-long step budget.
        """
        for st in self.stages:
            if step <= st["until_step"]:
                return st
        return self.stages[-1]

    # ------------------------------------------------------------------ canonical requested dose
    # These two methods are the ONE canonical answer for "what mixture was requested". They return the
    # SAME `dist` object `select()` draws from, so no caller can reinterpret the YAML differently. A
    # second interpretation is wrong for the level shorthand: `{L1: 0.6}` is expanded HERE into
    # per-spec weights, so re-parsing the YAML reports `L1` against per-spec realisations and puts the
    # requested and optimized sides in different key spaces.

    def requested_dist(self, step: int, *, is_validation: bool = False) -> Dict[str, float]:
        """The normalised per-SPEC distribution `select()` would draw from at `step`.

        Same branch as `select()`: validation, or a step < 1, uses the constant eval distribution.
        Keys are always SPEC names -- never a level shorthand -- because `expand_weights()` has
        already run at load time. Returns a copy so a caller cannot mutate the schedule.
        """
        if bool(is_validation) or int(step) < 1:
            return dict(self.eval_dist)
        return dict(self.stage_for_step(int(step))["dist"])

    def level_mass(self, dist: Dict[str, float], level: str) -> float:
        """Aggregate the mass a per-spec distribution (or realised fraction map) puts on `level`.

        Uses the harness's own `level_index` (populated from the artifact's curated `by_level`), not a
        prefix match on the spec name, which mis-buckets any spec whose level is not encoded in its
        name. Unknown keys contribute nothing rather than raising: this is telemetry.
        """
        members = set(self.level_index.get(str(level), ()))
        return float(sum(float(v) for k, v in dist.items() if k in members))

    def _rng_for(self, step_key: Any, problem: str) -> random.Random:
        """Deterministic across processes/nodes: hashlib, NOT the process-salted builtin hash().

        Seeded on (seed, step_key, problem_text). The problem text is byte-identical across the N
        rollouts of a problem within a step, so all N draw the SAME spec -> the GRPO group is
        coherent, with no dependence on verl's per-row index plumbing.
        """
        key = f"{self.seed}:{step_key}:{problem}".encode("utf-8", "surrogatepass")
        return random.Random(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))

    def _draw(self, names: Sequence[str], weights: Sequence[float], step_key: Any, problem: str) -> str:
        """Weighted draw. SHORT-CIRCUITS a single-non-zero-weight distribution (faithfulness).

        With one candidate the RNG is never constructed or consumed, so `weights: {X: 1.0}` selects
        X structurally -- independent of seed, step, problem text and RNG implementation.
        """
        if len(names) == 1:
            return names[0]
        return self._rng_for(step_key, problem).choices(list(names), weights=list(weights))[0]

    def select(self, problem: str, step: int, is_validation: bool) -> Dict[str, Any]:
        """Pick the spec for one rollout. Pure; returns the bookkeeping dict."""
        # Validation (or an unavailable step) uses the constant eval distribution and a CONSTANT step
        # key, so the measuring stick never moves with the training step.
        use_eval = bool(is_validation) or step < 1
        if use_eval:
            names, weights, step_key, stage_idx = (self.eval_names, self.eval_weights_list, EVAL_STEP_KEY, -1)
        else:
            stage = self.stage_for_step(step)
            names, weights, step_key, stage_idx = (stage["names"], stage["weights"], step, stage["index"])

        spec_name = self._draw(names, weights, step_key, problem)
        spec = self.specs[spec_name]
        level = str(spec.get("level", "?"))
        return {
            "spec": spec_name,
            "level": level,
            "level_num": _LEVEL_NUM.get(level, -1),
            "n_steps": int(spec.get("n_steps", len(spec.get("turns", ())))),
            "step": int(step),
            "stage": stage_idx,  # -1 == eval distribution
            "is_validation": bool(is_validation),
            "used_eval_dist": use_eval,
            "has_digest": bool(spec.get("has_digest", False)),
        }

    def prior_work_for(self, has_digest: bool, is_validation: bool, problem_key: str) -> Tuple[str, bool]:
        """Resolve the turn-0 `{previous_attempts}` text. Returns (text, injected).

        The lookup key is the GLOBALLY-UNIQUE namespaced key resolved by the agent loop, with NO
        bare-index fallback (bare `index` collides across datasets). Validation NEVER injects prior
        work. A missing key yields NO_PRIOR_WORK, never a dangling placeholder. The key is
        per-problem, so the filled turn-0 is byte-identical across the N rollouts and the GRPO group
        stays coherent.
        """
        if is_validation or not has_digest or not problem_key:
            return NO_PRIOR_WORK, False
        text = self.start_context_map.get(problem_key)
        if not text:
            return NO_PRIOR_WORK, False
        return str(text), True

    # ------------------------------------------------------------------ dose telemetry
    def dose_metrics(
        self,
        realised_specs: Sequence[Any],
        step: int,
        *,
        is_validation: bool = False,
        levels: Sequence[str] = ("L1", "L2", "L3"),
        prefix: str = DOSE_METRIC_PREFIX,
    ) -> Dict[str, float]:
        """REQUESTED vs OPTIMIZED per-spec dose, computed by the OBJECT THAT SELECTS.

        `realised_specs` is the post-DAPO-filter `curriculum_spec` column -- the specs that actually
        receive gradient. The requested side comes from `requested_dist()`, so both sides are
        guaranteed to share one key space (per-spec names).

        Emitted keys (all under `prefix`):
          requested_<spec> / optimized_<spec>          per-spec mass
          l1_requested / l1_optimized (+ l2_*, l3_*)   aggregate per level, via `level_index`
          max_abs_dose_gap                            max |requested - optimized|; the validity gate
          telemetry_ok                                1.0 iff both sides are usable AND comparable:
                                                      non-empty requested dist, non-empty realised
                                                      batch, and no realised spec outside the
                                                      requested key space. 0.0 means the gap above
                                                      must not be read at all.

        Never raises: unparseable input degrades to `telemetry_ok=0.0` with whatever is computable.
        """
        req = self.requested_dist(step, is_validation=is_validation)
        counts: Dict[str, int] = {}
        total = 0
        for raw in realised_specs or ():
            name = "" if raw is None else str(raw)
            if not name or name in ("nan", "None"):
                continue
            counts[name] = counts.get(name, 0) + 1
            total += 1
        out: Dict[str, float] = {}
        opt = {k: c / float(total) for k, c in counts.items()} if total > 0 else {}
        for name in sorted(set(req) | set(opt)):
            if name in req:
                out[f"{prefix}/requested_{name}"] = float(req[name])
            out[f"{prefix}/optimized_{name}"] = float(opt.get(name, 0.0))
        for lv in levels:
            key = str(lv).lower()
            out[f"{prefix}/{key}_requested"] = self.level_mass(req, lv)
            out[f"{prefix}/{key}_optimized"] = self.level_mass(opt, lv)
        if req and opt:
            out[f"{prefix}/max_abs_dose_gap"] = float(
                max(abs(req.get(k, 0.0) - opt.get(k, 0.0)) for k in set(req) | set(opt))
            )
        # HEALTH SCALAR. `unknown` is a key-space disagreement: a spec was realised that the requested
        # distribution does not even mention, which is what a re-derived requested side produces.
        unknown = sorted(set(opt) - set(req))
        ok = bool(req) and total > 0 and not unknown
        out[f"{prefix}/telemetry_ok"] = 1.0 if ok else 0.0
        out[f"{prefix}/n_optimized_rollouts"] = float(total)
        if unknown:
            # print, do not raise: this is a measurement, and a run must not die on telemetry. Dedup on
            # the offending set so a persistent disagreement does not flood the log every step.
            fp = "dose_unknown:" + ",".join(unknown)
            if fp not in _LOGGED_SCHEDULES:
                _LOGGED_SCHEDULES.add(fp)
                print(
                    f"[curriculum] {prefix}/telemetry_ok=0: realised spec(s) {unknown} are NOT in "
                    f"the requested distribution for step {step} (requested keys: {sorted(req)}). "
                    f"requested and optimized are in different key spaces, so the dose gap is NOT "
                    f"interpretable."
                )
        return out

    # -------------------------------------------------- behavioral observation + steering (shaping)
    def _menu_for(self, turn: Dict[str, Any]) -> Tuple[str, ...]:
        """The strategy IDs this turn actually RENDERS, memoised per template TEXT.

        Parsed from the compiled `### STRATEGIES` bullets rather than read from a spec field, because
        the compiler drops `TurnSpec.strategy` when building the artifact -- so the bullets are the
        only record of what the model was really shown.

        ⚠️ Keyed on the template STRING, not `id(turn)`. CPython reuses `id()` after garbage
        collection, so an id-keyed cache can silently hand one turn another turn's menu -- and a
        wrong menu would corrupt both the steering draw and menu-validity scoring with no error.
        The template is the exact thing the menu is derived from, so it is the correct key.
        """
        template = turn.get("template", "") or ""
        cached = self._menu_cache.get(template)
        if cached is None:
            cached = shaping.parse_menu(template)
            self._menu_cache[template] = cached
        return cached

    @staticmethod
    def _candidates_from(reports: Sequence[str]) -> List[str]:
        """Boxed answers a prior turn's reports actually produced -- the evidence a verification task
        must cite. Grounded in what happened, so there is no detector and no false-positive surface."""
        out: List[str] = []
        for report in reports or ():
            out.extend(shaping.boxed_answers(report or ""))
        return out

    def _observe_turn(
        self,
        ctx: HarnessContext,
        turn: Dict[str, Any],
        prior_tasks: Sequence[str],
        candidates: Sequence[str],
        turn_index: int = -1,
    ) -> Dict[str, Any]:
        """One delegating turn's four SEPARATE measurements: declared label, emitted tasks, offered
        menu, and the prior evidence state. Never collapsed into a single number.

        `turn_index` is the turn's index IN THE SPEC, not its position among delegating turns. It is
        carried explicitly so per-turn steering compliance can be matched to the turn that was
        actually steered; relying on list position works only while every delegating turn is
        observed, which is a coincidence rather than a guarantee.
        """
        last = ctx.last_turn or {}
        return {
            "declared": shaping.parse_strategy(last.get("assistant") or ""),
            "tasks": list(last.get("tasks") or ()),
            "menu": self._menu_for(turn),
            "candidates": list(candidates),
            "prior_tasks": list(prior_tasks),
            "turn_index": int(turn_index),
        }

    def _steering_for(self, turn: Dict[str, Any], step: int, problem: str, is_validation: bool, turn_index: int) -> str:
        """Steering text for this turn, or "" when it does not apply.

        EVAL IS ALWAYS UNSTEERED: steering is a training-only scaffold, and the project goal is
        minimal steering at deployment. Also skipped on non-delegating turns and empty menus.

        Assignment is a deterministic hash draw, so it is reproducible across processes and nodes and
        survives a resume. A DISTINCT salt keeps it from perturbing the existing spec draw. In
        `group` mode the key omits the rollout ordinal, so all n rollouts of a problem are steered
        alike (coherent group, unbiased GRPO baseline); in `rollout` mode the ordinal is mixed in, so
        strategy choice varies WITHIN the group and the advantage ranks strategies on that problem.
        `balanced` mode deals slots instead (`_balanced_slots`).
        """
        if not self.steering_mode or is_validation or turn.get("action") != "delegate":
            return ""
        menu = self._menu_for(turn)
        if not menu:
            return ""
        ordinal = self._resolve_rollout_ordinal() if self.steering_mode in ("rollout", "balanced") else -1

        # ---------------- balanced assignment (steering_mode="balanced") ----------------
        # Deal the strategies round-robin instead of drawing per rollout, so group composition is fixed
        # rather than left to chance; at the shipped defaults every group holds every offered strategy
        # with >=2 rollouts and no stratum is a singleton (whose `r - mean_k` is identically 0). The
        # slot pattern is rotated per (step, problem) so no rollout index is bound to one strategy;
        # otherwise the policy could learn the position rather than the instruction.
        if self.steering_mode == "balanced":
            if ordinal < 0:
                return ""  # no ordinal -> fall back to unsteered, never to a guess
            slots = self._balanced_slots(menu, turn_index)
            off = int.from_bytes(
                hashlib.sha256(f"bal:{step}:{turn_index}:{problem}".encode("utf-8", "surrogatepass")).digest()[:4],
                "big",
            ) % len(slots)
            chosen = slots[(ordinal + off) % len(slots)]
            return shaping.steering_line(chosen) if chosen else ""

        key = f"steer:{self.steering_mode}:{step}:{turn_index}:{ordinal}:{problem}"
        rng = random.Random(int.from_bytes(hashlib.sha256(key.encode("utf-8", "surrogatepass")).digest()[:8], "big"))
        if rng.random() >= self.steering_fraction:
            return ""  # this group/rollout is deliberately left unsteered
        return shaping.steering_line(shaping.choose_steering(menu, rng.random()) or "")

    def _balanced_slots(self, menu: Sequence[str], turn_index: int) -> List[str]:
        """`rollout_n` slots: each offered strategy an equal number of times, remainder UNSTEERED.

        Unsteered slots are not filler -- they keep a matched, instruction-free subpopulation inside
        every group, which is what makes "steered vs not" comparable at fixed problem difficulty and
        keeps part of the batch identical to eval (eval is always unsteered).

        The steered/unsteered split follows from `per = n // (len(offered) + 1)`, where `offered` is
        the menu AFTER `steering_exclude_identical` filtering. At the shipped defaults -- n=8, a 3-id
        turn-0 menu, exclude_identical=True -> 2 offered ids -- `per` is 8//3 = 2, giving 4 STEERED
        and 4 UNSTEERED slots (4 strata x 2 rollouts, no singletons). Widening the menu shrinks `per`:
        a 4-id offered menu gives 1 per strategy and 4 unsteered, so the per-strategy strata become
        singletons -- which is why `stratified_alpha` must stay < 1 for wide menus.
        """
        offered = [s for s in menu if s in shaping.CANON_IDS]
        # Never prescribe the duplication id: dealing it made steered rollouts duplicate more than
        # unsteered ones in a within-group paired comparison, and steering exists to broaden the
        # repertoire, so it names only diversifying strategies. `search_independent_identical` stays
        # available and rewarded when the model chooses it; one fewer offered id also raises the
        # unsteered share.
        if self.steering_exclude_identical:
            filtered = [s for s in offered if s not in shaping.REQUIRES_IDENTICAL]
            if filtered:  # never empty the menu; a verify turn may be all-verify
                offered = filtered
        n = int(self.rollout_n or 0)
        if not offered or n <= 0:
            return [""] * max(n, 1)
        per = n // (len(offered) + 1)  # +1 reserves a share for the unsteered stratum
        per = max(per, 1)
        slots: List[str] = []
        for s in offered:
            slots.extend([s] * per)
        slots.extend([""] * max(n - len(slots), 0))
        return slots[:n]

    # ------------------------------------------------------------------ plan
    def plan(self, ctx: HarnessContext) -> Iterator[Step]:
        step = self._resolve_step()
        is_validation = self._resolve_is_validation()
        problem_key = self._resolve_problem_key()

        sel = self.select(ctx.problem, step, is_validation)
        spec = self.specs[sel["spec"]]

        prior_work, injected = self.prior_work_for(sel["has_digest"], is_validation, problem_key)
        sel["prior_work_injected"] = injected
        sel["problem_key"] = problem_key
        self.last_selected = sel
        # publish for the agent loop's extra_fields (mutation, not .set(): see _SELECTION_SINK).
        sink = _SELECTION_SINK.get()
        if sink is not None:
            sink.update(sel)

        turns = spec["turns"]
        prev_tasks: List[str] = []
        prev_reports: List[str] = []
        # Behavioral observations for the shaping term + telemetry, one entry per DELEGATING turn.
        # Collected here because this is the only frame where the declared label, the emitted tasks,
        # the turn's own offered menu and the prior reports' boxed candidates are simultaneously in
        # scope. Published via the selection sink, which the agent loop reads after run() returns.
        observations: List[Dict[str, Any]] = []
        all_prior_tasks: List[str] = []
        candidates: List[str] = []
        for i, turn in enumerate(turns):
            # Fill EVERY placeholder that is meaningful at this point, so no template can leave a
            # dangling `{...}` in the prompt. `.replace` on an absent placeholder is a no-op.
            if i == 0:
                ctx.next_user = fill(turn["template"], problem=ctx.problem, previous_attempts=prior_work)
            else:
                ctx.next_user = fill(
                    turn["template"],
                    problem=ctx.problem,
                    previous_attempts=prior_work,
                    subagent_results=ctx.format_results(prev_tasks, prev_reports),
                )
            # STEERING (proactive arm). Appends a directive naming ONE strategy from THIS turn's own
            # rendered menu; a no-op when steering is disabled or the menu is empty. Applied after
            # fill() so it cannot disturb placeholder substitution.
            steer = self._steering_for(turn, step, ctx.problem, is_validation, i)
            # Count the DENOMINATOR too: how many turns were even eligible for a steer. Without it the
            # per-TURN rate cannot be recovered, and the rollout-level flag alone overstates the dose
            # whenever a spec has more than one delegating turn.
            if (
                sink is not None
                and turn.get("action") == "delegate"
                and self.steering_mode
                and not is_validation
                and self._menu_for(turn)
            ):
                sink["steering_n_turns"] = int(sink.get("steering_n_turns", 0)) + 1
                if steer:
                    sink["steering_n_steered"] = int(sink.get("steering_n_steered", 0)) + 1
            if steer:
                ctx.next_user = (ctx.next_user or "") + steer
                # RECORD IT: a treatment whose dose cannot be observed cannot be reported.
                if sink is not None:
                    sink["steering_applied"] = True
                    # which strategy was PRESCRIBED, so prescription-vs-declaration can be compared
                    # (that gap is the whole point: a steered rollout may ignore the instruction).
                    for sid in shaping.CANON_IDS:
                        if sid in steer:
                            # ⛔ PER-TURN, keyed by turn index. Delegating turns draw INDEPENDENTLY
                            # and their menus are DISJOINT (search ids vs verify ids), so one shared
                            # slot lets a later turn overwrite an earlier one and the comparison
                            # becomes structurally impossible to satisfy.
                            sink.setdefault("steering_by_turn", {})[int(i)] = sid
                            # THE STRATUM LABEL IS TURN 0 ONLY -- a design decision, not a shortcut.
                            # Labelling on the first steered turn spans (search ids + verify ids + "")
                            # strata over only n rollouts, so fine-grained that most strata have no
                            # usable mean. Turn 0 is also the collapse-relevant decision (search-side
                            # duplication), so it is the axis the correction is FOR. Turn-1 mis-credit
                            # is left uncorrected; see stratified_advantage.py.
                            if int(i) == 0:
                                sink["steering_strategy"] = sid
                            break
            delegates = turn["action"] == "delegate"
            yield RootTurn(turn["label"], answering=turn["answering"], delegates=delegates, max_tasks=turn["max_tasks"])
            if delegates:
                # Observe BEFORE the subagent phase: the assistant text and parsed tasks exist as soon
                # as the root turn returns, and `candidates` must reflect only PRIOR turns' reports.
                observations.append(self._observe_turn(ctx, turn, all_prior_tasks, candidates, turn_index=i))
                yield SubagentPhase(turn["label"])
                prev_tasks = ctx.last_turn["tasks"]
                prev_reports = ctx.last_reports
                all_prior_tasks = all_prior_tasks + list(prev_tasks or ())
                candidates = candidates + self._candidates_from(prev_reports)
        if sink is not None:
            sink["turn_observations"] = observations
