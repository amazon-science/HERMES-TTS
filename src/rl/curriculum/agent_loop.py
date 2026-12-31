"""CurriculumDelegationAgentLoop: the production delegation agent loop, harness swapped.

SUBCLASS, DO NOT FORK. `DelegationAgentLoop` owns the whole verl-facing path -- the async
`agenerate` closure, sticky rollout routing, `top_k` injection, the dual-driver `dataset_cls`/
`dataset_config` defaults, root-trajectory encoding, the assistant-only `response_mask`, grading,
the length caps and the reward-alignment gate (`answer_dropped` -> reward 0). All of that is
INHERITED verbatim. This subclass changes three things:

  1. `__init__` overrides `self._harness_kwargs`, so the base's
     `HARNESS_REGISTRY[self.harness_name](**self._harness_kwargs)` constructs
     MetaCurriculumHarness(artifact=..., schedule=..., start_context_map=...);
  2. `run()` publishes the per-rollout curriculum inputs on ContextVars, delegates to
     `super().run()`, and stamps the realised selection into the returned `extra_fields`;
  3. `_apply_shaping()` REWRITES `reward_score` -- i.e. the trained objective is modified here.
     With beta = gamma = 0 (the default) the delta is exactly 0.0, so the baseline arm's objective
     is byte-identical to an unshaped run, but the code path is not a no-op by construction.

verl reaches this class through a CONFIG POINTER, not an import edit: `registry.yaml` is passed as
`actor_rollout_ref.rollout.agent.agent_loop_config_path` and every entry in it is registered into
verl's agent-loop registry. So no shared file changes.

THE ContextVar SEAM. The harness object is constructed INSIDE the base class's `run()`, which we do not
edit, so per-rollout inputs that arrive with `run()` cannot reach its constructor. The subclass
publishes them on module-level ContextVars in `meta_curriculum` instead (re-exported here):

    _CURRICULUM_STEP  : int   verl's 1-based global_steps for this rollout (-1 = unavailable)
    _IS_VALIDATION    : bool  True when this rollout belongs to a validation generation batch
    _PROBLEM_KEY      : str   globally-unique namespaced sidecar key ("" = none resolvable)
    _SELECTION_SINK   : dict  mutable dict plan() writes its selection bookkeeping into
    _ROLLOUT_ORDINAL  : int   this rollout's index within its GRPO group (-1 = unavailable)

Each rollout is an `asyncio.create_task` with its own COPY of the context, so one rollout's values
cannot leak into another's. `_SELECTION_SINK` carries a mutable dict rather than being `.set()` from
inside `plan()`: a `.set()` deeper in the task would not be visible to this frame; mutation is.

VALIDATION IS DETECTED BY TWO INDEPENDENT SIGNALS, BOTH FAILING SAFE, because verl does not forward
`meta_info["validate"]` into the agent loop's kwargs -- they are assembled from `non_tensor_batch`
only, so validation-ness must arrive as a per-row COLUMN. Either suffices: an explicit
`curriculum_is_validation` bool, or the ABSENCE of a usable `curriculum_step`. The second is
load-bearing and unambiguous: inside `fit()` verl's `global_steps` is always >= 1, so a rollout with
no step cannot be a training rollout and the fixed eval mixture is the safe destination. A driver that
stamps neither column degrades to "always the eval mixture" rather than to a moving measuring stick.

WHY THE CURRICULUM CONFIG STILL CARRIES THE FIXED PROMPT PATHS. `DelegationAgentLoop.__init__` reads
the six `harness.*_prompt_path` keys by ATTRIBUTE, and Hydra configs are struct-mode, so a missing key
raises `ConfigAttributeError`. `super().__init__()` must run FIRST -- that is how the reward gate,
sticky routing, `top_k` injection and the dual-driver defaults are inherited -- so a curriculum config
MUST keep all six even though three templates are then discarded. `preflight()` asserts they are
present and readable at STARTUP, so a config that omits them fails once on the driver rather than once
per rollout inside an actor.

PER-ROLLOUT COST. `__init__` runs once per ROLLOUT, not once per worker, so the artifact and any
prior-work sidecar would otherwise be re-parsed hundreds of times per step. Both are memoised per
process on (path, mtime_ns, size), so a rebuilt artifact is still picked up without a stale cache.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from verl.experimental.agent_loop.agent_loop import AgentLoopOutput

# rl/ is on sys.path (curriculum/__init__.py puts it there), so the production loop is imported
# ABSOLUTELY by module name -- no relative import into rl/ and no edit to it. Importing it also
# re-registers "delegation"; @register is idempotent by name.
from delegation_agent_loop import DelegationAgentLoop  # noqa: E402

from .meta_curriculum import (  # noqa: E402
    _CURRICULUM_STEP,
    _IS_VALIDATION,
    _PROBLEM_KEY,
    _ROLLOUT_ORDINAL,
    _SELECTION_SINK,
    NO_PRIOR_WORK,
    MetaCurriculumHarness,
)

__all__ = [
    "CurriculumDelegationAgentLoop",
    "preflight",
    "resolve_problem_key",
    "load_artifact",
    "load_start_context_map",
    "_CURRICULUM_STEP",
    "_IS_VALIDATION",
    "_PROBLEM_KEY",
    "_SELECTION_SINK",
    "_ROLLOUT_ORDINAL",
]

#: the six prompt keys the BASE __init__ reads by attribute; absent -> ConfigAttributeError.
_BASE_REQUIRED_PROMPT_KEYS = (
    "system_prompt_path",
    "search_prompt_path",
    "verification_prompt_path",
    "report_prompt_path",
    "subagent_solve_prompt_path",
    "subagent_report_prompt_path",
)

#: process-local memo: {resolved_path: (stat_key, parsed_json)}
_JSON_CACHE: Dict[str, Tuple[Tuple[int, int], Any]] = {}
#: one-shot warning dedup for a configured-but-absent sidecar.
_WARNED_PATHS: set = set()


def _stat_key(path: Path) -> Tuple[int, int]:
    st = path.stat()
    return (st.st_mtime_ns, st.st_size)


def _load_json_cached(path: str, what: str) -> Any:
    """json.load with a per-process (mtime, size) memo. Raises FileNotFoundError if absent."""
    p = Path(path)
    resolved = str(p.resolve())
    try:
        key = _stat_key(p)
    except FileNotFoundError as err:
        raise FileNotFoundError(f"curriculum {what} not found: {path} (cwd={os.getcwd()})") from err
    hit = _JSON_CACHE.get(resolved)
    if hit is not None and hit[0] == key:
        return hit[1]
    with open(p) as fh:
        obj = json.load(fh)
    _JSON_CACHE[resolved] = (key, obj)
    return obj


def load_artifact(path: str) -> Dict[str, Any]:
    """Parse the compiled prompt artifact (cached). A missing artifact is FATAL, not degradable."""
    art = _load_json_cached(path, "artifact (harness.curriculum_artifact_path)")
    if not isinstance(art, dict) or "specs" not in art:
        raise ValueError(
            f"curriculum artifact {path} has no 'specs' key; rebuild it with rl/curriculum/build_artifact.py"
        )
    return art


def load_start_context_map(path: Optional[str], *, strict: bool = False) -> Dict[str, str]:
    """Parse the prior-work sidecar (cached).

    An UNCONFIGURED path returns {} silently. A CONFIGURED-BUT-ABSENT path either raises (strict --
    what `preflight()` uses, so it fails LOUDLY on the driver before any Ray actor exists) or emits
    ONE warning per process and degrades to {} (non-strict -- the per-rollout path, where raising
    would crash training once per rollout; every digest turn-0 then renders "(none provided)").
    """
    if not path:
        return {}
    try:
        obj = _load_json_cached(path, "prior-work sidecar (harness.curriculum_start_context_path)")
    except FileNotFoundError:
        if strict:
            raise
        if path not in _WARNED_PATHS:
            _WARNED_PATHS.add(path)
            print(
                f"[curriculum] WARNING: curriculum_start_context_path={path!r} is configured but "
                f"MISSING; every digest turn-0 will render {NO_PRIOR_WORK!r}. "
                f"(cwd={os.getcwd()})"
            )
        return {}
    if not isinstance(obj, dict):
        raise ValueError(
            f"prior-work sidecar {path} must be a JSON object {{namespaced_key: text}}, got {type(obj).__name__}"
        )
    return {str(k): str(v) for k, v in obj.items()}


def resolve_problem_key(kwargs: Dict[str, Any], default_tag: str = "") -> str:
    """Build the GLOBALLY-UNIQUE prior-work sidecar key for one dataset row.

    Precedence:
      1. `extra_info.problem_key` -- an explicit, already-namespaced key wins outright;
      2. `"<tag>:<index>"` where tag = `extra_info.dataset_tag` or the row's `data_source` or the
         configured `harness.curriculum_dataset_tag`, and index = `extra_info.problem_id` or
         `extra_info.index` or the row's top-level `index`
         (verl's `RLHFDataset.__getitem__` sets `row_dict["index"] = extra_info.index`).

    There is deliberately NO bare-index fallback: the bare `index` is what collided (AIME-2025 val
    rows are 0..29, overlapping AceReason ids), so an unresolvable TAG yields "" -> no injection,
    which is the safe direction. Missing key -> "(none provided)", never a dangling placeholder.
    """
    extra = kwargs.get("extra_info") or {}
    if not isinstance(extra, dict):
        extra = {}
    explicit = extra.get("problem_key")
    if explicit:
        return str(explicit)
    tag = extra.get("dataset_tag") or kwargs.get("data_source") or default_tag
    idx = extra.get("problem_id", extra.get("index", kwargs.get("index")))
    if not tag or idx is None:
        return ""
    return f"{tag}:{idx}"


def _coerce_step(raw: Any) -> int:
    """kwargs values arrive as numpy scalars / 0-d arrays / None. Unusable -> -1 (== eval, safe)."""
    if raw is None:
        return -1
    try:
        return int(raw)
    except (TypeError, ValueError):
        return -1


def _coerce_bool(raw: Any, default: bool = False) -> bool:
    if raw is None:
        return default
    if isinstance(raw, str):
        return raw.strip().lower() in ("1", "true", "yes", "y", "on")
    try:
        return bool(int(raw))
    except (TypeError, ValueError):
        try:
            return bool(raw)
        except Exception:
            return default


def _harness_kwargs_from_config(hc, *, strict_sidecar: bool = False) -> Dict[str, Any]:
    """Build MetaCurriculumHarness's constructor kwargs from the `harness:` config block."""
    from omegaconf import OmegaConf

    artifact = load_artifact(hc.curriculum_artifact_path)
    schedule = hc.curriculum
    # accept a plain dict too, so preflight/tests can pass a non-OmegaConf config
    if not isinstance(schedule, dict):
        schedule = OmegaConf.to_container(schedule, resolve=True)
    start_context_map = load_start_context_map(hc.get("curriculum_start_context_path", None), strict=strict_sidecar)
    return {
        "artifact": artifact,
        "schedule": dict(schedule),
        "start_context_map": start_context_map,
        # proactive steering (training-only). "" == OFF, so every existing config is unchanged.
        "steering_mode": str(hc.get("steering_mode", "") or ""),
        "steering_fraction": float(hc.get("steering_fraction", 0.5)),
        # rollout.n, REQUIRED by steering_mode="balanced" (it deals n slots across the offered
        # strategies). Read from the harness block so the harness never has to reach into the
        # trainer config; the launcher keeps the two in sync and `balanced` refuses if it is <2.
        "rollout_n": int(hc.get("rollout_n", 0) or 0),
        # never PRESCRIBE search_independent_identical (it stays available and rewarded); dealing it
        # spent 1/3 of the steering budget instructing the attractor and measurably backfired.
        "steering_exclude_identical": bool(hc.get("steering_exclude_identical", True)),
    }


def shaping_params_from_config(hc) -> Dict[str, Any]:
    """Reward-shaping knobs from the `harness:` block. Defaults are OFF, so an unmodified config
    trains the byte-identical unshaped objective and the baseline arm needs no yaml change."""
    return {
        "beta": float(hc.get("shaping_beta", 0.0)),
        "gamma": float(hc.get("shaping_gamma", 0.0)),
        "quality_gate": bool(hc.get("shaping_quality_gate", True)),
        # DUPLICATION GATE: withhold the WHOLE shaping bonus from a fully-duplicated rollout.
        # A larger gamma is barred by assert_correctness_dominates, and a small one cannot work on
        # its own: reward can rise while duplication free-rides on the bonus.
        "dup_gate": bool(hc.get("shaping_dup_gate", False)),
        # DIGEST FALSE-RELIANCE PENALTY (digestion training; see rl/digestion/): subtracted from a FAILED
        # training rollout whose final answer adopted the wrong answer its served digest asserts or
        # leads to (the base loop's `hit_digest_wrong`). OFF by default, so the objective is
        # byte-identical to the paper's unless this is set.
        "false_reliance_beta": float(hc.get("digest_false_reliance_beta", 0.0)),
    }


def preflight(config, *, verbose: bool = True) -> Dict[str, Any]:
    """Validate the curriculum config ON THE DRIVER, before any Ray actor exists.

    Call this from the entrypoint (rl/main_curriculum.py) BEFORE `trainer.init_workers()`. It turns
    two failure modes that would otherwise surface once per rollout inside a Ray actor into one loud
    startup error:

      * a configured-but-absent `curriculum_start_context_path` (strict here; the rollout path
        degrades with a single warning);
      * an unreachable first stage / non-increasing `until_step`, plus a typo'd spec name -- all
        raised by `MetaCurriculumHarness.__init__`, which is exercised here.

    It also asserts the six prompt-path keys the BASE `__init__` reads by attribute exist and are
    readable, so a curriculum config that drops them fails here rather than as a
    `ConfigAttributeError` per rollout (see the module docstring).

    Returns a summary dict: {harness, artifact_version, n_specs, stages, final_until_step,
    eval_dist, n_sidecar}.
    """
    hc = config.harness
    name = hc.get("name", None)
    if name != "meta_curriculum":
        raise ValueError(f"curriculum preflight: harness.name must be 'meta_curriculum', got {name!r}")

    missing = [k for k in _BASE_REQUIRED_PROMPT_KEYS if hc.get(k, None) is None]
    if missing:
        raise ValueError(
            f"curriculum preflight: harness config is missing {missing}. "
            f"DelegationAgentLoop.__init__ reads these by ATTRIBUTE (delegation_agent_loop.py:76-86) "
            f"and Hydra configs are struct-mode, so an absent key raises ConfigAttributeError once "
            f"PER ROLLOUT. Point them at the existing inference/prompts/*.txt files (read-only); "
            f"the root_* templates are then discarded when the curriculum overrides _harness_kwargs."
        )
    unreadable = [k for k in _BASE_REQUIRED_PROMPT_KEYS if not Path(str(hc.get(k))).is_file()]
    if unreadable:
        raise FileNotFoundError(
            f"curriculum preflight: prompt path(s) not readable from cwd={os.getcwd()}: "
            + ", ".join(f"{k}={hc.get(k)!r}" for k in unreadable)
        )

    # Shaping terms change the OBJECTIVE, so validate them here rather than once per rollout inside a
    # Ray actor. `assert_filter_metric_is_binary` matters most: DAPO must keep filtering groups on the
    # UNSHAPED binary outcome, or a continuous shaping term gives most unanimous groups a non-zero std,
    # they survive the filter, and the shaped arm trains on a different group population than the
    # baseline -- a different algorithm, not a different treatment.
    sp = shaping_params_from_config(hc)
    if sp["beta"] or sp["gamma"] or sp["false_reliance_beta"]:
        from . import strategy_shaping

        strategy_shaping.assert_filter_metric_is_binary(config)
        if not 0.0 <= sp["false_reliance_beta"] < 1.0:
            raise ValueError(
                f"digest_false_reliance_beta={sp['false_reliance_beta']} must be in [0, 1): a correct "
                "answer must outrank every wrong one, and copying the wrong digest must rank below every "
                "other failure"
            )

    kwargs = _harness_kwargs_from_config(hc, strict_sidecar=True)
    harness = MetaCurriculumHarness(**kwargs, quiet=not verbose)

    art_version = kwargs["artifact"].get("version", "(unversioned)")
    summary = {
        "harness": harness,
        "artifact_version": art_version,
        "n_specs": len(kwargs["artifact"]["specs"]),
        "stages": [{"steps": f"{s['start_step']}..{s['until_step']}", "dist": s["dist"]} for s in harness.stages],
        "final_until_step": harness.final_until_step,
        "eval_dist": dict(harness.eval_dist),
        "n_sidecar": len(kwargs["start_context_map"]),
    }
    if verbose:
        print(
            f"[curriculum] preflight OK: artifact {art_version} "
            f"({summary['n_specs']} specs), {len(harness.stages)} stage(s), "
            f"schedule horizon (final until_step) = {harness.final_until_step}, "
            f"sidecar entries = {summary['n_sidecar']}"
        )
    return summary


class CurriculumDelegationAgentLoop(DelegationAgentLoop):
    """DelegationAgentLoop with the harness swapped for the staged-curriculum sampler.

    Registered from `rl/curriculum/registry.yaml` as `curriculum.agent_loop.
    CurriculumDelegationAgentLoop`; no `@register` decorator is used here because the registry yaml
    is the pointer mechanism and a decorator would need this module imported in the worker.
    """

    def __init__(
        self, trainer_config, server_manager, tokenizer, processor, dataset_cls=None, dataset_config=None, **kwargs
    ):
        # FIRST: the base does everything verl-facing (see module docstring). It also reads the six
        # prompt files, three of which the curriculum discards -- that redundancy is the price of not
        # editing a live file, and `preflight()` guards the config keys it needs.
        super().__init__(trainer_config, server_manager, tokenizer, processor, dataset_cls, dataset_config, **kwargs)
        hc = self.config.harness
        # THEN: replace the harness construction kwargs. `self.harness_name` (== "meta_curriculum",
        # from harness.name) and everything else the base set up stays as-is, so base run()'s
        # HARNESS_REGISTRY[self.harness_name](**self._harness_kwargs) builds the curriculum harness.
        self._harness_kwargs = _harness_kwargs_from_config(hc, strict_sidecar=False)
        # tag used when a row carries no data_source/dataset_tag of its own (see resolve_problem_key)
        self._dataset_tag_default = str(hc.get("curriculum_dataset_tag", "") or "")
        # reward shaping: OFF by default (beta = gamma = 0 -> delta is exactly 0.0), so the baseline
        # arm runs the byte-identical unshaped objective through the same code path.
        self._shaping = shaping_params_from_config(hc)

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        step = _coerce_step(kwargs.get("curriculum_step"))
        # validation if EITHER signal says so; both fail safe onto the fixed eval mixture.
        is_validation = _coerce_bool(kwargs.get("curriculum_is_validation"), False) or step < 1
        problem_key = resolve_problem_key(kwargs, self._dataset_tag_default)
        sink: Dict[str, Any] = {}

        # THE ROLLOUT ORDINAL. Without it, `_resolve_rollout_ordinal()` returns -1 and
        # `steering_mode=rollout` degrades to a group-coherent draw -- an exact synonym for
        # `steering_mode=group`. The driver stamps `curriculum_rollout_ordinal` on the post-repeat
        # generation batch (main_curriculum._install_rollout_ordinal_patch); -1 keeps the documented
        # deterministic fallback when the column is absent.
        ordinal = _coerce_step(kwargs.get("curriculum_rollout_ordinal"))
        # Name each ContextVar ONCE, next to its value, and derive the reset list from the same pairs:
        # two parallel tuples would let a `zip` truncate silently and leave a var un-reset.
        tokens = [
            (var, var.set(value))
            for var, value in (
                (_CURRICULUM_STEP, step),
                (_IS_VALIDATION, is_validation),
                (_PROBLEM_KEY, problem_key),
                (_SELECTION_SINK, sink),
                (_ROLLOUT_ORDINAL, ordinal),
            )
        ]
        try:
            # INHERIT THE ENTIRE PATH: engine build, rollout, grading, root-trajectory encoding,
            # assistant-only mask, length caps and the answer-drop reward gate. That is the point of
            # subclassing -- the curriculum cannot silently diverge from the production objective.
            out = await super().run(sampling_params, **kwargs)
        finally:
            for var, tok in reversed(tokens):
                var.reset(tok)

        # The base builds extra_fields itself and must not be edited, so annotate the returned
        # object. AgentLoopOutput is a pydantic BaseModel whose `extra_fields` is a plain dict --
        # verified mutable in place (`o.extra_fields[k] = v` works, model_config sets no frozen/
        # validate_assignment), and the postprocess step then copies every key into
        # `batch.non_tensor_batch` as a dtype=object array (agent_loop.py:_agent_loop_postprocess).
        # A driver-side metrics patch reduces the numeric ones to `<key>/mean|min|max` for wandb.
        out.extra_fields.update(
            {
                # numeric so a batch mean is meaningful: mean curriculum_level == average guidedness
                # sampled at this step (falls at a stage boundary as L1 mass rises).
                "curriculum_level": float(sink.get("level_num", -1)),
                "curriculum_n_steps": float(sink.get("n_steps", -1)),
                "curriculum_has_digest": float(bool(sink.get("has_digest", False))),
                # fraction of rollouts that actually received prior-work text -- distinct from
                # has_digest, which only says the SPEC has the slot (validation and sidecar misses
                # render "(none provided)"), so a silent sidecar failure is visible in the metrics.
                "curriculum_prior_work_injected": float(bool(sink.get("prior_work_injected", False))),
                "curriculum_stage": float(sink.get("stage", -1)),
                "curriculum_used_eval_dist": float(bool(sink.get("used_eval_dist", False))),
                "curriculum_step": float(step),
                # strings: NOT reduced to wandb scalars, but they land in non_tensor_batch, so a rollout
                # dump can be attributed to an exact spec after the fact.
                "curriculum_spec": str(sink.get("spec", "")),
                "curriculum_is_validation": bool(is_validation),
            }
        )
        self._apply_shaping(out, sink, is_validation)
        return out

    def _apply_shaping(self, out, sink: Dict[str, Any], is_validation: bool) -> None:
        """Add the shaping delta to `out.reward_score` and publish the behavioral telemetry.

        Runs for EVERY arm. With beta = gamma = 0 the delta is exactly 0.0, so the baseline arm's
        objective is byte-identical to an unshaped run -- but its behavior is still MEASURED by the
        same code that shapes the treatments, which is what makes the arms comparable.

        Three invariants:
          * `reward_binary` is published UNSHAPED. `algorithm.filter_groups.metric` must point at it,
            or DAPO's degenerate-group filter reads a continuous value and retains a different group
            population on the shaped arm.
          * shaping is re-gated on `answer_dropped`, mirroring the base loop's reward-alignment
            gate: if truncation removed the graded answer from the trained window, the outcome reward
            was zeroed and a bonus here would credit tokens that are not in the optimized sequence.
          * validation is NEVER shaped -- the measuring stick must not move with the treatment.
        """
        from . import strategy_shaping as shaping

        observations = sink.get("turn_observations") or []
        binary = float(out.extra_fields.get("reward", 0.0) or 0.0)
        answer_dropped = bool(out.extra_fields.get("answer_dropped", False))

        delta, telemetry = shaping.shaping_delta(
            observations,
            beta=0.0 if is_validation else self._shaping["beta"],
            gamma=0.0 if is_validation else self._shaping["gamma"],
            answer_dropped=answer_dropped,
            outcome_reward=binary,
            quality_gate=self._shaping["quality_gate"],
            dup_gate=self._shaping.get("dup_gate", False),
        )

        # the UNSHAPED binary column DAPO's filter must read (see strategy_shaping.BINARY_REWARD_KEY)
        out.extra_fields[shaping.BINARY_REWARD_KEY] = binary
        out.extra_fields.update({k: float(v) for k, v in telemetry.items()})
        # ⚠️ DOSE SEMANTICS. The steering coin is drawn per (problem, step, TURN), and this flag
        # latches True if ANY delegating turn was steered. A spec with two delegating turns therefore
        # has a ROLLOUT-level dose of 1 - (1 - steering_fraction)^2, not steering_fraction. Both
        # quantities are legitimate but different, and `steering_fraction` names the per-TURN rate --
        # so publish both and let no reader guess which one they are reading.
        steered = bool(sink.get("steering_applied", False))
        out.extra_fields["steering_applied"] = float(steered)  # >=1 turn steered (rollout)
        n_turns = int(sink.get("steering_n_turns", 0) or 0)
        n_steered = int(sink.get("steering_n_steered", 0) or 0)
        # per-TURN rate: the knob's own units, so it tracks steering_fraction directly
        out.extra_fields["steering_turn_rate"] = float(n_steered) / float(n_turns) if n_turns else float("nan")
        # STEERING COMPLIANCE: did a steered rollout actually declare what it was told to? Emitted
        # ONLY on steered rollouts (NaN otherwise), so the batch mean is the compliance RATE among
        # steered rollouts rather than a figure diluted by unsteered ones.
        # ⛔ MUST BE MATCHED PER TURN. Delegating turns draw independently and their menus are
        # DISJOINT (turn 0 offers search ids, turn 1 verify ids), so comparing every turn against one
        # overwritten `steering_strategy` slot is structurally impossible to satisfy and caps the
        # metric well below 1. Score EACH steered turn against ITS OWN instruction.
        prescribed = str(sink.get("steering_strategy", "") or "")
        by_turn = sink.get("steering_by_turn") or {}
        if steered and by_turn:
            hits = 0
            n = 0
            for t_idx, sid in by_turn.items():
                # observations are appended per delegating turn, in order; `t_idx` is the turn index
                # in the spec, so find the observation whose turn matches.
                obs = None
                if isinstance(observations, list):
                    for o in observations:
                        if int(o.get("turn_index", -1)) == int(t_idx):
                            obs = o
                            break
                    if obs is None and int(t_idx) < len(observations):
                        obs = observations[int(t_idx)]
                if obs is None:
                    continue
                n += 1
                hits += int(obs.get("declared") == sid)
            out.extra_fields["steering_complied"] = (float(hits) / n) if n else float("nan")
        elif steered:
            # no per-turn record: fall back to the flat key, which records turn 0 only, and compare
            # it against turn 0.
            declared_first = observations[0].get("declared") if observations else None
            out.extra_fields["steering_complied"] = float(bool(prescribed) and declared_first == prescribed)
        else:
            out.extra_fields["steering_complied"] = float("nan")
        # The stratum key for curriculum/stratified_advantage.py, published as a string column (like
        # `task_signature` below). With `steering_mode=rollout` a group mixes conditionings, so GRPO's
        # group mean adds a per-steer offset of (mean_k - mean_global) to every rollout in a stratum;
        # the correction needs the label on the batch, or it sees one stratum and silently no-ops. ""
        # (unsteered) is a real stratum, not missing.
        out.extra_fields["steering_strategy"] = prescribed
        # Turn-0 steering flag, published separately from the rollout-level `steering_applied`, which
        # is the OR across delegating turns: under `balanced` some groups then have no unsteered
        # rollout and yield no usable pair. The turn-0 deal holds a fixed steered/unsteered split in
        # every group, and turn 0 is the search-side decision where duplication collapse happens.
        out.extra_fields["steering_applied_t0"] = float(bool(by_turn.get(0)))
        # STRING key (not reduced to a wandb scalar): the driver groups these by problem to compute
        # per-step solution multiplicity.
        out.extra_fields["task_signature"] = shaping.task_signature(observations)

        # DIGEST FALSE-RELIANCE PENALTY. Same three invariants as the strategy term above: never on
        # validation, never on a rollout whose graded answer was dropped from the trained window, and
        # DAPO still filters on the UNSHAPED `reward_binary`. So the penalty only reorders rollouts
        # INSIDE groups that already contain a success (correct 1 > other wrong 0 > copied wrong
        # -beta), and an all-wrong group -- which DAPO drops -- can never teach "pick a different
        # wrong answer".
        fr = shaping.false_reliance_delta(
            float(out.extra_fields.get("hit_digest_wrong", 0.0) or 0.0),
            beta=0.0 if is_validation else self._shaping.get("false_reliance_beta", 0.0),
            outcome_reward=binary,
            answer_dropped=answer_dropped,
        )
        out.extra_fields["digest_false_reliance_delta"] = float(fr)
        delta = float(delta) + fr

        if delta:
            shaped = binary + delta
            out.reward_score = shaped
            out.extra_fields["reward"] = shaped
