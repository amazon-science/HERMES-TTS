"""Entrypoint: Stage II GRPO on the Hermes curriculum harness (verl 0.7 + DAPO dynamic sampling).

Reuses `rl/ray_bootstrap.py` for the Ray bring-up and the DAPO trainer construction, so this file is
exactly the curriculum's own additions (each has its own docstring; `TaskRunner.run` installs them):

  * `_preflight` -- driver-side, BEFORE any Ray actor exists: fails loudly on a missing/stale artifact,
    a missing prior-work sidecar, an invalid schedule, or an unknown spec name;
  * `_install_curriculum_step_patch` -- stamps the per-row `curriculum_step` column the harness
    schedules on, and stamps a VALIDATION SENTINEL rather than the training step on val batches;
  * `_install_rollout_ordinal_patch` -- stamps each rollout's index within its GRPO group, without
    which `steering_mode=rollout`/`balanced` silently degrade to group-coherent steering;
  * `_install_metrics_patch` -- surfaces the realised curriculum mix as wandb/console scalars;
  * `_install_dose_patch` -- logs requested-vs-optimized per-spec dose plus a validity scalar;
  * `install_prefilter_metrics_patch` / `install_prefilter_publish_patch` (curriculum/) -- reward and
    behaviour telemetry on the PRE-DAPO-filter batch, which is the only comparable population;
  * `install_stratified_advantage_patch` (curriculum/), only when `harness.stratified_alpha > 0`.

WHY MONKEYPATCHES AND NOT A verl SOURCE EDIT. verl is an EDITABLE install whose .pth points at ONE
checkout, and Ray actors re-import from disk, so editing verl source would leak into any concurrent
job on its next auto-resume. Every patch here mutates a class/module object inside THIS process only.
They are also no-ops for a batch consumed by a harness that ignores `curriculum_step`.

Run (from src/, under .venv_verl, through your scheduler):
  python rl/main_curriculum.py --config-path config --config-name hermes_curriculum_grpo
"""

import json
import os
import sys
from pathlib import Path

# Slurm's GPU GRES plugin can export ROCR_VISIBLE_DEVICES (ROCm) alongside CUDA_VISIBLE_DEVICES;
# verl's worker refuses when both are set. Drop it before Ray starts so no worker inherits it.
os.environ.pop("ROCR_VISIBLE_DEVICES", None)

# config/*.yaml resolve absolute paths as ${oc.env:HARNESS_ROOT}/...; default it to the src/ tree this
# file lives in so a plain `python rl/main_curriculum.py` (or --cfg job --resolve) works without the
# launcher exporting it. Workers never read it: `ray_bootstrap.run_grpo` resolves the config on the driver.
os.environ.setdefault("HARNESS_ROOT", str(Path(__file__).resolve().parents[1]))

import hydra
import ray
from omegaconf import OmegaConf

# make rl/ importable and register the agent loops (populates _agent_loop_registry)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from verl.utils.device import auto_set_device, is_cuda_available  # noqa: F401,E402

# THE DRIVER/WORKER REGISTRATION SPLIT: both halves are required, by different mechanisms.
#   * DRIVER (this process + the TaskRunner actor) needs "meta_curriculum" in HARNESS_REGISTRY so the
#     preflight can construct the harness and validate the schedule before any GPU is touched -- which
#     is what this plain `import curriculum` does.
#   * WORKERS are separate Ray actor processes a driver-side import cannot reach. They register via the
#     CONFIG POINTER `rollout.agent.agent_loop_config_path` -> curriculum/registry.yaml, and importing
#     the class named there pulls in `curriculum.meta_curriculum` too.
# `curriculum.agent_loop` is deliberately NOT imported here: it pulls in verl's agent-loop module and
# the production DelegationAgentLoop, which the driver does not need.
import curriculum  # noqa: F401,F811,E402  (side effect: @register_harness("meta_curriculum"))
import delegation_agent_loop  # noqa: F401,E402  (side effect: @register("delegation"))
import ray_bootstrap  # noqa: E402

#: Stamped as `curriculum_step` on VALIDATION generation batches instead of the live training step.
#: Any value < 1 routes MetaCurriculumHarness to its constant eval distribution; -1 is also the
#: ContextVar default, so a val rollout and an unstamped rollout take the same fail-safe path.
VALIDATION_STEP_SENTINEL = -1

#: grep this token in a job's own stdout to read back the prompt set the run actually used.
RUNTIME_PROMPT_TOKEN = "RUNTIME_PROMPT_HASH"

#: process cache for the dose telemetry's scheduler: (schedule_json, MetaCurriculumHarness).
_DOSE_HARNESS = None
#: one-shot print dedup for dose-telemetry failures (the wrapper runs once per optimizer step).
_DOSE_WARNED: set = set()


@hydra.main(config_path="config", config_name="hermes_curriculum_grpo", version_base=None)
def main(config):
    auto_set_device(config)
    _preflight(config)  # BEFORE ray.init: no actors, no GPUs, no partial cluster to clean up
    ray_bootstrap.run_grpo(config, TaskRunner)


# =================================================================================================
# DRIVER-SIDE PREFLIGHT
# =================================================================================================


def _preflight(config) -> None:
    """Validate everything curriculum-specific ON THE DRIVER, before Ray actors exist.

    Each of these would otherwise surface once per ROLLOUT, inside a Ray actor, after the GPUs are up:
      * a configured-but-absent `curriculum_start_context_path` (the sidecar is gitignored, so a fresh
        clone hits it);
      * an unreachable first stage, a non-increasing `until_step`, or a typo'd spec name -- all raised by
        `MetaCurriculumHarness.__init__`, which is exercised here;
      * ARTIFACT STALENESS: `provenance.compiler_prompt_hash` re-derived from the tracked meta_harness
        and compared. `spec_id` is BLIND to prompt-text drift, so the guard keys on prompt TEXT;
        `harness.allow_stale_artifact: true` downgrades a mismatch to a warning naming both hashes;
      * RUNTIME PROMPT PROVENANCE: every `harness.*_prompt_path` hashed into one `runtime_prompt_hash`,
        because the artifact hash covers the compiled curriculum prompts ONLY;
      * the registry yaml exists and declares `rollout.agent.default_agent_loop`, so a half-switched
        config fails here rather than at the first rollout;
      * the schedule horizon vs `trainer.total_training_steps`, printed side by side.

    `curriculum.agent_loop` is imported HERE rather than at module scope, so `--help` and a config-only
    `--cfg job` dump do not pull in verl's agent-loop module.
    """
    from curriculum import agent_loop as _cal
    from curriculum import build_artifact as _ba

    hc = config.harness
    print("=" * 96)
    print("[curriculum] PREFLIGHT (driver-side, before Ray actors)")
    print("=" * 96)
    print(f"  cwd                      : {os.getcwd()}")
    print(f"  harness.name             : {hc.get('name', None)!r}")
    print(f"  artifact                 : {hc.curriculum_artifact_path}")
    print(f"  system_prompt            : {hc.system_prompt_path}")
    print(f"  prior-work sidecar       : {hc.get('curriculum_start_context_path', None)!r}")

    # ---- 1. artifact provenance vs the LIVE tracked compiler -------------------------------------
    # This must come first. The schedule names namespaced `rl_*` specs, which only a v3+ artifact
    # contains, so on an older artifact the schedule validation would fail with an "unknown curriculum
    # weight key" error that hides the cause: a stale artifact.
    artifact = _cal.load_artifact(hc.curriculum_artifact_path)
    prov = artifact.get("provenance") or {}
    stamped = prov.get("compiler_prompt_hash")
    mh_dir = hc.get("meta_harness_dir", None) or _ba.default_meta_harness_dir()
    print(f"  meta_harness_dir         : {mh_dir}")
    if not stamped:
        # v1/v2 artifacts predate the provenance block. Refuse unless explicitly allowed: they were
        # built by an older compiler, and training on one would reproduce a train/eval prompt mismatch.
        msg = (
            f"artifact {hc.curriculum_artifact_path} has NO provenance.compiler_prompt_hash "
            f"(keys: {sorted(prov) or 'no provenance block at all'}). v1/v2 are frozen historical "
            f"records built by a compiler that no longer exists; build a current artifact with "
            f"`python3 rl/curriculum/build_artifact.py`."
        )
        if not bool(hc.get("allow_stale_artifact", False)):
            raise ValueError("[curriculum] PREFLIGHT FAIL: " + msg)
        print("[curriculum] " + "!" * 84)
        print(f"[curriculum] !! allow_stale_artifact=true: {msg}")
        print("[curriculum] " + "!" * 84)
    else:
        # The hash depends on the declare_strategy variant as well as the compiler source, so the guard
        # recomputes the variant the artifact records. An artifact that does not record it is refused
        # like one with no hash; the flag is not inferred from `provenance.argv`, which is lossy
        # (build_artifact is also callable programmatically).
        if "declare_strategy" not in prov:
            msg = (
                f"artifact {hc.curriculum_artifact_path} does not record "
                f"provenance.declare_strategy, so the prompt-text guard cannot know which variant to "
                f"re-derive. Rebuild it with `python3 rl/curriculum/build_artifact.py --no-declare`."
            )
            if not bool(hc.get("allow_stale_artifact", False)):
                raise ValueError("[curriculum] PREFLIGHT FAIL: " + msg)
            print(f"[curriculum] !! allow_stale_artifact=true: {msg}")
        declare = bool(prov.get("declare_strategy", True))
        live = _ba.compute_compiler_prompt_hash(mh_dir, declare=declare)
        if live == stamped:
            print(
                f"  compiler_prompt_hash     : {stamped[:16]}... MATCHES the tracked compiler "
                f"(declare_strategy={declare})"
            )
        else:
            detail = (
                f"artifact compiler_prompt_hash MISMATCH -- the model would train on prompts "
                f"OTHER than the ones the tracked compiler now produces.\n"
                f"    artifact ({hc.curriculum_artifact_path}) : {stamped}\n"
                f"    live compiler ({mh_dir}, declare_strategy={declare}) : {live}\n"
                f"    artifact version                         : "
                f"{artifact.get('version', '(unversioned)')}\n"
                f"  Rebuild with `python3 rl/curriculum/build_artifact.py`, or set "
                f"harness.allow_stale_artifact=true to proceed deliberately."
            )
            if not bool(hc.get("allow_stale_artifact", False)):
                raise ValueError("[curriculum] PREFLIGHT FAIL: " + detail)
            print("[curriculum] " + "!" * 84)
            print("[curriculum] !! allow_stale_artifact=true -- PROCEEDING ON A STALE ARTIFACT")
            print(f"[curriculum] !! {detail}")
            print("[curriculum] " + "!" * 84)

    # ---- 2. sidecar + schedule + spec names + prompt paths (raises with a specific message) -------
    # strict_sidecar=True inside preflight(): a CONFIGURED-BUT-ABSENT sidecar raises HERE. The rollout
    # path uses strict=False and degrades to one warning + "(none provided)". Constructing the harness
    # is also what validates the schedule (unreachable first stage, non-increasing until_step) and
    # every referenced spec name against the artifact just verified above.
    summary = _cal.preflight(config, verbose=True)
    harness = summary["harness"]

    # ---- 2b. RUNTIME PROMPT PROVENANCE -----------------------------------------------------------
    _print_runtime_prompt_hash(config)

    # ---- 2c. ACTION-PROTOCOL PARSEABILITY: can the runtime parse what the prompts instruct? -------
    _print_protocol_check(artifact, harness)

    # ---- 3. the agent-loop registry pointer ------------------------------------------------------
    agent_cfg = config.actor_rollout_ref.rollout.agent
    reg_path = agent_cfg.get("agent_loop_config_path", None)
    want_loop = agent_cfg.get("default_agent_loop", None)
    if not reg_path:
        raise ValueError(
            "[curriculum] PREFLIGHT FAIL: actor_rollout_ref.rollout.agent.agent_loop_config_path is "
            "unset. Without it the AgentLoopWorker Ray actors never register "
            "CurriculumDelegationAgentLoop (the driver-side import does not reach them) and every "
            "rollout fails the registry assertion at agent_loop.py:501."
        )
    reg_file = Path(str(reg_path))
    if not reg_file.is_file():
        raise FileNotFoundError(
            f"[curriculum] PREFLIGHT FAIL: agent_loop_config_path={reg_path!r} does not exist "
            f"(cwd={os.getcwd()}). It must be an ABSOLUTE path to the checkout being run -- the "
            f"launcher sets it to ${{STAGED}}/rl/curriculum/registry.yaml."
        )
    reg_entries = OmegaConf.load(str(reg_file))
    reg_names = [str(e.get("name")) for e in reg_entries]
    if want_loop not in reg_names:
        raise ValueError(
            f"[curriculum] PREFLIGHT FAIL: default_agent_loop={want_loop!r} is not declared in "
            f"{reg_path} (declares {reg_names}). A half-switched config (curriculum config + the "
            f"production registry, or the reverse) must not run."
        )
    print(f"  agent registry           : {reg_path}")
    print(
        f"  default_agent_loop       : {want_loop!r} -> "
        f"{[str(e.get('_target_')) for e in reg_entries if str(e.get('name')) == want_loop][0]}"
    )

    # ---- 4. schedule horizon vs the declared step budget -----------------------------------------
    steps = config.trainer.get("total_training_steps", None)
    print(f"  schedule                 : {len(harness.stages)} stage(s), 1-based INCLUSIVE step axis")
    for st in harness.stages:
        tail = "  (open-ended: later steps keep this stage)" if st is harness.stages[-1] else ""
        print(
            f"      steps {st['start_step']}..{st['until_step']}: "
            + ", ".join(f"{n}={st['dist'][n]:.4f}" for n in st["names"])
            + tail
        )
    print(
        "  eval (FIXED measuring stick, step-independent): "
        + ", ".join(f"{n}={harness.eval_dist[n]:.4f}" for n in sorted(harness.eval_dist))
    )
    if steps is not None and int(steps) > int(harness.final_until_step):
        # NOT fatal: the last stage is open-ended by design, so training simply continues on the
        # final mixture. Worth shouting about, because it usually means the schedule was written for
        # a shorter run than the one being launched.
        print(
            f"  NOTE: total_training_steps={steps} exceeds the schedule horizon "
            f"(final until_step={harness.final_until_step}); steps "
            f"{int(harness.final_until_step) + 1}..{steps} run the FINAL stage's mixture."
        )
    print(
        f"  validation               : test_freq={config.trainer.get('test_freq', -1)}, "
        f"val_before_train={config.trainer.get('val_before_train', None)}; val batches are stamped "
        f"curriculum_step={VALIDATION_STEP_SENTINEL} (sentinel), never the training step"
    )
    print(
        f"  recipe                   : adv={config.algorithm.adv_estimator} "
        f"norm_adv_by_std={config.algorithm.norm_adv_by_std_in_grpo} "
        f"agg={config.actor_rollout_ref.actor.loss_agg_mode} "
        f"scale={config.actor_rollout_ref.actor.loss_scale_factor} "
        f"use_kl_loss={config.actor_rollout_ref.actor.use_kl_loss} "
        f"use_kl_in_reward={config.algorithm.use_kl_in_reward} "
        f"filter_metric={config.algorithm.filter_groups.metric} "
        f"bs={config.data.train_batch_size}/mini={config.actor_rollout_ref.actor.ppo_mini_batch_size} "
        f"gen_bs={config.data.get('gen_batch_size', None)} "
        f"resp_len={config.data.max_response_length}"
    )
    print("[curriculum] PREFLIGHT OK")
    print("=" * 96)


def _print_protocol_check(artifact, harness) -> dict:
    """Refuse a schedule whose instructed action format the RL runtime cannot parse.

    The compiled curriculum prompts instruct a TWO-action contract (`TASK:` lines to delegate, a
    line-anchored `### RETURN` to end the episode), but the RL runtime parses every root turn with the
    offline harness's `parse_tasks`, whose own prompts never mention `### RETURN`. So the runtime
    implements only action 1, and with the fixed harness's looser rules. `harness/fixed.py` and
    `rl/harness/engine.py` are shared with the fixed-harness recipes, so they are NOT edited; instead
    `curriculum/protocol.py` does two things on the DRIVER, before any Ray actor exists:

      * FAIL-CLOSED on the one case that silently destroys a run -- a spec whose instructed task
        marker `parse_tasks` cannot read. A compiler edit that renamed the marker (leaving
        `action: "delegate"` intact) would make every rollout delegate nothing, at full cost.
      * PRINT the accepted residual divergences and which of them each scheduled spec can hit, so the
        run's own stdout carries the evidence. See `curriculum/protocol.py` for the measured rates.

    Checks every spec the schedule can draw (all training stages and `eval_weights`), so a spec first
    drawn in a later stage cannot fail a hundred steps into the run.
    """
    from curriculum import protocol as _proto

    names = sorted({n for st in harness.stages for n in st["names"]} | set(harness.eval_dist))
    summary = _proto.assert_specs_parse(artifact, names)  # raises ValueError on an unparseable spec
    residual = _proto.check_specs_protocol(artifact, names)

    print(
        f"  action protocol          : {len(names)} schedulable spec(s) verified parseable by "
        f"harness/fixed.py.parse_tasks (the runtime parser)"
    )
    for n in names:
        rows = summary[n]["turns"]
        shape = " ".join(
            f"{r['turn']}:{r['action'][:3]}"
            + (f"/{r['task_marker']}x{r['parsed']}" if r["action"] == "delegate" else "/RETURN")
            for r in rows
        )
        print(f"      {n:24s} {shape}")
    can_d1 = [n for n in names if residual[n]["can_hit_D1_skeleton_echo"]]
    can_d3 = [n for n in names if residual[n]["can_hit_D3_min_fanout"]]
    print(
        f"  accepted divergences     : D1 skeleton-echo + D2 early-RETURN reachable on "
        f"{len(can_d1)}/{len(names)} spec(s) (any spec with a delegating turn); measured base rate "
        f"0/124,992 real root turns. D3 min-fanout reachable on {len(can_d3)}/{len(names)} "
        f"(artifact builds every spec with fanout=(1,3), so the minimum is 1)."
    )
    if can_d3:
        raise ValueError(
            "[curriculum] PREFLIGHT FAIL: spec(s) "
            + ", ".join(f"{n} (min fanout {residual[n]['instructed_min_fanout']})" for n in can_d3)
            + " instruct a MINIMUM fanout above 1, which the RL runtime does not enforce -- the "
            "compiled turn carries only max_tasks (rl/harness/plan.py:29). A SPIRAL-style (3,3) "
            "spec would accept one task. Rebuild the artifact with fanout=(1,3) or add enforcement "
            "before scheduling it."
        )
    return {"summary": summary, "residual": residual, "names": names}


def _print_runtime_prompt_hash(config) -> str:
    """Hash EVERY prompt file this run will read and print one grep-able line.

    `provenance.compiler_prompt_hash` identifies the COMPILED curriculum prompts. It does NOT identify
    the subagent solve/report templates (which the curriculum configs point at the shared canonical
    files on purpose, and which `TurnEngine` formats every subagent turn from), nor
    `harness.system_prompt_path` (read from a sibling .txt; equal to `artifact["system_prompt"]` today
    but not enforced), nor the three root templates (read by the base `__init__` and then discarded
    here, so inert under the curriculum but load-bearing under `fixed`). Editing any of them changes
    what the model is trained on while leaving the artifact, its hash and every config leaf identical.

    So this prints the combined hash plus per-file sha256s, and FAILS LOUDLY on the driver if any
    declared prompt file is unreadable. Grep with `grep RUNTIME_PROMPT_HASH <job>.out`. Returns the
    hash so a caller can record it alongside the run.
    """
    import prompt_provenance as pp

    # resolve=True on purpose: hashing an unresolved `${...}` path string would produce a different
    # (and useless) answer. Raising is correct -- TaskRunner.run does the same conversion moments later.
    doc = OmegaConf.to_container(config, resolve=True)
    files = pp.runtime_prompt_files(doc)
    if not files:
        raise ValueError(
            "[curriculum] PREFLIGHT FAIL: the harness config declares NO harness.*_prompt_path keys, "
            "so no prompt provenance can be established. DelegationAgentLoop.__init__ reads six of "
            "them by attribute; a config without them cannot run."
        )
    unreadable = [(k, p) for k, p, sha in files if sha is None]
    if unreadable:
        # Deliberately FATAL, and deliberately here. `curriculum.agent_loop.preflight()` already
        # is_file()-checks the six BASE-required keys, but this covers ANY harness.*_prompt_path
        # (including a future one) and also catches unreadable-but-present files.
        raise FileNotFoundError(
            "[curriculum] PREFLIGHT FAIL: prompt file(s) declared in the harness config cannot be "
            f"read from cwd={os.getcwd()}: "
            + ", ".join(f"{k}={p!r}" for k, p in unreadable)
            + ". Every rollout reads these, so this must fail once on the driver, not once per "
            "rollout inside a Ray actor."
        )
    combined = pp.runtime_prompt_hash(doc, files)  # reuse the digests already computed above
    print(
        f"  runtime prompts          : {len(files)} file(s), combined hash "
        f"{combined[:16]}... (sha256 over {{config key: sha256(file bytes)}})"
    )
    for key, path, sha in files:
        print(f"      {key:30s} {sha[:16]}  {path}")
    print(
        "  artifact vs runtime      : compiler_prompt_hash covers the COMPILED curriculum prompts "
        "only; the subagent templates above are OUTSIDE it"
    )
    # One grep-able line, so the running job's own stdout carries the evidence. Keep it single-line
    # and machine-parseable: token, hash, then key=sha pairs.
    print(f"[curriculum] {RUNTIME_PROMPT_TOKEN} {combined} " + " ".join(f"{k}={sha}" for k, _p, sha in files))
    return combined


# =================================================================================================
# stamp the per-row curriculum_step column (train), or the validation sentinel
# =================================================================================================


def _install_curriculum_step_patch():
    """Wrap `RayPPOTrainer._get_gen_batch` to stamp a per-row `curriculum_step` non_tensor column.

    `_get_gen_batch` is inherited unchanged by RayDAPOTrainer and is the SOLE gen-batch builder for BOTH
    the training and validation paths. It pops every non-reward-model non_tensor key into the returned
    gen_batch, so a column added AFTER the original returns survives repeat/chunk and reaches the
    rollout's kwargs -- verl assembles agent-loop kwargs from `non_tensor_batch`.

    ⚠️ VALIDATION MUST NOT BE STAMPED WITH THE TRAINING STEP. Because the SAME method serves both paths,
    stamping `global_steps` unconditionally makes the eval mixture change at every stage boundary, i.e.
    the measuring stick moves with the treatment.

    HOW TRAIN AND VAL ARE DISTINGUISHED. `_validate` sets `meta_info["validate"] = True` on the object
    THIS wrapper just returned, one statement later, so the flag cannot be read from the batch here. We
    key on the CALLER instead -- `frame.f_back.f_code.co_name == "fit"` -- which is unambiguous because
    the only call sites are `_validate` and the two `fit` implementations. Belt-and-braces, an
    already-set `meta_info["validate"]` also counts as validation. Anything not positively identified as
    TRAINING gets the sentinel: routing a training batch to the eval mixture is a visible curriculum
    bug, whereas routing an unknown batch to the training step is the silent, corrupting direction.

    `self.global_steps` is live at call time; read defensively so the patch can never raise.
    """
    import inspect

    import numpy as np
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer

    if getattr(RayPPOTrainer._get_gen_batch, "_curriculum_wrapped", False):
        return  # idempotent (Ray may re-import the actor module)

    _orig_get_gen_batch = RayPPOTrainer._get_gen_batch

    def _get_gen_batch_with_curriculum(self, batch):
        gen_batch = _orig_get_gen_batch(self, batch)
        # 1) caller-name probe: the only call sites are _validate / fit (see docstring).
        caller = ""
        frame = inspect.currentframe()
        try:
            if frame is not None and frame.f_back is not None:
                caller = frame.f_back.f_code.co_name
        finally:
            del frame  # break the reference cycle promptly
        # 2) belt-and-braces: a batch already flagged as validation.
        already_flagged = bool(getattr(batch, "meta_info", None) and batch.meta_info.get("validate", False)) or bool(
            getattr(gen_batch, "meta_info", None) and gen_batch.meta_info.get("validate", False)
        )
        is_train = (caller == "fit") and not already_flagged
        step = int(getattr(self, "global_steps", 0) or 0) if is_train else VALIDATION_STEP_SENTINEL
        n = len(gen_batch)
        gen_batch.non_tensor_batch["curriculum_step"] = np.array([step] * n, dtype=object)
        # explicit per-row validation flag; the agent loop accepts it as an independent signal.
        gen_batch.non_tensor_batch["curriculum_is_validation"] = np.array([not is_train] * n, dtype=object)
        if not is_train:
            print(
                f"[curriculum] gen_batch from {caller or '<unknown>'}(): stamped VALIDATION "
                f"sentinel curriculum_step={VALIDATION_STEP_SENTINEL} on {n} rows "
                f"(fixed eval mixture; NOT global_steps={getattr(self, 'global_steps', '?')})"
            )
        return gen_batch

    _get_gen_batch_with_curriculum._curriculum_wrapped = True
    RayPPOTrainer._get_gen_batch = _get_gen_batch_with_curriculum
    print(
        "[curriculum] installed _get_gen_batch monkeypatch (per-row curriculum_step column; "
        f"validation stamped with sentinel {VALIDATION_STEP_SENTINEL})"
    )


# =================================================================================================
# stamp the per-rollout ORDINAL so within-group steering can actually vary
# =================================================================================================


def _install_rollout_ordinal_patch():
    """Stamp `curriculum_rollout_ordinal` on the POST-REPEAT generation batch.

    ⛔ WITHOUT THIS, `steering_mode=rollout` IS AN EXACT SYNONYM FOR `group`. `_ROLLOUT_ORDINAL` has a
    default of -1, and `_resolve_rollout_ordinal()`'s documented fallback for -1 is a group-coherent
    draw -- so the steering hash key becomes identical for all n rollouts of a problem and the mode
    fails SILENTLY, with nothing asserting it did anything. The symptom is arithmetic: with
    group-coherent steering `steering_applied/mean` can only be a multiple of 1/n_groups, never of
    1/n_rollouts.

    WHERE. DAPO repeats the gen batch with `interleave=True` and only THEN calls `generate_sequences`,
    so at rollout time row i of the repeated batch is rollout `i % n` of group `i // n` -- exactly the
    ordinal. (verl's own `uid` assignment happens after generation, too late to use.) We wrap the async
    rollout manager's `generate_sequences`, which receives that post-repeat batch, rather than editing
    vendored verl.
    """
    import numpy as np

    def _stamp(batch, n: int):
        try:
            size = len(batch)
        except Exception:
            return batch
        if not n or n < 2 or not size:
            return batch
        if size % n:
            # Not a clean multiple -> we cannot infer the grouping, so refuse to guess. Steering
            # degrades to group-coherent (the documented fallback) instead of being silently WRONG.
            print(
                f"[curriculum] ⚠️ rollout-ordinal stamp SKIPPED: batch size {size} is not a "
                f"multiple of rollout.n={n}; within-group steering stays group-coherent"
            )
            return batch
        batch.non_tensor_batch["curriculum_rollout_ordinal"] = np.array([i % n for i in range(size)], dtype=object)
        return batch

    def wrap(mgr, n: int):
        gen = getattr(mgr, "generate_sequences", None)
        if gen is None or getattr(gen, "_ordinal_wrapped", False):
            return

        def generate_sequences_with_ordinal(batch, *a, **kw):
            return gen(_stamp(batch, n), *a, **kw)

        generate_sequences_with_ordinal._ordinal_wrapped = True
        mgr.generate_sequences = generate_sequences_with_ordinal
        print(f"[curriculum] installed rollout-ordinal stamp on generate_sequences (n={n})")

    return wrap


# =================================================================================================
# surface the realised curriculum mix as scalar metrics
# =================================================================================================


def _install_metrics_patch():
    """Make the per-rollout curriculum fields appear as scalar wandb/console metrics.

    verl's `compute_data_metrics` reduces only a couple of hardcoded non_tensor keys. The curriculum
    agent loop puts `curriculum_level`, `curriculum_stage`, `curriculum_n_steps`,
    `curriculum_prior_work_injected` and friends into `AgentLoopOutput.extra_fields`, which the
    agent-loop postprocess DOES copy into `batch.non_tensor_batch` as dtype=object arrays -- but nothing
    reduces them, so they never reach the logger. This wrapper adds the reduction.

    `compute_data_metrics` is imported by name into each trainer module, and every fit() call site uses
    its own module-local binding. Patching only `metric_utils` or `verl.trainer.ppo.ray_trainer` is a
    silent no-op, because the DAPO trainer's fit() calls `dapo_ray_trainer`'s binding; hence
    `import_dapo_trainer()` runs first, and the rebind covers every loaded module whose
    `compute_data_metrics` still points at the unwrapped original. Per-process (this actor only).
    """
    import sys as _sys

    import numpy as np
    import verl.trainer.ppo.metric_utils as _mu

    _orig_compute_data_metrics = _mu.compute_data_metrics
    if getattr(_orig_compute_data_metrics, "_curriculum_wrapped", False):
        return  # already installed (idempotent across Ray actor module re-imports)

    # the curriculum extra_fields to surface. All are written as floats by the agent loop
    # (curriculum.agent_loop.CurriculumDelegationAgentLoop.run), including the bools.
    _CURRIC_KEYS = (
        "curriculum_level",
        "curriculum_n_steps",
        "curriculum_stage",
        "curriculum_has_digest",
        "curriculum_prior_work_injected",
        "curriculum_used_eval_dist",
        # inherited from the production agent loop; cheap to surface alongside, and the truncation
        # keys are what make the reward-alignment gate observable.
        "answer_dropped",
        "response_truncated",
        "prompt_truncated",
        "reward_pretrunc",
        "n_root_assistant_tokens",
        "n_subagents",
        "parse_failed",
        # behavioural / shaping telemetry -- emitted by EVERY arm (zero-valued on the baseline), so
        # the collapse metrics are readable on all arms with one code path.
        "reward_binary",
        # Digest false-reliance (digestion training, see rl/digestion/). Numeric on every row, so the rate on
        # wrong-digest rows reads as mean(hit_digest_wrong) / mean(digest_wrong_row). All four are 0.0
        # on every arm that serves no perturbed digests.
        "digest_wrong_row",
        "hit_digest_wrong",
        "digest_false_reliance_delta",
        "digest_probe_error",
        "shaping_delta",
        "shaping_consistency",
        "shaping_gate_passed",
        "shaping_redundant_calls",
        "shaping_all_identical",
        "shaping_label_present",
        "shaping_label_on_menu",
        "shaping_first_turn_fanout",
        "shaping_max_jaccard",
        "shaping_distinct_tasks",
        "shaping_n_tasks",
        "steering_applied",
        "steering_complied",
        "steering_turn_rate",
        # per-ID declared-strategy shares: the search/verify BALANCE, which label-present cannot show
        "decl_is_identical",
        "decl_is_verify",
        "decl_search_decompose_parallel",
        "decl_search_independent_diverse",
        "decl_search_independent_identical",
        "decl_search_alternative_approach",
        "decl_verify_answer_targeted",
        "decl_verify_supporting_steps",
        "decl_verify_resolve_disagreement",
        "decl_search_counterexample",
    )

    def _compute_data_metrics_with_curriculum(batch, use_critic=True):
        metrics = _orig_compute_data_metrics(batch=batch, use_critic=use_critic)
        ntb = getattr(batch, "non_tensor_batch", {}) or {}
        for key in _CURRIC_KEYS:
            if key not in ntb:
                continue
            try:
                arr = np.asarray(ntb[key], dtype=float)  # extra_fields are dtype=object -> cast
                arr = arr[np.isfinite(arr)]  # drop NaN/None sentinels
                if arr.size == 0:
                    continue
                metrics[f"{key}/mean"] = float(arr.mean())
                metrics[f"{key}/min"] = float(arr.min())
                metrics[f"{key}/max"] = float(arr.max())
            except (TypeError, ValueError):
                continue  # never let a logging convenience break training
        # Realised per-spec dose. Computed on the post-filter batch (DAPO already dropped
        # zero-variance groups), so this is the trained mixture, not the requested one;
        # `_install_dose_patch` logs both so the gap can be measured.
        specs = ntb.get("curriculum_spec")
        if specs is not None:
            try:
                names, counts = np.unique(np.asarray(specs, dtype=object).astype(str), return_counts=True)
                total = float(counts.sum())
                for name, count in zip(names, counts):
                    if name:
                        metrics[f"curriculum_spec_frac/{name}"] = float(count) / total
            except (TypeError, ValueError):
                pass
        return metrics

    _compute_data_metrics_with_curriculum._curriculum_wrapped = True
    # rebind on metric_utils itself (source of truth) AND every module that imported it by name.
    _mu.compute_data_metrics = _compute_data_metrics_with_curriculum
    _patched = ["verl.trainer.ppo.metric_utils"]
    for _modname, _mod in list(_sys.modules.items()):
        if _mod is None or _mod is _mu:
            continue
        if getattr(_mod, "compute_data_metrics", None) is _orig_compute_data_metrics:
            _mod.compute_data_metrics = _compute_data_metrics_with_curriculum
            _patched.append(_modname)
    print(
        f"[curriculum] installed compute_data_metrics monkeypatch on {_patched} "
        "(curriculum_level/mean, curriculum_spec_frac/* etc. -> wandb)"
    )


def _dose_harness(config):
    """Build (and process-cache) the SAME MetaCurriculumHarness object the rollouts select with.

    The requested-dose numbers must come from the SCHEDULER, not from a second interpretation of the
    YAML. `curriculum.agent_loop._harness_kwargs_from_config` is the one constructor the ROLLOUT path
    uses, so calling it here means the driver reads the same expanded distribution -- level shorthand
    included -- that `select()` draws from.

    Cached on the resolved schedule, not on the config object: the trainer holds one config for the
    whole run, and constructing the harness parses the artifact. `quiet=True` so this never re-prints
    the schedule banner the rollout path already logs.
    Returns None if the config is not a curriculum config (then dose telemetry is simply absent).
    """
    global _DOSE_HARNESS
    try:
        hc = config.harness
        if str(hc.get("name", "")) != "meta_curriculum":
            return None
        sched = OmegaConf.to_container(hc.curriculum, resolve=True)
        key = json.dumps(sched, sort_keys=True, default=str)
        if _DOSE_HARNESS is not None and _DOSE_HARNESS[0] == key:
            return _DOSE_HARNESS[1]
        from curriculum.agent_loop import _harness_kwargs_from_config
        from curriculum.meta_curriculum import MetaCurriculumHarness

        harness = MetaCurriculumHarness(**_harness_kwargs_from_config(hc, strict_sidecar=False), quiet=True)
        _DOSE_HARNESS = (key, harness)
        return harness
    except Exception as exc:  # telemetry must never break training
        # Deduped: this runs once per OPTIMIZER STEP, so an unguarded print would emit one line per
        # step for the rest of the run. The wandb scalar `telemetry_ok=0` is the durable signal; this
        # print only has to name the cause once.
        from curriculum.meta_curriculum import DOSE_METRIC_PREFIX as _p

        if "build" not in _DOSE_WARNED:
            _DOSE_WARNED.add("build")
            print(
                f"[curriculum] dose telemetry DISABLED: could not build the scheduler ({exc!r}). "
                f"{_p}/telemetry_ok will be 0 for the rest of this run."
            )
        return None


def _install_dose_patch():
    """Log the requested vs optimized per-spec dose each step.

    The sampler is asked for a mixture, but DAPO drops zero-variance UIDs after generation and trims to
    the first `train_batch_size` groups. Retention can differ by harness, so the requested share of a
    level need not be the optimized share, and the metrics patch above sees only the post-filter side.

    The requested side comes from `MetaCurriculumHarness.dose_metrics()`, not the YAML: re-parsing
    `harness.curriculum.stages` misreads the level shorthand, which the harness has already expanded
    per-spec, and puts the two sides in different key spaces.

    Wraps `RayDAPOTrainer.compute_kl_related_metrics`, which has two mutually exclusive call sites: the
    pre-filter batch when `use_kl_in_reward=true`, and the final post-filter, post-trim batch when it is
    false. The shipped recipe sets it false, so the wrapper sees exactly the rollouts that receive
    gradient. Under `curriculum_dose/`:
      requested_<spec> / optimized_<spec>   the schedule's weight for this step vs the realised share
      l<N>_requested / l<N>_optimized       the same aggregated per level
      max_abs_dose_gap                      max |requested - optimized|; the validity gate
      telemetry_ok                          1 iff that gate is interpretable (both sides non-empty, no
                                            realised spec outside the requested key space)
    A persistently large gap at telemetry_ok == 1 means an ordering-only causal claim is not licensed.
    telemetry_ok == 0 means the gap must not be read at all.

    Per-spec generated counts and retention are not logged: they live inside DAPO's filter loop and are
    not observable here.
    """
    # ⚠️ compute_kl_related_metrics is defined on RayDAPOTrainer, NOT on the RayPPOTrainer base, so
    # patching the base class would be a SILENT NO-OP. dapo_ray_trainer is already in sys.modules --
    # TaskRunner.run imports it before calling us.
    import dapo_ray_trainer as _dapo
    import numpy as np

    from curriculum.meta_curriculum import DOSE_METRIC_PREFIX

    _T = _dapo.RayDAPOTrainer

    if getattr(_T.compute_kl_related_metrics, "_dose_wrapped", False):
        return
    _orig_kl = _T.compute_kl_related_metrics

    def _compute_kl_related_metrics_with_dose(self, batch, metrics, timing_raw):
        out = _orig_kl(self, batch, metrics, timing_raw)
        try:
            specs = (getattr(batch, "non_tensor_batch", {}) or {}).get("curriculum_spec")
            if specs is None:
                return out
            harness = _dose_harness(self.config)
            if harness is None:
                # A curriculum run whose scheduler could not be rebuilt: publish the health scalar so
                # the absence is VISIBLE in wandb rather than looking like "no curriculum".
                metrics[f"{DOSE_METRIC_PREFIX}/telemetry_ok"] = 0.0
                return out
            # This wrapper only runs inside fit(), so the batch is a training batch and the step is the
            # live optimizer step, the value `_install_curriculum_step_patch` stamps on the gen batch.
            # Validation never reaches here (compute_kl_related_metrics is not called from _validate).
            metrics.update(
                harness.dose_metrics(
                    np.asarray(specs, dtype=object).tolist(),
                    int(getattr(self, "global_steps", 0) or 0),
                    is_validation=False,
                )
            )
        except Exception as exc:
            # Telemetry must never break training, nor vanish silently. The scalar is set every step
            # (so a wandb plot shows which steps were unhealthy); only the print is deduped, since this
            # runs once per optimizer step.
            try:
                metrics[f"{DOSE_METRIC_PREFIX}/telemetry_ok"] = 0.0
                if repr(exc) not in _DOSE_WARNED:
                    _DOSE_WARNED.add(repr(exc))
                    print(
                        f"[curriculum] dose telemetry failed ({exc!r}); "
                        f"{DOSE_METRIC_PREFIX}/telemetry_ok=0 on affected steps"
                    )
            except Exception:
                pass
        return out

    _compute_kl_related_metrics_with_dose._dose_wrapped = True
    _T.compute_kl_related_metrics = _compute_kl_related_metrics_with_dose
    print(
        f"[curriculum] installed dose monkeypatch ({DOSE_METRIC_PREFIX}/"
        "{requested,optimized}_* + l<N>_requested/l<N>_optimized/max_abs_dose_gap/telemetry_ok "
        "-> wandb; requested side comes from MetaCurriculumHarness.dose_metrics, NOT from the yaml)"
    )


@ray.remote(num_cpus=1)
class TaskRunner:
    def run(self, config):
        # register the agent loop AND the curriculum harness inside the Ray actor process too
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import curriculum  # noqa: F401,F811  (registers "meta_curriculum")
        import delegation_agent_loop  # noqa: F401,F811

        # ORDER: `dapo_ray_trainer` must be in sys.modules BEFORE the patches below, because the
        # metrics and dose patches rebind that module's OWN by-name bindings.
        ray_bootstrap.import_dapo_trainer()

        # Every patch here mutates an object living in THIS actor process only.
        _install_curriculum_step_patch()
        _install_metrics_patch()
        _install_dose_patch()
        # PRE-FILTER reward + behavior telemetry. compute_data_metrics runs on the POST-filter batch,
        # and DAPO drops every unanimous group, so critic/score/* is conditioned on within-group
        # disagreement and is NOT the policy's accuracy. A shaping term also changes WHICH groups
        # survive, so arms can only be compared pre-filter.
        # ORDER: the publish patch MUST come after _install_metrics_patch() (it asserts this) so the
        # curriculum keys are computed by the inner wrapper.
        from curriculum.prefilter_metrics import install_prefilter_metrics_patch, install_prefilter_publish_patch

        install_prefilter_metrics_patch()
        install_prefilter_publish_patch()
        # STRATIFIED BASELINE, required by any arm with within-group steering (`steering_mode=rollout`
        # or `balanced`). A different steer per rollout makes the group a MIXTURE over conditionings, so
        # GRPO's group mean adds a per-stratum offset (mean_k - mean_global) to every rollout in that
        # stratum (Stratified GRPO, arXiv:2510.06214 Prop. 1) -- measured monotone in steer difficulty,
        # so uncorrected the arm partly learns "pick the easiest steer". Installed only when the knob is
        # on: for every other arm the stratum column is constant and the patch is an exact numerical
        # no-op, but not installing it keeps the controls on an untouched code path.
        _strat_alpha = float(config.get("harness", {}).get("stratified_alpha", 0.0) or 0.0)
        if _strat_alpha > 0.0:
            from curriculum.stratified_advantage import install_stratified_advantage_patch

            if config.algorithm.get("norm_adv_by_std_in_grpo", True):
                raise RuntimeError(
                    "stratified_alpha>0 requires algorithm.norm_adv_by_std_in_grpo=false: "
                    "dividing by std_k reinstates the per-stratum difficulty bias it corrects"
                )
            install_stratified_advantage_patch(alpha=_strat_alpha)

        # Reward: our AgentLoop already sets rm_scores per rollout (final-answer correctness); the
        # naive manager short-circuits and returns those pre-set rm_scores.
        trainer = ray_bootstrap.build_dapo_trainer(config)
        trainer.init_workers()
        # THE ROLLOUT-ORDINAL STAMP, installed HERE because `async_rollout_manager` does not exist
        # until init_workers() has run. Without it `steering_mode=rollout` is an exact synonym for
        # `group`: every rollout of a problem draws the same steer.
        _mgr = getattr(trainer, "async_rollout_manager", None)
        _n = int(config.actor_rollout_ref.rollout.n)
        _steering_mode = str(config.get("harness", {}).get("steering_mode", "") or "")
        # "balanced" needs the ordinal just as much as "rollout": it IS the slot index in the deal.
        if _steering_mode in ("rollout", "balanced"):
            # The balanced deal is built from `harness.rollout_n`; if that disagrees with the real
            # rollout.n the group composition is silently wrong -- i.e. a different treatment than
            # the one being reported. Refuse rather than deal the wrong number of slots.
            _hn = int(config.get("harness", {}).get("rollout_n", 0) or 0)
            if _steering_mode == "balanced" and _hn != _n:
                raise RuntimeError(
                    f"harness.rollout_n={_hn} != actor_rollout_ref.rollout.n={_n}; "
                    "steering_mode='balanced' deals harness.rollout_n slots per group, so a mismatch "
                    "silently changes the group composition and therefore the treatment"
                )
            if _mgr is None:
                raise RuntimeError(
                    "harness.steering_mode=rollout requires the async rollout manager to stamp the "
                    "per-rollout ordinal, but trainer.async_rollout_manager is None. Without it the "
                    "mode silently degrades to group-coherent steering and the arm tests NOTHING."
                )
            _install_rollout_ordinal_patch()(_mgr, _n)
        trainer.fit()


if __name__ == "__main__":
    main()
