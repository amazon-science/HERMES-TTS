"""Ray bring-up and DAPO trainer construction, shared by the rl/ GRPO entrypoints.

`main_curriculum.py` and `main_inline_grpo.py` need the same Ray bring-up and the same trainer
construction, and none of it depends on which config or agent loop is in play.

`build_dapo_trainer` deliberately stops short of `init_workers()`: each entrypoint appends its own
post-init work (the curriculum stamps a per-rollout ordinal on the rollout manager, which does not
exist until the workers are up), so the tail stays in the entrypoint where it is visible.

WHAT MUST STAY IN THE ENTRYPOINTS. The function-local registration imports inside each
`TaskRunner.run` -- `import delegation_agent_loop` / `import curriculum` / `import inline_reward_manager`
-- run in the Ray ACTOR process, where the module-level import never executed. Moving them here would
change which agent loop or reward manager the actor resolves, so they stay put.
"""

from __future__ import annotations

import os
import socket
import sys
from pathlib import Path

import ray
from omegaconf import OmegaConf

from repo_paths import DAPO_RECIPE_DIR, RL_DIR, VENDORED_VERL, differing_verl_sources

#: Rollout-behaviour flags forwarded from the DRIVER env into the workers' env. Ray propagates only
#: what is listed in runtime_env, so a plain `export` in the launcher would never reach the
#: AgentLoopWorker actors that read them.
#:
#: HARNESS_ROOT is deliberately NOT here. `run_grpo` resolves the config on the driver, so nothing
#: the actor receives still contains an `${oc.env:...}` interpolation to resolve -- which is the
#: property `tests/check_rl_config.py` asserts. Forwarding the variable would make the workers agree
#: by luck instead.
FORWARDED_ENV_FLAGS = ("STICKY_ROLLOUT_AFFINITY",)


def assert_vendored_verl_present() -> None:
    """Fail loudly if `third_party/verl` is not at the expected path.

    Worth its own check because BOTH ways we reach vendored verl fail QUIETLY. A stale
    `hydra.searchpath` only warns and then composes the base recipe from the `pkg://` fallback --
    i.e. from whatever checkout the editable install's `.pth` names, not this one. And a stale recipe
    path surfaces as `ModuleNotFoundError: dapo_ray_trainer` inside a Ray actor, after the allocation
    is already up. One driver-side check turns both into a startup error.
    """
    if not DAPO_RECIPE_DIR.is_dir():
        raise RuntimeError(
            f"vendored verl not found: {DAPO_RECIPE_DIR} is missing. Every arm composes its base recipe "
            f"from {VENDORED_VERL} and imports the DAPO trainer from that recipe dir; a wrong path here "
            f"degrades to a Hydra warning plus a mid-run ModuleNotFoundError instead of failing now."
        )


def assert_live_verl_is_vendored() -> None:
    """Fail if the verl that `import verl` actually resolves to is not the code under `third_party/verl`.

    `assert_vendored_verl_present` only proves the directory exists. Which checkout gets imported is
    decided by the editable install's `.pth`, and one left over from another clone wins silently.

    The comparison is on `.py` content, not the path: every patch in `OUR_PATCHES.md` is to a `.py` file.
    A venv shared between a checkout and its worktrees (the normal state when a worktree's `.venv_verl` is
    a symlink) resolves `verl` to the sibling tree while running identical code, which is allowed.
    Executing verl sources that differ from the vendored, patched ones is refused, because the run would
    then not be the released code.
    """
    if os.environ.get("ALLOW_FOREIGN_VERL"):
        print("[verl] ALLOW_FOREIGN_VERL set -- not checking which tree `import verl` resolves to.")
        return

    import verl

    pkg_file = getattr(verl, "__file__", None)
    if pkg_file is None:
        raise RuntimeError(
            "`import verl` produced a namespace package with no __file__, so which tree is live cannot be "
            "determined. Install verl editable from this checkout, or set ALLOW_FOREIGN_VERL=1 to skip:\n"
            f"  uv pip install --python src/.venv_verl/bin/python --no-deps -e {VENDORED_VERL}"
        )
    live = Path(pkg_file).resolve().parent
    vendored = (VENDORED_VERL / "verl").resolve()
    if live == vendored:
        return
    differing = differing_verl_sources(live, vendored)
    if differing:
        raise RuntimeError(
            f"`import verl` resolves to {live}, not the vendored {vendored}, and their .py sources DIFFER "
            f"(e.g. {', '.join(differing)}), so the patches in {VENDORED_VERL}/OUR_PATCHES.md are not the "
            f"code that would run. Re-install editable verl from this checkout:\n"
            f"  uv pip install --python src/.venv_verl/bin/python --no-deps -e {VENDORED_VERL}\n"
            f"Set ALLOW_FOREIGN_VERL=1 to proceed anyway, knowing the run is not the released code."
        )
    print(
        f"[verl] imported from {live}, not {vendored}, but every .py under verl/ and recipe/ is the\n"
        f"       same program (comments and formatting may differ; code does not)."
    )


def run_grpo(config, task_runner_cls) -> None:
    """ray.init (if needed) with our runtime_env, run `task_runner_cls.run(config)`, then shut down."""
    from verl.trainer.constants_ppo import get_ppo_ray_runtime_env

    assert_vendored_verl_present()  # before any actor exists, not after 32 GPUs are allocated
    assert_live_verl_is_vendored()  # ... and that the verl being imported IS that one
    if not ray.is_initialized():
        default_runtime_env = get_ppo_ray_runtime_env()
        ray_init_kwargs = config.ray_kwargs.get("ray_init", {})
        runtime_env_kwargs = ray_init_kwargs.get("runtime_env", {})
        runtime_env = OmegaConf.merge(default_runtime_env, runtime_env_kwargs)
        # rl/ on the workers' PYTHONPATH so they can import the agent loop, the reward manager, and the
        # `curriculum` package (which lives at rl/curriculum/ and is therefore importable as top-level).
        env_vars = dict(runtime_env.get("env_vars", {}))
        inherited = env_vars.get("PYTHONPATH", os.environ.get("PYTHONPATH", ""))
        env_vars["PYTHONPATH"] = str(RL_DIR) + os.pathsep + inherited
        # Values are str()-ed because Ray validates env_vars as Dict[str, str] and rejects ints.
        # Truthiness, not `is not None`: launchers export these unconditionally with an empty default,
        # so only forward a flag that actually carries a value. Passing them as Hydra overrides
        # instead is fragile -- the runner expands them inside a double-quoted `bash -lc`, which eats
        # the quotes.
        for flag in FORWARDED_ENV_FLAGS:
            if os.environ.get(flag):
                env_vars[flag] = str(os.environ[flag])
        runtime_env = OmegaConf.create({**runtime_env, "env_vars": env_vars})
        ray_init_kwargs = OmegaConf.create({**ray_init_kwargs, "runtime_env": runtime_env})
        init_kwargs = OmegaConf.to_container(ray_init_kwargs)
        # Ray builds AF_UNIX sockets under its temp dir (107-byte cap); use a SHORT node-local dir.
        ray_tmp = os.environ.get("RAY_TMPDIR")
        if ray_tmp:
            init_kwargs["_temp_dir"] = ray_tmp
        # Multi-node: join the Ray cluster the launcher started (head+workers via srun). Single-node:
        # RAY_ADDRESS unset -> ray.init starts a local cluster. Don't pass _temp_dir when joining an
        # existing cluster (the head already owns the temp dir).
        ray_addr = os.environ.get("RAY_ADDRESS")
        if ray_addr:
            init_kwargs["address"] = ray_addr
            init_kwargs.pop("_temp_dir", None)
        ray.init(**init_kwargs)

    # Resolve on the driver, before the config is pickled to the actor. Only this process runs under
    # @hydra.main, so only it can resolve env- or hydra-derived values such as `${oc.env:HARNESS_ROOT}`;
    # on a multi-node run the actor's workers come from `ray start` and need not share this environment.
    OmegaConf.resolve(config)

    runner = task_runner_cls.remote()
    try:
        ray.get(runner.run.remote(config))
    finally:
        if ray.is_initialized():
            ray.shutdown()


def import_dapo_trainer():
    """Put verl's DAPO recipe dir on sys.path and return `RayDAPOTrainer`. Idempotent.

    RayDAPOTrainer gives us the dynamic-sampling (filter_groups) fit() loop. `build_dapo_trainer` calls
    this itself; call it directly only when you need `dapo_ray_trainer` in `sys.modules` EARLIER than
    that, which the curriculum does because its patches rebind that module's own globals.
    """
    dapo_dir = str(DAPO_RECIPE_DIR)
    if dapo_dir not in sys.path:
        sys.path.insert(0, dapo_dir)
    from dapo_ray_trainer import RayDAPOTrainer

    return RayDAPOTrainer


def build_dapo_trainer(config, *, train_num_examine: int = 0, reward_kwargs: dict | None = None):
    """Build the DAPO trainer for `config`. Does NOT call `init_workers()` -- the caller does.

    GRPO means no critic. A RefPolicy worker is created only when the KL term is actually enabled,
    which is why the KL knobs can stay a single launcher flag.

    `num_examine` is verl's "print this many graded samples per step" knob. The val manager always gets
    1; `train_num_examine` is 1 only on the inline arm, where a printed sample is how a silent all-zero
    reward regime (e.g. a prompt-format regression) gets caught by eye in the log rather than 40 hours
    later. The harness arms leave it 0 because their AgentLoop already sets rm_scores per rollout.
    """
    from pprint import pprint

    import verl.single_controller.ray as _vray
    from verl.trainer.ppo.ray_trainer import ResourcePoolManager, Role
    from verl.trainer.ppo.reward import load_reward_manager
    from verl.utils import hf_processor, hf_tokenizer
    from verl.utils.fs import copy_to_local
    from verl.workers.fsdp_workers import AsyncActorRolloutRefWorker

    print(f"TaskRunner host={socket.gethostname()} pid={os.getpid()}")
    pprint(OmegaConf.to_container(config, resolve=True))
    OmegaConf.resolve(config)

    local_path = copy_to_local(config.actor_rollout_ref.model.path)
    trust_remote_code = config.data.get("trust_remote_code", False)
    tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
    processor = hf_processor(local_path, trust_remote_code=trust_remote_code, use_fast=True)

    role_worker_mapping = {Role.ActorRollout: ray.remote(AsyncActorRolloutRefWorker)}
    global_pool_id = "global_pool"
    resource_pool_spec = {global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes}
    mapping = {Role.ActorRollout: global_pool_id}
    if config.actor_rollout_ref.actor.use_kl_loss or config.algorithm.use_kl_in_reward:
        role_worker_mapping[Role.RefPolicy] = ray.remote(AsyncActorRolloutRefWorker)
        mapping[Role.RefPolicy] = global_pool_id

    rk = reward_kwargs or {}
    reward_fn = load_reward_manager(config, tokenizer, train_num_examine, **rk)
    val_reward_fn = load_reward_manager(config, tokenizer, 1, **rk)

    return import_dapo_trainer()(
        config=config,
        tokenizer=tokenizer,
        processor=processor,
        role_worker_mapping=role_worker_mapping,
        resource_pool_manager=ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping),
        ray_worker_group_cls=_vray.RayWorkerGroup,
        reward_fn=reward_fn,
        val_reward_fn=val_reward_fn,
    )
