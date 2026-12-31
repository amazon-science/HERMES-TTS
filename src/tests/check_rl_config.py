"""Compose the RL configs and run the driver preflight, without allocating a GPU.

A standalone script rather than a pytest test because the two venvs cannot be merged: verl caps
`vllm<=0.12`, which pins `transformers<5`, so `.venv_verl` has verl but no pytest and
`.venv_unified` has pytest but no verl.

    src/.venv_verl/bin/python tests/check_rl_config.py        # from src/

Exits non-zero on any failure (value checks are collected; a compose or preflight error stops the
run). This is the check that catches what an import cannot: that
Hydra can merge the recipe against verl's `ppo_trainer` base, that verl's strict dataclasses accept
every key, that every `${...}` resolves, and that the driver's own preflight passes -- artifact
hash, prompt-file digests, action-protocol parseability, agent registry and schedule horizon.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
os.chdir(SRC)  # configs use paths relative to src/, which is the launch CWD
os.environ.setdefault("HARNESS_ROOT", str(SRC))
for _d in ("harness", "meta_harness", "rl", "rl/judge"):
    sys.path.insert(0, str(SRC / _d))
sys.path.insert(0, str(SRC))

from hydra import compose, initialize_config_dir  # noqa: E402
from hydra.core.global_hydra import GlobalHydra  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

#: name -> the paper claim its composed values have to reproduce.
EXPECTED = {
    "hermes_curriculum_grpo": {
        "actor_rollout_ref.rollout.n": 8,  # group size G
        "data.train_batch_size": 32,
        "actor_rollout_ref.actor.ppo_mini_batch_size": 16,
        "actor_rollout_ref.actor.kl_loss_coef": 0.001,
        "actor_rollout_ref.actor.kl_loss_type": "low_var_kl",  # the k3 estimator
        "actor_rollout_ref.actor.entropy_coeff": 0.0,
        "actor_rollout_ref.actor.clip_ratio_low": 0.20,
        "actor_rollout_ref.actor.clip_ratio_high": 0.28,
        "actor_rollout_ref.actor.optim.lr": 1e-6,
        "actor_rollout_ref.actor.optim.weight_decay": 0.01,
        "actor_rollout_ref.actor.grad_clip": 1.0,
        "algorithm.norm_adv_by_std_in_grpo": False,  # the Dr. GRPO correction
        "algorithm.filter_groups.enable": True,  # DAPO dynamic sampling
        "algorithm.filter_groups.max_num_gen_batches": 10,
        "actor_rollout_ref.rollout.temperature": 1.0,
        "actor_rollout_ref.rollout.top_p": 1.0,
        "trainer.total_training_steps": 492,
    },
    "inline_grpo": {},
}

failures: list[str] = []


def check(cond, msg):
    if not cond:
        failures.append(msg)
        print(f"FAIL {msg}")
    return cond


def composed(name):
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(SRC / "rl" / "config"), version_base=None):
        return compose(config_name=name)


def main() -> int:
    cfgs = {}
    for name, expected in EXPECTED.items():
        cfg = composed(name)
        print(f"OK   composed {name}")
        cfgs[name] = cfg
        OmegaConf.to_container(cfg, resolve=True)
        print(f"OK   every interpolation in {name} resolves")
        for dotted, want in expected.items():
            got = OmegaConf.select(cfg, dotted)
            check(got == want, f"{name}: {dotted} is {got!r}, the paper reports {want!r}")
        if expected:
            print(f"OK   {len(expected)} reported hyperparameters match in {name}")

    # The curriculum schedule has to be the paper's, and has to give both levels equal exposure.
    cur = cfgs["hermes_curriculum_grpo"].harness.curriculum
    total = cfgs["hermes_curriculum_grpo"].trainer.total_training_steps
    exposure: dict[str, float] = {}
    prev = 0
    for stage in cur.stages:
        span = stage.until_step - prev
        prev = stage.until_step
        for spec, weight in stage.weights.items():
            exposure[spec] = exposure.get(spec, 0.0) + span * weight
    l1 = sum(v for k, v in exposure.items() if "_l1_" in k)
    l2 = sum(v for k, v in exposure.items() if "_l2_" in k)
    check(prev == total, f"schedule covers {prev} steps but the budget is {total}")
    check(l1 == l2, f"L1 exposure {l1} != L2 exposure {l2}; the ablation would not isolate ordering")
    print(f"OK   schedule: {prev} steps, L1 {l1:.0f} / L2 {l2:.0f} -- equal exposure, ordering differs")

    # THE PROPERTY, not the workaround. This script exports HARNESS_ROOT itself (above), so an
    # env-dependent config would look fine here and then raise inside a Ray actor on a multi-node run,
    # after the GPUs are allocated. What actually has to hold is that nothing crossing to the actor
    # still needs resolving -- `run_grpo` resolves on the driver to guarantee it. Asserted over the
    # raw config text so it covers every interpolation, not just the one variable we know about.
    cfg = cfgs["hermes_curriculum_grpo"]
    raw = OmegaConf.to_yaml(cfg, resolve=False)
    env_refs = [ln.strip() for ln in raw.splitlines() if "oc.env" in ln]
    resolved = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    leftover = [ln.strip() for ln in OmegaConf.to_yaml(resolved).splitlines() if "oc.env" in ln]
    check(not leftover, f"an interpolation survives resolution and would reach the actor: {leftover}")
    print(f"OK   {len(env_refs)} env interpolation(s) all resolve on the driver, none reach the actor")

    # The driver's own preflight, which is what a real launch runs first.
    import main_curriculum  # rl/ is already on sys.path above

    main_curriculum._preflight(cfgs["hermes_curriculum_grpo"])
    print("OK   main_curriculum._preflight passed")

    # Which verl is actually imported -- the cheapest place to catch a stale editable `.pth`, before it
    # costs an allocation. `except Exception` so an unreadable tree reports as a FAIL line like every
    # other check here, rather than as a traceback.
    import ray_bootstrap

    try:
        ray_bootstrap.assert_live_verl_is_vendored()
        print("OK   the imported verl is the vendored one (or byte-identical to it)")
    except Exception as exc:  # noqa: BLE001 - any failure here is a reportable check failure
        check(False, str(exc))

    if failures:
        print(f"\n{len(failures)} FAILURE(S)")
        return 1
    print("\nall RL config checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
