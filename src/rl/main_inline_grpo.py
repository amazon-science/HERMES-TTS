"""Entrypoint: GRPO on INLINE reasoning (NO harness) via verl 0.7 + DAPO dynamic sampling.

The recipe-matched control for the HERMES arms. Identical to the harness GRPO entrypoint except:
  - it registers `rl/inline_reward_manager.py` (`@register("inline_boxed")`) instead of importing the
    delegation agent loop, so NO harness code is loaded in the driver or in any worker;
  - rollouts come from verl's BUILT-IN `single_turn_agent` loop (one prompt -> one completion), which
    is registered simply by importing `verl.experimental.agent_loop`;
  - reward is computed on the DRIVER after generation (the DAPO trainer calls the synchronous
    `compute_reward`), by batch-grading the last \\boxed{} against gold with the same
    `harness/evaluation.grade_records` the delegation arms and every offline eval use.

Everything else -- Ray bring-up, RayDAPOTrainer for filter_groups dynamic sampling, GRPO with no
critic, a RefPolicy for the fixed in-loss KL, AsyncActorRolloutRefWorker for the async vLLM server
path -- comes from the shared `rl/ray_bootstrap.py`, so the two runs differ in the harness, not the
plumbing.

Run (from src/, under .venv_verl via Slurm):
  python rl/main_inline_grpo.py --config-path config --config-name inline_grpo
"""

import os
import sys
from pathlib import Path

# Slurm's GPU GRES plugin can export ROCR_VISIBLE_DEVICES (ROCm) alongside CUDA_VISIBLE_DEVICES;
# verl's worker refuses when both are set. Drop it before Ray starts so no worker inherits it.
os.environ.pop("ROCR_VISIBLE_DEVICES", None)

import hydra
import ray

# make rl/ importable and register the inline reward manager (populates REWARD_MANAGER_REGISTRY)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from verl.utils.device import auto_set_device

import inline_reward_manager  # noqa: F401  (side effect: @register("inline_boxed"))
import ray_bootstrap
from inline_preflight import preflight


@hydra.main(config_path="config", config_name="inline_grpo", version_base=None)
def main(config):
    auto_set_device(config)
    preflight(config)
    ray_bootstrap.run_grpo(config, TaskRunner)


@ray.remote(num_cpus=1)
class TaskRunner:
    def run(self, config):
        # register the inline reward manager inside the Ray actor process too: load_reward_manager
        # resolves "inline_boxed" through REWARD_MANAGER_REGISTRY, which is per-process.
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import inline_reward_manager  # noqa: F401,F811

        # num_examine=1 on both managers: the printed train sample is how a silent all-zero reward
        # regime (e.g. a prompt-format regression) gets caught in the log. reward_kwargs are forwarded
        # as verl's main_ppo does, so timeout_seconds/max_workers come from config. The val manager
        # exists only because RayDAPOTrainer takes one; it is unreachable at test_freq=-1 /
        # val_before_train=false and does not mean validation is configured.
        trainer = ray_bootstrap.build_dapo_trainer(
            config,
            train_num_examine=1,
            reward_kwargs=dict(config.reward_model.get("reward_kwargs", {})),
        )
        trainer.init_workers()
        trainer.fit()


if __name__ == "__main__":
    main()
