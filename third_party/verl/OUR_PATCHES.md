# Our patches to vendored verl

This tree is [volcengine/verl](https://github.com/volcengine/verl) at tag `v0.7.0`,
vendored (git stripped) rather than submoduled so a clone reconstructs the training
environment without a re-clone. `src/setup_env.sh` will fetch the same tag if the
directory is absent.

**1,189 of 1,198 files are byte-identical to upstream. Do not edit them.** The nine
below are ours, totalling +385 / −33 lines. Two independent checks agree on exactly
this set: git history since the vendor commit, and testing each vendored file's blob
against upstream's full object database (a blob that exists anywhere in upstream
history is verbatim upstream content).

## The nine

| file | +/− | what we changed |
|---|---|---|
| `recipe/dapo/dapo_ray_trainer.py` | +45/−1 | Preserve an existing sparse `response_mask` instead of overwriting it with the dense one; re-anchor the KL reference on resume; periodic hard ref re-anchor after `update_actor`, gated on `trainer.ref_update_freq` |
| `recipe/fully_async_policy/agent_loop/agent_loop.py` | +71/−0 | On-demand fallback registration of a custom agent loop into `_agent_loop_registry`; `_run_coro_blocking`; a validation-safe `generate_sequences` override that actually awaits async `wake_up`/`sleep` |
| `recipe/fully_async_policy/detach_utils.py` | +28/−15 | Conditionally pop pre-tokenized generation tensors that AgentLoop datasets do not produce; honour `rollout.agent.default_agent_loop` instead of hardcoding the agent name |
| `recipe/fully_async_policy/fully_async_rollouter.py` | +55/−8 | `_resumed_first_epoch` StatefulDataLoader resume fix; propagate `streaming_error` so a crashed rollouter fails loudly instead of exiting 0 |
| `recipe/fully_async_policy/fully_async_trainer.py` | +19/−6 | Guard `rollout.test_freq == 0` against `ZeroDivisionError`; `is_final` end-of-fit checkpoint so final weights survive a step count that is not a multiple of `save_freq` |
| `recipe/fully_async_policy/ray_trainer.py` | +88/−0 | New `_filter_zero_variance_groups` — drop-only DAPO dynamic sampling, no refill |
| `verl/trainer/ppo/ray_trainer.py` | +18/−0 | Persist and restore the adaptive KL-in-reward controller coefficient across resume |
| `verl/workers/actor/dp_actor.py` | +10/−3 | `gradient_accumulation = len(micro_batches)` — use the actual microbatch count, not the config constant, so short minibatches are not under-weighted |
| `verl/workers/fsdp_workers.py` | +51/−0 | Two new worker methods, `export_model_state` and `update_ref_from_path`: the sharded actor→ref export/load pair behind the KL re-anchoring above |

We added no new files.

## They are three features, not nine edits

Touch one part and check the others.

1. **KL-reference re-anchoring** — `fsdp_workers.py` provides the primitives,
   `dapo_ray_trainer.py` calls them, `trainer/ppo/ray_trainer.py` persists the
   controller state across resume.
2. **Fully-async rollout robustness** — the five `fully_async_policy` files: custom
   agent loop, resume correctness, error propagation, zero-variance group filtering.
3. **Loss normalisation** — `dp_actor.py`. A comment in feature 2's `ray_trainer.py`
   records that it relies on this fix.

## Note

The vendored tree is installed editable (`pip install -e`), so it *is* the live
runtime — an edit here changes behaviour on the next process start.
