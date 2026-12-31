"""Driver-side checks for the inline-GRPO recipe, kept out of the entrypoint on purpose.

Deliberately light: pyarrow + transformers, no hydra, no ray, no verl. That is what lets the CPU-only
test layer import and exercise it under `.venv_unified`, the same reasoning as `repo_paths.py` being
stdlib-only. `main_inline_grpo.py` calls `preflight(config)` before Ray comes up.
"""

from __future__ import annotations


def preflight(config) -> None:
    """Two driver-side checks, before any allocation comes up. Both are silent failures otherwise.

    1. THE GENERATION WINDOW IS THE INIT'S, NOT THE CONFIG'S. `rollout.max_model_len` is inert:
       verl's async vLLM server overwrites it from the checkpoint's `max_position_embeddings`
       (see the note on that key in `config/inline_grpo.yaml`). At the paper's 8K the two agree, so
       nothing shows. Widen the recipe to a 56K window without re-preparing the init and generation is
       silently capped at 8192 instead -- the run completes, the numbers are just not the experiment.
       `prepare_checkpoint.py --max_pos` is what sets the init's window.

    2. THE DATALOADER MUST OUTLAST THE STEP BUDGET. DAPO's dynamic sampling refills a batch until it
       has enough non-degenerate groups, so one optimizer step can consume several generation batches.
       The loader is built with `drop_last=True` and iterated inside a plain epoch loop
       (`recipe/dapo/dapo_ray_trainer.py:163-164`, with the refill a `continue` at :307), so when it
       runs dry the epoch simply ends and `fit()` returns -- no exception. The run stops short at a step
       count that looks deliberate, and `config/inline_grpo.yaml` notes the same trap from the other
       side: verl still publishes a `global_step` label for an update that never ran.
    """
    import os

    import pyarrow.parquet as pq
    from transformers import AutoConfig

    want = int(config.data.max_prompt_length) + int(config.data.max_response_length)
    path = str(config.actor_rollout_ref.model.path)
    # A path-shaped `model.path` that is not there must say THAT. `AutoConfig.from_pretrained` on a
    # missing local directory raises a HuggingFace repo-id error about the Hub, which is the opposite of
    # the actual problem ("you have not prepared the init yet") -- and the init is not shipped, so this
    # is the first thing a reader hits.
    if ("/" not in path or path.count("/") > 1 or os.path.isabs(path)) and not os.path.isdir(path):
        raise SystemExit(
            f"inline preflight: no checkpoint directory at {path!r}. Prepare it first:\n"
            f"  rl/prepare_checkpoint.py --max_pos {want} --checkpoint <base> "
            f"--base_tokenizer <hub id> --output {path}"
        )
    declared = int(getattr(AutoConfig.from_pretrained(path), "max_position_embeddings", 0) or 0)
    if declared < want:
        raise SystemExit(
            f"inline preflight: {path} declares max_position_embeddings={declared}, but the recipe asks "
            f"for {want} ({config.data.max_prompt_length} prompt + {config.data.max_response_length} "
            f"response). verl takes vLLM's max_model_len from the checkpoint, so generation would be "
            f"capped at {declared} and the run would quietly measure a narrower window than configured. "
            f"Re-prepare the init: rl/prepare_checkpoint.py --max_pos {want}"
        )
    print(f"OK   init window: declares {declared} >= {want} requested")

    train_files = config.data.train_files
    train_files = [train_files] if isinstance(train_files, str) else list(train_files)
    rows = sum(pq.ParquetFile(f).metadata.num_rows for f in train_files)
    gen_batch = int(config.data.get("gen_batch_size", config.data.train_batch_size))
    per_epoch = rows // gen_batch
    epochs = int(config.trainer.total_epochs)
    steps = int(config.trainer.get("total_training_steps", 0) or 0)
    # Only DAPO's dynamic sampling pulls extra generation batches per step. With the filter off there
    # is exactly one, so reading max_num_gen_batches regardless would demand ~10x the data a plain GRPO
    # run needs and refuse a healthy config.
    fg = config.algorithm.filter_groups
    max_refills = int(fg.get("max_num_gen_batches", 1) or 1) if fg.get("enable", True) else 1
    if steps and per_epoch and epochs * per_epoch < steps * max_refills:
        need = (steps * max_refills + per_epoch - 1) // per_epoch
        raise SystemExit(
            f"inline preflight: {rows} rows / gen_batch {gen_batch} = {per_epoch} batches per epoch, so "
            f"{epochs} epochs supply {epochs * per_epoch}, but {steps} steps x {max_refills} refills can "
            f"need {steps * max_refills}. The loader would exhaust and end the run early. "
            f"Raise trainer.total_epochs to {need}."
        )
    print(f"OK   dataloader: {epochs}x{per_epoch} batches >= {steps}x{max_refills} worst case")
