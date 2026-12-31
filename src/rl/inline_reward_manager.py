"""Outcome reward for the inline (no-harness) GRPO baseline.

One rollout = one assistant turn answering the problem directly. Reward = 1.0 iff the last balanced
``\\boxed{...}`` in that turn math-verifies against gold, else 0.0. It calls
``rl/reward.py::grade_record_rewards``, the helper the delegation arms score with, which wraps
``harness/evaluation.grade_records``, so inline and harness share one grader by construction.

Why a reward manager and not ``custom_reward_function``: verl's naive manager calls compute_score once
per sample, sequentially, and ``grade_records`` opens a Pebble ProcessPool per call (the pool provides
kill-on-timeout, which ``grade_one`` lacks: ``_math_equivalent`` calls math_verify with
``parsing_timeout=None``). At train_batch_size 32 x n 8 that is 256 pools per step, and one hung parse
stalls training. Grading the whole batch in one pool keeps the offline grader's semantics, including
its per-answer timeout. Measured: 384 long records grade in ~0.33 s against a ~340 s step.

What is graded is what is trained. The decoded text comes from the response tensor, which
``SingleTurnAgentLoop`` has already sliced to ``response_length``, so a boxed answer that ran past the
window scores 0 and reports no box. Grading the untruncated answer would credit the model for tokens
it never trained on.

Why this logs instead of returning ``reward_extra_info``:
  * It is never consumed. ``dapo_ray_trainer.py`` writes it into ``non_tensor_batch``, but
    ``compute_data_metrics`` only reduces ``__num_turns__``/``tool_call_counts``, and
    ``_log_rollout_data`` is gated on ``trainer.rollout_data_dir`` (null here).
  * It is a crash risk. ``compute_reward`` wraps this manager in a bare ``except Exception`` and on
    retry sets ``reward_extra_infos_dict = {}``. One transient raise on a step that pulls >=2
    generation batches then gives the accumulated and new batches different non-tensor key sets, and
    ``DataProto.concat`` fails. The inline run pulled >=2 batches on 30/328 steps (9%).
The batch aggregate is printed to stdout instead, where it lands in the job log. ``1 - has_box_rate``
is the rate at which the 8K window truncated the answer away, the quantity this baseline turns on.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import torch
from verl.protocol import DataProto
from verl.workers.reward_manager.abstract import AbstractRewardManager
from verl.workers.reward_manager.registry import register

# the delegation arms' own grader helper (rl/reward.py -> harness/evaluation.grade_records)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from reward import grade_record_rewards  # noqa: E402

# Log prefix; grep the job log for this to get the per-step reward/truncation series.
TAG = "[inline_boxed]"


@register("inline_boxed")
class InlineBoxedRewardManager(AbstractRewardManager):
    """Batch-grade single-turn inline responses: 1.0 iff the last \\boxed{} matches gold."""

    def __init__(
        self,
        tokenizer: Any,
        num_examine: int = 0,
        compute_score: Any = None,
        reward_fn_key: str = "data_source",
        timeout_seconds: float = 8.0,
        max_workers: int = 8,
        **kwargs: Any,
    ) -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine
        # compute_score is part of the AbstractRewardManager contract but is deliberately IGNORED:
        # the grading rule for this baseline must be the offline grader, not a swappable scorer.
        self.compute_score = compute_score
        self.reward_fn_key = reward_fn_key
        self.timeout_seconds = timeout_seconds
        self.max_workers = max_workers
        self._calls = 0

    def __call__(self, data: DataProto, return_dict: bool = False) -> torch.Tensor | dict[str, Any]:
        # Honour a pre-computed rm_scores if some other component already scored the batch (it never
        # does on this path -- SingleTurnAgentLoop sets no reward_score -- but the contract is shared).
        from_rm = self._extract_reward_from_rm_scores(data, return_dict)
        if from_rm is not None:
            return from_rm

        responses = data.batch["responses"]  # [bsz, response_length]
        attention_mask = data.batch["attention_mask"]  # [bsz, prompt_len + response_length]
        prompt_length = data.batch["prompts"].shape[-1]
        response_length = responses.shape[-1]
        # one host sync for the whole batch, not one per row
        valid_lens = attention_mask[:, prompt_length:].sum(dim=-1).tolist()

        texts = self.tokenizer.batch_decode(
            [responses[i, : valid_lens[i]] for i in range(len(valid_lens))], skip_special_tokens=True
        )
        golds = [str(rm["ground_truth"]) for rm in data.non_tensor_batch["reward_model"]]

        # Minimal records in the offline schema: answering_turn_texts() falls back to the last
        # assistant turn, which is exactly single_shot.py's 1-turn [user, assistant] shape.
        records = [
            {"answer": gold, "root": {"messages": [{"role": "assistant", "content": text}]}}
            for text, gold in zip(texts, golds)
        ]
        # ONE pool for the whole batch. Legacy (non-confirmatory) mode maps timeout/parse failure to
        # 0.0, the same failure-closed convention the delegation arms trained under.
        scores = grade_record_rewards(records, timeout_seconds=self.timeout_seconds, max_workers=self.max_workers)

        reward_tensor = torch.zeros_like(responses, dtype=torch.float32)
        has_box = [bool(rec.get("has_box", False)) for rec in records]
        n_at_cap = 0
        for i, (score, valid_len) in enumerate(zip(scores, valid_lens)):
            # An empty response has no token to attach credit to; its reward row stays all-zero.
            if valid_len > 0:
                reward_tensor[i, valid_len - 1] = score
            if valid_len >= response_length:
                n_at_cap += 1

        self._calls += 1
        n = max(1, len(scores))
        print(
            f"{TAG} call={self._calls} n={len(scores)} reward_mean={sum(scores) / n:.4f} "
            f"has_box_rate={sum(has_box) / n:.4f} no_box={n - sum(has_box)} "
            f"at_response_cap={n_at_cap} ({n_at_cap / n:.4f})",
            flush=True,
        )
        for i in range(min(self.num_examine, len(records))):
            print(
                f"{TAG}   sample gold={golds[i]!r} score={scores[i]} has_box={has_box[i]} "
                f"resp_tokens={valid_lens[i]}\n{TAG}   tail: ...{texts[i][-300:]!r}",
                flush=True,
            )

        # Deliberately NO reward_extra_info -- see the module docstring.
        if return_dict:
            return {"reward_tensor": reward_tensor}
        return reward_tensor
