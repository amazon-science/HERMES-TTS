"""Assistant-only masking for TRL DPO/RPO via the completion_mask hook.

TRL's DPOTrainer keys everything off a positional `completion_mask` (0 on the shared [system,U1]
prompt, 1 on every completion token = [A1,U2,A2,U3,A3]): policy and reference logps, the
`sigmoid_norm` length-normalization denominator, and the RPO `sft` NLL term. Load-bearing:
`attention_mask` is built INDEPENDENTLY of it (all-ones over prompt+completion), so narrowing
`completion_mask` removes U2/U3 from the LOSS without hiding them from the model as CONTEXT.
Assistant-only masking is therefore just (completion_position AND assistant_token), in two pieces:

  1. `tokenize_pair_with_masks` produces `prompt_ids` / `chosen_ids` / `rejected_ids` exactly as TRL
     would, plus `chosen_assistant_mask` / `rejected_assistant_mask` (same lengths) that are 1 only
     on assistant tokens. They come from the SAME TRL generation-marker template SFT's
     `assistant_only_loss` uses, so all arms agree token-for-token on what counts.
  2. `AssistantMaskedPreferenceCollator` is TRL's DataCollatorForPreference except that it builds
     `completion_mask` from those per-example masks instead of `[1]*len(completion)`.

`MaskedDPOTrainer` in trainer_ext.py wires both in. Because the override lives entirely at the
completion_mask boundary it is robust to the internal loss math (sigmoid_norm, ipo, sft, ref-logps);
masking needs no `_compute_loss` change (that override chunks the RPO `sft` CE and adds eval metrics).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import torch
from trl.trainer.dpo_trainer import DataCollatorForPreference

from masking import assistant_mask


def _shared_prefix_len(a: List[Dict], b: List[Dict]) -> int:
    """Number of leading messages identical in both lists (TRL extract_prompt logic)."""
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def tokenize_pair_with_masks(tokenizer, example: Dict[str, Any]) -> Dict[str, Any]:
    """Tokenize one conversational preference example, adding assistant masks.

    Input (implicit-prompt conversational):
        {"chosen": [msgs...], "rejected": [msgs...]}   (share a [system,U1] prefix)
    Output columns:
        prompt_ids, chosen_ids, rejected_ids,
        chosen_assistant_mask (len==len(chosen_ids)), rejected_assistant_mask

    The assistant mask for a completion is the full-conversation assistant mask (from the
    generation-marker template) sliced at the prompt boundary -- so it is 1 exactly on the
    A1/A2/A3 tokens that fall in the completion. `tokenizer` must already have generation
    markers (call masking.ensure_generation_markers once at trainer init).
    """
    chosen_msgs, rejected_msgs = example["chosen"], example["rejected"]
    p = _shared_prefix_len(chosen_msgs, rejected_msgs)
    prompt_msgs = chosen_msgs[:p]

    # Prompt tokens: match TRL (add_generation_prompt=True on the prompt alone).
    # NB: on transformers>=5, apply_chat_template(tokenize=True) returns a BatchEncoding,
    # so index ["input_ids"] rather than treating the return value as a bare id list.
    prompt_ids = tokenizer.apply_chat_template(
        prompt_msgs,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
    )["input_ids"]

    def completion(msgs):
        # Full-conversation ids + assistant mask, then slice off the prompt prefix.
        full_ids, full_mask = assistant_mask(tokenizer, msgs)
        # Assumes prompt_ids is a prefix of the full tokenization; not checked here (TRL warns on it).
        n = len(prompt_ids)
        comp_ids = full_ids[n:]
        comp_mask = full_mask[n:]
        return comp_ids, comp_mask

    chosen_ids, chosen_amask = completion(chosen_msgs)
    rejected_ids, rejected_amask = completion(rejected_msgs)
    return {
        "prompt_ids": prompt_ids,
        "chosen_ids": chosen_ids,
        "rejected_ids": rejected_ids,
        "chosen_assistant_mask": chosen_amask,
        "rejected_assistant_mask": rejected_amask,
    }


@dataclass
class AssistantMaskedPreferenceCollator(DataCollatorForPreference):
    """Like DataCollatorForPreference but completion_mask = assistant tokens only.

    Requires each example to carry `chosen_assistant_mask` / `rejected_assistant_mask`
    aligned to `chosen_ids` / `rejected_ids`. attention_mask stays all-ones (U2/U3 remain
    visible as context); only completion_mask (which drives loss/logps/ref) is narrowed.
    """

    def torch_call(self, examples: List[Dict[str, Any]]) -> Dict[str, Any]:
        prompt_chosen_ids = [ex["prompt_ids"] + ex["chosen_ids"] for ex in examples]
        prompt_rejected_ids = [ex["prompt_ids"] + ex["rejected_ids"] for ex in examples]
        # completion_mask: 0 over the prompt, assistant-mask over the completion.
        chosen_mask = [[0] * len(ex["prompt_ids"]) + list(ex["chosen_assistant_mask"]) for ex in examples]
        rejected_mask = [[0] * len(ex["prompt_ids"]) + list(ex["rejected_assistant_mask"]) for ex in examples]

        if self.max_length is not None:
            if self.truncation_mode == "keep_start":
                sl = slice(None, self.max_length)
            elif self.truncation_mode == "keep_end":
                sl = slice(-self.max_length, None)
            else:
                raise ValueError(f"Unsupported truncation mode: {self.truncation_mode}")
            prompt_chosen_ids = [ids[sl] for ids in prompt_chosen_ids]
            prompt_rejected_ids = [ids[sl] for ids in prompt_rejected_ids]
            chosen_mask = [m[sl] for m in chosen_mask]
            rejected_mask = [m[sl] for m in rejected_mask]

        chosen_attention_mask = [[1] * len(ids) for ids in prompt_chosen_ids]
        rejected_attention_mask = [[1] * len(ids) for ids in prompt_rejected_ids]
        input_ids = prompt_chosen_ids + prompt_rejected_ids
        attention_mask = chosen_attention_mask + rejected_attention_mask
        completion_mask = chosen_mask + rejected_mask

        input_ids = [torch.tensor(ids) for ids in input_ids]
        attention_mask = [torch.tensor(m, dtype=torch.long) for m in attention_mask]
        completion_mask = [torch.tensor(m, dtype=torch.long) for m in completion_mask]

        from trl.trainer.utils import pad  # local import to mirror TRL's own dependency

        output = {
            "input_ids": pad(
                input_ids,
                padding_value=self.pad_token_id,
                padding_side="right",
                pad_to_multiple_of=self.pad_to_multiple_of,
            ),
            "attention_mask": pad(
                attention_mask, padding_value=0, padding_side="right", pad_to_multiple_of=self.pad_to_multiple_of
            ),
            "completion_mask": pad(
                completion_mask, padding_value=0, padding_side="right", pad_to_multiple_of=self.pad_to_multiple_of
            ),
        }
        if "ref_chosen_logps" in examples[0]:
            output["ref_chosen_logps"] = torch.tensor([ex["ref_chosen_logps"] for ex in examples])
        if "ref_rejected_logps" in examples[0]:
            output["ref_rejected_logps"] = torch.tensor([ex["ref_rejected_logps"] for ex in examples])
        return output
