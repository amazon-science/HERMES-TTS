"""Assistant-token masking for the Stage I pipeline (RFT / DPO / RPO).

All three arms train on the ROOT trajectory only and compute loss on ASSISTANT tokens only: for
    [system, U1, A1(delegation), U2(search results), A2, U3(verify results), A3]
only A1/A2/A3 count -- the interior user turns carry subagent-result blocks the policy never
generates.

TRAP: the Qwen3-4B-Instruct-2507 chat template has no `{% generation %}` / `{% endgeneration %}`
markers, so `apply_chat_template(..., return_assistant_tokens_mask=True)` silently returns an
ALL-ZERO mask. TRL's SFTTrainer swaps in a patched template via `get_training_chat_template` when
`assistant_only_loss=True`; we reuse THE SAME helper so the DPO/RPO collator produces masks
byte-identical to SFT's.

Single source of truth for (a) a training tokenizer whose template has the markers and (b) turning
chat messages into `(input_ids, assistant_mask)`, assistant_mask[t] == 1 iff token t belongs to an
assistant turn. CPU-only; needs transformers + trl.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from trl.chat_template_utils import get_training_chat_template, has_generation_markers


def ensure_generation_markers(tokenizer) -> bool:
    """Ensure ``tokenizer.chat_template`` has ``{% generation %}`` markers, patching if not.

    Mutates the tokenizer's ``chat_template`` in place using TRL's own
    ``get_training_chat_template`` (the exact mechanism SFTTrainer uses under
    ``assistant_only_loss=True``), so an assistant-token mask can be extracted. Idempotent:
    a no-op if the template already has markers. Returns True iff a patch was applied.
    """
    if has_generation_markers(tokenizer.chat_template):
        return False
    patched = get_training_chat_template(tokenizer)
    if patched is None or not has_generation_markers(patched):
        raise RuntimeError(
            "Could not obtain a chat template with {% generation %} markers for this "
            "tokenizer; assistant-only masking is not possible. (TRL "
            "get_training_chat_template returned no marked template.)"
        )
    tokenizer.chat_template = patched
    return True


def assistant_mask(tokenizer, messages: List[Dict[str, str]]) -> Tuple[List[int], List[int]]:
    """Tokenize ``messages`` and return ``(input_ids, assistant_mask)``.

    ``assistant_mask[t] == 1`` iff ``input_ids[t]`` belongs to an assistant turn (across
    ALL assistant turns in the conversation, e.g. A1/A2/A3 of a root trajectory). Requires
    the tokenizer's template to carry generation markers -- call
    ``ensure_generation_markers(tokenizer)`` once beforehand. Raises if no assistant token
    is found (a sign the template is unmarked or the conversation has no assistant turn),
    matching SFTTrainer's own guard.
    """
    out = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        return_assistant_tokens_mask=True,
        return_dict=True,
        add_generation_prompt=False,
    )
    input_ids = out["input_ids"]
    mask = out.get("assistant_masks")
    if mask is None or not any(mask):
        raise RuntimeError(
            "assistant_mask found no assistant tokens. The chat template is likely "
            "missing {% generation %} markers -- call ensure_generation_markers(tokenizer) "
            "first, or check the conversation has at least one assistant turn."
        )
    return input_ids, mask


def count_assistant_spans(mask: List[int]) -> int:
    """Number of contiguous 1-runs in ``mask`` (i.e. distinct assistant turns)."""
    spans = 0
    prev = 0
    for b in mask:
        if b == 1 and prev == 0:
            spans += 1
        prev = b
    return spans


# ----------------------------------------------------------------- self-check


def _self_check() -> None:
    """Validate masking against a real dry-run record + a synthetic root trajectory.

    Run: python masking.py   (needs the HF cache + offline env; CPU only.)
    Asserts: (a) Qwen3 template starts WITHOUT markers and gets patched; (b) a
    7-message root trajectory yields exactly 3 assistant spans (A1,A2,A3) with a
    nonzero, strictly-interior mask; (c) system/user tokens are never masked.
    """
    import json
    from pathlib import Path

    from transformers import AutoTokenizer

    MODEL = "Qwen/Qwen3-4B-Instruct-2507"
    tok = AutoTokenizer.from_pretrained(MODEL)

    assert not has_generation_markers(tok.chat_template), "expected Qwen3 template WITHOUT markers"
    patched = ensure_generation_markers(tok)
    assert patched, "expected a patch to be applied"
    assert has_generation_markers(tok.chat_template), "template still lacks markers after patch"
    print("[1/3] template patch: OK (markers added)")

    # Synthetic root-shaped conversation.
    synthetic = [
        {"role": "system", "content": "You are a meta-agent."},
        {"role": "user", "content": "### PROBLEM ... ### INSTRUCTIONS Delegate 1-3 tasks."},
        {"role": "assistant", "content": "TASK: do X\nTASK: do Y"},  # A1 delegation
        {"role": "user", "content": "### SUBAGENT RESULTS [Subagent 1] ..."},  # U2 search
        {"role": "assistant", "content": "### ANSWER ... best answer so far"},  # A2
        {"role": "user", "content": "### SUBAGENT RESULTS [Subagent 1] verify ..."},  # U3 verify
        {"role": "assistant", "content": "### ANSWER final \\boxed{70}"},  # A3
    ]
    ids, mask = assistant_mask(tok, synthetic)
    spans = count_assistant_spans(mask)
    assert spans == 3, f"expected 3 assistant spans (A1,A2,A3), got {spans}"
    assert 0 < sum(mask) < len(mask), "mask should be nonzero and strictly interior"
    print(f"[2/3] synthetic root: OK ({sum(mask)}/{len(ids)} assistant tokens, {spans} spans)")

    # Real dry-run record, if present.
    dry = Path(__file__).resolve().parents[1] / "harness" / "outputs" / "dryrun" / "aime_2025_dryrun.jsonl"
    if dry.exists():
        rec = json.loads(dry.open().readline())
        msgs = rec["root"]["messages"]
        n_assist_turns = sum(1 for m in msgs if m["role"] == "assistant")
        ids, mask = assistant_mask(tok, msgs)
        spans = count_assistant_spans(mask)
        assert spans == n_assist_turns, f"spans {spans} != #assistant turns {n_assist_turns}"
        # The first token (system prefix) must never be assistant.
        assert mask[0] == 0, "first token should not be masked as assistant"
        print(
            f"[3/3] real dryrun record: OK ({sum(mask)}/{len(ids)} assistant tokens, "
            f"{spans} spans over {n_assist_turns} assistant turns)"
        )
    else:
        print(f"[3/3] SKIPPED: no dry-run file at {dry}")

    print("masking.py self-check PASSED.")


if __name__ == "__main__":
    _self_check()
