"""Stage I trainer extensions: assistant-masked DPO/RPO with length-normalized eval
metrics, plus an arithmetic diff callback for RFT.

All per-eval-step metric computation rides on TRL's / HF's OWN eval loop, which drives forwards
symmetrically across all ranks and so is collective-safe by construction. Never run manual FSDP
forwards from a callback.

1. `MaskedDPOTrainer(DPOTrainer)` -- three concerns in one subclass:
   (a) ASSISTANT-ONLY loss: `_prepare_dataset` tokenizes pairs WITH per-completion assistant masks
       (collator.py) and keeps them in the signature columns, and
       `AssistantMaskedPreferenceCollator` narrows `completion_mask` to assistant tokens
       (A1/A2/A3). All downstream loss / logps / ref inherit the mask.
   (b) UNITS: TRL logs `logps/chosen`, `rewards/chosen`, `rewards/margins` etc. token-SUMMED
       (per_token_logps.sum), even under `sigmoid_norm` whose /len is local to the loss. All of
       TRL's metrics are kept and length-normalized `_norm` companions ADDED, each
       avg_over_sequences(sum_logp / completion_len): logps/{chosen,rejected,diff}_norm,
       kl/{chosen,rejected}_norm, rewards/margins_norm. They come from an eval-only recompute
       INSIDE the eval loop, so training pays nothing and the work stays rank-symmetric.
   (c) PER-DATASET naming: TRL's `log()` hardcodes an `eval_` prefix and CLEARS `_metrics` between
       the per-dataset eval calls, so a dict eval_dataset would collide the custom metrics; the
       current eval dataset's display name is captured and prefixed instead
       (`eval_acereason_...`, `eval_aime_...`, `eval_hmmt_...`).

2. `RFTLogpDiffCallback` -- SFTTrainer has no chosen/rejected, so correct vs incorrect are SEPARATE
   eval datasets and HF prefixes the loss per dataset (no collision). Mean per-token assistant
   logp = -eval_<name>_loss. ARITHMETIC ONLY: it reads the two losses out of `state.log_history`
   and logs logp_correct / logp_incorrect / logp_diff per distribution. No forwards, no collectives.

TRAP: `kl/*_norm` is E_data[logp_policy - logp_ref] per token on FIXED eval trajectories -- an
offline policy-drift measure, NOT true on-policy KL(pi||pi_ref).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F
import trl.trainer.dpo_trainer as _dpo_mod
from transformers import TrainerCallback
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR
from trl import DPOTrainer, SFTTrainer
from trl.trainer.utils import selective_log_softmax

from collator import AssistantMaskedPreferenceCollator, tokenize_pair_with_masks
from masking import ensure_generation_markers

_MASK_COLUMNS = ["chosen_assistant_mask", "rejected_assistant_mask"]

# Chunk size (rows) for the memory-bounded SFT cross-entropy. 1024 keeps the transient
# fp32 softmax buffer at 1024 x vocab (~0.6GB for Qwen3's 151936 vocab) regardless of how
# long the chosen sequence is.
_CE_CHUNK = 1024

# Bind the ORIGINAL torch CE once, so the helper never calls the (monkey-patched) F.cross_entropy.
# We patch `_dpo_mod.F.cross_entropy`, but `_dpo_mod.F` IS torch.nn.functional (the same module
# object `F` refers to), so patching it also rebinds F.cross_entropy globally -- calling F.cross_entropy
# inside the helper would recurse infinitely (RecursionError). Use this captured reference instead.
_TORCH_CE = F.cross_entropy


def _chunked_cross_entropy(
    logits: torch.Tensor, labels: torch.Tensor, *, reduction: str = "mean", chunk: int = _CE_CHUNK, **kwargs
) -> torch.Tensor:
    """Token cross-entropy identical to F.cross_entropy(logits, labels, reduction=...), but
    computed in row-chunks so the full [N, vocab] fp32 softmax is never materialized at once.

    RPO's `sft` loss term (trl dpo_trainer.py:1495) calls F.cross_entropy on the FULL selected
    chosen-token logits [N, V]; F.cross_entropy upcasts to fp32 and retains an [N, V] softmax for
    backward -- ~3.48GB for a 6145-token sequence at V=151936, which OOMs the 40GB A100s (the
    RPO-specific excess over plain DPO's cheap selective_log_softmax). Summing per-row CE over
    chunks gives the exact same total/mean (and exact same gradients), with peak memory bounded by
    `chunk`. Extra CE kwargs (weight/ignore_index/label_smoothing) are forwarded; TRL's call uses
    defaults + the default reduction="mean". Uses _TORCH_CE (the un-patched torch CE) to avoid
    recursing into itself through the module-level monkey-patch.
    """
    n = logits.shape[0]
    if n == 0:
        return logits.sum() * 0.0  # degenerate empty selection -> 0 loss (won't occur in practice)
    total = logits.new_zeros(())
    for s in range(0, n, chunk):
        # reduction="sum" per chunk so chunks are additive; combine to match the requested reduction.
        total = total + _TORCH_CE(logits[s : s + chunk], labels[s : s + chunk], reduction="sum", **kwargs)
    if reduction == "sum":
        return total
    if reduction == "none":
        # rare; fall back to a full (unchunked) call to preserve exact per-element shape/semantics.
        return _TORCH_CE(logits, labels, reduction="none", **kwargs)
    return total / n  # "mean" (TRL's default)


class WSDDecayStepsMixin:
    """Inject the absolute `num_decay_steps` a warmup-stable-decay schedule requires.

    transformers' `get_wsd_schedule` takes `num_decay_steps` as a required positional arg with
    NO default, and `Trainer.create_scheduler` forwards only `num_warmup_steps` /
    `num_training_steps` -- everything else must come from `args.lr_scheduler_kwargs`. So without
    this, `lr_scheduler_type="warmup_stable_decay"` hard-errors.

    We compute it HERE (not in the config) because only at `create_scheduler` time does the
    framework hand us the resolved `num_training_steps` (from dataset size / grad-accum / epochs).
    `num_decay_steps = round(args.wsd_decay_ratio * num_training_steps)`; the stable phase then
    auto-fills the remainder (`total - warmup - decay`). No-op for any other scheduler type.
    """

    def create_scheduler(self, num_training_steps, optimizer=None):
        if self.lr_scheduler is None and self.args.lr_scheduler_type == "warmup_stable_decay":
            ratio = float(getattr(self.args, "wsd_decay_ratio", 0.1))
            warmup = self.args.get_warmup_steps(num_training_steps)
            # keep warmup + decay < total so the stable phase is non-negative
            max_decay = max(1, num_training_steps - warmup - 1)
            n_decay = min(max_decay, max(1, round(ratio * num_training_steps)))
            kw = dict(self.args.lr_scheduler_kwargs or {})
            kw.setdefault("num_decay_steps", n_decay)
            self.args.lr_scheduler_kwargs = kw
        return super().create_scheduler(num_training_steps, optimizer)


class WSDSFTTrainer(WSDDecayStepsMixin, SFTTrainer):
    """SFTTrainer (RFT arm) with the WSD num_decay_steps injection."""


class MaskedDPOTrainer(WSDDecayStepsMixin, DPOTrainer):
    """DPOTrainer with assistant-only loss + length-normalized, per-dataset eval metrics.

    The eval_dataset dict keys ARE the display names used in metric prefixes (e.g.
    {"acereason": ds_id, "aime": ds_aime, "hmmt": ds_hmmt}). The current key is tracked in
    `evaluate()` so `log()` and the length-normalized recompute prefix correctly.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        ensure_generation_markers(self._tokenizer)
        old = self.data_collator
        self.data_collator = AssistantMaskedPreferenceCollator(
            pad_token_id=old.pad_token_id,
            max_length=old.max_length,
            truncation_mode=old.truncation_mode,
            pad_to_multiple_of=old.pad_to_multiple_of,
        )
        self._eval_ds_name = None  # set during evaluate() for per-dataset metric naming

    # ---- assistant masking ----

    def _set_signature_columns_if_needed(self):
        super()._set_signature_columns_if_needed()
        for c in _MASK_COLUMNS:
            if c not in self._signature_columns:
                self._signature_columns.append(c)

    def _prepare_dataset(self, dataset, processing_class, args, dataset_name):
        ensure_generation_markers(processing_class)
        remove = [c for c in dataset.column_names if c not in _MASK_COLUMNS]
        map_kwargs = {}
        try:
            map_kwargs["num_proc"] = args.dataset_num_proc
        except AttributeError:
            pass
        dataset = dataset.map(
            lambda ex: tokenize_pair_with_masks(processing_class, ex),
            remove_columns=remove,
            desc=f"Tokenizing+masking {dataset_name}",
            **map_kwargs,
        )
        return dataset

    # ---- per-dataset naming: capture the current eval dataset key ----

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        # HF/TRL recurse into evaluate() once per key for a dict eval_dataset. We record the
        # key here so log() + the _norm recompute can prefix custom metrics per dataset,
        # sidestepping TRL's hardcoded `eval_` + `_metrics.clear()` collision.
        if isinstance(eval_dataset, dict):
            return super().evaluate(eval_dataset, ignore_keys, metric_key_prefix)
        # Single-dataset call (possibly from the dict recursion): metric_key_prefix carries
        # the name as "eval_<key>"; strip the leading "eval_" to get the display name.
        name = metric_key_prefix[len("eval_") :] if metric_key_prefix.startswith("eval_") else None
        self._eval_ds_name = name
        try:
            return super().evaluate(eval_dataset, ignore_keys, metric_key_prefix)
        finally:
            self._eval_ds_name = None

    # ---- length-normalized metrics (eval only; rank-symmetric inside the eval loop) ----

    def _compute_loss(self, model, inputs, return_outputs=False):
        # MEMORY FIX for the RPO `sft` term: TRL's sft loss calls F.cross_entropy on the full
        # [N_chosen_tokens, vocab] logits (dpo_trainer.py:1495), which retains a full-vocab fp32
        # softmax for backward (~3.48GB for a 6145-token sequence at vocab=151936) -> OOMs the 40GB
        # A100s on long multi-model sequences. The buffer is a per-sequence ACTIVATION, so more GPUs
        # do NOT shard it. Swap the trainer's single F.cross_entropy call site (the sft branch) for a
        # row-chunked, numerically-identical version, so peak memory is bounded by _CE_CHUNK.
        _orig_ce = _dpo_mod.F.cross_entropy
        _dpo_mod.F.cross_entropy = _chunked_cross_entropy
        try:
            out = super()._compute_loss(model, inputs, return_outputs=return_outputs)
        finally:
            _dpo_mod.F.cross_entropy = _orig_ce
        # Only add _norm metrics during EVALUATION (training pays nothing). This runs inside
        # prediction_step -> compute_loss, identically on every rank, so it's collective-safe.
        if not model.training:
            try:
                self._log_norm_metrics(model, inputs)
            except Exception as e:  # never let a diagnostic break eval
                if self.accelerator.is_main_process:
                    print(f"[MaskedDPOTrainer] _norm metrics skipped: {type(e).__name__}: {e}")
        return out

    @torch.no_grad()
    def _log_norm_metrics(self, model, inputs):
        """Append length-normalized logps/KL/margin to self._metrics['eval'].

        Recomputes per-sequence summed logps from one forward (eval batch), divides each by
        its completion (assistant) length -> per-token mean, then macro-averages over the
        batch's sequences. `mode` is 'eval' here. One extra forward at eval only.
        """
        mode = "eval"
        model_kwargs = {
            k: v for k, v in inputs.items() if k not in {"completion_mask", "ref_chosen_logps", "ref_rejected_logps"}
        }
        logits = model(**model_kwargs).logits
        cm = inputs["completion_mask"]
        shift_labels = inputs["input_ids"][..., 1:]
        shift_cm = cm[..., 1:]
        per_tok = selective_log_softmax(logits[..., :-1, :], shift_labels)
        per_tok = per_tok * shift_cm  # zero non-assistant tokens
        seq_sum = per_tok.sum(dim=1)  # summed logp per sequence
        seq_len = shift_cm.sum(dim=1).clamp(min=1)  # assistant-token count per sequence
        seq_norm = seq_sum / seq_len  # per-token mean logp per sequence
        chosen_norm, rejected_norm = seq_norm.chunk(2, dim=0)

        # ref logps: precomputed (in inputs) or from a live ref forward.
        if "ref_chosen_logps" in inputs and "ref_rejected_logps" in inputs:
            # precomputed values are token-SUMMED; normalize by the same lengths.
            clen, rlen = seq_len.chunk(2, dim=0)
            ref_chosen_norm = inputs["ref_chosen_logps"] / clen
            ref_rejected_norm = inputs["ref_rejected_logps"] / rlen
        elif self.ref_model is not None:
            ref_logits = self.ref_model(**model_kwargs).logits
            ref_per_tok = selective_log_softmax(ref_logits[..., :-1, :], shift_labels) * shift_cm
            ref_seq_norm = ref_per_tok.sum(dim=1) / seq_len
            ref_chosen_norm, ref_rejected_norm = ref_seq_norm.chunk(2, dim=0)
        else:
            ref_chosen_norm = ref_rejected_norm = None

        def _log(key, val):
            self._metrics[mode][key].append(self.accelerator.gather(val).mean().item())

        _log("logps/chosen_norm", chosen_norm)
        _log("logps/rejected_norm", rejected_norm)
        _log("logps/diff_norm", chosen_norm - rejected_norm)
        if ref_chosen_norm is not None:
            kl_chosen = chosen_norm - ref_chosen_norm
            kl_rejected = rejected_norm - ref_rejected_norm
            _log("kl/chosen_norm", kl_chosen)
            _log("kl/rejected_norm", kl_rejected)
            _log("rewards/margins_norm", self.beta * (kl_chosen - kl_rejected))

    # ---- per-dataset prefixing: mirror TRL's log() but honor _eval_ds_name ----

    def log(self, logs: Dict[str, float], start_time: float | None = None) -> None:
        mode = "train" if self.model.training else "eval"
        metrics = {key: sum(val) / len(val) for key, val in self._metrics[mode].items()}
        if mode == "eval":
            # Prefix with the current eval dataset's display name so id/ood metrics don't
            # collide under a single `eval_` key (TRL's default) -> eval_acereason_..., etc.
            name = self._eval_ds_name
            prefix = f"eval_{name}_" if name else "eval_"
            metrics = {f"{prefix}{k}": v for k, v in metrics.items()}
        logs.update(metrics)
        # NOTE: skip TRL's own log() (it re-prefixes with a bare 'eval_'); call the grandparent.
        super(DPOTrainer, self).log(logs, start_time)
        self._metrics[mode].clear()


# ------------------------------------------------------- RFT diff callback


class RFTLogpDiffCallback(TrainerCallback):
    """Log per-distribution logp_correct / logp_incorrect / logp_diff for RFT (SFT).

    Correct and incorrect are SEPARATE eval datasets named `<dist>_correct` / `<dist>_incorrect`
    (dist in dist_names, e.g. acereason/aime/hmmt). TRL logs `eval_<name>_loss` per set (mean
    per-token assistant NLL). We read those from state.log_history after each evaluation and
    log logp = -loss and the diff. Arithmetic only -- no forwards, no collectives.
    """

    def __init__(self, dist_names: List[str]):
        self.dist_names = dist_names

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        # metrics for the just-evaluated subset are in `metrics`; earlier subsets are in
        # state.log_history. Merge the latest known loss per subset.
        losses: Dict[str, float] = {}
        for record in state.log_history:
            for k, v in record.items():
                if k.endswith("_loss") and k.startswith("eval_"):
                    losses[k] = v
        if metrics:
            losses.update({k: v for k, v in metrics.items() if k.endswith("_loss")})

        logs: Dict[str, float] = {}
        for dist in self.dist_names:
            lc = losses.get(f"eval_{dist}_correct_loss")
            li = losses.get(f"eval_{dist}_incorrect_loss")
            if lc is not None:
                logs[f"eval_{dist}_logp_correct"] = -lc
            if li is not None:
                logs[f"eval_{dist}_logp_incorrect"] = -li
            if lc is not None and li is not None:
                logs[f"eval_{dist}_logp_diff"] = (-lc) - (-li)  # correct - incorrect
        if logs:
            trainer = getattr(self, "trainer", None)
            if trainer is not None:
                trainer.log(logs)


# ------------------------------------------------------- cross-version config eval-fix


def patch_config_for_eval(ckpt_dir: str | Path) -> List[str]:
    """Make a just-saved config.json safe for transformers-4.x consumers (compat shim).

    transformers 5.x serializes RoPE under `rope_parameters` and DROPS the legacy top-level
    `rope_theta`, so a transformers-4.x consumer silently falls back to rope_theta=10000 and
    corrupts all generation. Inert for our unified transformers-5 stack; it protects checkpoints
    shared with older ones. Copies rope_parameters.rope_theta up to a top-level `rope_theta`, sets
    `dtype` -> "bfloat16" if float32 (sparing a dtype-less `from_pretrained` a full fp32 load; disk
    weights stay fp32), and KEEPS `rope_parameters` as the transformers-5 source of truth.
    Idempotent; returns the applied actions (empty if nothing to do). No .orig backup -- these are
    fresh saves.
    """
    cfg_path = Path(ckpt_dir) / "config.json"
    if not cfg_path.is_file():
        return []
    cfg = json.loads(cfg_path.read_text())
    actions: List[str] = []
    rp = cfg.get("rope_parameters")
    if isinstance(rp, dict) and "rope_theta" not in cfg and rp.get("rope_theta") is not None:
        cfg["rope_theta"] = rp["rope_theta"]
        actions.append(f"add top-level rope_theta={rp['rope_theta']}")
    if cfg.get("dtype") == "float32":
        cfg["dtype"] = "bfloat16"
        actions.append("dtype float32 -> bfloat16")
    if actions:
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
    return actions


class SaveConfigEvalFixCallback(TrainerCallback):
    """After each checkpoint save, add the legacy-compat config keys (see patch_config_for_eval;
    inert for our unified transformers-5 stack, protects transformers-4.x consumers). Main process
    only, so concurrent ranks never race the same file. on_save fires AFTER _save_checkpoint has
    written config.json, so the file always exists.
    """

    def on_save(self, args, state, control=None, **kwargs):
        if not getattr(state, "is_world_process_zero", True):
            return control
        ckpt_dir = Path(args.output_dir) / f"{PREFIX_CHECKPOINT_DIR}-{state.global_step}"
        actions = patch_config_for_eval(ckpt_dir)
        if actions:
            print(f"[SaveConfigEvalFixCallback] {ckpt_dir.name}: {'; '.join(actions)}")
        return control
