"""Prepare the Olmo 3 Stage I checkpoint for verl-0.7 GRPO, with an Olmo-correct verification gate.

The build step is imported from rl/prepare_checkpoint.py, so the Olmo checkpoint receives the same
transformation as every Qwen arm: copy weights and config, clamp `max_position_embeddings`, swap in the
base model's tokenizer files (transformers 5.14 serialises `extra_special_tokens` as a list and 4.57
calls `.keys()` on it, which crashes verl's tokenizer load), and keep the checkpoint's
`{% generation %}` chat template.

Only the verify step is replaced, because the shared one expects Qwen's `rope_theta` of 5000000 and
Olmo 3's is 500000. Rather than weaken a gate that protects every Qwen arm, this file asserts the Olmo
values, restores the flat rope keys (`restore_legacy_rope`), and adds two checks the Qwen path does
not need: `rope_scaling` matches the released model, and the clamp is inert.

The clamp check: verl forces vLLM's `max_model_len` to `max_position_embeddings`, so the shared build
clamps it 65536 -> 8192 (Qwen: 262144 -> 8192). Olmo 3, unlike Qwen3, uses YaRN on its 8 full-attention
layers (`rope_scaling = {rope_type: yarn, factor: 8.0, original_max_position_embeddings: 8192,
attention_factor: 1.2079...}`), and some YaRN implementations derive the interpolation ramp from
`max_position_embeddings`, so a clamp could silently change positional encoding on those layers. The
gate calls transformers' own YaRN initialiser on the unclamped and the clamped config and requires
`inv_freq` and `attention_scaling` to be bit-identical; if they differ, the run must not start.

The output does not train under the default recipe. Olmo 3 cannot use gradient checkpointing here: its
rotary tensors are recomputed in float32 where the forward saved them in bfloat16, and
`torch.utils.checkpoint` raises `CheckpointError` before the first optimizer step. Disabling it alone
runs out of memory at 8K on a 40 GiB card. Pass both:

    actor_rollout_ref.model.enable_gradient_checkpointing=false
    actor_rollout_ref.model.enable_activation_offload=true

Offloading activations to CPU replaces the recomputation, so no recomputed tensor is left to disagree.
With these, `tests/smoke_rl.sh` passes in 31 min on one 8xA100-40GB node (two steps, including engine
init); `actor.ulysses_sequence_parallel_size=2` also passes, in 42 min. Qwen needs neither override.

Usage:
  .venv_verl/bin/python rl/prepare_olmo_checkpoint.py \
      --checkpoint sft/outputs/runs/olmo3_7b_it_mh4arm4_s0/checkpoint-684 \
      --base_tokenizer allenai/Olmo-3-7B-Instruct \
      --max_pos 8192 \
      --output rl/prepared/olmo3_7b_it_rft_ep4
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# import the SHARED build logic so the transformation is identical to the Qwen arms
sys.path.insert(0, str(Path(str(Path(__file__).resolve().parents[2] / "src/rl"))))
from prepare_checkpoint import prepare  # noqa: E402

OLMO_ROPE_THETA = 500000
OLMO_EOS_WITH_TURN_END = 100265  # <|im_end|>, the turn terminator; must survive into the prepared dir


def restore_legacy_rope(output: Path, released: str) -> list[str]:
    """Write the transformers-4.x-readable FLAT rope keys into the prepared config.

    The Stage I checkpoint was saved by transformers 5.14.1, which serialises rope under the NESTED
    per-attention-type key `rope_parameters` and writes NO top-level `rope_theta` / `rope_scaling`.
    The verl env reads it with transformers 4.57.6, which does not understand `rope_parameters` and
    therefore falls back to its own defaults:

        prepared config as read by 4.57:  rope_theta=10000.0   rope_scaling=None
        released Olmo 3 values:           rope_theta=500000    rope_scaling={rope_type: yarn, ...}

    That is a 50x rope_theta error and the loss of YaRN on the 8 full-attention layers, and it is
    silent: the model loads, trains and produces plausible numbers.

    `sft/trainer_ext.py:patch_config_for_eval` lifts `rope_parameters.rope_theta` to a top-level key,
    but it is inert for Olmo and Gemma, whose `rope_parameters` is a nested per-attention-type dict
    with no top-level `rope_theta` to copy, so the restoration happens here.

    We take the values from the RELEASED config.json -- the authoritative source -- rather than
    reconstructing them from the nested dict, and we KEEP `rope_parameters` so a transformers-5
    consumer still reads the same thing. Both views then agree.
    """
    from transformers import AutoConfig

    rel_path = Path(AutoConfig.from_pretrained(released).name_or_path)
    if not (rel_path.exists() and (rel_path / "config.json").is_file()):
        import transformers

        rel_path = Path(transformers.utils.hub.cached_file(released, "config.json")).parent
    rel = json.loads((rel_path / "config.json").read_text())

    cfg_path = output / "config.json"
    cfg = json.loads(cfg_path.read_text())
    actions: list[str] = []
    for key in ("rope_theta", "rope_scaling"):
        want = rel.get(key)
        if want is None:
            raise SystemExit(f"released config has no {key}; refusing to guess")
        if cfg.get(key) != want:
            cfg[key] = want
            actions.append(f"restored {key}={json.dumps(want)[:80]}")
    if actions:
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
    for a in actions:
        print(f"  {a}")
    if not actions:
        print("  legacy rope keys already present")
    return actions


def verify_olmo(output: Path, max_pos: int, released: str) -> bool:
    from transformers import AutoConfig, AutoTokenizer

    ok = True
    cfg = AutoConfig.from_pretrained(output)
    rope = getattr(cfg, "rope_theta", None)
    scaling = getattr(cfg, "rope_scaling", None)
    print(
        f"\n[verify] model_type={cfg.model_type} arch={cfg.architectures} "
        f"rope_theta={rope} max_position_embeddings={cfg.max_position_embeddings} "
        f"hidden={cfg.hidden_size} vocab={cfg.vocab_size}"
    )
    print(f"[verify] rope_scaling={json.dumps(scaling)}")
    print(
        f"[verify] sliding_window={getattr(cfg, 'sliding_window', None)} "
        f"layer_types={len(getattr(cfg, 'layer_types', []) or [])} entries"
    )

    if cfg.model_type != "olmo3" or "Olmo3ForCausalLM" not in (cfg.architectures or []):
        print("[verify] FAIL: not an Olmo3ForCausalLM checkpoint")
        ok = False
    if rope != OLMO_ROPE_THETA:
        print(
            f"[verify] FAIL: rope_theta={rope} (expected {OLMO_ROPE_THETA} for Olmo 3 -- the shared "
            f"gate's 5000000 is the QWEN value)"
        )
        ok = False
    if cfg.max_position_embeddings != max_pos:
        print(
            f"[verify] FAIL: max_position_embeddings={cfg.max_position_embeddings} "
            f"(expected {max_pos}; verl forces vLLM max_model_len to this)"
        )
        ok = False

    # ---- the load-bearing check: rope must be untouched by the clamp -----------------------------
    rel_cfg = AutoConfig.from_pretrained(released)
    if json.dumps(getattr(rel_cfg, "rope_scaling", None), sort_keys=True) != json.dumps(scaling, sort_keys=True):
        print("[verify] FAIL: rope_scaling differs from the released model")
        ok = False
    else:
        print("[verify] rope_scaling byte-identical to the released model: OK")
    try:
        import torch
        from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

        rope_type = (scaling or {}).get("rope_type", "default")
        fn = ROPE_INIT_FUNCTIONS[rope_type]
        inv_a, scale_a = fn(rel_cfg, device="cpu")  # UNCLAMPED (max_pos 65536)
        inv_b, scale_b = fn(cfg, device="cpu")  # CLAMPED   (max_pos 8192)
        same_inv = torch.equal(inv_a, inv_b)
        same_scale = float(scale_a) == float(scale_b)
        print(
            f"[verify] YaRN init under clamp: rope_type={rope_type} "
            f"inv_freq identical={same_inv} attention_scaling {float(scale_a)}=={float(scale_b)} "
            f"-> {same_scale}"
        )
        if not (same_inv and same_scale):
            print(
                "[verify] FAIL: clamping max_position_embeddings CHANGED the rope parameters. "
                "Do not train on this dir -- positional encoding would differ from the RFT model."
            )
            ok = False
        else:
            print("[verify] clamp is inert for rope (frequencies and mscale unchanged): OK")
    except Exception as e:  # noqa: BLE001
        print(f"[verify] FAIL: could not evaluate the rope initialiser: {type(e).__name__}: {e}")
        ok = False

    # ---- tokenizer must load under THIS env (transformers 4.57) ---------------------------------
    try:
        tok = AutoTokenizer.from_pretrained(output)
        print(
            f"[verify] tokenizer OK: {type(tok).__name__} vocab={tok.vocab_size} "
            f"eos={tok.eos_token_id} pad={tok.pad_token_id}"
        )
    except Exception as e:  # noqa: BLE001
        print(f"[verify] FAIL: tokenizer load: {type(e).__name__}: {e}")
        return False

    # ---- the turn terminator must still be an eos, or rollouts will not stop at a turn ----------
    gpath = output / "generation_config.json"
    if gpath.is_file():
        g = json.loads(gpath.read_text())
        eos = g.get("eos_token_id")
        eos_l = eos if isinstance(eos, list) else [eos]
        if OLMO_EOS_WITH_TURN_END in eos_l:
            print(f"[verify] generation_config eos_token_id={eos} contains <|im_end|>: OK")
        else:
            print(
                f"[verify] FAIL: generation_config eos_token_id={eos} lacks "
                f"{OLMO_EOS_WITH_TURN_END} (<|im_end|>) -- harness turns would not terminate"
            )
            ok = False
    else:
        print("[verify] FAIL: no generation_config.json in the prepared dir")
        ok = False

    # ---- assistant mask from the {% generation %} template (verl needs it) ----------------------
    msgs = [
        {"role": "system", "content": "You are a meta-agent."},
        {"role": "user", "content": "U1 search"},
        {"role": "assistant", "content": "TASK: a"},
        {"role": "user", "content": "U2 verify\n### SUBAGENT RESULTS\nx"},
        {"role": "assistant", "content": "reason \\boxed{4}\nTASK: b"},
        {"role": "user", "content": "U3 report\n### SUBAGENT RESULTS\ny"},
        {"role": "assistant", "content": "final \\boxed{4}"},
    ]
    try:
        enc = tok.apply_chat_template(
            msgs, tokenize=True, return_dict=True, return_assistant_tokens_mask=True, add_generation_prompt=False
        )
        am = enc.get("assistant_masks")
        if not am or sum(am) == 0:
            print("[verify] FAIL: no/zero assistant_masks -- template lacks {% generation %}")
            ok = False
        else:
            n_spans = sum(1 for i, b in enumerate(am) if b == 1 and (i == 0 or am[i - 1] == 0))
            print(f"[verify] assistant_masks OK: {sum(am)}/{len(am)} tokens, {n_spans} spans (expect 3 = A1+A2+A3)")
            if n_spans != 3:
                print(f"[verify] FAIL: {n_spans} assistant spans, expected 3")
                ok = False
    except Exception as e:  # noqa: BLE001
        print(f"[verify] FAIL: apply_chat_template(return_assistant_tokens_mask): {type(e).__name__}: {e}")
        ok = False

    # ---- weights present and index-consistent ---------------------------------------------------
    idx = output / "model.safetensors.index.json"
    if idx.is_file():
        shards = sorted(set(json.loads(idx.read_text())["weight_map"].values()))
        missing = [s for s in shards if not (output / s).is_file()]
        print(f"[verify] {len(shards)} weight shards, missing={missing or 'none'}")
        if missing:
            ok = False
    else:
        n = len(list(output.glob("*.safetensors")))
        print(f"[verify] {n} safetensors file(s), no index")
        if n == 0:
            ok = False

    print(f"\n[verify] {'PASS -- prepared dir is training-ready' if ok else 'FAIL -- do not train on this dir'}")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--base_tokenizer", type=str, default="allenai/Olmo-3-7B-Instruct")
    ap.add_argument(
        "--released",
        type=str,
        default="allenai/Olmo-3-7B-Instruct",
        help="released model to compare rope_scaling against",
    )
    ap.add_argument("--max_pos", type=int, default=8192)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--verify_only", action="store_true")
    args = ap.parse_args()

    if not args.verify_only:
        prepare(
            args.checkpoint,
            args.base_tokenizer,
            args.output,
            keep_ckpt_template=True,
            template_from=args.checkpoint,
            max_pos=args.max_pos,
        )
        # MUST run after prepare(): the tfmrs-5 checkpoint carries only the nested rope_parameters,
        # so without this the verl env (tfmrs 4.57) silently reads rope_theta=10000 and no YaRN.
        restore_legacy_rope(args.output, args.released)
    ok = verify_olmo(args.output, args.max_pos, args.released)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
