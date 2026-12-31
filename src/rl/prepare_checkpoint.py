"""Build a verl-loadable model dir from a Stage I checkpoint saved by TRL / transformers 5.14.

The GRPO env `.venv_verl` runs transformers 4.57. Two cross-version facts drive this script:

  - config.json and the weights already load correctly under 4.57: SaveConfigEvalFixCallback
    (sft/trainer_ext.py) writes a legacy top-level ``rope_theta`` next to the 5.x nested
    ``rope_parameters``, so 4.57 reads rope_theta=5e6, not the 10000 default. Weights are stock
    Qwen3 keys (399/399 match). Both are copied unchanged.

  - tokenizer_config.json crashes under 4.57: transformers 5.14 serialises ``extra_special_tokens``
    as a list, and 4.57 calls ``.keys()`` on it ("'list' object has no attribute 'keys'"). verl loads
    the tokenizer from ``model.path`` at startup, so a raw checkpoint path aborts the Ray job. The
    checkpoint's tokenizer files are replaced by the base Qwen3-4B-Instruct-2507 tokenizer
    (byte-identical vocab and merges), which loads under 4.57.

The checkpoint's ``chat_template.jinja`` (the training variant with ``{% generation %}`` markers) is
kept, so rendering with ``return_assistant_tokens_mask=True`` yields the assistant-token mask.
transformers' apply_chat_template handles the generation tags; only raw-Jinja consumers choke on them.

verl sets vLLM's ``max_model_len`` to ``max_position_embeddings``, which is 262144 for
Qwen3-4B-Instruct-2507; that KV cache does not fit a 40GB A100, so ``--max_pos`` clamps it, e.g. to 8192.

Output dir = checkpoint config and weights + base tokenizer + checkpoint chat template. Point the GRPO
config's ``actor_rollout_ref.model.path`` at it. Run under .venv_verl (CPU-only):
    .venv_verl/bin/python rl/prepare_checkpoint.py --max_pos 8192 \
        --checkpoint sft/outputs/runs/mh4_arm4_mixed_all/checkpoint-684 \
        --base_tokenizer Qwen/Qwen3-4B-Instruct-2507 \
        --output rl/prepared/mh4_arm4_all_s0_ckpt684

Base-model arm (GRPO with no Stage I): pass the base model as ``--checkpoint`` and take the template
from a Stage I checkpoint with ``--template_from``. The stock Qwen3 chat template has no
``{% generation %}`` tags, so the assistant mask, and with it the advantage mask, would be empty. The
base config carries ``rope_theta=5e6`` natively, so it needs no legacy key.
    .venv_verl/bin/python rl/prepare_checkpoint.py \
        --checkpoint <your HF cache>/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/<hash> \
        --template_from sft/outputs/runs/mh4_arm4_mixed_all/checkpoint-684 \
        --max_pos 8192 --output rl/prepared/base_qwen3_4b
"""

import argparse
import json
import shutil
from pathlib import Path

# checkpoint files copied through unchanged (config + generation config)
_MODEL_FILES = ("config.json", "generation_config.json")
# any safetensors shard(s) + index
_WEIGHT_GLOBS = ("model*.safetensors", "*.safetensors.index.json")
# tokenizer files taken from the BASE model (NOT the checkpoint) to dodge the 5.14->4.57 crash
_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
)


def prepare(
    checkpoint: Path,
    base_tokenizer: str,
    output: Path,
    keep_ckpt_template: bool = True,
    template_from: Path | None = None,
    max_pos: int | None = None,
):
    from transformers import AutoTokenizer

    output.mkdir(parents=True, exist_ok=True)

    # 1. model weights + config from the checkpoint (= the base model, for the RL-zero arm)
    for name in _MODEL_FILES:
        src = checkpoint / name
        if src.exists():
            shutil.copy2(src, output / name)
            print(f"  copied checkpoint {name}")
    n_weight = 0
    for pat in _WEIGHT_GLOBS:
        for src in checkpoint.glob(pat):
            shutil.copy2(src, output / src.name)
            n_weight += 1
            print(f"  copied checkpoint {src.name}")
    if n_weight == 0:
        raise SystemExit(f"no safetensors weights found under {checkpoint}")

    # 1b. optionally clamp max_position_embeddings (base Qwen3 ships 262144; verl forces vLLM
    #     max_model_len = max_position_embeddings, which won't fit a 40GB A100 KV cache).
    if max_pos is not None:
        cfg_path = output / "config.json"
        cfg = json.loads(cfg_path.read_text())
        old = cfg.get("max_position_embeddings")
        if old != max_pos:
            cfg["max_position_embeddings"] = max_pos
            cfg_path.write_text(json.dumps(cfg, indent=2))
            print(f"  patched max_position_embeddings {old} -> {max_pos}")
        else:
            print(f"  max_position_embeddings already {max_pos}")

    # 2. tokenizer from the BASE model (resolve the local snapshot, then copy its files in)
    base_tok = AutoTokenizer.from_pretrained(base_tokenizer)
    base_dir = Path(base_tok.name_or_path)
    if not (base_dir.exists() and (base_dir / "tokenizer.json").exists()):
        # name_or_path may be the repo id; fall back to save_pretrained
        base_tok.save_pretrained(output)
        print(f"  wrote base tokenizer via save_pretrained ({base_tokenizer})")
    else:
        for name in _TOKENIZER_FILES:
            src = base_dir / name
            if src.exists():
                shutil.copy2(src, output / name)
                print(f"  copied base tokenizer {name}")

    # 3. chat template: keep the {% generation %} training variant (enables
    #    return_assistant_tokens_mask). apply_chat_template reads chat_template.jinja if present.
    #    For the base arm, --template_from points at a Stage I checkpoint that has the generation
    #    tags (the raw base template does not), while weights/config come from --checkpoint (base).
    if keep_ckpt_template:
        tmpl_dir = template_from or checkpoint
        src = tmpl_dir / "chat_template.jinja"
        if src.exists():
            shutil.copy2(src, output / "chat_template.jinja")
            print(f"  copied chat_template.jinja from {tmpl_dir} (training {{% generation %}} variant)")
        else:
            print(f"  WARNING: {tmpl_dir} has no chat_template.jinja; using base tokenizer template")

    return output


def verify(output: Path, max_pos: int | None = None):
    """Load the prepared dir under the CURRENT env and assert it is training-ready."""
    from transformers import AutoConfig, AutoTokenizer

    ok = True
    cfg = AutoConfig.from_pretrained(output)
    rope = getattr(cfg, "rope_theta", None)
    print(
        f"\n[verify] model_type={cfg.model_type} rope_theta={rope} "
        f"max_position_embeddings={cfg.max_position_embeddings} "
        f"hidden={cfg.hidden_size} dtype={getattr(cfg, 'torch_dtype', getattr(cfg, 'dtype', None))}"
    )
    if rope != 5000000:
        print(f"[verify] FAIL: rope_theta={rope} (expected 5000000 — cross-version RoPE skew!)")
        ok = False
    if max_pos is not None and cfg.max_position_embeddings != max_pos:
        print(
            f"[verify] FAIL: max_position_embeddings={cfg.max_position_embeddings} (expected {max_pos} "
            f"— verl forces vLLM max_model_len to this; unpatched 262144 won't fit)"
        )
        ok = False

    tok = AutoTokenizer.from_pretrained(output)
    print(f"[verify] tokenizer OK: vocab={tok.vocab_size} eos={tok.eos_token_id} pad={tok.pad_token_id}")

    # 3-turn root conversation; assert the {% generation %} mask marks assistant tokens only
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
        if am is None:
            print("[verify] FAIL: no assistant_masks (template lacks {% generation %})")
            ok = False
        else:
            print(
                f"[verify] assistant_masks OK: {sum(am)}/{len(am)} tokens flagged assistant "
                f"(the 3 root answering turns A1+A2+A3)"
            )
            if sum(am) == 0:
                print("[verify] FAIL: zero assistant tokens flagged")
                ok = False
    except Exception as e:
        print(f"[verify] FAIL: apply_chat_template with return_assistant_tokens_mask: {type(e).__name__}: {e}")
        ok = False

    print(f"\n[verify] {'PASS — prepared dir is training-ready' if ok else 'FAIL — do not train on this dir'}")
    return ok


def main():
    ap = argparse.ArgumentParser(description="Prepare a TRL/tfmrs-5 checkpoint for verl-0.7 GRPO under .venv_verl.")
    ap.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="weights+config source: a warm_up checkpoint, OR the raw base model for the RL-zero arm",
    )
    ap.add_argument(
        "--base_tokenizer",
        type=str,
        default="Qwen/Qwen3-4B-Instruct-2507",
        help="base model whose tokenizer files replace the checkpoint's (fixes 5.14->4.57 crash)",
    )
    ap.add_argument(
        "--template_from",
        type=Path,
        default=None,
        help="dir to take chat_template.jinja from (with {%% generation %%}); defaults to --checkpoint. "
        "For the base arm, point at a warmed checkpoint since the raw base template lacks the tags.",
    )
    ap.add_argument(
        "--max_pos",
        type=int,
        default=None,
        help="clamp max_position_embeddings (verl forces vLLM max_model_len to it); use 8192 for the base model",
    )
    ap.add_argument("--output", type=Path, required=True, help="prepared model dir for the GRPO config's model.path")
    ap.add_argument(
        "--use_base_chat_template",
        action="store_true",
        help="use the base tokenizer's inference template instead of the checkpoint's {%% generation %%} one",
    )
    ap.add_argument("--verify_only", action="store_true", help="skip build; just verify an existing output dir")
    args = ap.parse_args()

    if not args.verify_only:
        prepare(
            args.checkpoint,
            args.base_tokenizer,
            args.output,
            keep_ckpt_template=not args.use_base_chat_template,
            template_from=args.template_from,
            max_pos=args.max_pos,
        )
    ok = verify(args.output, max_pos=args.max_pos)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
