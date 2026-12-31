"""Assemble an Olmo 3 model directory whose tokenizer already carries the {% generation %} markers.

train.py calls `masking.ensure_generation_markers` on the tokenizer, which is a NO-OP when the
template already has the markers but otherwise calls TRL's `get_training_chat_template` -- and that
RAISES for Olmo 3 ("patching is not supported for this template"), so a stock Olmo 3 path would abort
training. Rather than touch train.py (shared with every Qwen arm), hand it the released Olmo 3
snapshot with ONE substitution: the chat template is the hand-marked, byte-identical one verified by
build_olmo3_training_tokenizer.py. `ensure_generation_markers` then short-circuits and the recipe runs
unmodified.

Weights are SYMLINKED rather than copied, so the directory costs kilobytes; everything else is a real
copy, so it is self-describing.

Asserts before finishing:
  - the assembled tokenizer's template HAS generation markers, and ensure_generation_markers() is a no-op
  - the assembled tokenizer renders byte-identically to the released snapshot tokenizer
  - config.json still declares model_type olmo3 / Olmo3ForCausalLM
  - every weight shard in the index resolves through its symlink
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

# The revision is pinned because it names the exact Olmo 3 release these results were produced against,
# but it sits in whichever HF cache you use, so `--snapshot` is how you point at yours. The other two
# default inside the tree, so the documented chain (build_olmo3_training_tokenizer.py -> this script ->
# configs/olmo3_7b_it_mh4arm4.yaml) resolves with no paths to edit.
_SFT_DIR = Path(__file__).resolve().parent
SNAPSHOT = Path(
    "~/.cache/huggingface/hub/models--allenai--Olmo-3-7B-Instruct/snapshots/6e5971d9eba42665f5bd5a0fcf047f299ce1dccc"
).expanduser()
MARKED_TOK = _SFT_DIR / "outputs" / "olmo3" / "tok_training" / "Olmo-3-7B-Instruct"
OUT = _SFT_DIR / "outputs" / "olmo3" / "model_marked" / "Olmo-3-7B-Instruct"

COPY_FROM_SNAPSHOT = [
    "config.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
]
# tokenizer files come from the MARKED dir and must win over the snapshot's
COPY_FROM_MARKED = ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]
SYMLINK_GLOBS = ["*.safetensors"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--snapshot", type=Path, default=SNAPSHOT, help="released Olmo 3 snapshot in your HF cache")
    ap.add_argument("--marked-tokenizer", type=Path, default=MARKED_TOK)
    args = ap.parse_args()
    out = args.out
    snapshot = args.snapshot
    marked_tok = args.marked_tokenizer

    if not snapshot.is_dir():
        raise SystemExit(f"Olmo 3 snapshot missing: {snapshot} (pass --snapshot pointing at your HF cache)")
    if not marked_tok.is_dir():
        raise SystemExit(f"marked tokenizer missing: {marked_tok} (run build_olmo3_training_tokenizer.py first)")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    for name in COPY_FROM_SNAPSHOT:
        src = snapshot / name
        if src.is_file():
            shutil.copy2(src, out / name)
            print(f"  copied  {name}")
    for name in COPY_FROM_MARKED:
        src = marked_tok / name
        if not src.is_file():
            raise SystemExit(f"marked tokenizer is missing {name}")
        shutil.copy2(src, out / name)
        print(f"  copied  {name}  (MARKED)")
    n_link = 0
    for pat in SYMLINK_GLOBS:
        for src in sorted(snapshot.glob(pat)):
            (out / src.name).symlink_to(src.resolve())
            n_link += 1
            print(f"  symlink {src.name} -> snapshot")
    if not n_link:
        raise SystemExit("no weight shards found to symlink")

    # ---------------------------------------------------------------- assertions
    import sys

    from transformers import AutoConfig, AutoTokenizer
    from trl.chat_template_utils import has_generation_markers

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from masking import ensure_generation_markers  # sft/masking.py

    cfg = AutoConfig.from_pretrained(out)
    assert cfg.model_type == "olmo3", f"model_type is {cfg.model_type}"
    assert "Olmo3ForCausalLM" in (cfg.architectures or []), cfg.architectures
    print(f"  [ok] config: {cfg.model_type} / {cfg.architectures}")

    tok = AutoTokenizer.from_pretrained(out)
    assert has_generation_markers(tok.chat_template), "assembled tokenizer LACKS generation markers"
    patched = ensure_generation_markers(tok)
    assert patched is False, "ensure_generation_markers tried to patch -- it must be a no-op"
    print("  [ok] generation markers present; ensure_generation_markers() is a no-op")

    ref = AutoTokenizer.from_pretrained(snapshot)
    msgs = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "U1"},
        {"role": "assistant", "content": "A1"},
        {"role": "user", "content": "U2"},
        {"role": "assistant", "content": "A2"},
    ]
    a = ref.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    b = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    assert a == b, f"render differs from released:\n{a!r}\n{b!r}"
    print("  [ok] render byte-identical to the released snapshot tokenizer")

    idx = json.loads((out / "model.safetensors.index.json").read_text())
    shards = sorted(set(idx["weight_map"].values()))
    for s in shards:
        p = out / s
        assert p.exists(), f"shard {s} does not resolve"
    print(f"  [ok] all {len(shards)} weight shards resolve through symlinks")

    print(f"\nASSEMBLED -> {out}")
    print("Use it as the `model:` value in the Olmo warm-up config; train.py then needs no change.")


if __name__ == "__main__":
    main()
