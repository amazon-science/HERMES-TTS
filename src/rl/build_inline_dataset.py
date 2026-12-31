#!/usr/bin/env python
"""Build the INLINE (no-harness) GRPO datasets from an existing RL parquet.

Two things this fixes, both of which would otherwise silently invalidate the baseline:

1. TRAIN/EVAL PROMPT PARITY. The RL parquets carry the BARE problem text, because the delegation
   harness builds its own root prompt at rollout time. Inline has no harness, so the prompt the
   model trains on is whatever the parquet says -- and if that differs from what
   `harness/single_shot.py` sends at eval time, the reported avg@16 measures a prompt the model
   never trained on. So the instruction suffix is read OUT OF single_shot.py itself (parsed from the
   source with `ast`, no import, so this stays free of the vllm dependency) rather than copied.
   The rendered prompt is therefore byte-identical to single_shot's by construction.

2. OVERLONG PROMPTS. verl 0.7's RLHFDataset.__getitem__ no longer tokenizes (chat templating moved
   into the AgentLoop), so `data.truncation` is dead on this path and `SingleTurnAgentLoop` does not
   truncate prompt_ids either -- it hands them straight to `tokenizer.pad(padding="max_length")`,
   which PADS but never TRUNCATES. A prompt longer than `prompt_length` therefore keeps its own
   length and `AgentLoopWorker._postprocess`'s `torch.cat(..., dim=0)` dies on the shape mismatch
   MID-RUN. We drop those rows HERE, so the parquet that trains is exactly the parquet on disk and
   the drop is recorded in a manifest instead of happening invisibly inside verl's own filter.

   Measured on the 5,239-row stage-1 release (prompt tokens: median 106, p95 255, p99 880, max 2191):
       --max_prompt_length 1024 -> 5,194 kept (45 dropped)
       --max_prompt_length  512 -> 5,126 kept (113 dropped)   <- what the baseline ships
   512 is the shipped cap because verl's prompt/response split is STATIC: every token reserved for
   prompts is taken out of generation, and vLLM already generates
   `response_length + prompt_length - len(prompt_ids)` tokens which SingleTurnAgentLoop then slices
   to `response_length`. Reserving 1024 for a median-106-token prompt therefore throws away ~918
   already-generated tokens per long rollout; 512 hands 512 of them back as response budget.

   The keep rule is verl's, character for character (verl/utils/dataset/rl_dataset.py:255):
       len(tokenizer.apply_chat_template(prompt, add_generation_prompt=True)) <= max_prompt_length
   so leaving `data.filter_overlong_prompts=true` on in the config is a belt-and-braces no-op.

Usage (from src/, under .venv_verl):
  python rl/build_inline_dataset.py \
      --src rl/data/reasoning_cache_stage1_train_release.parquet \
      --out rl/data/inline_stage1_train_release_p512.parquet --max_prompt_length 512
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

SRC = Path(__file__).resolve().parents[1]
SINGLE_SHOT = SRC / "harness" / "single_shot.py"


def instruction_from_single_shot(path: Path = SINGLE_SHOT) -> str:
    """The INSTRUCTION literal from harness/single_shot.py, parsed (not imported).

    single_shot.py imports vllm at module scope, so importing it here would drag the whole engine in
    for one string. Parsing the AST keeps ONE source of truth without the dependency.
    """
    tree = ast.parse(path.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "INSTRUCTION":
                    value = ast.literal_eval(node.value)
                    if not isinstance(value, str) or not value.strip():
                        raise ValueError(f"INSTRUCTION in {path} is not a non-empty string literal")
                    return value
    raise ValueError(f"no module-level INSTRUCTION assignment found in {path}")


def user_content(problem: str, instruction: str) -> str:
    """EXACTLY single_shot.py's `user_content`: f"{problem}\\n\\n{INSTRUCTION}"."""
    return f"{problem}\n\n{instruction}"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def problem_text(prompt) -> str:
    """The bare problem out of a 1-message user prompt; refuses anything else."""
    msgs = list(prompt)
    if len(msgs) != 1:
        raise ValueError(f"expected a 1-message prompt, got {len(msgs)} messages")
    if msgs[0]["role"] != "user":
        raise ValueError(f"expected a single user message, got role={msgs[0]['role']!r}")
    return msgs[0]["content"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True, help="source RL parquet (bare-problem prompts)")
    ap.add_argument("--out", type=Path, required=True, help="destination inline parquet")
    # __file__-relative, like SRC/SINGLE_SHOT above, so the script works from any CWD. A CWD-relative
    # default would fall through to a Hub lookup for the repo id "rl/prepared/base_qwen3_4b" and fail
    # with a 404 instead of "tokenizer dir not found".
    ap.add_argument("--tokenizer", type=str, default=str(SRC / "rl" / "prepared" / "base_qwen3_4b"))
    ap.add_argument(
        "--max_prompt_length",
        type=int,
        default=512,
        help="verl's data.max_prompt_length; rows whose templated prompt exceeds it are dropped",
    )
    ap.add_argument("--manifest", type=Path, default=None, help="default: <out>.manifest.json")
    args = ap.parse_args()

    instruction = instruction_from_single_shot()
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    src = pd.read_parquet(args.src)
    if len(src) == 0:
        raise SystemExit(f"source parquet has 0 rows: {args.src}")

    rows, lengths, dropped = [], [], []
    for i, row in enumerate(src.itertuples(index=False)):
        d = row._asdict()
        prompt = [{"role": "user", "content": user_content(problem_text(d["prompt"]), instruction)}]
        # verl's own keep rule, verbatim (rl_dataset.py maybe_filter_out_long_prompts)
        ids = tok.apply_chat_template(prompt, add_generation_prompt=True)
        n_tok = len(ids["input_ids"] if isinstance(ids, Mapping) else ids)  # transformers 5 returns a dict
        lengths.append(n_tok)
        if n_tok > args.max_prompt_length:
            dropped.append({"src_index": i, "prompt_tokens": n_tok})
            continue

        extra = dict(d["extra_info"]) if d.get("extra_info") is not None else {}
        extra.setdefault("index", i)
        extra.setdefault("problem_id", str(i))
        extra.setdefault("answer", str(dict(d["reward_model"])["ground_truth"]))
        extra["src_index"] = i
        rows.append(
            {
                "data_source": d["data_source"],
                "prompt": prompt,
                "ability": d["ability"],
                "reward_model": dict(d["reward_model"]),
                "extra_info": extra,
            }
        )

    if not rows:
        raise SystemExit(
            f"every one of the {len(src)} rows exceeded --max_prompt_length {args.max_prompt_length}; "
            "refusing to write an empty parquet"
        )
    out = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)

    lengths_sorted = sorted(lengths)

    def pct(p: float) -> int:
        idx = min(len(lengths_sorted) - 1, max(0, int(p / 100 * len(lengths_sorted))))
        return int(lengths_sorted[idx])

    manifest = {
        "built_by": "rl/build_inline_dataset.py",
        "purpose": "inline (no-harness) GRPO baseline: prompts match inference/single_shot.py exactly",
        "src": str(args.src),
        "src_sha256": sha256_file(args.src),
        "src_rows": int(len(src)),
        "out": str(args.out),
        "out_sha256": sha256_file(args.out),
        "out_rows": int(len(out)),
        "tokenizer": args.tokenizer,
        "max_prompt_length": args.max_prompt_length,
        "instruction": instruction,
        "instruction_sha256": hashlib.sha256(instruction.encode()).hexdigest(),
        "instruction_source": str(SINGLE_SHOT.relative_to(SRC)),
        "prompt_tokens": {
            "min": int(lengths_sorted[0]),
            "median": pct(50),
            "p99": pct(99),
            "max": int(lengths_sorted[-1]),
        },
        "dropped_overlong": {"count": len(dropped), "rows": dropped},
    }
    manifest_path = args.manifest or Path(str(args.out) + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    print(f"{args.src} -> {args.out}")
    print(f"  rows {len(src)} -> {len(out)}  (dropped {len(dropped)} with prompt > {args.max_prompt_length} tokens)")
    print(f"  prompt tokens: min {lengths_sorted[0]} median {pct(50)} p99 {pct(99)} max {lengths_sorted[-1]}")
    print(f"  manifest: {manifest_path}")


if __name__ == "__main__":
    main()
