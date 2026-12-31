"""Single-shot inference worker (Bedrock/Claude) — the Bedrock twin of single_shot.py.

Measures RAW inline math reasoning on a teacher (Sonnet 5) in ONE turn, no delegation harness:

    <problem>\n\nPlease reason step by step, and put your final answer within \\boxed{}.

Two uses: an inline CEILING on the eval sets at high N (what a strong teacher scores single-shot),
and inline TRAINING data on the train problems at low N, filtered by correctness and kept as SFT
targets.

Records use the SAME schema as single_shot.py / fixed.py `to_record`: one line per rollout with
`root.messages = [user, assistant]` and empty `subagents`, so finalize.py grading + dedup and the
RFT builder both work UNCHANGED.

Reuses `generate_bedrock.BedrockGenerator` (Converse API, thinking control, throttle backoff).
thinking="disabled" (default) keeps ONLY the visible step-by-step text: hidden CoT cannot be
distilled and would eat the maxTokens budget.

CPU-only (inference is remote on Bedrock). Chunk-pull coordination / resume / steal is
worker_common's, as in single_shot.py, so the same finalize path applies. Auth:
AWS_BEARER_TOKEN_BEDROCK. Run via the isolated .venv-bedrock (requirements-bedrock.txt), or
.venv_unified, which also has boto3.
"""

import argparse
import os
from pathlib import Path

from transformers import AutoTokenizer

from dataset_io import OPTIONAL_RECORD_FIELDS, load_dataset
from generate_bedrock import BedrockGenerator
from worker_common import chunk_bounds, count_tokens, prepare_shard_dir, run_chunks, worker_order, write_jsonl_atomic

INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Single-shot inference worker (Bedrock/Claude).")
    p.add_argument("--dataset_path", type=Path, required=True)
    p.add_argument("--shard_dir", type=Path, required=True, help="dir for chunk_<i>.jsonl shards")
    # model / api
    p.add_argument(
        "--model_id",
        type=str,
        default="us.anthropic.claude-sonnet-5",
        help="Bedrock inference-profile id (regional prefix required)",
    )
    p.add_argument("--region", type=str, default=os.environ.get("AWS_REGION", "us-east-2"))
    p.add_argument(
        "--thinking",
        type=str,
        default="disabled",
        choices=["disabled", "adaptive", "none"],
        help="'disabled' (default; visible step-by-step text only, learnable for SFT), "
        "'adaptive' (hidden CoT — NOT distillable), 'none' (don't send the field)",
    )
    p.add_argument(
        "--send_sampling",
        action="store_true",
        help="send temperature/topP (older models like Qwen); OMIT for Sonnet 5 which rejects them",
    )
    p.add_argument(
        "--top_k",
        type=int,
        default=None,
        help="Qwen card param via additionalModelRequestFields (only when --send_sampling)",
    )
    p.add_argument(
        "--min_p",
        type=float,
        default=None,
        help="Qwen card param via additionalModelRequestFields (only when --send_sampling)",
    )
    p.add_argument(
        "--tokenizer_path",
        type=str,
        default="Qwen/Qwen3-4B-Instruct-2507",
        help="length-estimator tokenizer for the context budget (NOT Claude's tokenizer)",
    )
    p.add_argument("--max_concurrency", type=int, default=128, help="TPM-bounded; Bedrock has no GPU")
    # sharding / work distribution
    p.add_argument("--chunk_size", type=int, default=128, help="problems per chunk (>= concurrency)")
    p.add_argument("--worker_id", type=int, default=0)
    p.add_argument("--num_workers", type=int, default=1)
    # generation
    p.add_argument("--n", type=int, default=2, help="independent samples per problem")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_p", type=float, default=0.8)
    # context budget: single-turn, so generation gets the whole window minus the prompt. 8192 matches
    # the training window and the Qwen inline eval, for a fair ceiling.
    p.add_argument("--context_length", type=int, default=8192)
    p.add_argument("--min_new_tokens", type=int, default=16)
    # safety
    p.add_argument(
        "--max_requests", type=int, default=0, help="hard cap on total Converse calls this worker makes (0 = unlimited)"
    )
    return p.parse_args()


def run_worker(args: argparse.Namespace):
    dataset = load_dataset(args.dataset_path)
    chunks = chunk_bounds(len(dataset), args.chunk_size)
    shard_dir = args.shard_dir
    claims_dir = prepare_shard_dir(shard_dir)

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)
    gen_backend = BedrockGenerator(
        model_id=args.model_id,
        region=args.region,
        temperature=args.temperature,
        top_p=args.top_p,
        max_concurrency=args.max_concurrency,
        send_sampling=args.send_sampling,
        thinking=(None if args.thinking == "none" else args.thinking),
        top_k=args.top_k,
        min_p=args.min_p,
    )

    tag = f"worker={args.worker_id} model={args.model_id}"
    print(
        f"[{tag}] {len(dataset)} problems, {len(chunks)} chunks of <= {args.chunk_size}, "
        f"n={args.n} concurrency={args.max_concurrency}",
        flush=True,
    )

    def prompt_len(text):
        return count_tokens(text, tokenizer)

    def user_content(problem):
        return f"{problem}\n\n{INSTRUCTION}"

    def render(problem):
        # Same render as single_shot.py; BedrockGenerator.parse_qwen_template round-trips it to
        # (system="", messages=[{user}]) and drops the trailing generation-prompt marker.
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": user_content(problem)}],
            add_generation_prompt=True,
            tokenize=False,
        )

    # log the exact wrapped request once (worker 0), for format inspection
    if args.worker_id == 0 and dataset:
        log_path = shard_dir.parent / f"{args.dataset_path.stem}.requests.txt"
        wrapped = render(dataset[0]["problem"])
        log_path.write_text(
            f"# Single-shot Bedrock wrapped request (model={args.model_id} "
            f"dataset={args.dataset_path.stem}).\n# n={args.n} context_length={args.context_length} "
            f"thinking={args.thinking}\n{'=' * 80}\n{wrapped}\n"
            f"[[END OF WRAPPED PROMPT]]  (prompt_tokens={prompt_len(wrapped)})\n"
        )

    def shard_path(ci):
        return shard_dir / f"chunk_{ci}.jsonl"

    def fuse_tripped():
        """The --max_requests cost fuse, checked by run_chunks before every chunk."""
        if args.max_requests and gen_backend.n_calls >= args.max_requests:
            print(f"[{tag}] max_requests={args.max_requests} reached ({gen_backend.n_calls}); stopping.", flush=True)
            return True
        return False

    def do_chunk(ci, s, e):
        batch = dataset[s:e]
        prompts, caps = [], []
        for d in batch:
            wrapped = render(d["problem"])
            cap = max(args.context_length - prompt_len(wrapped), args.min_new_tokens)
            prompts.append(wrapped)
            caps.append(cap)
        # flat outputs ordered [p0_s0..p0_s(n-1), p1_s0..]
        flat = gen_backend.generate_fn(prompts, args.n, caps)

        records = []
        for pi, d in enumerate(batch):
            u = user_content(d["problem"])
            for j in range(args.n):
                text = flat[pi * args.n + j]
                records.append(
                    {
                        "problem_id": d["problem_id"],
                        "problem": d["problem"],
                        "answer": d["label"],
                        **{field: d[field] for field in OPTIONAL_RECORD_FIELDS if field in d},
                        "rollout_id": j,
                        "root": {
                            "messages": [
                                {"role": "user", "content": u},
                                {"role": "assistant", "content": text},
                            ]
                        },
                        "subagents": [],
                        "reward": None,
                        "parse_failed": False,
                    }
                )
        write_jsonl_atomic(shard_path(ci), records)
        print(
            f"[{tag}] chunk {ci} [{s},{e}) -> {len(records)} rollouts | "
            f"calls={gen_backend.n_calls} throttles={gen_backend.n_throttles} errors={gen_backend.n_errors} "
            f"-> {shard_path(ci).name}",
            flush=True,
        )

    order = worker_order(len(chunks), args.worker_id, args.num_workers)
    n_done, n_stolen = run_chunks(chunks, order, shard_path, do_chunk, claims_dir, should_stop=fuse_tripped)

    print(
        f"[{tag}] DONE: generated {n_done}, stole {n_stolen}. "
        f"total calls={gen_backend.n_calls} throttles={gen_backend.n_throttles} errors={gen_backend.n_errors}",
        flush=True,
    )


if __name__ == "__main__":
    run_worker(parse_args())
