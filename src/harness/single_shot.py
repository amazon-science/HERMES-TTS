"""Single-shot inference worker (vLLM), chunk-pulling + resumable.

Baseline to the delegation-synthesis harness: the model solves each problem in ONE turn.
The prompt is exactly the Qwen3-4B-Instruct-2507 card's recommended math format --

    <problem>\n\nPlease reason step by step, and put your final answer within \\boxed{}.

-- and the model generates a single response (n independent samples per problem).

Records use the SAME schema as the harness (fixed.py `to_record`): each rollout is one
line with `root.messages = [user, assistant]` (a 1-turn conversation) and empty `subagents`.
Because evaluation.py grades the root's last assistant turn and finalize.py dedups by
(problem_id, rollout_id), the existing finalize + grading path works UNCHANGED.

Coordination (claim / resume / steal / crash-safe writes) is worker_common's, as in generate.py,
so the same launch + finalize scripts apply.

Never run vLLM on a login node -- launch through your scheduler.
"""

import argparse
import os
from pathlib import Path

import vllm
from transformers import AutoTokenizer

from dataset_io import OPTIONAL_RECORD_FIELDS, load_dataset
from worker_common import chunk_bounds, count_tokens, prepare_shard_dir, run_chunks, worker_order, write_jsonl_atomic

INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Single-shot inference worker (vLLM).")
    p.add_argument("--dataset_path", type=Path, required=True)
    p.add_argument("--shard_dir", type=Path, required=True, help="dir for chunk_<i>.jsonl shards")
    # Model / engine
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--tokenizer_path", type=str, default=None)
    p.add_argument("--tp_size", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    p.add_argument("--enforce_eager", action="store_true")
    # Sharding / work distribution
    p.add_argument("--chunk_size", type=int, default=50, help="problems per chunk")
    p.add_argument("--worker_id", type=int, default=0)
    p.add_argument("--num_workers", type=int, default=1)
    # Generation
    p.add_argument("--n", type=int, default=32, help="independent samples per problem")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_p", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=20)
    p.add_argument("--min_p", type=float, default=0.0)
    # Context budget: single-turn, so generation gets the whole window minus the prompt.
    p.add_argument("--context_length", type=int, default=8192)
    p.add_argument("--min_new_tokens", type=int, default=16)
    # An EXPLICIT generation cap, for cap-matched controls against the RSA/DSM scaffolds.
    # Default 0 keeps the historical behaviour exactly (generation gets the whole window minus the
    # prompt), so every existing single-shot number stays reproducible. A scaffold that caps
    # generation at 2432 must be compared against i.i.d. sampling at the SAME cap -- otherwise the
    # baseline is handed 3.3x the per-sample budget and the comparison measures the cap.
    p.add_argument(
        "--gen_cap", type=int, default=0, help="explicit max_tokens per sample; 0 = whole window minus the prompt"
    )
    # Thinking toggle (mirrors generate.py --use_think_tags). Default OFF: the Qwen3-4B-Instruct-2507
    # baseline is non-thinking and its template ignores this kwarg, so runs stay byte-identical.
    # But hybrid-reasoning models (e.g. Qwen3.5-4B) default thinking ON when the kwarg is ABSENT;
    # passing enable_thinking=False explicitly keeps them non-thinking too, so the single-shot
    # comparison holds the thinking confound fixed across models.
    p.add_argument(
        "--use_think_tags",
        action="store_true",
        help="enable <think> reasoning (default off; matches non-thinking baseline)",
    )
    return p.parse_args()


def run_worker(args: argparse.Namespace):
    dataset = load_dataset(args.dataset_path)
    chunks = chunk_bounds(len(dataset), args.chunk_size)
    shard_dir = args.shard_dir
    claims_dir = prepare_shard_dir(shard_dir)

    tag = f"worker={args.worker_id} host={os.uname().nodename} gpu={os.environ.get('CUDA_VISIBLE_DEVICES', '?')}"
    print(f"[{tag}] {len(dataset)} problems, {len(chunks)} chunks of <= {args.chunk_size}", flush=True)

    # --- engine (loaded once, reused across all chunks this worker does) ---
    tok_path = args.tokenizer_path or args.model_path
    tokenizer = AutoTokenizer.from_pretrained(tok_path)
    llm = vllm.LLM(
        model=args.model_path,
        dtype="bfloat16",
        tensor_parallel_size=args.tp_size,
        seed=args.seed,
        enforce_eager=args.enforce_eager,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.context_length,
        trust_remote_code=True,
    )
    base_sp = vllm.SamplingParams(
        temperature=args.temperature, top_p=args.top_p, top_k=args.top_k, min_p=args.min_p, seed=args.seed
    )

    def prompt_len(text):
        return count_tokens(text, tokenizer)

    def user_content(problem):
        return f"{problem}\n\n{INSTRUCTION}"

    def render(problem):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": user_content(problem)}],
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=args.use_think_tags,
        )

    # log the exact wrapped request once (worker 0), for format inspection
    if args.worker_id == 0 and dataset:
        log_path = shard_dir.parent / f"{args.dataset_path.stem}.requests.txt"
        wrapped = render(dataset[0]["problem"])
        log_path.write_text(
            f"# Single-shot wrapped request (model={args.model_path} dataset={args.dataset_path.stem}).\n"
            f"# n={args.n} context_length={args.context_length}\n{'=' * 80}\n{wrapped}\n"
            f"[[END OF WRAPPED PROMPT]]  (prompt_tokens={prompt_len(wrapped)})\n"
        )

    def shard_path(ci):
        return shard_dir / f"chunk_{ci}.jsonl"

    def do_chunk(ci, s, e):
        batch = dataset[s:e]
        prompts, sps = [], []
        for d in batch:
            wrapped = render(d["problem"])
            cap = max(args.context_length - prompt_len(wrapped), args.min_new_tokens)
            if args.gen_cap > 0:
                cap = min(cap, args.gen_cap)
            sp = base_sp.clone()
            sp.n = args.n
            sp.max_tokens = cap
            prompts.append(wrapped)
            sps.append(sp)
        outs = llm.generate(prompts, sps)  # outs[i].outputs = n samples for problem i

        records = []
        for d, req_out in zip(batch, outs):
            u = user_content(d["problem"])
            for j, o in enumerate(req_out.outputs):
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
                                {"role": "assistant", "content": o.text},
                            ]
                        },
                        "subagents": [],
                        "reward": None,
                        "parse_failed": False,
                    }
                )
        write_jsonl_atomic(shard_path(ci), records)
        print(f"[{tag}] chunk {ci} [{s},{e}) -> {len(records)} rollouts -> {shard_path(ci).name}", flush=True)

    order = worker_order(len(chunks), args.worker_id, args.num_workers)
    n_done, n_stolen = run_chunks(chunks, order, shard_path, do_chunk, claims_dir)
    print(f"[{tag}] DONE: generated {n_done} chunks, stole {n_stolen}.", flush=True)


if __name__ == "__main__":
    run_worker(parse_args())
