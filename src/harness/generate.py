"""Offline fixed-harness inference worker (vLLM), chunk-pulling + resumable.

One invocation = ONE worker = one vLLM engine on one GPU, driving the fixed 3-turn delegation
harness (fixed.FixedHarnessRolloutGenerator): [system, U1 search, A1, U2 verify, A2,
U3 report, A3] with subagents per search/verify turn. Output is a per-chunk JSONL shard of
unified per-rollout records (see fixed.py `to_record`).

Chunk claiming, resume, stealing and crash-safe shard writes live in worker_common.

Never run vLLM on a login node -- launch through your scheduler.
"""

import argparse
import os
from pathlib import Path
from typing import TYPE_CHECKING

from transformers import AutoTokenizer

from dataset_io import load_dataset
from fixed import FixedHarnessRolloutGenerator
from worker_common import chunk_bounds, prepare_shard_dir, run_chunks, worker_order, write_jsonl_atomic

if TYPE_CHECKING:
    import vllm


def make_vllm_generate_fn(llm: "vllm.LLM", base_sampling_params: "vllm.SamplingParams"):
    """Wrap a vLLM engine as a `generate_fn(prompts, n, max_tokens_per_prompt) -> texts`.

    Uses a per-prompt SamplingParams list so each prompt gets its own max_tokens
    (the context-budget clamp computed in fixed.py). Returns a flat list of
    length ``len(prompts) * n`` in vLLM's native order [p0_s0..p0_sn-1, p1_s0..].

    Confirmatory callers may additionally pass ``request_seeds`` as a keyword-only
    flat list in that same order. The prompts are then expanded with ``n=1`` so
    vLLM receives the exact seed for every rollout instead of deriving child seeds
    from batch position. The ordinary three-argument path is unchanged.
    """

    def generate_fn(prompts, n, max_tokens_per_prompt, *, request_seeds=None):
        assert len(max_tokens_per_prompt) == len(prompts)
        if request_seeds is not None:
            expected = len(prompts) * n
            if len(request_seeds) != expected:
                raise ValueError(f"request_seeds has {len(request_seeds)} entries; expected {expected}")
            expanded_prompts = []
            sp_list = []
            for prompt_index, (prompt, max_toks) in enumerate(zip(prompts, max_tokens_per_prompt)):
                for sample_index in range(n):
                    sp = base_sampling_params.clone()
                    sp.n = 1
                    sp.max_tokens = max_toks
                    sp.seed = request_seeds[prompt_index * n + sample_index]
                    expanded_prompts.append(prompt)
                    sp_list.append(sp)
            outputs = llm.generate(expanded_prompts, sp_list)
            return [o.text for req_out in outputs for o in req_out.outputs]

        sp_list = []
        for max_toks in max_tokens_per_prompt:
            sp = base_sampling_params.clone()
            sp.n = n
            sp.max_tokens = max_toks
            sp_list.append(sp)
        outputs = llm.generate(prompts, sp_list)
        return [o.text for req_out in outputs for o in req_out.outputs]

    return generate_fn


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Offline fixed-harness inference worker (vLLM).")
    # Paths (fixed 3-turn harness: system + 3 root turns + 2 subagent turns)
    p.add_argument("--dataset_path", type=Path, required=True)
    p.add_argument("--system_prompt_path", type=Path, required=True)  # system_prompt.txt
    p.add_argument("--search_prompt_path", type=Path, required=True)  # root_search_prompt.txt (U1)
    p.add_argument("--verification_prompt_path", type=Path, required=True)  # root_verification_prompt.txt (U2)
    p.add_argument("--report_prompt_path", type=Path, required=True)  # root_report_prompt.txt (U3)
    p.add_argument("--subagent_solve_prompt_path", type=Path, required=True)  # subagent_solve_prompt.txt
    p.add_argument("--subagent_report_prompt_path", type=Path, required=True)  # subagent_report_prompt.txt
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
    p.add_argument("--worker_id", type=int, default=0, help="global worker index (for start offset)")
    p.add_argument("--num_workers", type=int, default=1, help="total workers (for start offset)")
    # Generation
    p.add_argument("--n", type=int, default=16, help="Independent rollouts per problem")
    p.add_argument("--max_search_tasks", type=int, default=3, help="max TASK lines parsed from A1")
    p.add_argument("--max_verify_tasks", type=int, default=3, help="max TASK lines parsed from A2")
    # multi-model dataset tagging (flows into config -> fixed.py)
    p.add_argument("--model_tag", type=str, default="", help="tag stamped into each record (e.g. qwen3-4b)")
    p.add_argument(
        "--rollout_id_offset",
        type=int,
        default=0,
        help="added to each rollout_id so model/collection groups don't collide",
    )
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_p", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=20)
    p.add_argument("--min_p", type=float, default=0.0)
    p.add_argument("--use_think_tags", action="store_true")
    # Context budgets. The ROOT accumulates: its conversation ([system,U1,A1,U2,A2,U3,A3]) grows
    # toward root_context_length across the 3 turns while each root turn generates at most
    # root_gen_cap tokens (the root delegates short TASK lines + brief boxed reasoning). Subagents
    # do NOT accumulate (fresh two-turn conversation each), so they keep a turn-1 sub-budget:
    # solve (U1+A1) <= subagent_solve_budget so the report (U2+A2) still fits the subagent window.
    p.add_argument("--root_context_length", type=int, default=8192)
    p.add_argument("--subagent_context_length", type=int, default=8192)
    p.add_argument("--min_new_tokens", type=int, default=16)
    p.add_argument(
        "--eos_reserve",
        type=int,
        default=2,
        help="tokens held back from each gen cap for the assistant closing marker "
        "(Qwen <|im_end|>\\n = 2 tokens), so the serialised turn (prompt+gen+closing) fits the budget",
    )
    p.add_argument(
        "--root_gen_cap",
        type=int,
        default=1024,
        help="max tokens the root generates per turn (< root_context_length; lets the "
        "root window accumulate across the 3 turns instead of one turn consuming it)",
    )
    p.add_argument(
        "--subagent_solve_budget",
        type=int,
        default=7680,
        help="subagent turn-1 (U1 solve + A1 reasoning) token budget; rest of subagent window -> report",
    )
    return p.parse_args()


def run_worker(args: argparse.Namespace):
    import vllm

    dataset = load_dataset(args.dataset_path)
    chunks = chunk_bounds(len(dataset), args.chunk_size)
    shard_dir = args.shard_dir
    claims_dir = prepare_shard_dir(shard_dir)

    tag = f"worker={args.worker_id} host={os.uname().nodename} gpu={os.environ.get('CUDA_VISIBLE_DEVICES', '?')}"
    print(f"[{tag}] {len(dataset)} problems, {len(chunks)} chunks of <= {args.chunk_size}", flush=True)

    # --- engine (loaded once, reused across all chunks this worker does) ---
    tok_path = args.tokenizer_path or args.model_path
    tokenizer = AutoTokenizer.from_pretrained(tok_path)
    max_model_len = max(args.root_context_length, args.subagent_context_length)
    # vLLM loads its OWN tokenizer from `tokenizer=` (defaults to `model=`). When --tokenizer_path
    # is given (e.g. RFT checkpoints whose tokenizer_config.json was saved by a newer transformers
    # and can't be parsed by this env), point vLLM at that tokenizer too — otherwise vLLM re-loads
    # the incompatible one from the checkpoint dir and crashes. RFT didn't change the tokenizer.
    llm = vllm.LLM(
        model=args.model_path,
        tokenizer=tok_path,
        dtype="bfloat16",
        tensor_parallel_size=args.tp_size,
        seed=args.seed,
        enforce_eager=args.enforce_eager,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=max_model_len,
        trust_remote_code=True,
    )
    base_sp = vllm.SamplingParams(
        temperature=args.temperature, top_p=args.top_p, top_k=args.top_k, min_p=args.min_p, seed=args.seed
    )
    generate_fn = make_vllm_generate_fn(llm, base_sp)

    gen = FixedHarnessRolloutGenerator(
        generate_fn=generate_fn,
        tokenizer=tokenizer,
        system_prompt=args.system_prompt_path.read_text(),
        search_prompt_template=args.search_prompt_path.read_text(),
        verification_prompt_template=args.verification_prompt_path.read_text(),
        report_prompt_template=args.report_prompt_path.read_text(),
        subagent_solve_prompt_template=args.subagent_solve_prompt_path.read_text(),
        subagent_report_prompt_template=args.subagent_report_prompt_path.read_text(),
        config=vars(args),
    )

    # Log one representative wrapped request per phase (worker 0 only) so the EXACT strings
    # sent to vLLM can be inspected for chat-template correctness. Written to the outputs dir
    # (parent of shard_dir) so it survives the finalize shard cleanup. Only the first prompt
    # of each phase is dumped once -- inspecting format, not archiving the whole dataset.
    if args.worker_id == 0:
        log_path = shard_dir.parent / f"{args.dataset_path.stem}.requests.txt"
        seen_phases = set()

        def request_logger(phase, prompts, caps, n):
            if phase in seen_phases or not prompts:
                return
            seen_phases.add(phase)
            p, cap = prompts[0], caps[0]
            n_tok = len(tokenizer(p, add_special_tokens=False)["input_ids"])
            with open(log_path, "a") as f:
                f.write(
                    f"{'=' * 80}\nPHASE: {phase}   (n={n}, prompt_tokens={n_tok}, "
                    f"max_new_tokens={cap})\n{'-' * 80}\n{p}\n[[END OF WRAPPED PROMPT]]\n\n"
                )
            print(f"[{tag}] logged {phase} request -> {log_path}", flush=True)

        # Fresh file for this run.
        log_path.write_text(
            f"# Exact chat-template-wrapped requests sent to vLLM (one sample per phase).\n"
            f"# model={args.model_path}  dataset={args.dataset_path.stem}  "
            f"use_think_tags={args.use_think_tags}\n\n"
        )
        gen.request_logger = request_logger

    def shard_path(ci):
        return shard_dir / f"chunk_{ci}.jsonl"

    def do_chunk(ci, s, e):
        batch = dataset[s:e]
        rollouts = gen.generate_rollouts(batch)
        records = [st.to_record() for st in rollouts]
        write_jsonl_atomic(shard_path(ci), records)
        n_fail = sum(1 for st in rollouts if st.parse_failed)
        print(
            f"[{tag}] chunk {ci} [{s},{e}) -> {len(records)} rollouts "
            f"({n_fail} TASK-parse fallbacks) -> {shard_path(ci).name}",
            flush=True,
        )

    order = worker_order(len(chunks), args.worker_id, args.num_workers)
    n_done, n_stolen = run_chunks(chunks, order, shard_path, do_chunk, claims_dir)
    print(f"[{tag}] DONE: generated {n_done} chunks, stole {n_stolen}.", flush=True)


if __name__ == "__main__":
    run_worker(parse_args())
