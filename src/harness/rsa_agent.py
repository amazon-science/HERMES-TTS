"""RSA (Recursive Self-Aggregation) worker, run as a cross-harness generalization probe.

RSA, from arXiv:2509.26626: hold a population of M candidate solutions. Each round, replace every
member with a fresh solution written while looking at k members drawn uniformly without
replacement. After T rounds the final population is the answer set. RSA selects from it uniformly
at random, so avg@M over the final population IS RSA's Pass@1 and pass@M is its Pass@N.

Hermes is deliberately not part of this: no delegation, no strategy menu, no digest, no
rolling cache. Each call is a plain single-turn conversation and the scaffold's state lives in
Python. The question is whether a policy trained to delegate in our harness is also better at
using someone else's, so mixing ours in would answer a different question.

`--candidate_mode` chooses how a candidate is carried into the next round -- the choice an 8192
window forces, since a candidate IS a previous generation:
  full        published RSA, whole solutions. `problem + k*candidate + solution` must fit, which
              caps generation at 2432 tokens at k=2.
  summarize   RSA's OWN released summariser (`--summarize-cot`) compresses each candidate to 1024
              tokens, which buys a 4032-token solution cap. Nothing in this arm is ours. The cap
              is 1024 rather than 512 because at 512 every summary truncated before the
              `\\boxed{}` RSA's summariser is asked to retain, leaving candidates with no answer
              to agree or disagree about.
  report      as `summarize` but our trained subagent report does the compressing, so the pair is
              a one-variable contrast on our format. Base never saw that format, so this arm on
              its own says nothing about generalization.

`--generator harness` / `--agg_generator harness` draw that step as a full Hermes rollout
instead. Those are COUPLED arms -- our machinery inside their scaffold -- so they cannot support a
generalization claim, only the separate claim that our harness feeds theirs well.

A NOTE ON T. RSA's Algorithm 1 loops t = 1..T-1, so the paper's T=10 is one initialisation plus
NINE aggregation rounds. `--rounds` counts rounds after init: T=10 is `--rounds 9`.

Accuracy, cost and the measured effect of each cap live in
the paper's Tab. 6.

Never run vLLM on a login node -- launch through your scheduler.
"""

from __future__ import annotations

import argparse
import os
import random
from pathlib import Path

import vllm
from transformers import AutoTokenizer

from dataset_io import load_dataset
from harness_candidates import HarnessCandidateGenerator, harness_spec_root_cap
from scaffold_common import (
    TEMPLATE_SLACK,
    BudgetError,
    fit_budget,
    render_conversation,
    render_user,
    request_seed,
    rsa_aggregate_prompt,
    rsa_summarize_prompt,
    solve_prompt,
    subagent_report_prompt,
    subagent_solve_prompt,
    to_record,
)
from worker_common import (
    chunk_bounds,
    count_tokens,
    prepare_shard_dir,
    run_chunks,
    worker_order,
    write_jsonl_atomic,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="RSA scaffold worker (vLLM).")
    p.add_argument("--dataset_path", type=Path, required=True)
    p.add_argument("--shard_dir", type=Path, required=True)
    # Model / engine
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--tokenizer_path", type=str, default=None)
    p.add_argument("--tp_size", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    p.add_argument("--enforce_eager", action="store_true")
    # Sharding
    p.add_argument("--chunk_size", type=int, default=15)
    p.add_argument("--worker_id", type=int, default=0)
    p.add_argument("--num_workers", type=int, default=1)
    # RSA structure (RC Sec. 7.4's values)
    p.add_argument("--pop_size", type=int, default=8, help="M: population size")
    p.add_argument("--agg_size", type=int, default=2, help="k: candidates per aggregation")
    p.add_argument(
        "--rounds",
        type=int,
        default=9,
        help="aggregation rounds AFTER init. RSA's Algorithm 1 loops t=1..T-1, "
        "so the paper's T=10 is 1 init + 9 aggregation rounds: pass 9, not 10.",
    )
    # Arm
    p.add_argument(
        "--candidate_mode",
        choices=("full", "summarize", "report"),
        default="full",
        help="full = published RSA, whole-solution candidates (forces a small "
        "generation cap); summarize = RSA's OWN summariser compresses each "
        "candidate; report = our trained subagent report does the compressing",
    )
    # Initial population: `solve` is published RSA (one single-turn generation per member, most of
    # which truncate at this window); `harness` draws each member as a full Hermes rollout, so
    # round 0 starts from finished answers. Only round 0 changes -- rounds 1..T are ordinary RSA over
    # full-length solutions, so `problem + k*candidate + solution <= context` still binds and harness
    # mode therefore REQUIRES `summarize` (a 4032-token cap does not fit at k=2). Harness answers are
    # ~76 tokens, shorter than the summary they would compress to, so they pass through uncompressed.
    p.add_argument("--generator", choices=("solve", "harness"), default="solve")
    # `--agg_generator harness` delegates the AGGREGATION, which is where the harness acts as a
    # context extender: the aggregate prompt becomes the harness's problem, so it only has to fit the
    # root's window and subagents write the new solution in windows of their own.
    p.add_argument("--agg_generator", choices=("solve", "harness"), default="solve")
    # Pass `work` (subagent findings + conclusion) when a harness output becomes a candidate; preflight
    # requires it for --agg_generator harness. A bare `answer` return is a ~76-token claim; the model
    # re-derives it from scratch and hits the cap (round-1 boxed rate 99.8% -> 41.7%).
    p.add_argument("--harness_view", choices=("answer", "work"), default="answer")
    p.add_argument(
        "--harness_work_cap",
        type=int,
        default=1536,
        help="token bound on the `work` view's findings; the boxed conclusion is appended "
        "after the clip and never truncated",
    )
    p.add_argument("--harness_spec", default="l1_3step")
    p.add_argument(
        "--harness_fanout_max",
        type=int,
        default=0,
        help="0 leaves the spec's fanout alone, which is (1,3) for l1_3step and is the "
        "condition the RL runs were trained under. Lowering it is a cost lever.",
    )
    # Budgets
    p.add_argument("--context_length", type=int, default=8192)
    p.add_argument("--gen_cap", type=int, default=2432, help="solution generation cap (full arm)")
    p.add_argument("--gen_cap_solve", type=int, default=4032, help="solution generation cap (summarize/report arms)")
    p.add_argument(
        "--gen_cap_report", type=int, default=1024, help="candidate-summary generation cap (summarize/report arms)"
    )
    p.add_argument("--min_new_tokens", type=int, default=256)
    # Sampling: house params, matching every other cell in this project
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_p", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=20)
    p.add_argument("--min_p", type=float, default=0.0)
    p.add_argument("--use_think_tags", action="store_true")
    p.add_argument("--save_rounds", type=int, default=1)
    return p.parse_args()


def agg_indices(seed: int, problem_id: str, rnd: int, member: int, pop_size: int, agg_size: int):
    """k distinct population indices, uniform without replacement, deterministically seeded.

    Seeded per (seed, problem_id, round, member) rather than from one global stream, so the draw
    is a pure function of position in the experiment. A resumed run, or a re-run at a different
    worker count, reproduces the same aggregation sets.
    """
    rng = random.Random(f"{seed}:{problem_id}:{rnd}:{member}")
    return rng.sample(range(pop_size), min(agg_size, pop_size))


def solution_cap(args: argparse.Namespace) -> int:
    return args.gen_cap if args.candidate_mode == "full" else args.gen_cap_solve


def candidate_source(mode: str, population_row: list, reports_row: list) -> list:
    """What the next aggregation round actually shows as candidates.

    Only `full` uses whole solutions; every compressed arm, `summarize` included, uses its
    compressed candidate. Testing `mode == "report"` instead would silently aggregate whole
    solutions in `summarize`, the primary arm.
    """
    return population_row if mode == "full" else reports_row


def compressor_prompt(mode: str) -> str:
    """The instruction that turns a solution into the short candidate the next round sees.

    `summarize` uses RSA's own released summariser prompt; `report` is our own trained prompt, read
    verbatim from disk. Running both is what separates "short candidates make RSA work at 8K" from "our
    models recognise their own report format".
    """
    return subagent_report_prompt() if mode == "report" else rsa_summarize_prompt()


def preflight(args: argparse.Namespace, longest_problem_tokens: int) -> None:
    """Prove the worst-case prompts fit before loading a model or claiming a node.

    fit_budget() would catch an overrun, but only mid-chunk and only by raising, which loses the
    cell. The failure is entirely predictable from the config, so it belongs here with a message
    that says what to change.
    """
    if args.agg_generator == "harness":
        # The aggregate prompt becomes the harness's problem and subagents write the new solution in
        # their own windows, so only the ROOT reading problem + k candidates must fit one window. In the
        # compressed arms a candidate is a summary (--gen_cap_report); otherwise it is the work-view
        # clip plus the root's return.
        if args.candidate_mode in ("summarize", "report"):
            cand_len = args.gen_cap_report
        else:
            cand_len = args.harness_work_cap + harness_spec_root_cap(args.harness_spec)
        need = longest_problem_tokens + TEMPLATE_SLACK + args.agg_size * cand_len
        print(
            f"[preflight] aggregate: DELEGATED to the harness; root reads {need} tokens "
            f"(k={args.agg_size} x candidate <= {cand_len}, mode={args.candidate_mode}) "
            f"vs window {args.context_length}",
            flush=True,
        )
        if need > args.context_length:
            raise BudgetError(
                f"the delegated aggregate root would read {need} tokens but the window is "
                f"{args.context_length}. Lower --gen_cap_report, --harness_work_cap or --agg_size."
            )
        # `work` is required in EVERY delegated-aggregation mode. Uncompressed, a bare `answer` return
        # is a ~76-token claim that RSA re-derives from scratch (round-1 boxed rate 99.8% -> 41.7%).
        # Compressed, the summariser sees the claim as the assistant turn and the k parents in the user
        # turn, so it summarises the parents and the candidate is not the member's own text.
        if args.harness_view != "work":
            raise BudgetError(
                "--agg_generator harness requires --harness_view work. Uncompressed, a bare return is a "
                "claim and RSA re-derives when handed one (round-1 boxed rate 99.8% -> 41.7%). "
                "Compressed, RSA's summariser would be asked to summarise reasoning that was never "
                "written, and would summarise the visible parents instead."
            )
        # Also bound the COMPRESSION call: it must hold the aggregate prompt plus the harness's raw
        # return plus the compressor instruction plus its own output. At a large --harness_work_cap
        # `fit_budget` silently squeezes the summary cap, and RSA's summariser is asked to keep the
        # boxed answer LAST -- so a squeezed cap cuts off precisely the answer and the aggregator gets
        # candidates with nothing to agree about. That failure is invisible in accuracy.
        raw = args.harness_work_cap + harness_spec_root_cap(args.harness_spec) + 32
        need_cmp = need + raw + TEMPLATE_SLACK + args.gen_cap_report
        print(f"[preflight] compress-after-delegated-aggregate: {need_cmp} vs window {args.context_length}", flush=True)
        if need_cmp > args.context_length:
            raise BudgetError(
                f"the compression call after a delegated aggregation needs {need_cmp} tokens but the "
                f"window is {args.context_length}: aggregate prompt {need} + raw harness return {raw} "
                f"+ summary {args.gen_cap_report}. Lower --harness_work_cap or --gen_cap_report."
            )
        return

    if args.generator == "harness" and args.candidate_mode != "summarize":
        # Only round 0 comes from the harness. Rounds 1..T are ordinary aggregation solves whose
        # outputs become the next round's candidates, so without compression the binding constraint is
        # still problem + k*solution_cap + solution_cap, which at k=2 caps the solve near 2548 and
        # throws away the reason to couple in the first place.
        raise BudgetError(
            f"--generator harness requires --candidate_mode summarize, got "
            f"{args.candidate_mode!r}: from round 1 the candidates are full solutions again, so "
            f"they have to be compressed or a usable solution cap does not fit."
        )
    sol_cap = solution_cap(args)
    cand_len = sol_cap if args.candidate_mode == "full" else args.gen_cap_report
    agg_prompt = longest_problem_tokens + TEMPLATE_SLACK + args.agg_size * cand_len

    checks = [("aggregate", agg_prompt + sol_cap)]
    if args.candidate_mode == "report":
        # The report call must see the solve it is reporting on, so its prompt is the
        # aggregation prompt plus the whole solution plus the report instruction.
        checks.append(("report", agg_prompt + sol_cap + TEMPLATE_SLACK + args.gen_cap_report))

    for name, need in checks:
        print(f"[preflight] {name}: {need} tokens vs window {args.context_length}", flush=True)
    for name, need in checks:
        if need > args.context_length:
            raise BudgetError(
                f"RSA {name} step needs {need} tokens but the window is {args.context_length}. "
                f"mode={args.candidate_mode} k={args.agg_size} solution_cap={sol_cap} "
                f"candidate_len={cand_len}. Lower the solution cap."
            )


def run_worker(args: argparse.Namespace) -> None:
    dataset = load_dataset(args.dataset_path)
    chunks = chunk_bounds(len(dataset), args.chunk_size)
    shard_dir = args.shard_dir
    claims_dir = prepare_shard_dir(shard_dir)

    tag = f"worker={args.worker_id} host={os.uname().nodename} gpu={os.environ.get('CUDA_VISIBLE_DEVICES', '?')}"
    per_answer = (1 + args.rounds) * solution_cap(args)
    if args.candidate_mode == "report":
        per_answer += (1 + args.rounds) * args.gen_cap_report
    print(
        f"[{tag}] RSA mode={args.candidate_mode} M={args.pop_size} k={args.agg_size} "
        f"T={args.rounds} -> {args.pop_size * (1 + args.rounds)} solves/problem, "
        f"~{per_answer} cap-tokens/answer; {len(dataset)} problems, {len(chunks)} chunks",
        flush=True,
    )

    tok_path = args.tokenizer_path or args.model_path
    tokenizer = AutoTokenizer.from_pretrained(tok_path)
    preflight(args, max(count_tokens(d["problem"], tokenizer) for d in dataset))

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
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        min_p=args.min_p,
        seed=args.seed,
    )

    agg_by_harness = args.agg_generator == "harness"
    hgen = None
    if args.generator == "harness" or agg_by_harness:
        hgen = HarnessCandidateGenerator(
            llm,
            tokenizer,
            base_sp,
            spec_name=args.harness_spec,
            base_seed=args.seed,
            fanout_max=args.harness_fanout_max,
            use_think_tags=args.use_think_tags,
            model_tag=os.environ.get("MODEL_TAG", ""),
            candidate_view=args.harness_view,
            work_cap=args.harness_work_cap,
        )
        if hgen.spec.root_context_length > args.context_length:
            raise BudgetError(
                f"harness spec wants a {hgen.spec.root_context_length}-token root window but "
                f"--context_length is {args.context_length}"
            )
        # Name the steps that are actually delegated, so the log describes the condition that ran.
        delegated = [
            s
            for s, on in (
                ("initial population", args.generator == "harness"),
                ("every aggregation", args.agg_generator == "harness"),
            )
            if on
        ]
        native = [
            s
            for s, on in (
                ("initial population", args.generator != "harness"),
                ("aggregation", args.agg_generator != "harness"),
                (f"compression ({args.candidate_mode})", args.candidate_mode != "full"),
            )
            if on
        ]
        print(
            f"[{tag}] {args.harness_spec} performs: {', '.join(delegated) or 'nothing'}; "
            f"published RSA performs: {', '.join(native) or 'nothing'} "
            f"(fanout={hgen.spec.fanout}, root_gen_cap={hgen.spec.root_gen_cap}, "
            f"subagent_budget={hgen.spec.subagent_solve_budget}, view={args.harness_view})",
            flush=True,
        )

    def generate(prompts: list[str], caps: list[int], seeds: list[int], n: int = 1):
        """One batched vLLM call, with a DISTINCT sampling seed per request.

        Identical prompt plus identical seed is a deterministic decode. With a shared seed, 26-36% of
        population members that drew the same parent pair came back byte-identical, so RSA
        aggregated over clones.
        """
        sps = []
        for cap, sd in zip(caps, seeds):
            sp = base_sp.clone()
            sp.n = n
            sp.max_tokens = cap
            sp.seed = sd
            sps.append(sp)
        outs = llm.generate(prompts, sps)
        n_out = sum(len(r.outputs) for r in outs)
        n_len = sum(1 for r in outs for o in r.outputs if o.finish_reason == "length")
        if n_len:
            print(f"[{tag}] truncated at cap: {n_len}/{n_out}", flush=True)
        return [[o.text for o in req.outputs] for req in outs]

    def solve_batch(user_contents: list[str], seed_keys: list[tuple], n: int = 1):
        """Generate solutions for a batch of user messages, and their reports if in report mode.

        `seed_keys[i]` identifies request i's position in the experiment; it is hashed into that
        request's sampling seed so the draw is distinct per member yet reproducible on resume.

        Returns (solutions, reports) as parallel lists of lists. In the `full` arm reports are
        empty strings and the candidate the next round sees is the solution itself.
        """
        prompts, caps, seeds = [], [], []
        for content, key in zip(user_contents, seed_keys):
            wrapped = render_user(content, tokenizer, args.use_think_tags)
            prompts.append(wrapped)
            caps.append(
                fit_budget(
                    args.context_length, count_tokens(wrapped, tokenizer), solution_cap(args), args.min_new_tokens
                )
            )
            seeds.append(request_seed(args.seed, *key))
        sols = generate(prompts, caps, seeds, n=n)
        if args.candidate_mode == "full":
            return sols, [["" for _ in row] for row in sols]
        return sols, compress_batch(user_contents, sols, seed_keys)

    def compress_batch(user_contents: list[str], sols: list[list[str]], seed_keys: list[tuple]):
        """Run the arm's compressor over already-generated solutions, one call each.

        Separate from `solve_batch` so that a Hermes solution, a short claim, can be compressed by
        RSA'S OWN summariser, which is asked to keep the approach, key steps, intermediate results and
        dead ends. Using theirs rather than a format of ours keeps the coupled arm's candidate
        comparable to the uncoupled arm's.
        """
        compressor = compressor_prompt(args.candidate_mode)
        rprompts, rcaps, rseeds, rmeta = [], [], [], []
        for i, (content, row, key) in enumerate(zip(user_contents, sols, seed_keys)):
            for j, sol in enumerate(row):
                convo = [
                    {"role": "user", "content": content},
                    {"role": "assistant", "content": sol},
                    {"role": "user", "content": compressor},
                ]
                wrapped = render_conversation(convo, tokenizer, args.use_think_tags)
                rprompts.append(wrapped)
                rcaps.append(
                    fit_budget(
                        args.context_length, count_tokens(wrapped, tokenizer), args.gen_cap_report, min_new_tokens=32
                    )
                )
                rseeds.append(request_seed(args.seed, *key, "report", j))
                rmeta.append((i, j))
        reps = [["" for _ in row] for row in sols]
        for (i, j), texts in zip(rmeta, generate(rprompts, rcaps, rseeds, n=1)):
            reps[i][j] = texts[0]
        # The candidate the NEXT round aggregates over is this compressed text, and RSA's
        # summariser is explicitly asked to "retain [the final answer] at the end in \boxed{ }".
        # If the compression cap truncates before that line, the candidate carries no answer and
        # the aggregator has nothing to agree or disagree with. Logged because a low rate here
        # invalidates the arm and is invisible in the accuracy.
        n_rep = sum(len(r) for r in reps)
        n_box = sum(1 for r in reps for t in r if "\\boxed" in (t or ""))
        print(f"[{tag}] candidate summaries carrying an answer: {n_box}/{n_rep}", flush=True)
        return reps

    if args.worker_id == 0 and dataset:
        probe = dataset[0]["problem"]
        # The dump MUST mirror what do_chunk actually sends: the subagent solve prompt only in `report`.
        init_content = subagent_solve_prompt(probe) if args.candidate_mode == "report" else solve_prompt(probe)
        fake = ["(a candidate would appear here)"] * args.agg_size
        lines = [
            f"# RSA requests (model={args.model_path} dataset={args.dataset_path.stem})",
            f"# mode={args.candidate_mode} M={args.pop_size} k={args.agg_size} T={args.rounds}",
            f"# ctx={args.context_length} solution_cap={solution_cap(args)}",
            "=" * 80,
            "INITIAL PROMPT",
            "=" * 80,
            render_user(init_content, tokenizer, args.use_think_tags),
            "=" * 80,
            "AGGREGATION PROMPT (placeholder candidates; note it receives solve_prompt(problem), "
            "which carries the boxing instruction, exactly as RSA's own query does)",
            "=" * 80,
            render_user(rsa_aggregate_prompt(solve_prompt(probe), fake), tokenizer, args.use_think_tags),
        ]
        if args.candidate_mode != "full":
            label = (
                "RSA'S OWN SUMMARISER PROMPT (--summarize-cot)"
                if args.candidate_mode == "summarize"
                else "OUR TRAINED SUBAGENT REPORT PROMPT (verbatim from prompts/)"
            )
            lines += ["=" * 80, f"COMPRESSOR: {label}", "=" * 80, compressor_prompt(args.candidate_mode)]
        (shard_dir.parent / f"{args.dataset_path.stem}.rsa_{args.candidate_mode}_requests.txt").write_text(
            "\n".join(lines) + "\n"
        )

    # Counts problems whose population came back short. Reported at the end so a degraded
    # cell is visible in the log rather than only in the accuracy.
    n_degraded = [0]

    def shard_path(ci: int) -> Path:
        return shard_dir / f"chunk_{ci}.jsonl"

    def rounds_path(ci: int) -> Path:
        return shard_dir / f"rounds_chunk_{ci}.jsonl"

    def do_chunk(ci: int, s: int, e: int) -> None:
        batch = dataset[s:e]

        # ---- initial population -----------------------------------------------------------
        # `full` and `summarize` both open with the inline baseline's own prompt, so their round-0
        # population is drawn from exactly the distribution the inline number was measured on --
        # which is what makes round 0 comparable to the cap-matched control. Only `report` opens
        # with our trained subagent solve prompt, because that is the format its reports come from,
        # and that difference is precisely what `summarize` controls for.
        init_contents = [
            subagent_solve_prompt(item["problem"]) if args.candidate_mode == "report" else solve_prompt(item["problem"])
            for item in batch
        ]
        # One request per problem with n=M, so the M initial members are independent draws within
        # the request; the per-problem seed only has to differ across problems.
        init_keys = [(item["problem_id"], 0, "init") for item in batch]
        if args.generator == "harness":
            answers = hgen.sample(batch, n=args.pop_size, tag=f"init_c{ci}")
            if args.candidate_mode == "full":
                # Uncompressed: the harness's return IS the candidate. Only coherent with the `work`
                # view, which preflight enforces.
                sols, reps = answers, [list(row) for row in answers]
            else:
                # Compress with the ARM's OWN compressor. For `summarize` that is RSA's published
                # summariser, which is what turns the harness's output into a reasoning-bearing
                # candidate -- their mechanism, not one of ours.
                sols = answers
                reps = compress_batch(init_contents, answers, init_keys)
        else:
            sols, reps = solve_batch(init_contents, init_keys, n=args.pop_size)
        population, reports = [], []
        for row_s, row_r in zip(sols, reps):
            row_s, row_r = list(row_s), list(row_r)
            # A short row means vLLM returned fewer than n samples. Padding by duplication would
            # silently reweight avg@M toward the duplicated member, and padding with "" would feed
            # empty `---- Solution i ----` blocks into every later round -- both produce a
            # plausible number from a broken population. Record the degradation loudly instead.
            if len(row_s) < args.pop_size:
                n_degraded[0] += 1
                print(f"[{tag}] WARNING degraded population: got {len(row_s)} of {args.pop_size} samples", flush=True)
            while len(row_s) < args.pop_size:
                row_s.append(row_s[-1] if row_s else "")
                row_r.append(row_r[-1] if row_r else "")
            population.append(row_s[: args.pop_size])
            reports.append(row_r[: args.pop_size])

        # (problem_id, member) -> the exact user content of the last call that produced that
        # member, so the emitted record carries the real condition.
        final_contents: dict = {}

        history = []
        if args.save_rounds:
            for item, pop, rep in zip(batch, population, reports):
                for i, text in enumerate(pop):
                    history.append(
                        {
                            "problem_id": item["problem_id"],
                            "round": 0,
                            "idx": i,
                            "parents": None,
                            "text": text,
                            "report": rep[i],
                        }
                    )

        # ---- T aggregation rounds ---------------------------------------------------------
        for rnd in range(1, args.rounds + 1):
            contents, keys, meta = [], [], []
            for p, item in enumerate(batch):
                for i in range(args.pop_size):
                    idxs = agg_indices(args.seed, item["problem_id"], rnd, i, args.pop_size, args.agg_size)
                    source = candidate_source(args.candidate_mode, population[p], reports[p])
                    # solve_prompt(), not the bare problem: RSA passes its ORIGINAL QUERY into the
                    # `Problem:` block, and upstream notes that the query "also contains the
                    # formatting instructions". Passing the bare problem drops the boxing
                    # instruction from every aggregation round -- which, on a panel where
                    # correctness requires a box, is exactly the wrong thing to drop.
                    contents.append(rsa_aggregate_prompt(solve_prompt(item["problem"]), [source[j] for j in idxs]))
                    # Seed on (problem, round, member): two members that drew the SAME parent pair
                    # get the same prompt, so only the seed keeps them from being clones.
                    keys.append((item["problem_id"], rnd, i))
                    final_contents[(item["problem_id"], i)] = contents[-1]
                    meta.append((p, i, idxs))
            if agg_by_harness:
                # The aggregate prompt becomes the harness's PROBLEM. The root reads the query and its
                # k candidates, delegates the actual work to subagents that each get their own window,
                # and returns the `work` view -- findings plus a boxed conclusion -- which is the next
                # round's candidate. So no single call ever has to hold k candidates AND a new solution.
                abatch = [
                    {
                        "problem": c,
                        "problem_id": f"{batch[p]['problem_id']}#a{i}r{rnd}",
                        "label": batch[p]["label"],
                        "answer_schema": batch[p].get("answer_schema"),
                    }
                    for c, (p, i, _idxs) in zip(contents, meta)
                ]
                answers = hgen.sample(abatch, n=1, tag=f"agg_c{ci}_r{rnd}")
                new_sols = answers
                if args.candidate_mode == "full":
                    new_reps = [list(row) for row in answers]
                else:
                    new_reps = compress_batch(contents, answers, keys)
            else:
                new_sols, new_reps = solve_batch(contents, keys, n=1)

            nxt_pop = [list(x) for x in population]
            nxt_rep = [list(x) for x in reports]
            for (p, i, idxs), sol_row, rep_row in zip(meta, new_sols, new_reps):
                nxt_pop[p][i] = sol_row[0]
                nxt_rep[p][i] = rep_row[0]
                if args.save_rounds:
                    history.append(
                        {
                            "problem_id": batch[p]["problem_id"],
                            "round": rnd,
                            "idx": i,
                            "parents": idxs,
                            "text": sol_row[0],
                            "report": rep_row[0],
                        }
                    )
            population, reports = nxt_pop, nxt_rep
            print(f"[{tag}] chunk {ci} round {rnd}/{args.rounds} ({len(contents)} solves)", flush=True)

        # ---- emit the final population ----------------------------------------------------
        # The graded text is the SOLUTION, because the solution is the population member. In the
        # compressed arms the candidate passed forward was the summary, so it is stored too, with
        # whether it carries a boxed answer: a summary without one gives the next round nothing to
        # aggregate, a failure that grading only the solution hides.
        records = []
        for item, pop, rep in zip(batch, population, reports):
            for i, text in enumerate(pop):
                extra = {
                    "scaffold": "rsa",
                    "rsa_mode": args.candidate_mode,
                    "rsa_rounds": args.rounds,
                    "rsa_agg_size": args.agg_size,
                    "rsa_pop_size": args.pop_size,
                    # WHICH STEPS WERE COUPLED. Without these a coupled cell's records look like a
                    # plain one's, and `last_prompt` below misleads: in a delegated arm the model saw
                    # that aggregation prompt inside `### PROBLEM` of a delegating rollout.
                    "rsa_generator": args.generator,
                    "rsa_agg_generator": args.agg_generator,
                }
                if args.generator == "harness" or args.agg_generator == "harness":
                    extra["rsa_harness_spec"] = args.harness_spec
                    extra["rsa_harness_view"] = args.harness_view
                    extra["rsa_harness_work_cap"] = args.harness_work_cap
                    extra["rsa_prompt_is_harness_problem"] = bool(args.agg_generator == "harness" and args.rounds > 0)
                if args.candidate_mode != "full":
                    extra["candidate_summary"] = rep[i]
                    extra["candidate_has_box"] = "\\boxed" in (rep[i] or "")
                # The REAL prompt this member's text came from. A placeholder would look genuine, so
                # SFT curation off root.messages would train on a (prompt, response) pair that never existed.
                last_prompt = final_contents.get((item["problem_id"], i), solve_prompt(item["problem"]))
                records.append(to_record(item, i, last_prompt, text, extra))
        # Sidecar FIRST: the shard is the completion marker, so writing it first leaves a
        # window in which a crash yields a chunk nobody redoes and a trajectory nobody can read.
        if args.save_rounds:
            write_jsonl_atomic(rounds_path(ci), history)
        write_jsonl_atomic(shard_path(ci), records)
        # The harness's generated tokens are invisible to this module's own accounting, because a
        # delegated step never touches `generate()`. dsm_agent prints this for the same reason: without
        # it a coupled cell reports a cost orders of magnitude below the truth.
        cost = f" | harness={hgen.stats}" if hgen is not None else ""
        print(f"[{tag}] chunk {ci} [{s},{e}) -> {len(records)} final rollouts{cost}", flush=True)

    # claim_steals=True: a chunk here is minutes of GPU, so the steal phase claims as well.
    order = worker_order(len(chunks), args.worker_id, args.num_workers)
    n_done, n_stolen = run_chunks(chunks, order, shard_path, do_chunk, claims_dir, claim_steals=True)
    print(f"[{tag}] DONE: {n_done} chunks, stole {n_stolen}, degraded_populations={n_degraded[0]}.", flush=True)


if __name__ == "__main__":
    run_worker(parse_args())
