"""DSM Agent (DeepSeekMath-V2) worker -- an UNCOUPLED cross-harness generalization probe.

Source of truth is DeepSeekMath-V2's released reference implementation,
github.com/deepseek-ai/DeepSeek-Math-V2/inference/{main,math_templates,utils}.py, plus
arxiv.org/src/2511.22570 appendix/prompt.tex, and RC Sec. 7.4 / Appendix G.2 for the hyperparameters.

THE ALGORITHM (main.py's loop, which RC's G.2 restates). Draw a pool of n_g solutions and verify each
n_v times against a 0 / 0.5 / 1 rubric. Then each iteration: take the highest-scoring members by
average verification score, refine each while showing it its own lowest-scoring analyses, verify the
children and ADD them to the pool so parents survive, and stop as soon as a member passes every
verification. The answer is the best-scoring member of the final pool.

Hermes is not part of this. No delegation, no strategy menu, no digest, no rolling cache.
Every call is a fresh single-turn conversation and all scaffold state lives in Python.

HYPERPARAMETERS are RC's: n_g = 8, n_v = 4, T = 6.

FIVE RULES THAT ARE EASY TO GET WRONG. Breaking any one silently disables a mechanism while accuracy
still looks plausible:

  * The ceiling stop is STRICT: every one of the n_v analyses must parse AND score 1. Averaging over
    only the parseable analyses lets a single draw decide the verdict; it settled 92-99% of
    problems at round 0 instead of 2-6%.
  * Verifications are RESAMPLED until n_v of them parse (bounded by --max_verify_attempts), so a
    score is a mean over n_v values rather than over however many survived truncation.
  * Ties are shuffled and broken by self-eval score, and a refined child beats its parent. Python's
    stable sort otherwise hands a tie to the lowest index, and the pool is ordered
    [initial..., children...], so refinement could never win one.
  * `parse_dsm_score` anchors on the score lead-in. Scanning for any in-rubric boxed value read a
    verifier restating the candidate's own `\\boxed{1}` as a score of 1, and AIME answers include 0
    and 1 -- a false positive straight into the ceiling stop.
  * Verification samples at temperature 1.0 / top_p 0.95 / no top_k, upstream's setting. The value
    of n_v draws is their diversity; house params make them near-duplicates, which inflates
    agreement and fires the ceiling stop.

ONE HONEST LIMITATION. Embedding A.1 in the refine prompt costs ~640 tokens, so at 8192 the window
cannot also hold several full analyses: the refiner sees ONE analysis, the corroborated lowest,
rather than upstream's four. Corroboration is still computed over all n_v scores, so the guard
against acting on a hallucinated critique survives; only the displayed text is reduced. The
solution cap is 2304 rather than the RSA arm's 2432 for the same reason, and because a generation
now carries both sections the Solution part is shorter still -- this arm is cap-matched to RSA on
total generation, not on solution tokens.

Results and the full rationale: the paper's Tab. 6.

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
from evaluation import extract_boxed
from harness_candidates import (
    HarnessCandidateGenerator,
    harness_spec_root_cap,
    prior_work_block,
    verify_prior_work_block,
)
from scaffold_common import (
    TEMPLATE_SLACK,
    BudgetError,
    dsm_candidates_block,
    dsm_format_ok,
    dsm_generation_prompt,
    dsm_refine_prompt,
    dsm_verify_prompt,
    extract_self_eval,
    extract_solution,
    fit_budget,
    harness_agreement_score,
    parse_dsm_score,
    render_user,
    request_seed,
    solve_prompt,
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
    p = argparse.ArgumentParser(description="DSM-Agent scaffold worker (vLLM).")
    p.add_argument("--dataset_path", type=Path, required=True)
    p.add_argument("--shard_dir", type=Path, required=True)
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--tokenizer_path", type=str, default=None)
    p.add_argument("--tp_size", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    p.add_argument("--enforce_eager", action="store_true")
    p.add_argument("--chunk_size", type=int, default=4)
    p.add_argument("--worker_id", type=int, default=0)
    p.add_argument("--num_workers", type=int, default=1)
    # Structure (RC Sec. 7.4's values)
    p.add_argument("--pool_size", type=int, default=8, help="n_g: candidate solutions")
    p.add_argument("--n_verify", type=int, default=4, help="n_v: verifications per solution")
    p.add_argument("--rounds", type=int, default=6, help="T: verify+refine iterations")
    # `solve` is published DSM (one single-turn generation per candidate, most of which truncate at
    # 8192); `harness` draws each candidate as a full Hermes rollout, so it is finished. Both
    # harness modes are COUPLED arms -- our machinery inside their scaffold -- and cannot support a
    # generalization claim, only the separate claim that our harness repairs theirs.
    p.add_argument("--generator", choices=("solve", "harness"), default="solve")
    # `harness` delegates verification to a Hermes rollout scored by binary answer agreement, not
    # A.2's rubric. It does not widen the root's window, so it needs short candidates (see preflight).
    p.add_argument("--verify_generator", choices=("solve", "harness"), default="solve")
    # A harness candidate's return turn is a claim (76 tokens median, 98.9% boxed; the system prompt
    # forbids the root to derive), while A.2 grades proof rigour. `answer` is the return verbatim and
    # starves the verifier; `work` adds the subagent findings (~900 tokens), where the derivation
    # lives. Neither is a monolithic solution, so run both.
    p.add_argument("--candidate_view", choices=("answer", "work"), default="answer")
    p.add_argument("--harness_spec", default="l1_3step")
    p.add_argument(
        "--harness_fanout_max",
        type=int,
        default=0,
        help="0 leaves the spec's fanout alone, which is (1,3) for l1_3step and is the "
        "condition the RL runs were trained under. Lowering it is a cost lever.",
    )
    p.add_argument(
        "--n_analyses_shown",
        type=int,
        default=1,
        help="how many of the lowest-scoring analyses the refiner SEES. Bounded by the "
        "window once A.1 is embedded; corroboration still uses all n_v scores.",
    )
    p.add_argument(
        "--min_corroboration",
        type=int,
        default=2,
        help="how many of the n_v analyses must agree on the lowest score before it is "
        "acted on. Guards against feeding a hallucinated worst-case critique, which "
        "a strict argmin over n_v draws maximally selects for.",
    )
    p.add_argument(
        "--max_verify_attempts",
        type=int,
        default=2,
        help="how many batched passes to spend resampling until n_v analyses parse",
    )
    # Budgets
    p.add_argument("--context_length", type=int, default=8192)
    p.add_argument("--gen_cap_init", type=int, default=2304)
    p.add_argument("--gen_cap_verify", type=int, default=2048)
    p.add_argument("--gen_cap_refine", type=int, default=2304)
    p.add_argument("--min_new_tokens", type=int, default=256)
    # Sampling. Solve/refine use house params to match every other cell; verification uses
    # upstream's, because its whole value is draw diversity and nothing else in the study shares it.
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_p", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=20)
    p.add_argument("--min_p", type=float, default=0.0)
    p.add_argument("--verify_temperature", type=float, default=1.0)
    p.add_argument("--verify_top_p", type=float, default=0.95)
    p.add_argument("--verify_top_k", type=int, default=-1)
    p.add_argument("--use_think_tags", action="store_true")
    p.add_argument("--save_rounds", type=int, default=1)
    return p.parse_args()


def corroborated_low(scores: list, min_corroboration: int):
    """The lowest score at least `min_corroboration` analyses agree on, else None.

    Section 2.3 does the same when auto-labelling: "For each proof, we examine analyses that assign
    the lowest score. If at least k such analyses are deemed valid, the proof is labeled with that
    lowest score. If no legitimate issues are identified across all verification attempts, the proof
    is labeled with 1."

    Without it, taking the strict argmin over n_v draws is an extreme-value selection: it maximally
    selects for critique severity and therefore for hallucination. At a 20% per-draw false-alarm rate,
    P(at least one of 4 draws invents a fatal flaw) is 59%, so on a CORRECT solution the refiner would
    be handed a fabricated score-0 critique as its only feedback more than half the time.
    """
    parsed = [s for s in scores if s is not None]
    if not parsed:
        return None
    for value in (0.0, 0.5):
        if sum(1 for s in parsed if s == value) >= min_corroboration:
            return value
    return None


def passes_every_verification(scores: list, n_verify: int) -> bool:
    """The paper's ceiling stop: every one of the n_v analyses parsed AND scored 1.

    Testing mean(parseable) >= 1.0 instead lets a single lucky draw end the search when many
    analyses fail to parse, so refinement never runs on those problems.
    """
    return len(scores) >= n_verify and all(s == 1.0 for s in scores)


def rank_pool(pool: list, rng: random.Random) -> list:
    """Indices best-first by (mean verification score, self-eval score), ties shuffled.

    Upstream shuffles ten times then sorts by exactly this key. Both parts matter. Sorting on the
    verifier mean alone left Python's stable sort returning the LOWEST-index member of a tied set,
    which is always an initial unrefined sample, so refinement could never win a tie. And a refined
    child outranks its parent on a full tie (`born` descending), because the growing-pool ratchet only
    works if a child that merely matches is allowed to survive.
    """
    order = list(range(len(pool)))
    rng.shuffle(order)
    return sorted(
        order,
        key=lambda i: (
            -1.0 if pool[i]["score"] is None else pool[i]["score"],
            -1.0 if pool[i]["self_score"] is None else pool[i]["self_score"],
            pool[i]["born"],
        ),
        reverse=True,
    )


def records_to_keep(ranked: list[int], truncated: list[bool], pool_size: int) -> tuple[list[int], int]:
    """Which pool members to persist, and which one is the scaffold's answer.

    Upstream drops length-truncated generations from the pool entirely. We keep them scored but refuse
    to SELECT one, because a truncated member often has no boxed answer at all and would grade wrong
    however well it was verified. `or ranked` is the fallback for a pool where everything was
    truncated -- better a bad answer than none.

    Refinement GROWS the pool past pool_size, so the first untruncated member can rank below the
    persisted top-pool_size cut. No record would then carry `dsm_selected`, and a selected-only
    summary would drop the problem: a model-dependent denominator that removes exactly the problems
    whose top-ranked members all truncated. The chosen member is therefore appended below the cut,
    giving that problem pool_size + 1 records.
    """
    eligible = [i for i in ranked if not truncated[i]] or ranked
    chosen = eligible[0]
    keep = list(ranked[:pool_size])
    if chosen not in keep:
        keep.append(chosen)
    return keep, chosen


def preflight(args: argparse.Namespace, longest_problem_tokens: int, candidate_cap: int | None = None) -> None:
    """Prove the verify and refine prompts fit before loading a model or claiming a node.

    In `harness` mode the candidate is a Hermes rollout's final root answer, bounded by the
    spec's `root_gen_cap` rather than by our solve cap, and there is no refine prompt at all -- the
    runner manages its own window per rollout. That frees room in the verify prompt.
    """
    cand = candidate_cap if candidate_cap is not None else args.gen_cap_init
    need_ver = longest_problem_tokens + TEMPLATE_SLACK + cand + args.gen_cap_verify

    if args.verify_generator == "harness":
        # Delegated verification, bounded by two measured facts.
        # (1) It does NOT widen the readable candidate. Subagents see only their task text, so the root
        #     reads the candidate in its own 8192 window, twice (the last turn adds every report). A
        #     single-turn verifier fits a candidate <= 5532 tokens, delegation about 3051, so this mode
        #     needs SHORT candidates: --generator harness (~76-token returns) or --gen_cap_init <= 2560.
        #     Its point is verification quality, subagents re-deriving independently, not room.
        # (2) The harness does not follow A.2's grading prompt, because the root's live instruction is
        #     its own return template: over 3808 l1_3step returns, none carried A.2's score lead-in.
        #     So the candidate rides the spec's `### PRIOR WORK SUMMARY` block (digest plus boxed
        #     answer) and the score is binary agreement between the root's answer and the candidate's
        #     (`harness_agreement_score`), not A.2's rubric of proof rigour.
        #     `verify_members` aborts the cell if the first batch's agreement rate collapses.
        if args.gen_cap_init > 2560 and args.generator != "harness":
            raise BudgetError(
                f"--verify_generator harness needs short candidates: the verify ROOT must read "
                f"problem + candidate + A.2 in one 8192 window and then again at its last turn. "
                f"--gen_cap_init is {args.gen_cap_init}; use --generator harness (76-token returns) "
                f"or keep the cap under ~2560. Delegation does not widen the root's window."
            )
        print(
            f"[preflight] verify: DELEGATED to the harness (candidate <= {cand}); the candidate rides "
            f"the prior-work block and the score is binary agreement, not A.2's rubric; the cell "
            f"aborts if the first batch's agreement rate collapses",
            flush=True,
        )
        return

    if args.generator == "harness":
        print(
            f"[preflight] verify: {need_ver} vs window {args.context_length} "
            f"(candidate <= {cand}; no refine prompt in harness mode)",
            flush=True,
        )
        if need_ver > args.context_length:
            raise BudgetError(
                f"DSM verify step needs {need_ver} tokens but the window is "
                f"{args.context_length}. candidate_cap={cand} "
                f"verify_cap={args.gen_cap_verify}. Lower --gen_cap_verify."
            )
        return

    a1 = 640 + longest_problem_tokens  # A.1 is embedded in the refine prompt; ~640 measured
    need_ref = (
        a1
        + TEMPLATE_SLACK
        + 100
        + args.gen_cap_init
        + args.n_analyses_shown * args.gen_cap_verify
        + args.gen_cap_refine
    )
    # The refine prompt is the tightest constraint DSM has -- A.1 plus the problem plus the candidate plus
    # an analysis plus a new solution, all in one window -- and it is what pins the candidate near 2304.
    # With --rounds 0 refinement never runs, so checking it would refuse a legitimate cell. This is the
    # guard that makes the long-candidate DSM cell possible: at rounds 0 the only binding constraint is
    # the verify prompt, 292 + 320 + cand + 2048 <= 8192, i.e. cand <= 5532.
    checks = [("verify", need_ver)]
    if args.rounds > 0:
        checks.append(("refine", need_ref))
    print(
        f"[preflight] verify: {need_ver} | refine: {need_ref} "
        f"{'(checked)' if args.rounds > 0 else '(SKIPPED, rounds=0)'} "
        f"vs window {args.context_length}",
        flush=True,
    )
    for name, need in checks:
        if need > args.context_length:
            raise BudgetError(
                f"DSM {name} step needs {need} tokens but the window is {args.context_length}. "
                f"n_analyses_shown={args.n_analyses_shown} verify_cap={args.gen_cap_verify} "
                f"solution_cap={args.gen_cap_init}. Lower --n_analyses_shown, --gen_cap_verify, or "
                f"the solution caps."
            )


def run_worker(args: argparse.Namespace) -> None:
    dataset = load_dataset(args.dataset_path)
    chunks = chunk_bounds(len(dataset), args.chunk_size)
    shard_dir = args.shard_dir
    claims_dir = prepare_shard_dir(shard_dir)

    tag = f"worker={args.worker_id} host={os.uname().nodename} gpu={os.environ.get('CUDA_VISIBLE_DEVICES', '?')}"
    print(
        f"[{tag}] DSM n_g={args.pool_size} n_v={args.n_verify} T={args.rounds} "
        f"shown={args.n_analyses_shown} corroboration={args.min_corroboration}; "
        f"{len(dataset)} problems, {len(chunks)} chunks",
        flush=True,
    )

    tok_path = args.tokenizer_path or args.model_path
    tokenizer = AutoTokenizer.from_pretrained(tok_path)
    longest_problem = max(count_tokens(d["problem"], tokenizer) for d in dataset)
    # A harness candidate is the root's final turn, so its length is bounded by the spec's
    # root_gen_cap (1024 for l1_3step), not by our solve cap.
    candidate_cap = harness_spec_root_cap(args.harness_spec) if args.generator == "harness" else None
    preflight(args, longest_problem, candidate_cap)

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
    solve_sp = vllm.SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        min_p=args.min_p,
        seed=args.seed,
    )
    verify_sp = vllm.SamplingParams(
        temperature=args.verify_temperature,
        top_p=args.verify_top_p,
        top_k=args.verify_top_k,
        min_p=0.0,
        seed=args.seed,
    )

    counters = {"gen": 0, "trunc": 0, "verify": 0, "unparsed": 0, "format_bad": 0}

    hgen = None
    if args.generator == "harness" or args.verify_generator == "harness":
        hgen = HarnessCandidateGenerator(
            llm,
            tokenizer,
            solve_sp,
            spec_name=args.harness_spec,
            base_seed=args.seed,
            fanout_max=args.harness_fanout_max,
            use_think_tags=args.use_think_tags,
            model_tag=os.environ.get("MODEL_TAG", ""),
            candidate_view=args.candidate_view,
        )
        if hgen.spec.root_context_length > args.context_length:
            # The runner budgets every harness prompt against the SPEC's window while vLLM is built
            # with --context_length; unchecked, a mismatch surfaces mid-chunk, after the node is claimed.
            raise BudgetError(
                f"harness spec wants a {hgen.spec.root_context_length}-token root window but "
                f"--context_length is {args.context_length}"
            )
        print(
            f"[{tag}] candidates come from the {args.harness_spec} meta-harness, "
            f"view={args.candidate_view}, fanout={hgen.spec.fanout}, "
            f"root_gen_cap={hgen.spec.root_gen_cap}, "
            f"subagent_budget={hgen.spec.subagent_solve_budget}",
            flush=True,
        )

    def generate(base_sp, prompts, caps, seeds, n=1):
        """One batched vLLM call with a DISTINCT per-request seed.

        Per-request seeds are not cosmetic: vLLM's SamplingParams.seed is per request, so identical
        prompt + identical seed is a deterministic decode. Measured on the RSA pilot, a shared seed
        made 26-56% of same-parent population members byte-identical.
        """
        sps = []
        for cap, sd in zip(caps, seeds):
            sp = base_sp.clone()
            sp.n = n
            sp.max_tokens = cap
            sp.seed = sd
            sps.append(sp)
        outs = llm.generate(prompts, sps)
        rows = [[o.text for o in req.outputs] for req in outs]
        fins = [[o.finish_reason for o in req.outputs] for req in outs]
        counters["gen"] += sum(len(r) for r in rows)
        counters["trunc"] += sum(1 for f in fins for x in f if x == "length")
        return rows, fins

    def build(contents, cap, seed_keys, min_new=None):
        prompts, caps, seeds = [], [], []
        for content, key in zip(contents, seed_keys):
            wrapped = render_user(content, tokenizer, args.use_think_tags)
            prompts.append(wrapped)
            caps.append(
                fit_budget(args.context_length, count_tokens(wrapped, tokenizer), cap, min_new or args.min_new_tokens)
            )
            seeds.append(request_seed(args.seed, *key))
        return prompts, caps, seeds

    if args.worker_id == 0 and dataset:
        probe = dataset[0]["problem"]
        gen = render_user(dsm_generation_prompt(probe), tokenizer, args.use_think_tags)
        ver = render_user(dsm_verify_prompt(probe, "(a solution)"), tokenizer, args.use_think_tags)
        ref = render_user(
            dsm_refine_prompt(probe, dsm_candidates_block("(a solution)", ["(an evaluation)"])),
            tokenizer,
            args.use_think_tags,
        )
        (shard_dir.parent / f"{args.dataset_path.stem}.dsm_requests.txt").write_text(
            f"# DSM requests (model={args.model_path} dataset={args.dataset_path.stem})\n"
            f"# n_g={args.pool_size} n_v={args.n_verify} T={args.rounds} "
            f"shown={args.n_analyses_shown} ctx={args.context_length}\n"
            f"{'=' * 80}\nGENERATION PROMPT (A.1)\n{'=' * 80}\n{gen}\n"
            f"[[END]] prompt_tokens={count_tokens(gen, tokenizer)}\n\n"
            f"{'=' * 80}\nVERIFY PROMPT (A.2)\n{'=' * 80}\n{ver}\n"
            f"[[END]] prompt_tokens={count_tokens(ver, tokenizer)}\n\n"
            f"{'=' * 80}\nREFINE PROMPT (A.4)\n{'=' * 80}\n{ref}\n"
            f"[[END]] prompt_tokens={count_tokens(ref, tokenizer)}\n"
        )

    def shard_path(ci):
        return shard_dir / f"chunk_{ci}.jsonl"

    def rounds_path(ci):
        return shard_dir / f"rounds_chunk_{ci}.jsonl"

    # In `harness` mode the candidate is a Hermes rollout's final root answer. It carries no
    # A.1 `## Solution` / `## Self Evaluation` headers, so the header split does not apply and there
    # is no self-assigned score to break ties with -- `format_ok` would otherwise read False for
    # every member and the counter would be meaningless.
    from_harness = args.generator == "harness"
    verify_by_harness = args.verify_generator == "harness"

    def make_member(text: str, finish: str, born: int, meta: dict | None = None, digest: str = "") -> dict:
        """One pool member. In `solve` mode `solution` is A.1's Solution section."""
        if from_harness:
            # The harness already returns a finished answer; there is no section to split out and no
            # self-evaluation, so ties fall through to recency as the paper's search does.
            solution, self_score, ok = (text or "").strip(), None, True
            # A harness rollout makes many internal calls, so there is no single finish_reason to read.
            # Use the observable property that matters for selection instead: a candidate with no boxed
            # answer is unselectable for the same reason a truncated solve is. This also catches the
            # one way a harness candidate CAN be a fragment -- the runner's tail policy squeezing the
            # final turn's budget after a window overflow.
            truncated = "\\boxed{" not in solution
            if truncated:
                counters["format_bad"] += 1
        else:
            solution = extract_solution(text)
            self_eval = extract_self_eval(text)
            self_score = parse_dsm_score(self_eval) if self_eval else None
            ok = dsm_format_ok(text)
            # Veto on "no extractable answer", not merely on "hit the length cap". Upstream drops
            # length-truncated generations because they cannot be graded; a generation that STOPPED but
            # whose Solution section carries no `\boxed{}` is unselectable for exactly the same reason,
            # and it is common here because `extract_solution` cuts at the `## Self Evaluation` header,
            # so a model that boxes only inside its self-evaluation leaves the Solution answerless.
            # On the pooled-238 cells a finish_reason-only veto cost 10.5 points (RFT) and 5.5 (RL).
            truncated = finish == "length" or "\\boxed{" not in solution
            if not ok:
                counters["format_bad"] += 1
        return {
            "solution": solution,
            "self_score": self_score,
            "format_ok": ok,
            "truncated": truncated,
            "born": born,
            "scores": [],
            "score": None,
            "analyses": [],
            "harness_meta": meta,
            "digest": digest,
        }

    verdict_samples: list = []

    def verify_members(batch, targets, rnd, stage, ci) -> None:
        """Verify each member n_v times, RESAMPLING until n_v analyses parse.

        Resampling is what makes the ceiling stop meaningful. Without it a member's score is the mean
        over whichever analyses parsed, so one lucky draw can read as "passed every verification" and
        end the search for that problem.
        """
        need = [(p, i) for p, row in enumerate(targets) for i in range(len(row))]
        got = {k: [] for k in need}
        for attempt in range(args.max_verify_attempts):
            contents, keys, meta = [], [], []
            for p, i in need:
                if len(got[(p, i)]) >= args.n_verify:
                    continue
                if verify_by_harness:
                    # The problem goes in the problem slot; the CANDIDATE goes in the harness's own
                    # `### PRIOR WORK SUMMARY` block, below. That is what lets the root reach for the
                    # verify strategies its menu already offers -- "verify the current boxed answer
                    # using independent targeted checks" -- so the check is targeted, not blind.
                    contents.append(solve_prompt(batch[p]["problem"]))
                else:
                    contents.append(dsm_verify_prompt(batch[p]["problem"], targets[p][i]["solution"]))
                keys.append((batch[p]["problem_id"], rnd, stage, i, "verify", attempt))
                meta.append((p, i))
            if not contents:
                break
            if verify_by_harness:
                # Each (problem, member) needs its own prior-work block, and the map is keyed per
                # problem, so each gets a synthetic id, as refinement does. All n_v draws for one
                # member share its block: n_v independent checks of one candidate.
                vbatch, vids, vctx = [], [], {}
                for c, (p, i) in zip(contents, meta):
                    vid = f"{batch[p]['problem_id']}#v{i}r{rnd}{stage}"
                    vbatch.append(
                        {
                            "problem": c,
                            "problem_id": vid,
                            "label": batch[p]["label"],
                            "answer_schema": batch[p].get("answer_schema"),
                        }
                    )
                    vids.append(vid)
                    # The harness's OWN digest of the candidate's rollout, not a clipped transcript.
                    # Falls back to the solution text when the digest is missing or empty.
                    vctx[vid] = verify_prior_work_block(
                        targets[p][i].get("digest") or targets[p][i]["solution"],
                        extract_boxed(targets[p][i]["solution"]),
                        tokenizer=tokenizer,
                    )
                answers = hgen.sample(
                    vbatch,
                    n=args.n_verify,
                    tag=f"verify_c{ci}_r{rnd}_{stage}_a{attempt}",
                    start_context=vctx,
                    problem_ids=vids,
                )
                rows = answers
            else:
                prompts, caps, seeds = build(contents, args.gen_cap_verify, keys, min_new=64)
                # Top up the largest SHORTFALL, not the full n_v: redrawing n_v per short member costs
                # 1.6x on the arm's dominant cost at the measured ~20% unparse rate.
                want = max(1, args.n_verify - min(len(got[k]) for k in meta)) if meta else args.n_verify
                rows, _ = generate(verify_sp, prompts, caps, seeds, n=want)
            for (p, i), texts in zip(meta, rows):
                counters["verify"] += len(texts)
                cand_ans = extract_boxed(targets[p][i]["solution"]) if verify_by_harness else None
                for t in texts:
                    v = harness_agreement_score(t, cand_ans) if verify_by_harness else parse_dsm_score(t)
                    if v is None and len(verdict_samples) < 12:
                        # Persist a few raw verdicts so a dead score channel can be diagnosed without
                        # re-running the cell.
                        verdict_samples.append(
                            {
                                "problem_id": batch[p]["problem_id"],
                                "member": i,
                                "round": rnd,
                                "stage": stage,
                                "candidate_answer": cand_ans,
                                "verdict": t[:1200],
                            }
                        )
                    if v is None:
                        counters["unparsed"] += 1
                    elif len(got[(p, i)]) < args.n_verify:
                        got[(p, i)].append((t, v))

        for p, i in need:
            pairs = got[(p, i)]
            scores = [v for _t, v in pairs]
            targets[p][i]["scores"] = scores
            targets[p][i]["score"] = (sum(scores) / len(scores)) if scores else None
            targets[p][i]["analyses"] = pairs
        # HARD GATE. If the score channel is dead, every member's score is None, rank_pool degenerates
        # to a tie, and the cell reports a shuffle under the verifier's name -- with nothing in the
        # artifact to show it happened. That is the single most dangerous failure this arm has, so it
        # aborts the worker instead of finishing. Only checked on the first call, when there is enough
        # signal to judge and before hours of compute are spent.
        if verify_by_harness and rnd == 0 and stage == "init":
            rate = 1.0 - (counters["unparsed"] / max(counters["verify"], 1))
            print(
                f"[{tag}] delegated check: {rate:.1%} of independent rollouts produced a "
                f"comparable answer on the first batch",
                flush=True,
            )
            if rate < 0.25:
                # Print the samples before raising: the abort fires before the end-of-chunk write of
                # unparsed verdicts.
                for smp in verdict_samples[:3]:
                    print(
                        f"[{tag}] SAMPLE unparsed verdict (candidate answered "
                        f"{smp['candidate_answer']!r}):\n{smp['verdict'][:700]}\n---",
                        flush=True,
                    )
                raise BudgetError(
                    f"delegated verification parsed only {rate:.1%} of its verdicts on the first "
                    f"batch ({counters['unparsed']}/{counters['verify']} unparsed). The score channel "
                    f"is dead: every member would score None and selection would become a shuffle. "
                    f"Check that the required-final-line instruction is reaching the harness root."
                )
        n_short = sum(1 for k in need if len(got[k]) < args.n_verify)
        print(
            f"[{tag}] verify r{rnd}/{stage}: {len(need)} members, {n_short} short of "
            f"n_v={args.n_verify}, unparsed so far {counters['unparsed']}/{counters['verify']}",
            flush=True,
        )

    def do_chunk(ci: int, s: int, e: int) -> None:
        verdict_samples.clear()  # per-chunk diagnostics: the 12-sample cap and the dump cover this chunk only
        batch = dataset[s:e]
        rng = random.Random(request_seed(args.seed, "rank", ci))

        if from_harness:
            # One Hermes rollout per pool slot. A rollout has no single finish_reason, so `make_member`
            # treats a candidate without a boxed answer as truncated; hgen.stats counts generator truncations.
            answers = hgen.sample(batch, n=args.pool_size, tag=f"init_c{ci}", digest=verify_by_harness)
            rows = answers
            fins = [["stop"] * len(a) for a in answers]
        else:
            keys = [(it["problem_id"], 0, "init") for it in batch]
            prompts, caps, seeds = build(
                [dsm_generation_prompt(it["problem"]) for it in batch], args.gen_cap_init, keys
            )
            rows, fins = generate(solve_sp, prompts, caps, seeds, n=args.pool_size)
        pool = []
        init_meta = hgen.last_meta if from_harness else None
        for pi, (row, fin) in enumerate(zip(rows, fins)):
            metas = init_meta[pi] if init_meta else [None] * len(row)
            digs = hgen.last_digests[pi] if (from_harness and hgen.last_digests) else [""] * len(row)
            members = [make_member(t, f, 0, mm, dg) for t, f, mm, dg in zip(row, fin, metas, digs)]
            if len(members) < args.pool_size:
                print(f"[{tag}] WARNING degraded pool: {len(members)} of {args.pool_size}", flush=True)
            pool.append(members)

        verify_members(batch, pool, 0, "init", ci)

        history = []

        def log(rnd, stage, p, i, m):
            if args.save_rounds:
                history.append(
                    {
                        "problem_id": batch[p]["problem_id"],
                        "round": rnd,
                        "idx": i,
                        "stage": stage,
                        "score": m["score"],
                        "scores": m["scores"],
                        "self_score": m["self_score"],
                        "format_ok": m["format_ok"],
                        "truncated": m["truncated"],
                        "parent_idx": m.get("parent_idx"),
                        "text": m["solution"],
                    }
                )

        for p in range(len(batch)):
            for i, m in enumerate(pool[p]):
                log(0, "init", p, i, m)

        done = [any(passes_every_verification(m["scores"], args.n_verify) for m in pool[p]) for p in range(len(batch))]
        print(f"[{tag}] chunk {ci} after init: {sum(done)}/{len(batch)} settled", flush=True)

        for rnd in range(1, args.rounds + 1):
            contents, keys, meta = [], [], []
            refine_batch, refine_ids, start_context = [], [], {}
            for p, item in enumerate(batch):
                if done[p]:
                    continue
                for i in rank_pool(pool[p], rng)[: args.pool_size]:
                    m = pool[p][i]
                    low = corroborated_low(m["scores"], args.min_corroboration)
                    if low is None:
                        shown = [t for t, _v in m["analyses"][: args.n_analyses_shown]]
                    else:
                        shown = [t for t, v in m["analyses"] if v == low][: args.n_analyses_shown]
                    if from_harness:
                        # The critique rides the harness's own `### PRIOR WORK SUMMARY` channel. It
                        # is keyed by problem_id, so each member gets a synthetic id and they all
                        # still batch into one call.
                        pid = f"{item['problem_id']}#m{i}"
                        refine_batch.append(item)
                        refine_ids.append(pid)
                        start_context[pid] = prior_work_block(
                            m["solution"], shown[0] if shown else "", tokenizer=tokenizer
                        )
                        contents.append(pid)
                    else:
                        contents.append(dsm_refine_prompt(item["problem"], dsm_candidates_block(m["solution"], shown)))
                        keys.append((item["problem_id"], rnd, i, "refine"))
                    meta.append((p, i))

            if not contents:
                print(f"[{tag}] chunk {ci} iter {rnd}/{args.rounds}: all settled early", flush=True)
                break

            if from_harness:
                answers = hgen.sample(
                    refine_batch,
                    n=1,
                    tag=f"refine_c{ci}_r{rnd}",
                    start_context=start_context,
                    problem_ids=refine_ids,
                    digest=verify_by_harness,
                )
                rows = answers
                fins = [["stop"] for _ in answers]
            else:
                prompts, caps, seeds = build(contents, args.gen_cap_refine, keys)
                rows, fins = generate(solve_sp, prompts, caps, seeds, n=1)

            children = [[] for _ in batch]
            refine_meta = hgen.last_meta if from_harness else None
            for ri, ((p, i), row, fin) in enumerate(zip(meta, rows, fins)):
                mm = refine_meta[ri][0] if refine_meta else None
                dg = hgen.last_digests[ri][0] if (from_harness and hgen.last_digests) else ""
                child = make_member(row[0], fin[0], rnd, mm, dg)
                child["parent_idx"] = i
                children[p].append(child)

            verify_members(batch, children, rnd, "refine", ci)

            for p in range(len(batch)):
                if not children[p]:
                    continue
                base = len(pool[p])
                # GROWING pool: parents survive, so a refinement that regresses cannot destroy the
                # better parent. That ratchet is the point of re-selecting from parents + children.
                pool[p].extend(children[p])
                for j, child in enumerate(children[p]):
                    log(rnd, "refine", p, base + j, child)
                if any(passes_every_verification(c["scores"], args.n_verify) for c in children[p]):
                    done[p] = True
            print(
                f"[{tag}] chunk {ci} iter {rnd}/{args.rounds}: refined {len(contents)}; "
                f"{sum(done)}/{len(batch)} settled",
                flush=True,
            )

        records = []
        for p, item in enumerate(batch):
            ranked = rank_pool(pool[p], rng)
            keep, chosen = records_to_keep(ranked, [m["truncated"] for m in pool[p]], args.pool_size)
            for rid, i in enumerate(keep):
                m = pool[p][i]
                records.append(
                    to_record(
                        item,
                        rid,
                        dsm_generation_prompt(item["problem"]),
                        m["solution"],
                        extra={
                            "scaffold": "dsm",
                            "dsm_verifier_score": m["score"],
                            "dsm_verifier_scores": m["scores"],
                            "dsm_self_score": m["self_score"],
                            "dsm_format_ok": m["format_ok"],
                            "dsm_truncated": m["truncated"],
                            "dsm_born_round": m["born"],
                            "dsm_selected": bool(i == chosen),
                            "dsm_rounds": args.rounds,
                            "dsm_pool_size_final": len(pool[p]),
                            "dsm_settled_early": bool(done[p]),
                            "dsm_pool_rank": i,
                            # In harness mode the prompt recorded above is a fiction -- the model never saw
                            # dsm_generation_prompt, it ran a 3-turn delegating rollout. Without this the
                            # cell cannot be audited afterwards for cost, fanout or termination.
                            **(
                                {
                                    "dsm_generator": "harness",
                                    "dsm_harness_spec": args.harness_spec,
                                    "dsm_candidate_view": args.candidate_view,
                                    **{f"dsm_{k}": v for k, v in (m.get("harness_meta") or {}).items()},
                                }
                                if from_harness
                                else {"dsm_generator": "solve"}
                            ),
                        },
                    )
                )
        if verdict_samples:
            write_jsonl_atomic(shard_dir / f"unparsed_verdicts_chunk_{ci}.jsonl", verdict_samples)
        if args.save_rounds:
            write_jsonl_atomic(rounds_path(ci), history)
        write_jsonl_atomic(shard_path(ci), records)
        # `counters` only sees the calls THIS module makes, so in harness mode gen/trunc are
        # verification-only and the arm's real cost lives in hgen.stats. Print both or the log claims a
        # cost two orders of magnitude below the truth.
        extra_cost = f" | harness={hgen.stats}" if hgen is not None else ""
        print(
            f"[{tag}] chunk {ci} [{s},{e}) -> {len(records)} rollouts | gen={counters['gen']} "
            f"trunc={counters['trunc']} verify={counters['verify']} "
            f"unparsed={counters['unparsed']} format_bad={counters['format_bad']}{extra_cost}",
            flush=True,
        )

    # claim_steals=True: a chunk here is minutes of GPU, so the steal phase claims as well.
    order = worker_order(len(chunks), args.worker_id, args.num_workers)
    n_done, n_stolen = run_chunks(chunks, order, shard_path, do_chunk, claims_dir, claim_steals=True)

    print(
        f"[{tag}] DONE: {n_done} chunks, stole {n_stolen}. "
        f"unparsed={counters['unparsed']}/{counters['verify']} "
        f"format_bad={counters['format_bad']}",
        flush=True,
    )


if __name__ == "__main__":
    run_worker(parse_args())
