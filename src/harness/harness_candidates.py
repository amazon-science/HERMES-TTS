"""Use a Hermes rollout as a scaffold's candidate generator.

Both published scaffolds are bottlenecked at 8192 by the same thing: their candidates never finish.
DSM must hold the problem, the previous solution, its critique AND a new solution in one window,
which starves each solution to ~2300 tokens against the ~3900 a correct one needs, so only 6-16% of
its pool members carry a boxed answer at all. Hermes does not crowd the window -- each
solve gets a fresh one and the steps compress between each other -- so one rollout produces what
these scaffolds cannot make for themselves: a finished, boxed solution short enough to pass around.

This wraps `meta_harness.runner.MetaHarnessRolloutGenerator` so a scaffold can call it in place of a
single-turn solve. A scaffold run this way is NOT evidence that our models generalize to someone
else's harness, because our machinery is inside the loop; it answers the separate question of
whether our harness repairs theirs.

TWO RUNNER CONTRACTS an adapter has to respect:
  * `GenerateFn` is `(prompts, n, caps) -> List[str]`, flattened prompt-major, so the caller indexes
    `out[prompt_idx * n + sample_idx]`. The prompts arrive ALREADY chat-templated by the runner --
    do not apply the template again.
  * A critique goes back through `start_context_map`, which the runner looks up by `str(problem_id)`
    and drops into the first turn's `### PRIOR WORK SUMMARY` block (a channel `l1_3step` has because
    its spec uses `rolling_cache`). That map is keyed per problem but DSM needs a different critique
    per pool member, so refinement passes a synthetic id (`<problem_id>#m<idx>`).

Caveat: delegation training samples only specs without that block (the `*_digest` specs carry it),
so feeding prior work here puts a delegation-trained RL checkpoint slightly off its training condition.
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path
from typing import Any, Callable

from scaffold_common import request_seed

_MH = Path(__file__).resolve().parents[1] / "meta_harness"
if str(_MH) not in sys.path:
    sys.path.insert(0, str(_MH))

from digest import digest_records  # noqa: E402
from library import SPECS  # noqa: E402
from runner import MetaHarnessRolloutGenerator  # noqa: E402

# Clips on what may ride in the `### PRIOR WORK SUMMARY` block, and on the `work` view.
#
# Why they are small: the block sits in the root's FIRST user turn, so it is STILL THERE at the last
# turn on top of every subagent report. Measured on real `l1_3step` cells the turn-3 root prompt
# reaches 6751 tokens at worst, and the runner builds prompts up to
# `root_context_length - min_new_tokens - eos_reserve` = 7934, past which it keeps the prompt's TAIL
# and so discards the system prompt and `### PROBLEM`. 384 + 768 plus framing lands near that 1183
# of headroom. The critique clip is the binding one: a verify analysis is capped at --gen_cap_verify,
# several times too large to carry uncut.
SOLUTION_CLIP = 384
CRITIQUE_CLIP = 768
# Floor the root's answer turn is guaranteed if the runner's tail policy fires. The runner's default
# 16 cannot write `### RETURN` plus a boxed answer, so one overflow would turn a candidate into a
# fragment that still looks like a legitimate member. Raising the floor makes overflow slightly more
# frequent but far less destructive, and `stats["squeezed"]` counts it.
MIN_NEW_TOKENS = 256
# How much of a candidate's REASONING a verification block carries. The ANSWER is stated separately
# above the body and is never clipped -- that is what a targeted check needs; the body only has to
# let the root see the approach and pick something to check.
VERIFY_BODY_CLIP = 256
# How long the `work` view's FINDINGS may be; the boxed conclusion is appended after the clip and is
# never truncated. Subagent reports run 127-162 tokens each and a rollout spawns 4.7-5.8 of them, so
# 1536 keeps essentially all of them while keeping `problem + k*candidate` provable at preflight.
WORK_CAP = 1536


def harness_spec_root_cap(spec_name: str = "l1_3step") -> int:
    """How long a harness candidate can be: the root's per-turn generation cap.

    A candidate is the root's final turn, so this bounds it -- 1024 for `l1_3step`, against the 2304
    a single-turn DSM solve would get. That is the whole point of the pairing: the candidate is
    shorter AND finished, which leaves the verify prompt more room.
    """
    if spec_name not in SPECS:
        raise ValueError(f"unknown harness spec {spec_name!r}; have {sorted(SPECS)}")
    return SPECS[spec_name].root_gen_cap


class HarnessCandidateGenerator:
    """Draws scaffold candidates by running full Hermes rollouts.

    `sample()` returns, per problem, a list of n finished root answers. Everything else about the
    scaffold (verification, refinement bookkeeping, selection) is unchanged.
    """

    def __init__(
        self,
        llm: Any,
        tokenizer: Any,
        sampling_params: Any,
        spec_name: str = "l1_3step",
        base_seed: int = 0,
        fanout_max: int = 0,
        use_think_tags: bool = False,
        model_tag: str = "",
        candidate_view: str = "answer",
        work_cap: int = WORK_CAP,
    ) -> None:
        if spec_name not in SPECS:
            raise ValueError(f"unknown harness spec {spec_name!r}; have {sorted(SPECS)}")
        if candidate_view not in CANDIDATE_VIEWS:
            raise ValueError(f"unknown candidate_view {candidate_view!r}; have {sorted(CANDIDATE_VIEWS)}")
        if fanout_max < 0:
            raise ValueError(f"fanout_max must be >= 0 (0 means leave the spec alone), got {fanout_max}")
        spec = SPECS[spec_name]
        # fanout_max 0 means "leave the spec alone", which is the default and is what the RL runs
        # were trained under: (1, 3), i.e. the root chooses one to three subagents per delegating
        # step. Overriding it downward is a cost lever, not a fidelity fix, so it is opt-in.
        if fanout_max:
            spec = dataclasses.replace(spec, fanout=(spec.fanout[0], fanout_max))
        self.spec = spec
        self.spec_name = spec_name
        self.llm = llm
        self.tokenizer = tokenizer
        self.sampling_params = sampling_params
        self.base_seed = base_seed
        self.use_think_tags = use_think_tags
        self.model_tag = model_tag
        self.candidate_view = candidate_view
        self.work_cap = work_cap
        self.last_meta: list[list[dict]] = []
        # Filled by sample(digest=True): the harness's own digest of each rollout, which is what a
        # later window should be handed instead of a hand-clipped transcript.
        self.last_digests: list[list[str]] = []
        # Distinguishes every vLLM request this generator makes, so per-request seeds stay unique
        # across rounds without the runner having to know anything about seeding.
        self._call = 0
        self.stats = {
            "requests": 0,
            "generations": 0,
            "truncated": 0,
            "gen_tokens": 0,
            "squeezed": 0,
            "max_cap_seen": 0,
            "rollouts": 0,
            "digests": 0,
        }

    # ---------------------------------------------------------------- vLLM adapter
    def _generate_fn(self, tag: str) -> Callable[[list[str], int, list[int]], list[str]]:
        """Build the runner's GenerateFn over our vLLM handle, with per-request seeds.

        Per-request seeds matter here for the same reason they did in RSA: vLLM's
        SamplingParams.seed is per request, so identical prompt plus identical seed is a
        deterministic decode. Inside a harness rollout the n root branches for one problem share a
        prompt at turn 0, so a single shared seed would collapse them into n copies.
        """

        def fn(prompts: list[str], n: int, caps: list[int]) -> list[str]:
            self._call += 1
            call = self._call
            self.stats["max_cap_seen"] = max(self.stats["max_cap_seen"], max(caps, default=0))
            # `<=`, not `<`. The runner computes `budget = max(window - prompt - eos, min_new_tokens)`,
            # so an overflowed prompt yields EXACTLY min_new_tokens and a `<` test can never fire.
            if min(caps, default=MIN_NEW_TOKENS + 1) <= MIN_NEW_TOKENS:
                # The runner squeezed a turn's budget, which means a prompt hit the window ceiling
                # and its head was discarded. Loud, because the resulting candidate looks normal.
                self.stats["squeezed"] += 1
                print(
                    f"[harness:{tag}] WARNING call {call} budgeted only {min(caps)} tokens "
                    f"(floor {MIN_NEW_TOKENS}); a prompt overflowed and was tail-truncated",
                    flush=True,
                )
            sps = []
            for i, cap in enumerate(caps):
                sp = self.sampling_params.clone()
                sp.n = n
                sp.max_tokens = cap
                sp.seed = request_seed(self.base_seed, tag, call, i)
                sps.append(sp)
            outs = self.llm.generate(prompts, sps)
            flat: list[str] = []
            for req in outs:
                texts = [o.text for o in req.outputs]
                # vLLM returns n outputs per request; pad defensively so the runner's
                # out[qi * n + s] indexing can never silently shift and mis-assign a rollout.
                while len(texts) < n:
                    texts.append(texts[-1] if texts else "")
                flat.extend(texts[:n])
                self.stats["truncated"] += sum(1 for o in req.outputs if o.finish_reason == "length")
                # Token count, not text length: it decides whether the arm is affordable, and the
                # scaffold's own counters only see the calls IT makes, never these.
                self.stats["gen_tokens"] += sum(len(getattr(o, "token_ids", None) or ()) for o in req.outputs)
            self.stats["requests"] += len(prompts)
            self.stats["generations"] += len(flat)
            return flat

        return fn

    # ---------------------------------------------------------------- public
    def sample(
        self,
        batch: list[dict],
        n: int,
        tag: str,
        start_context: dict[str, str] | None = None,
        problem_ids: list[str] | None = None,
        digest: bool = False,
    ) -> list[list[str]]:
        """Run n harness rollouts per problem; return each rollout's final root answer.

        `problem_ids` overrides the ids used for `start_context` lookup, which is how refinement gives
        each pool member its own critique while still batching them into one call.
        """
        if not batch:
            return []
        # Seeds must be a function of POSITION, not of history: chunk order rotates by worker_id,
        # resume skips finished chunks and the steal pass reruns them in another order. `tag` encodes
        # phase, chunk and round, so resetting `_call` here makes a rerun reproduce its original decode.
        self._call = 0
        ids = problem_ids or [str(d["problem_id"]) for d in batch]
        runner = MetaHarnessRolloutGenerator(
            self.spec,
            self._generate_fn(tag),
            self.tokenizer,
            {
                "n": n,
                "use_think_tags": self.use_think_tags,
                "model_tag": self.model_tag,
                # The runner's default floor is 16 tokens, which is not enough to write `### RETURN`
                # and a boxed answer. Raising it means that if a prompt ever does hit the ceiling we
                # get a short answer rather than a fragment that still passes for a pool member.
                "min_new_tokens": MIN_NEW_TOKENS,
            },
            start_context_map=start_context or {},
        )
        prompts_batch = [
            {
                "problem": d["problem"],
                "problem_id": pid,
                "label": d["label"],
                "answer_schema": d.get("answer_schema"),
            }
            for d, pid in zip(batch, ids)
        ]
        rollouts = runner.generate_rollouts(prompts_batch, phase_prefix=f"{tag}_")
        self.stats["rollouts"] += len(rollouts)

        # rollouts come back problem-major, n per problem -- the same ordering the runner uses
        # internally for out[qi * n + s].
        if digest:
            # The harness's own digester reduces a rollout's root context (root turns plus subagent
            # reports) to a short first-person digest that keeps prior information and adds no new
            # reasoning. A hand clip would keep an arbitrary prefix and drop the subagent findings; the
            # digest's length is bounded by the spec's digest `gen_cap`. One batched call per wave:
            # one generation per candidate on top of a ~30k-token rollout.
            recs = [rollouts[qi * n + s].to_record() for qi in range(len(batch)) for s in range(n)]
            digest_records(
                recs,
                self._generate_fn(f"{tag}_digest"),
                self.tokenizer,
                self.spec.digest,
                use_think_tags=self.use_think_tags,
                digest_model_tag=self.model_tag,
                total_context_length=self.spec.root_context_length,
            )
            self.last_digests = [
                [(recs[qi * n + s].get("digest") or {}).get("text", "") for s in range(n)] for qi in range(len(batch))
            ]
            self.stats["digests"] += len(recs)

        if self.candidate_view == "work":

            def render(st):
                return rollout_work(st, self.tokenizer, self.work_cap)
        else:
            render = CANDIDATE_VIEWS[self.candidate_view]
        out: list[list[str]] = []
        self.last_meta: list[list[dict]] = []
        for qi in range(len(batch)):
            answers, meta = [], []
            for s in range(n):
                st = rollouts[qi * n + s]
                answers.append(render(st))
                rec = st.to_record()
                # Deliberately NOT the record's `has_box`: that field is filled in by the finalizer,
                # not the runner, so at this point it is always False and would read as "the harness
                # produced no answer". `dsm_truncated`, which dsm_agent derives from the candidate text
                # itself, is the honest version of that signal.
                meta.append(
                    {
                        "n_search_subagents": rec.get("n_search_subagents"),
                        "n_turns": rec.get("n_turns"),
                        "terminated_by": rec.get("terminated_by"),
                    }
                )
            out.append(answers)
            self.last_meta.append(meta)
        return out


def final_root_answer(state: Any) -> str:
    """The root's last assistant turn, which is the answer the harness returns.

    Read off `to_record()` rather than the state's internals, because the record schema is the stable
    contract the graders already use.

    This string is a CLAIM, never a derivation: the return turn is instructed to give "at most two
    concise lines" plus the boxed answer, and the system prompt forbids the root from deriving
    anything itself. Measured at 76 tokens median, 98.9% boxed.
    """
    record = state.to_record()
    for message in reversed(record.get("root", {}).get("messages", [])):
        if message.get("role") == "assistant":
            return message.get("content") or ""
    return ""


_RESULTS_HDR = "### SUBAGENT RESULTS"
_INSTR_HDR = "### INSTRUCTIONS"


def rollout_work(state: Any, tokenizer: Any = None, cap: int = 0) -> str:
    """The harness's WORK: the subagent findings it was given, plus the answer it settled on.

    A.2 asks the verifier to "present in detail the key steps of the solution" and to score whether
    the answer has "a rigorous proof". `final_root_answer` gives it two lines and a number, which a
    faithful verifier can only score 0 or 0.5 -- not because the solution is bad but because it is
    not a solution document. The derivation lives in the subagent reports instead, which reach the
    root inside its `### SUBAGENT RESULTS` user turns, so this view returns those plus the
    conclusion. There is no single faithful answer to "what is this system's solution"; both views
    are flags and both get measured.

    Read from the root's USER messages rather than the `subagents` list on purpose: that block is
    already rendered, is exactly what the root conditioned on, and does not depend on the sub-record
    schema staying put.
    """
    record = state.to_record()
    messages = record.get("root", {}).get("messages", [])
    blocks = []
    for m in messages:
        if m.get("role") != "user":
            continue
        body = m.get("content") or ""
        start = body.find(_RESULTS_HDR)
        if start < 0:
            continue
        end = body.find(_INSTR_HDR, start)
        blocks.append(body[start : end if end > 0 else len(body)].strip())
    answer = final_root_answer(state)
    if not blocks:
        return answer
    # The findings get clipped, the CONCLUSION never does. A candidate whose boxed answer was cut off is
    # worse than useless to a scaffold -- it looks like a member and grades wrong -- so the answer is
    # appended after the clip rather than being part of it. Clipping at all is what makes the aggregate
    # prompt's arithmetic provable: without a bound, `problem + k*candidate` is unknown at preflight.
    body = "\n\n".join(blocks)
    if tokenizer is not None and cap > 0:
        body = _clip(body, tokenizer, cap)
    return (
        "The following findings were produced by independent workers, then combined.\n\n"
        + body
        + "\n\n### CONCLUSION\n"
        + answer
    )


# `work` is bound at call time to the generator's tokenizer and cap; see HarnessCandidateGenerator.
CANDIDATE_VIEWS = {"answer": final_root_answer, "work": rollout_work}


def verify_prior_work_block(
    solution: str, answer: str | None, tokenizer: Any = None, budget: int = VERIFY_BODY_CLIP
) -> str:
    """What a VERIFICATION task puts in the harness's `### PRIOR WORK SUMMARY` slot.

    Handed A.2's grading prompt as its problem, the harness re-solves rather than grades; handed a
    bare problem it solves blind, so comparing answers is only self-consistency. Putting the
    candidate HERE instead reaches the verification mode the checkpoints were trained on -- the
    strategy menu carries "verify the current boxed answer using independent targeted checks", and
    the first-turn template tells the root it "may build on it, verify it, or start fresh" -- so the
    check is targeted rather than blind.

    The root returns its own boxed answer and the candidate is scored on agreement. Still not A.2's
    rubric, since nothing here grades the rigour of a proof, so the arm stays labelled a check.
    """
    body = (solution or "").strip()
    if tokenizer is not None and budget > 0:
        body = _clip(body, tokenizer, budget)
    head = "A candidate answer to this problem has already been produced, and it needs checking.\n\n"
    if answer:
        head += f"Candidate answer: {str(answer).strip()}\n\n"
    return head + "The reasoning behind it:\n" + body


def _clip(text: str, tokenizer: Any, budget: int) -> str:
    """Keep the first `budget` tokens. Head, not tail: a critique states its verdict early."""
    text = (text or "").strip()
    if tokenizer is None or budget <= 0:
        return text
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) <= budget:
        return text
    return tokenizer.decode(ids[:budget]) + " [...]"


def prior_work_block(
    solution: str,
    critique: str,
    tokenizer: Any = None,
    solution_budget: int = SOLUTION_CLIP,
    critique_budget: int = CRITIQUE_CLIP,
) -> str:
    """What DSM's refinement puts in the harness's `### PRIOR WORK SUMMARY` slot.

    Deliberately plain: the surrounding template already tells the root it may build on this, verify
    it, or start fresh, so adding exhortations would mean inventing a prompt on top of two published
    ones.

    THE CLIP IS NOT COSMETIC. This block goes into the root's FIRST user turn, so its later turns
    carry it plus every subagent report. On overflow the runner's default `tail` policy keeps the END
    of the prompt -- discarding the system prompt and `### PROBLEM` -- and then hands the turn
    `max(window - prompt - eos, min_new_tokens)` tokens. An unbounded critique can therefore silently
    delete the problem statement and cut the final answer to a fragment, and it does so
    DIFFERENTIALLY: the trained checkpoints write longer subagent reports, so their turn-3 prompts are
    already larger and they overflow first, biasing the very checkpoint ordering the cell measures.
    """
    return (
        "A previous attempt at this problem, and a review of it.\n\n"
        "Previous attempt:\n"
        f"{_clip(solution, tokenizer, solution_budget)}\n\n"
        "Review of that attempt:\n"
        f"{_clip(critique, tokenizer, critique_budget)}"
    )
