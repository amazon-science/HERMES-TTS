"""verl AgentLoop that runs a delegation harness (fixed.py 3-turn, or any registered harness).

The base verl-facing agent loop; it is harness-generic. verl spawns one instance per rollout sample and
gathers them concurrently; run():
  1. builds a TurnEngine whose async `agenerate` awaits self.server_manager.generate (current actor
     weights -> on-policy), reusing the shared harness core (rl/harness);
  2. runs ONE rollout of the configured harness for this sample's problem (drivers.run_one_async);
  3. converts the ROOT trajectory to an AgentLoopOutput with a response_mask that is 1 ONLY on the
     root assistant tokens (A1+A2+A3) — subagent turns are excluded from training entirely;
  4. grades the final answer (A3) and sets reward_score = 1.0/0.0 (outcome reward).

verl then pads/batches, groups by uid (one problem's N rollouts share a uid via fit()'s
repeat(n)), computes GRPO group-relative advantage broadcast * response_mask, and updates the
actor — all stock. 'advantage only on root assistant tokens' falls out of the mask.

Config (config.actor_rollout_ref.rollout.agent + a custom `harness` block; see
rl/config/hermes_curriculum_grpo.yaml):
  harness.name                : registered harness name ("fixed" or "meta_curriculum")
  harness.system_prompt_path  : system_prompt.txt (root policy)
  harness.*_prompt_path       : the 3 root + 2 subagent prompt template files
  harness.max_search_tasks / max_verify_tasks / use_think_tags / *_budget / gen caps
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any
from uuid import uuid4

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput, register
from verl.utils.profiler import simple_timer

_RL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_RL_DIR))
from batch_builder import encode_root_trajectory, split_prompt_response  # noqa: E402
from harness import HARNESS_REGISTRY, TurnEngine  # noqa: E402
from harness.drivers import run_one_async  # noqa: E402
from reward import digest_answer_hit, grade_states  # noqa: E402


def _read(path: str) -> str:
    return Path(path).read_text()


@register("delegation")
class DelegationAgentLoop(AgentLoopBase):
    """One rollout of a delegation harness, driven on-policy via verl's async LLM server."""

    def __init__(
        self, trainer_config, server_manager, tokenizer, processor, dataset_cls=None, dataset_config=None, **kwargs
    ):
        # The stock (sync) AgentLoopWorker passes dataset_cls + dataset_config explicitly, but the
        # fully_async worker's hydra.utils.instantiate OMITS both (recipe/fully_async_policy/
        # agent_loop/agent_loop.py). AgentLoopBase.__init__ REQUIRES them (no defaults) and calls
        # dataset_config.get(...), so fill sane defaults here to work under BOTH drivers unchanged.
        if dataset_config is None:
            dataset_config = trainer_config.config.data
        if dataset_cls is None:
            from verl.utils.dataset.rl_dataset import RLHFDataset

            dataset_cls = RLHFDataset
        super().__init__(trainer_config, server_manager, tokenizer, processor, dataset_cls, dataset_config, **kwargs)
        rc = self.config.actor_rollout_ref.rollout
        self.prompt_length = rc.prompt_length
        self.response_length = rc.response_length
        # The fully_async worker builds sampling_params with temperature/top_p/repetition_penalty only
        # — it drops top_k (agent_loop.py generate_sequences_no_post). The sync reference samples with
        # top_k=20, so for a faithful async-vs-sync comparison inject top_k from the rollout config here
        # (harmless under the sync driver, which already passes top_k). None -> leave unset.
        self._sampling_top_k = rc.get("top_k", None)
        # Harness config lives in a TOP-LEVEL `harness:` block (not under rollout.agent, whose
        # AgentLoopConfig is a strict dataclass that rejects extra keys). self.config is the full
        # trainer config, so config.harness is reachable.
        hc = self.config.harness
        self.harness_name = hc.name
        self.system_prompt = _read(hc.system_prompt_path)
        self._harness_kwargs = dict(
            search_prompt_template=_read(hc.search_prompt_path),
            verification_prompt_template=_read(hc.verification_prompt_path),
            report_prompt_template=_read(hc.report_prompt_path),
            max_search_tasks=hc.get("max_search_tasks", 3),
            max_verify_tasks=hc.get("max_verify_tasks", 3),
            n_first=1,  # per-sample loop: verl already spawns N instances per problem
        )
        self._subagent_solve_template = _read(hc.subagent_solve_prompt_path)
        self._subagent_report_template = _read(hc.subagent_report_prompt_path)
        self._engine_config = dict(
            use_think_tags=hc.get("use_think_tags", False),
            root_context_length=hc.get("root_context_length", 8192),
            subagent_context_length=hc.get("subagent_context_length", 8192),
            min_new_tokens=hc.get("min_new_tokens", 16),
            eos_reserve=hc.get("eos_reserve", 2),
            root_gen_cap=hc.get("root_gen_cap", 1024),
            subagent_solve_budget=hc.get("subagent_solve_budget", 7680),
        )

    def _make_agenerate(self, sampling_params: dict, chain_id: str | None = None):
        """Build the async generate closure for ONE rollout.

        chain_id: when set (STICKY_ROLLOUT_AFFINITY=1), every call this rollout makes reuses the SAME
        request_id, which pins them to ONE vLLM replica via AsyncLLMServerManager._choose_server's LRU
        so that replica's prefix cache can hit. ~88% of the 22.2K prefill
        tokens/rollout are recomputable prefixes (the subagent report prompt IS solve-prompt +
        solve-output; root turns 2/3 are prefix-extensions of turn 1), worth ~9.5% of engine time.

        Quality-neutral by construction: the id only indexes the routing LRU and NEVER reaches vLLM --
        generate() mints a fresh uuid4 for the engine regardless ("use new
        request_id for each turn"), so reuse cannot collide. Same prompts, same sampling params.

        Off by default: pinning a rollout's up to three concurrent 7,680-token subagent solves to one
        replica concentrates load that is otherwise spread, which trades the prefill saving against a
        longer straggler tail. The net effect is an empirical question, so the default path does not
        reuse ids.
        """

        async def agenerate(prompt: str, max_tokens: int) -> str:
            sp = dict(sampling_params)
            sp["max_tokens"] = int(max_tokens)
            # match the sync reference's sampling: add top_k if the caller didn't already set it
            # (fully_async omits top_k; the sync driver already includes it, so this is a no-op there).
            if self._sampling_top_k is not None and "top_k" not in sp:
                sp["top_k"] = int(self._sampling_top_k)
            out = await self.server_manager.generate(
                request_id=chain_id or uuid4().hex,
                prompt_ids=self._encode(prompt),
                sampling_params=sp,
            )
            return self.tokenizer.decode(out.token_ids, skip_special_tokens=True)

        return agenerate

    def _encode(self, prompt: str):
        # prompt is already chat-template-rendered by the engine; tokenize to ids for the server.
        return self.tokenizer(prompt, add_special_tokens=False)["input_ids"]

    def _extract_problem(self, kwargs) -> tuple[str, str, str | None]:
        """Return problem text, gold answer, and optional grading schema."""
        # problem: prefer the last user message of raw_prompt; fall back to extra_info.
        problem = ""
        raw = kwargs.get("raw_prompt")
        if raw:
            for m in reversed(list(raw)):
                if m.get("role") == "user":
                    problem = m.get("content", "")
                    break
            if not problem:
                problem = raw[-1].get("content", "")
        extra = kwargs.get("extra_info") or {}
        if not problem:
            problem = extra.get("problem", "")
        # gold: verl convention reward_model.ground_truth; else extra_info.answer
        rm = kwargs.get("reward_model") or {}
        gold = rm.get("ground_truth", extra.get("answer", ""))
        answer_schema = str(extra["answer_schema"]) if "answer_schema" in extra else None
        return problem, str(gold), answer_schema

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        problem, gold, answer_schema = self._extract_problem(kwargs)
        # fully_async's batch assembly (detach_utils.assemble_batch_from_rollout_samples) reads
        # non_tensor_batch["param_version_start"/"param_version_end"] to compute staleness/partial
        # metrics — the recipe's partial agent loops set them in extra_fields, so a custom loop MUST
        # too or assembly KeyErrors. Our harness runs to completion under ONE param version, so
        # start == end == the version the rollouter injected (kwargs["param_version"]; default 0).
        param_version = int(kwargs.get("param_version", 0) or 0)

        # Sticky per-rollout routing (opt-in via env). One id per rollout => all of this rollout's ~10.8
        # calls land on one replica so its prefix cache can hit. See _make_agenerate for why this is
        # quality-neutral and why it is off by default.
        chain_id = uuid4().hex if os.environ.get("STICKY_ROLLOUT_AFFINITY") == "1" else None

        engine = TurnEngine(
            tokenizer=self.tokenizer,
            subagent_solve_prompt_template=self._subagent_solve_template,
            subagent_report_prompt_template=self._subagent_report_template,
            config=self._engine_config,
            agenerate=self._make_agenerate(sampling_params, chain_id=chain_id),
        )
        harness = HARNESS_REGISTRY[self.harness_name](**self._harness_kwargs)

        # fully_async's FullyAsyncAgentLoopWorker._addition_process reads item["tool_calls"] from
        # every output's metrics unconditionally (KeyError otherwise); our harness has no tool calls,
        # so seed it to 0.0. Harmless on the sync path (which never reads this key).
        metrics = {"tool_calls": 0.0}
        with simple_timer("generate_sequences", metrics):
            state = await run_one_async(
                harness,
                problem=problem,
                problem_id=str(kwargs.get("index", uuid4().hex)),
                label=gold,
                engine=engine,
                system_prompt=self.system_prompt,
                rollout_id=0,
                answer_schema=answer_schema,
            )

        # grade the final answer (A3) -> outcome reward 1.0/0.0 (runs the same math-verify grader,
        # offloaded so the pebble pool doesn't block the event loop)
        rewards = await self.loop.run_in_executor(None, lambda: grade_states([state], max_workers=1))
        reward = float(rewards[0]) if rewards else 0.0

        # DIGEST FALSE-RELIANCE PROBE (digestion training; see rl/digestion/): did the final answer adopt the
        # WRONG answer a served digest asserts or leads to? A row carries it as
        # `extra_info.digest_wrong_answer`, which no other dataset has -- absent means no probe and 0.0.
        # A correct answer cannot be the wrong one, so only failures are graded. MEASUREMENT ONLY: this
        # loop's reward is unchanged, and the penalty (if any) is applied by the curriculum loop's
        # shaping hook.
        digest_wrong = str((kwargs.get("extra_info") or {}).get("digest_wrong_answer") or "")
        hit_digest_wrong, probe_error = 0.0, 0.0
        if digest_wrong and reward == 0.0:
            try:
                hit_digest_wrong = await self.loop.run_in_executor(
                    None, lambda: digest_answer_hit(state, digest_wrong, answer_schema)
                )
            except Exception:  # a probe must never kill a rollout: count it, read it as no hit (no penalty)
                hit_digest_wrong, probe_error = 0.0, 1.0

        # root trajectory -> token ids + assistant-only mask (reuse the tested batch_builder logic)
        messages = state.history_messages()
        ids, amask = encode_root_trajectory(self.tokenizer, messages)
        prompt_ids, response_ids, response_mask = split_prompt_response(ids, amask)

        # --- length caps + the REWARD-ALIGNMENT gate ---------------------------------------------
        # The response is [A1, U2, A2, U3, A3] and A3's boxed answer sits at the TAIL. We head-truncate
        # the response to response_length, so a long trajectory loses its A3 answer — yet `reward` was
        # graded on the FULL A3 (grade_states above). Training that sequence with reward=1.0 rewards an
        # answer that is NOT in the optimized tokens (and verl pins the score at the last retained token,
        # i.e. the wrong position). Detect when truncation drops the graded answer and ZERO the reward
        # (overlong-past-answer = failure, matching DAPO's overlong philosophy). Prompt truncation
        # (generation saw the full prompt, training would see only the tail) is a smaller on-policy
        # mismatch; we flag it. Both rates are logged so we can raise the cap if they grow.
        full_prompt_len, full_resp_len = len(prompt_ids), len(response_ids)
        # index of the LAST assistant (A3-answer) token in the full response; reward corresponds to it.
        last_asst_idx = max((i for i, m in enumerate(response_mask) if m == 1), default=-1)

        prompt_ids = prompt_ids[-self.prompt_length :]
        response_ids = response_ids[: self.response_length]
        response_mask = response_mask[: self.response_length]

        prompt_truncated = full_prompt_len > self.prompt_length
        response_truncated = full_resp_len > self.response_length
        # answer dropped iff the last-assistant token fell outside the retained response window
        answer_dropped = last_asst_idx < 0 or last_asst_idx >= self.response_length
        reward_pretrunc = reward
        if answer_dropped:
            reward = 0.0  # do not reward an answer absent from the trained sequence

        return AgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=response_ids,
            response_mask=response_mask,
            reward_score=reward,
            num_turns=len(state.turns) * 2 + 1,  # system + (U,A) per turn
            metrics=metrics,
            extra_fields={
                "reward": reward,
                "reward_pretrunc": reward_pretrunc,
                "prompt_truncated": bool(prompt_truncated),
                "response_truncated": bool(response_truncated),
                "answer_dropped": bool(answer_dropped),
                "n_root_assistant_tokens": int(sum(response_mask)),
                "n_subagents": sum(len(t["subagents"]) for t in state.turns),
                "parse_failed": state.parse_failed,
                # Numeric on EVERY row so a batch mean is a rate: the false-reliance rate on
                # wrong-digest rows is mean(hit_digest_wrong) / mean(digest_wrong_row).
                "digest_wrong_row": float(bool(digest_wrong)),
                "hit_digest_wrong": float(hit_digest_wrong),
                "digest_probe_error": probe_error,
                # fully_async checks output.extra_fields["is_cancel"] to detect a partial (interrupted)
                # rollout; this harness runs to completion in one run(), so it is always False. The
                # sync path ignores it.
                "is_cancel": False,
                # staleness bookkeeping (see param_version above): full rollout under one version.
                "param_version_start": param_version,
                "param_version_end": param_version,
            },
        )
