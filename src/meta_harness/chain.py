"""Episode chaining: unbounded test-time scaling with bounded context.

A finished episode is DIGESTED by a dedicated fresh-context pass (DigestSpec) and the next episode —
fresh context, possibly a different model — resumes from that digest via the rolling_cache start
context. Chaining T episodes scales compute ~ T x (episode + digest budget) while no single context
exceeds the per-link caps.

Aggregation is take_last: the chain's answer is the LAST link's answer, not a vote. Every link is
recorded and graded, which gives anytime curves for free.

Digest packing is a pure function of (record, budgets). The digest TEXT is model output and so is
stochastic, but the chain STRUCTURE — which link runs which spec on which inputs — is fully
determined by ChainSpec.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

from compiler import DIGEST_TEMPLATES, compile_spec

# HarnessSpec fields added after the ChainSpec.spec_id formula was frozen. Excluded from the chain id
# so schema growth does not churn existing chain identities.
_CHAIN_ID_EXCLUDE = ("declare_strategy",)
from runner import NO_PRIOR_WORK, GenerateFn, MetaHarnessRolloutGenerator, MetaRolloutState
from runner import fill as _fill
from spec import DigestSpec, HarnessSpec


@dataclass(frozen=True)
class ChainSpec:
    """T links, each running `link_spec` seeded with the previous link's digest.

    link_spec must have start_context.kind == "rolling_cache" (link 0 sees an empty
    summary placeholder) and digest.enabled == True.
    Per-link models (e.g. RC's Think/Inst ablation or cross-model stitching) are not part of the
    spec: run_chain takes a list of generate_fns, one per link (or one shared).

    ablate_digest: the CONTROL. The digester still runs and its output is still measured, but the
    text handed to the next link carries no task information. `treatment - control` is then the
    value of the digest's CONTENT, separated from the extra attempt and the fresh-context
    resampling that chaining also buys. Recorded in spec_id, so an ablated run can never be
    confused with a treatment run.

    ablate_mode selects HOW the information is removed:
      "placeholder" -- hand the next link the same runner.NO_PRIOR_WORK opening link 0 sees.
          ⚠️ NOT token-matched: the digest becomes a ~6-token string, so the control's prompts are
          strictly shorter. A "same compute" claim is FALSE in this mode.
      "filler" (default) -- a length-matched, information-free string reproducing the real digest's
          token count. Holds prompt length, prefix-cache behaviour and generation budget fixed while
          removing only task-relevant content, so this is the compute-matched control.
    """

    name: str
    link_spec: HarnessSpec
    n_links: int
    aggregation: str = "take_last"
    ablate_digest: bool = False
    ablate_mode: str = "filler"

    def __post_init__(self):
        assert self.n_links >= 1
        assert self.aggregation == "take_last", "only take_last is implemented (RC semantics)"
        assert self.link_spec.start_context.kind == "rolling_cache", "chain links must resume from the rolling cache"
        assert self.link_spec.digest.enabled, "chain links must run the digest pass"
        assert self.ablate_mode in ("filler", "placeholder"), self.ablate_mode

    def spec_id(self) -> str:
        # Drop only fields added to HarnessSpec AFTER this chain id formula was frozen, so a post-hoc
        # field cannot renumber chain ids that already exist on disk. Note this list is NOT
        # HarnessSpec._ID_EXCLUDE: `shared_menu_prompt` predates this formula and IS part of the
        # frozen hash, so excluding it here would also renumber every chain id.
        ident = {
            "name": self.name,
            "n_links": self.n_links,
            "aggregation": self.aggregation,
            "link": {k: v for k, v in self.link_spec.to_dict().items() if k not in _CHAIN_ID_EXCLUDE},
        }
        # Only stamp the ablation when it is ON, so an ordinary (treatment) chain keeps the
        # spec_id it has always had -- the prior 2-window eval identities stay comparable.
        if self.ablate_digest:
            ident["ablate_digest"] = True
            ident["ablate_mode"] = self.ablate_mode
        blob = json.dumps(ident, sort_keys=True, separators=(",", ":"))
        return hashlib.sha1(blob.encode()).hexdigest()[:8]


# --------------------------------------------------------------------------- digest pass


def pack_transcript(
    record: Dict[str, Any], token_len: Callable[[str], int], budget: int, prefix_turns: int | None = None
) -> str:
    """Pure function packing an episode's ROOT TRAJECTORY into the digester's transcript block.

    The digest seeds the NEXT window, so it must summarize exactly what the previous window's root
    actually saw and produced — which is PRECISELY the root conversation, nothing else:
      - the root system prompt, and
      - each turn's user message (which already carries the compact ### SUBAGENT RESULTS the root
        received from that turn's delegation) and the root's assistant reply, in order.
    Subagents' FULL internal solve traces are deliberately NOT added: they never entered the root
    context, and the compact results the root actually saw are already inside the user messages.
    Packing the root messages verbatim therefore reproduces the root context with no duplication.
    Truncation is marked explicitly so the digester knows information is missing.

    prefix_turns=t packs only the episode PREFIX up to root assistant turn t (all messages up to
    and including the t-th assistant message) — used for per-turn checkpoint digests.
    """
    # Label every root message with a stable tag + running assistant-turn index.
    msgs = record.get("root", {}).get("messages", [])
    labeled = []  # list of (orig_index, rendered_block)
    a_i = 0
    cutoff_index = None
    for idx, m in enumerate(msgs):
        role = m["role"]
        if role == "assistant":
            a_i += 1
        label = "[SYSTEM]" if role == "system" else f"[ROOT TURN {a_i}]" if role == "assistant" else "[USER]"
        labeled.append((idx, f"{label}\n{m['content']}"))
        if prefix_turns is not None and role == "assistant" and a_i >= prefix_turns:
            cutoff_index = idx
            break
    if cutoff_index is not None:
        labeled = [t for t in labeled if t[0] <= cutoff_index]

    # When the transcript overflows, DROP THE OLDEST MIDDLE TURNS, not the newest: the most recent
    # turns carry the latest state and the final answer, which the next window needs most. Always keep
    # the protected head ([SYSTEM] + the first [USER] = original problem), then fill the remaining
    # budget with the MOST RECENT turns first, and restore chronological order.
    def cost(block):
        return token_len(block)

    protected_idx = set()
    for oi, block in labeled:
        if block.startswith("[SYSTEM]"):
            protected_idx.add(oi)
        elif block.startswith("[USER]"):
            protected_idx.add(oi)  # first user = the problem
            break
    protected = [(oi, b) for oi, b in labeled if oi in protected_idx]
    middle = [(oi, b) for oi, b in labeled if oi not in protected_idx]

    used = sum(cost(b) for _, b in protected)
    if used > budget:
        # even the protected head overflows: keep it (system+problem are load-bearing), mark truncation.
        return "\n\n".join([b for _, b in protected] + ["[transcript truncated: turns omitted to fit budget]"])

    kept_middle = []
    dropped = False
    for oi, b in reversed(middle):  # newest first
        c = cost(b)
        if used + c > budget:
            dropped = True
            continue
        kept_middle.append((oi, b))
        used += c
    kept = protected + kept_middle
    kept.sort(key=lambda t: t[0])  # restore chronological order
    out = [b for _, b in kept]
    if dropped:
        n_head = len(protected)
        out = out[:n_head] + ["[transcript truncated: older middle turns omitted to fit budget]"] + out[n_head:]
    return "\n\n".join(out)


# Kept SHORT so it survives intact even when the target digest is only a few tokens long; the
# padding that follows is what absorbs the length.
_FILLER_LEAD = "No summary is provided for this attempt."
_FILLER_PAD = " (withheld)"


def _length_matched_filler(digest_text: str, tokenizer: Any) -> str:
    """A neutral string whose token count matches `digest_text` as closely as possible.

    Used by the ablate_mode="filler" control: the next link's prompt keeps the treatment's LENGTH
    (so prefill cost, prefix-cache behaviour and the remaining generation budget are held fixed)
    while carrying none of the task information. Deterministic -- a pure function of the target
    length -- so the control is as reproducible as the treatment.

    Never OVERSHOOTS the target: overshooting would hand the control a larger prompt (and therefore a
    smaller generation budget) than the treatment, which is the very asymmetry this exists to remove.
    The lead sentence is short enough to survive even a few-token target, so the model is always told
    the summary is absent rather than being handed a truncated fragment.
    """

    def n_tok(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    target = n_tok(digest_text)
    if target <= 0:
        return ""
    lead = _FILLER_LEAD
    if n_tok(lead) >= target:
        # Target shorter than the lead: trim the lead itself, from the right, to fit.
        words = lead.split(" ")
        while len(words) > 1 and n_tok(" ".join(words)) > target:
            words.pop()
        return " ".join(words)
    out = lead
    while True:
        nxt = out + _FILLER_PAD
        if n_tok(nxt) > target:
            return out
        out = nxt


def run_digest(
    record: Dict[str, Any],
    previous_digest: str,
    digest_spec: DigestSpec,
    generate_fn: GenerateFn,
    tokenizer: Any,
    use_think_tags: bool = False,
    prefix_turns: int | None = None,
) -> Dict[str, Any]:
    """One fresh-context digester call over a finished episode record.

    Returns {"text", "digest_id", "template_id", "input_manifest"} — everything needed to
    train on stitched chains (digest provenance) and to seed the next link.
    prefix_turns digests only the episode prefix up to that root turn (checkpoint digest).
    """
    tpl = DIGEST_TEMPLATES[digest_spec.template_id]

    def token_len(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    def render(transcript_block: str) -> str:
        user = _fill(
            tpl["user"],
            problem=record["problem"],
            previous_digest=previous_digest or NO_PRIOR_WORK,
            transcript=transcript_block,
        )
        return tokenizer.apply_chat_template(
            [{"role": "system", "content": tpl["system"]}, {"role": "user", "content": user}],
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=use_think_tags,
        )

    # input_context_budget bounds the WHOLE digester prompt (system + template wrapper + problem +
    # chat markers + transcript), not just the transcript. Measure the fixed overhead by rendering
    # with an empty transcript, then pack the transcript into the remaining room. This makes the
    # provided budget the true prompt cap, so prompt + gen_cap fits the engine ceiling exactly.
    overhead = token_len(render(""))
    transcript_budget = max(digest_spec.input_context_budget - overhead, 0)
    transcript = pack_transcript(record, token_len, transcript_budget, prefix_turns=prefix_turns)
    prompt = render(transcript)
    prompt_tokens = token_len(prompt)
    out = generate_fn([prompt], 1, [digest_spec.gen_cap])[0]
    text = out.strip()
    gen_tokens = token_len(text)
    return {
        "text": text,
        "digest_id": hashlib.sha1(text.encode()).hexdigest()[:12],
        "template_id": digest_spec.template_id,
        "truncated_input": "[transcript truncated" in transcript,
        # ---- full provenance so the digester call is auditable directly from the record
        # (no reconstruction needed): the exact prompt sent, the packed W1 transcript, and the
        # token accounting to spot truncation / packing issues and verify prompt+gen <= ceiling. ----
        "prompt": prompt,  # exact digester prompt (system+wrapper+problem+transcript)
        "packed_transcript": transcript,  # the (possibly truncated) W1 root trajectory block
        "input_context_budget": digest_spec.input_context_budget,
        "gen_cap": digest_spec.gen_cap,
        "prompt_tokens": prompt_tokens,
        "gen_tokens": gen_tokens,
        "total_tokens": prompt_tokens + gen_tokens,  # engine load = prompt + generation
        "overhead_tokens": overhead,  # fixed (system+wrapper+problem+markers)
        "transcript_budget": transcript_budget,  # input_context_budget - overhead
        **({"prefix_turns": prefix_turns} if prefix_turns is not None else {}),
    }


def run_checkpoint_digests(
    record: Dict[str, Any],
    previous_digest: str,
    digest_spec: DigestSpec,
    generate_fn: GenerateFn,
    tokenizer: Any,
    use_think_tags: bool = False,
) -> List[Dict[str, Any]]:
    """Digest every per-turn PREFIX of a finished episode (turn 1, turns 1-2, ...).

    Gives resume states at every turn boundary of a prior attempt: seed a new episode's
    rolling_cache with checkpoint t to simulate starting from turn t+1. The last
    checkpoint equals the whole-episode digest. Costs n_turns digester calls per episode;
    intended for building start-state pools for RL, not for every chain link.
    """
    n_turns = record.get("n_turns") or sum(
        1 for m in record.get("root", {}).get("messages", []) if m["role"] == "assistant"
    )
    return [
        run_digest(
            record, previous_digest, digest_spec, generate_fn, tokenizer, use_think_tags=use_think_tags, prefix_turns=t
        )
        for t in range(1, n_turns + 1)
    ]


# --------------------------------------------------------------------------- chain driver


def run_chain(
    chain: ChainSpec,
    problems: List[Dict[str, Any]],
    generate_fns: List[GenerateFn],
    tokenizer: Any,
    config: Dict[str, Any],
    subagent_generate_fn: Optional[GenerateFn] = None,
    subagent_tokenizer: Any = None,
    emit_final_digest: bool = False,
) -> List[List[Dict[str, Any]]]:
    """Run a T-link chain over a batch of problems. Returns per-problem lists of link records.

    generate_fns: one per link (len == n_links) or a single-element list (shared model).
    subagent_generate_fn/subagent_tokenizer: optional per-ROLE subagent model, used for every
    link's subagent turns (the digester still runs on the link's own root generate_fn). None =
    subagents reuse the link model (unchanged).
    n (rollouts per problem) applies to link 0 only; each rollout then chains independently
    (chain c of problem p continues from chain c's own digest — parallel independent chains,
    matching RC's independent runs).

    The digest of the LAST link is never consumed (nothing chains after it), so the terminal-link
    digest is SKIPPED by default (at chain_links=2 it is half of all digester calls); pass
    emit_final_digest=True to keep it (e.g. building checkpoint pools). This is RESULT-NEUTRAL: no
    metric reads the terminal digest under take_last.

    Each link record additionally carries:
      chain: {chain_id, link_index, incoming_digest_id, incoming_digest}
      digest: the outgoing digest dict (run_digest output), or None on the skipped terminal link
    """
    assert len(generate_fns) in (1, chain.n_links)
    n = config.get("n", 1)
    compiled = compile_spec(chain.link_spec)

    # state[problem_idx][rollout_idx] = (digest_text, digest_id)
    state: List[List[Tuple[str, str]]] = [[("", "")] * n for _ in problems]
    all_records: List[List[Dict[str, Any]]] = [[] for _ in problems]

    for li in range(chain.n_links):
        gfn = generate_fns[li if len(generate_fns) > 1 else 0]
        link_cfg = {**config, "n": n if li == 0 else 1}

        # gfn is loop-scoped and bound as a default, so this closes over THIS link's generate_fn even
        # if a caller ever defers the call out of the iteration.
        def make_gen(cfg, ctx_map, gfn=gfn):
            return MetaHarnessRolloutGenerator(
                chain.link_spec,
                gfn,
                tokenizer,
                cfg,
                start_context_map=ctx_map,
                _compiled=compiled,
                subagent_generate_fn=subagent_generate_fn,
                subagent_tokenizer=subagent_tokenizer,
            )

        if li == 0:
            gen = make_gen(link_cfg, {str(p["problem_id"]): NO_PRIOR_WORK for p in problems})
            states = gen.generate_rollouts(problems, phase_prefix=f"link{li}_")
            # states order: [p0_r0..p0_r(n-1), p1_r0..]
            grouped = [states[pi * n : (pi + 1) * n] for pi in range(len(problems))]
        else:
            # one episode per (problem, rollout), seeded with that chain's own digest;
            # batch them as one flat call with unique per-chain problem ids.
            flat_batch, keys = [], []
            ctx_map = {}
            for pi, p in enumerate(problems):
                for ri in range(n):
                    key = f"{p['problem_id']}#c{ri}"
                    flat_batch.append(
                        {
                            "problem": p["problem"],
                            "problem_id": key,
                            "label": p["label"],
                            # link>0 rebuilds the batch from scratch; carry the schema
                            # so chained records grade against the dataset-declared schema.
                            "answer_schema": p.get("answer_schema"),
                        }
                    )
                    ctx_map[key] = state[pi][ri][0] or NO_PRIOR_WORK
                    keys.append((pi, ri))
            gen = make_gen(link_cfg, ctx_map)  # link_cfg already has n=1 for li>0
            states = gen.generate_rollouts(flat_batch, phase_prefix=f"link{li}_")
            grouped = [[None] * n for _ in problems]
            for (pi, ri), st in zip(keys, states):
                st.problem_id = str(problems[pi]["problem_id"])  # restore the real id
                grouped[pi][ri] = st

        # The terminal link's digest feeds no later link — skip it unless explicitly wanted.
        is_terminal_link = li == chain.n_links - 1
        skip_digest = is_terminal_link and not emit_final_digest
        for pi, p in enumerate(problems):
            for ri in range(n):
                st: MetaRolloutState = grouped[pi][ri]
                rec = st.to_record()
                rec["rollout_id"] = config.get("rollout_id_offset", 0) + ri
                prev_text, prev_id = state[pi][ri]
                if skip_digest:
                    digest = None
                else:
                    digest = run_digest(
                        rec,
                        prev_text,
                        chain.link_spec.digest,
                        gfn,
                        tokenizer,
                        use_think_tags=config.get("use_think_tags", False),
                    )
                chain_id = f"{chain.spec_id()}:{p['problem_id']}:{ri}"
                rec["chain"] = {
                    "chain_id": chain_id,
                    "link_index": li,
                    "incoming_digest_id": prev_id,
                    "incoming_digest": prev_text,
                    "ablate_digest": chain.ablate_digest,
                }
                if chain.ablate_digest:
                    rec["chain"]["ablate_mode"] = chain.ablate_mode
                rec["digest"] = digest
                all_records[pi].append(rec)
                if digest is not None:
                    if not chain.ablate_digest:
                        state[pi][ri] = (digest["text"], digest["digest_id"])
                    elif chain.ablate_mode == "filler":
                        # CONTROL: fold forward a length-matched, information-free stand-in so the
                        # next link's prompt has the same token count as the treatment's would --
                        # holding prefill, prefix-cache behaviour and generation budget fixed and
                        # removing ONLY the task-relevant content. The real digest is still recorded
                        # in rec["digest"] for audit; it just never reaches the model.
                        filler = _length_matched_filler(digest["text"], tokenizer)
                        state[pi][ri] = (filler, "filler:" + digest["digest_id"])
                    # "placeholder" mode leaves state empty, so the next link opens on the same
                    # runner.NO_PRIOR_WORK string link 0 sees (NOT token-matched -- see ChainSpec).

    return all_records
