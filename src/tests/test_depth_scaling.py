"""Recursive delegation depth: the subagent IS the root agent, one level down.

Run (from src/):  python3 -m pytest tests/test_depth_scaling.py -q
(no GPU, no network)

The claim these tests defend is that depth is PURE PLUMBING. It moves where the recursion stops and
nothing else — no prompt text is added, removed or reworded at any depth, and a nested agent is
compiled from the same spec fields as the root. That property is what makes a depth-1 vs depth-2
accuracy comparison interpretable: if depth also changed the wording, the comparison would confound
"my subagents can now delegate" with "my prompts changed".

So the load-bearing assertions are the prompt-equality ones. The runner tests then check that the
recursion actually executes, that the PARENT's view keeps its shape at every depth, and that the
training-prompt splice reaches the nested leaves.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
from dataclasses import replace

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "meta_harness"))

import library  # noqa: E402
from compiler import compile_spec, derive_subspec  # noqa: E402
from generate_meta import resolve_run_spec  # noqa: E402
from runner import MetaHarnessRolloutGenerator  # noqa: E402

# Inlined rather than added as a second shared mock layer beside `scripted_model.ScriptedModel`; this
# file needs only these two pieces.
BATCH = [{"problem": "What is 2+2?", "problem_id": "p1", "label": "4"}]


class MockTokenizer:
    """Whitespace 'tokenizer' implementing the two methods the runner uses."""

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(range(len(text.split())))}

    def decode(self, ids):
        return " ".join("tok" for _ in ids)

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False, enable_thinking=False):
        out = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>" for m in messages]
        if add_generation_prompt:
            out.append("<|im_start|>assistant\n")
        return "\n".join(out)


SPEC = "l1_3step"  # the deploy harness: search -> verify -> return, full menu each step

# The published pooled-238 condition every depth-1 baseline in this study comes from: l1_3step,
# no-declare, bare start context, cap 3. Pinned here so a refactor that silently moves the harness
# fails a unit test instead of silently rebasing the comparison.
PUBLISHED_BEHAVIOR_ID = "b1_8c3487a9"


def _args(**kw):
    """The argparse.Namespace fields resolve_run_spec reads."""
    base = dict(
        no_declare_strategy=True,
        max_subagents=3,
        digest_input_budget=None,
        depth=None,
        bare_start_context=True,
        start_context_path=None,
        chain_links=1,
    )
    base.update(kw)
    return argparse.Namespace(**base)


def _resolved(depth=None):
    return resolve_run_spec(_args(depth=depth), library.get(SPEC))


# --------------------------------------------------------------------------- derive_subspec
def test_subspec_inherits_the_parent_harness():
    """A depth-2 subagent runs the SAME harness, one delegation level less.

    Every prompt-affecting field is inherited; only depth, the window it lives in, and chaining
    change, so the subagent never runs a prompt family no checkpoint was trained on.
    """
    parent = replace(library.get(SPEC), depth=2)
    sub = derive_subspec(parent)

    assert sub.depth == 1, "one level of delegation is consumed per nesting"
    # inherited: everything the compiler reads to build a prompt
    for field in (
        "level",
        "schedule",
        "max_turns",
        "min_turns_before_return",
        "fanout",
        "strategy_menu",
        "shared_menu_prompt",
        "declare_strategy",
        "answer_adapter",
        "start_context",
        "root_gen_cap",
        "subagent_solve_budget",
        "subagent_context_length",
    ):
        assert getattr(sub, field) == getattr(parent, field), f"{field} was not inherited"
    # changed: the nested episode is a SUBAGENT, so it lives in the subagent window...
    assert sub.root_context_length == parent.subagent_context_length
    # ...and is never chained (only the root's windows are bridged by digests)
    assert sub.digest.enabled is False


def test_subspec_recurses_to_the_leaves():
    """depth 3 -> 2 -> 1, then stop: the depth-1 spec is the bottom (its children are leaves)."""
    spec = replace(library.get(SPEC), depth=3)
    seen = [spec.depth]
    while spec.depth >= 2:
        spec = derive_subspec(spec)
        seen.append(spec.depth)
    assert seen == [3, 2, 1]


def test_subspec_is_deterministic():
    parent = replace(library.get(SPEC), depth=2)
    assert derive_subspec(parent).to_dict() == derive_subspec(parent).to_dict()


# --------------------------------------------------------------------------- prompt neutrality
def test_depth_changes_no_prompt_byte():
    """THE load-bearing test: depth 1 and depth 2 compile BYTE-IDENTICAL prompts.

    The compiler's only depth branch is `depth >= 1` vs `depth == 0`, so raising depth above 1
    cannot reach any prompt text. Without this, a depth sweep would not be a clean knob.
    """
    d1 = compile_spec(library.get(SPEC)).all_prompt_texts()
    for d in (2, 3):
        dn = compile_spec(replace(library.get(SPEC), depth=d)).all_prompt_texts()
        assert dn == d1, f"depth={d} changed the compiled prompts"


def test_nested_agent_sees_the_same_prompts_as_the_root():
    """The subagent is the root agent: its compiled prompts equal the root's, byte for byte.

    It holds for the resolved run spec too (no-declare + bare start), which is the build the study
    runs.
    """
    for spec in (library.get(SPEC), _resolved()):
        root_d1 = compile_spec(spec).all_prompt_texts()
        nested = compile_spec(derive_subspec(replace(spec, depth=2))).all_prompt_texts()
        assert nested == root_d1


def test_depth_is_bound_into_run_identity():
    """Depth must change the run identity, or a depth-2 cell could resume from depth-1 shards.

    behavior_id hashes every behavior-affecting spec field (not just the prompts), so depth
    separates the cells even though the prompts are identical — which is exactly the combination
    this study needs.
    """
    d1, d2 = _resolved(depth=1), _resolved(depth=2)
    assert d1.behavior_id() != d2.behavior_id()
    assert d1.spec_id() != d2.spec_id()


def test_depth1_reproduces_the_published_condition():
    """--depth 1 is a no-op: the study's baseline is the ALREADY-PUBLISHED pooled-238 wave.

    The depth-1 numbers are not re-run, they are read from the b1_8c3487a9 cells, so `--depth 1`
    and "no --depth at all" must resolve to that exact harness. If this breaks, the baseline and
    the treatment are no longer in one condition and the whole comparison is void.
    """
    assert _resolved(depth=None).behavior_id() == PUBLISHED_BEHAVIOR_ID
    assert _resolved(depth=1).behavior_id() == PUBLISHED_BEHAVIOR_ID


def test_depth_flag_rejects_nonsense():
    for bad in (0, -1):
        try:
            _resolved(depth=bad)
        except SystemExit:
            continue
        raise AssertionError(f"--depth {bad} should have been refused")


# --------------------------------------------------------------------------- runner: execution
def _backend():
    """Mock generate_fn routing by which template a call is on, plus the prompts it saw.

    Routing CANNOT use "is this the root or a nested agent", because at every depth the prompts are
    identical — that is the property under test. It keys on the template instead:
      "Report the result"  -> a report turn (leaf or nested agent)
      "### TASK\\n"         -> a depth-1 leaf solve  (note: the root's skeleton says "### TASKS")
      "Do not delegate..." -> a return turn
      "### SUBAGENT RESULTS" -> a middle delegating turn
      otherwise            -> turn 1 (### PROBLEM)
    Order matters: a return turn carries the results block too, so it must be matched first.
    """
    seen = []

    def fn(prompts, n, caps):
        out = []
        for p in prompts:
            for _ in range(n):
                seen.append(p)
                if "Report the result" in p:
                    out.append("### RESULT\nScope: the sum\nFinding: it is 4\nAnswer: \\boxed{4}")
                elif "### TASK\n" in p:
                    out.append("inline step-by-step reasoning; the answer is 4")
                elif "Do not delegate additional tasks" in p:
                    out.append("### RETURN\nconfirmed\n\\boxed{4}")
                elif "### SUBAGENT RESULTS" in p:
                    out.append("### ANSWER\nlooks right\n\\boxed{4}\nI verify.\nTASK: check the sum")
                else:
                    out.append("I delegate.\nTASK: solve the subproblem fully")
        return out

    return fn, seen


def _run(depth, compiled=None):
    spec = replace(library.get(SPEC), depth=depth)
    fn, seen = _backend()
    gen = MetaHarnessRolloutGenerator(spec, fn, MockTokenizer(), {"n": 1}, _compiled=compiled or compile_spec(spec))
    return gen.generate_rollouts(BATCH)[0], seen


def test_depth2_subagent_runs_a_full_episode_and_delegates():
    """A first-level subagent runs the 3-step harness and spawns leaves of its own."""
    st, _ = _run(2)
    sub = st.turns[0]["subagents"][0]

    assert sub["depth"] == 2  # spawned by a depth-2 agent
    ep = sub["nested_episode"]
    assert ep["spec_depth"] == 1  # its own children are the inline leaves
    assert ep["n_turns"] == 3  # it ran the same search -> verify -> return plan
    assert ep["terminated_by"] == "return"
    assert ep["messages"][0]["role"] == "system"  # it is a meta-agent, like the root
    # it delegated on both of its delegating steps, so it has two leaves of its own
    assert len(sub["nested_subagents"]) == 2
    assert all(leaf["depth"] == 1 for leaf in sub["nested_subagents"])
    # the leaf is the standard subagent: solve then report, no system prompt
    leaf = sub["nested_subagents"][0]
    assert [m["role"] for m in leaf["messages"]] == ["user", "assistant", "user", "assistant"]
    assert "### TASK" in leaf["messages"][0]["content"]


def test_depth1_is_unchanged():
    """Depth 1 must be exactly the standard harness: inline solve + report leaves."""
    st, _ = _run(1)
    sub = st.turns[0]["subagents"][0]
    assert sub["depth"] == 1
    assert "nested_episode" not in sub and "nested_subagents" not in sub
    assert [m["role"] for m in sub["messages"]] == ["user", "assistant", "user", "assistant"]


def test_parent_sees_the_same_report_shape_at_both_depths():
    """The parent's `### SUBAGENT RESULTS` block must look the same at depth 1 and depth 2.

    Otherwise the depth comparison confounds "my subagents got better" with "my context changed
    format". The nested agent takes the SAME report turn the leaves take, so the parent reads a
    `### RESULT` block either way.
    """
    blocks = {}
    for d in (1, 2):
        st, _ = _run(d)
        blocks[d] = st.turns[1]["user"]  # the verify turn's user message
        assert "### SUBAGENT RESULTS" in blocks[d]
        assert "### RESULT" in blocks[d], f"depth {d} parent did not receive a report-shaped result"
        assert "Answer: \\boxed{4}" in blocks[d]
        assert "### RETURN" not in blocks[d], "the nested return marker leaked into the parent"
    assert blocks[1] == blocks[2], "identical scripted replies must render an identical parent view"


def test_nested_agent_reports_on_work_it_can_see():
    """The nested agent writes its report INSIDE its own conversation.

    Reporting inside its own conversation keeps the report a compression of visible work. Given only
    the post-`### RETURN` block (~237 characters on the RL checkpoint, against 7k-17k characters of
    solve text behind a depth-1 leaf report), the model must EXPAND a stub it cannot justify.
    """
    st, _ = _run(2)
    sub = st.turns[0]["subagents"][0]
    roles = [m["role"] for m in sub["messages"]]
    # its own conversation: system prompt kept, then its turns, ending in the report exchange
    assert roles[0] == "system", "the nested agent's system prompt must survive into its report call"
    assert roles[-1] == "assistant" and roles[-2] == "user"
    assert sub["messages"][-1]["content"].startswith("### RESULT")
    assert "Report the result" in sub["messages"][-2]["content"]
    # the evidence its own subagents returned is visible to the reporter
    seen = "\n".join(m["content"] for m in sub["messages"])
    assert "### SUBAGENT RESULTS" in seen, "the reporter cannot see the work it is summarising"
    # and it is NOT the 4-message leaf shape: a nested agent is not a leaf, and pretending otherwise
    # would hand downstream scripts a plausible-looking fake solve trace
    assert len(sub["messages"]) > 4
    assert sub["nested_episode"]["report_dropped_turns"] == 0  # short mock turns all fit


def test_nested_report_trims_from_the_front_when_it_does_not_fit():
    """When the episode plus a report request overflows, the OLDEST turns go and the system prompt
    stays. Tail-truncating instead would silently drop the system prompt."""
    spec = replace(library.get(SPEC), depth=2)
    fn, _ = _backend()
    # a window so small that the full episode cannot be replayed
    gen = MetaHarnessRolloutGenerator(
        spec, fn, MockTokenizer(), {"n": 1, "subagent_context_length": 60}, _compiled=compile_spec(spec)
    )
    st = gen.generate_rollouts(BATCH)[0]
    sub = st.turns[0]["subagents"][0]
    assert sub["messages"][0]["role"] == "system", "system prompt was dropped instead of old turns"
    assert sub["nested_episode"]["report_dropped_turns"] > 0, "trimming was not recorded"
    # the full untrimmed episode is still on the record, so nothing is lost
    assert sub["nested_episode"]["n_turns"] == 3


def test_nested_subagent_is_not_flagged_as_having_solved_inline():
    """`returned` must stay False on a nested agent.

    For a leaf, returned=True means "self-terminated during solve, 2 messages, no report turn", and
    finalize_meta asserts exactly that assistant-message count. Reusing the flag for "its episode
    ended by ### RETURN" would mark a 3-turn delegating agent as having solved inline.
    """
    st, _ = _run(2)
    sub = st.turns[0]["subagents"][0]
    assert sub["returned"] is False
    # how the episode ended is still recorded, just in its own field
    assert sub["nested_episode"]["terminated_by"] == "return"


def test_splice_reaches_the_nested_leaves():
    """The training-prompt splice must apply at EVERY depth.

    The nested runner re-compiles its sub-spec, which would regenerate the compiler's default
    subagent prompts — so without explicit propagation a spliced run would send training bytes to
    the root's leaves and compiler bytes to the nested ones: two prompt families in one cell.
    """
    spec = replace(library.get(SPEC), depth=2)
    spliced = replace(
        compile_spec(spec),
        subagent_solve_template="### TASK\n{task}\n\nSPLICED-SOLVE\n",
        subagent_report_prompt="Report the result. SPLICED-REPORT\n",
    )
    _, seen = _run(2, compiled=spliced)
    # A report call REPLAYS the solve turn, so the solve bytes also appear in report prompts; isolate
    # the actual solve calls rather than counting raw occurrences.
    leaf_solves = [p for p in seen if "### TASK\n" in p and "Report the result" not in p]
    reports = [p for p in seen if "Report the result" in p]
    assert len(leaf_solves) == 4, f"expected 4 nested leaf solves, saw {len(leaf_solves)}"
    assert all("SPLICED-SOLVE" in p for p in leaf_solves), "a nested leaf got unspliced solve bytes"
    # 4 leaf reports + 2 nested-agent reports, every one on the spliced report prompt
    assert len(reports) == 6, f"expected 6 report calls, saw {len(reports)}"
    assert all("SPLICED-REPORT" in p for p in reports), "a report call got unspliced bytes"
    assert not any("Solve the task carefully" in p for p in seen), "compiler default leaked in"


def test_depth_profile_only_emitted_when_the_harness_recurses():
    """`depth_profile` must be ABSENT at depth 1, so existing records stay byte-identical.

    finalize_meta's `_content_hash` hashes every non-volatile record key, so a new key on depth-0/1
    records would give a resumed shard dir two hashes for one rollout identity and hard-fail dedup.
    Gating the key on depth >= 2 keeps depth-0/1 records unchanged.
    """
    st1, seen1 = _run(1)
    rec1 = st1.to_record()
    assert "depth_profile" not in rec1
    # the accounting itself is still correct at depth 1: 3 root turns + 2 leaves x 2 calls = 7
    p1 = st1._depth_profile(rec1["subagents"])
    assert p1 == {"spec_depth": 1, "agents_by_depth": {"1": 2}, "n_leaf_solves": 2, "n_llm_calls": 7}
    assert p1["n_llm_calls"] == len(seen1), "call count must match the backend's actual calls"


def test_depth_profile_accounts_for_the_whole_tree():
    """Compute accounting, so the accuracy gain can be read against what it cost.

    depth 2: 3 root turns + 2 nested x (3 episode turns + 1 report) + 4 leaves x 2 = 19
    """
    st2, seen2 = _run(2)
    p2 = st2.to_record()["depth_profile"]
    assert p2 == {"spec_depth": 2, "agents_by_depth": {"2": 2, "1": 4}, "n_leaf_solves": 4, "n_llm_calls": 19}
    assert p2["n_llm_calls"] == len(seen2), "call count must match the backend's actual calls"


def test_depth3_terminates_and_stamps_every_level():
    """Depth generalises: nothing in the recursion is hardcoded to 2."""
    st, seen = _run(3)
    prof = st.to_record()["depth_profile"]
    assert prof["spec_depth"] == 3
    assert sorted(prof["agents_by_depth"]) == ["1", "2", "3"]
    # each level fans out by 2 (one task per delegating step, two delegating steps per agent)
    assert prof["agents_by_depth"] == {"3": 2, "2": 4, "1": 8}
    assert prof["n_leaf_solves"] == 8
    assert prof["n_llm_calls"] == len(seen)


def test_record_stays_schema_compatible():
    """The unified record keys every downstream consumer reads are untouched at depth 2."""
    st, _ = _run(2)
    rec = st.to_record()
    for key in (
        "problem_id",
        "problem",
        "answer",
        "rollout_id",
        "root",
        "subagents",
        "n_search_subagents",
        "answering_turns",
        "reward_list",
        "parse_failed",
        "harness",
        "n_turns",
        "terminated_by",
        "turn_types",
    ):
        assert key in rec, f"depth 2 dropped record key {key}"
    assert rec["answering_turns"] == [4, 6]  # A2, A3 — grading is unchanged
    assert rec["harness"]["spec"]["depth"] == 2
    assert replace(library.get(SPEC), depth=2).spec_id() == rec["harness"]["spec_id"]
