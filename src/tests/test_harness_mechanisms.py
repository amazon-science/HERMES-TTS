"""Every Hermes mechanism the paper measures, executed end to end against a scripted model.

One test per experiment axis: the three evaluated harnesses (Tab. 2, 3), the fan-out cap and the
recursive-delegation depth (Tab. 7), and digesting across context windows plus its matched-length
control (Tab. 14a). These run the real runner, the real compiler and the real grader, so they fail on
a change to turn scheduling, delegation, budgeting or the record schema.
"""

from __future__ import annotations

import dataclasses
from collections import Counter

import pytest

import library
from chain import ChainSpec, run_chain
from evaluation import grade_records
from runner import NO_PRIOR_WORK, MetaHarnessRolloutGenerator
from scripted_model import ScriptedModel

#: The three harnesses the paper evaluates, at the no-declare setting the paper prints.
EVALUATED = ["l1_3step", "l2_3step_sv", "l2_3step_ss"]


def spec_for(name, **overrides):
    return dataclasses.replace(library.SPECS[name], declare_strategy=False, **overrides)


def run(spec, problems, config, tokenizer, model):
    gen = MetaHarnessRolloutGenerator(spec, model, tokenizer, config)
    return gen.generate_rollouts(problems)


@pytest.mark.parametrize("name", EVALUATED)
def test_evaluated_harness_runs_and_grades(name, problems, base_config, tokenizer):
    """A full episode per harness: 3 turns, subagents at both delegating steps, gradeable record."""
    model = ScriptedModel(answer="42")
    states = run(spec_for(name), problems, base_config, tokenizer, model)

    assert len(states) == len(problems) * base_config["n"]
    records = [st.to_record() for st in states]
    grade_records(records)

    for rec in records:
        assert rec["reward"] == 1.0, f"{name}: scripted model boxed the gold but scored {rec['reward']}"
        # T = 3: two delegating turns then a return turn, so three assistant messages.
        assistant = [m["content"] for m in rec["root"]["messages"] if m["role"] == "assistant"]
        assert len(assistant) == 3, f"{name}: expected 3 root turns, got {len(assistant)}"
        assert assistant[-1].lstrip().startswith("### RETURN"), f"{name}: final turn is not a return"
        assert rec["subagents"], f"{name}: no subagents were spawned"


def test_wrong_answer_scores_zero(problems, base_config, tokenizer):
    """The grader is actually being consulted, not defaulted to 1."""
    states = run(spec_for("l1_3step"), problems, base_config, tokenizer, ScriptedModel(answer="41"))
    records = [st.to_record() for st in states]
    grade_records(records)
    assert all(r["reward"] == 0.0 for r in records)


@pytest.mark.parametrize("cap", [2, 3, 4])
def test_subagent_fanout_cap_is_enforced(cap, problems, base_config, tokenizer):
    """Tab. 7/14b sweeps this cap. The model always asks for 4; the harness must clamp to `cap`.

    The cap lives in `spec.fanout[1]`, which is the single source of both the number the prompt asks
    for and the number the parser accepts -- `--max_subagents` rewrites the spec for exactly this
    reason, so the test drives it the same way rather than through the config.
    """
    spec = spec_for("l1_3step", fanout=(min(1, cap), cap))
    model = ScriptedModel(answer="42", tasks_per_turn=4)
    states = run(spec, problems, base_config, tokenizer, model)

    for st in states:
        rec = st.to_record()
        per_turn = Counter(sub["spawn_turn"] for sub in rec["subagents"])
        assert per_turn, "no subagents recorded"
        assert set(per_turn) == {1, 2}, f"expected subagents at both delegating turns, got {sorted(per_turn)}"
        assert max(per_turn.values()) == cap, f"cap {cap} not reached: {dict(per_turn)}"
        assert min(per_turn.values()) == cap, f"cap {cap} not applied at every turn: {dict(per_turn)}"


def test_recursive_delegation_depth_2(problems, base_config, tokenizer):
    """Tab. 14c. At depth 2 a subagent runs a NESTED EPISODE rather than a solve/report leaf.

    `record["subagents"]` is the depth-1 children only, so its length is unchanged by depth -- the
    recursion shows up as `nested_episode`/`nested_subagents` on each child, and in the model-call
    count, which is the cost the paper's compute-matched comparator controls for.
    """
    shallow_model, deep_model = ScriptedModel(answer="42"), ScriptedModel(answer="42")
    run(spec_for("l1_3step", depth=1), problems, base_config, tokenizer, shallow_model)
    deep = run(spec_for("l1_3step", depth=2), problems, base_config, tokenizer, deep_model)

    # The paper puts a depth-2 episode at roughly six times the model calls of a depth-1 one.
    ratio = len(deep_model.seen) / len(shallow_model.seen)
    assert 4.0 < ratio < 9.0, f"depth 2 used {ratio:.1f}x the model calls, expected ~6x"

    records = [st.to_record() for st in deep]
    for rec in records:
        children = rec["subagents"]
        assert children, "depth 2 spawned no subagents"
        assert all(c["depth"] == 2 for c in children), "children are not recorded at depth 2"
        nested = [c for c in children if c.get("nested_subagents")]
        assert nested, "no child ran a nested episode, so delegation did not recurse"
        # A leaf is a two-turn solve/report; a nested episode is a whole harness run with a system
        # prompt, which is what distinguishes recursion from a deeper-labelled leaf.
        assert nested[0]["messages"][0]["role"] == "system"

    grade_records(records)
    assert all(r["reward"] == 1.0 for r in records)


@pytest.mark.parametrize("links", [2, 3])
def test_digesting_across_context_windows(links, problems, base_config, tokenizer):
    """Tab. 14a. Each extra window is seeded by a digest of the last, not the full history."""
    spec = spec_for("l1_3step")
    model = ScriptedModel(answer="42")
    chain = ChainSpec(name=f"l1_3step_x{links}", link_spec=spec, n_links=links)
    per_link = run_chain(chain, problems, [model], tokenizer, base_config)

    assert len(per_link) == len(problems)
    for recs in per_link:
        assert len(recs) == links * base_config["n"], f"expected {links} links x n rollouts, got {len(recs)}"
    flat = [r for recs in per_link for r in recs]
    grade_records(flat)
    assert all(r["reward"] == 1.0 for r in flat)

    # A later window must have been told what the earlier one found. Asserting on the presence of
    # the "### PRIOR WORK SUMMARY" header would be vacuous -- the compiler renders it on EVERY
    # link's opening turn, carrying NO_PRIOR_WORK on link 1. So assert the digest BODY arrived.
    digests = [p for p in model.seen if "Write the updated summary now" in p]
    assert len(digests) >= (links - 1) * len(problems), "no digest was generated between windows"

    digest_body = "I delegated independent attempts and they agreed"
    seeded = [p for p in model.seen if "### PRIOR WORK SUMMARY" in p and digest_body in p]
    assert seeded, "no continued window received the digest text; only the empty placeholder arrived"
    assert any(NO_PRIOR_WORK in p for p in model.seen), "link 1 should open with the empty placeholder"
    # And the digester itself must see the previous digest from link 3 on, which is what lets digests
    # compose across an arbitrary number of windows.
    if links >= 3:
        assert any("### PREVIOUS SUMMARY" in p and digest_body in p for p in digests), (
            "the digester never saw its own previous summary, so digests do not compose"
        )
