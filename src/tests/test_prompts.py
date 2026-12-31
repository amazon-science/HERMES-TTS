"""The prompts are the experiment, so they get pinned.

Prompt text is behaviour here: `harness/prompts/*.txt` are re-read on every rollout, and the compiled
curriculum prompts are hashed into the RL artifact. These tests are the bit-identity check the
repo asks for, expressed as assertions rather than as a procedure someone has to remember.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

import build_artifact
import library
from compiler import compile_spec

SRC = Path(__file__).resolve().parents[1]
ARTIFACT = SRC / "rl" / "curriculum" / "artifacts" / "curriculum_prompts_v4nd.json"

#: The paper prints these harnesses, at declare_strategy=False.
PAPER_SPECS = ["l1_3step", "l2_3step_sv", "l2_3step_ss"]

#: The six strategies Prompt A.2's menu offers, verbatim.
PAPER_MENU = [
    "solve independent subproblems obtained by decomposing the original problem",
    "solve the full problem independently using different named approaches",
    "solve the full problem independently using the same task and no prescribed approach",
    "verify the current boxed answer using independent targeted checks",
    "independently verify the assumptions and intermediate steps supporting the current boxed answer",
    "resolve the disagreement between the candidate answers and identify the source of the discrepancy",
]


def compiled(name):
    spec = dataclasses.replace(library.SPECS[name], declare_strategy=False)
    return compile_spec(spec).all_prompt_texts()


@pytest.mark.parametrize("name", PAPER_SPECS)
def test_l1_offers_exactly_the_published_menu(name):
    """L1 shows all six strategies at every delegating step; L2 shows one category per step."""
    texts = compiled(name)
    delegating = [v for k, v in texts.items() if k.startswith("turn") and "TASK:" in v]
    assert delegating, f"{name} has no delegating turn"
    for turn in delegating:
        offered = [m for m in PAPER_MENU if m in turn]
        expected = 6 if name == "l1_3step" else 3
        assert len(offered) == expected, f"{name}: turn offers {len(offered)} strategies, expected {expected}"


def test_no_declare_drops_the_strategy_declaration():
    """The paper's prompts carry no `STRATEGY:` line and no canonical strategy ids."""
    for name in PAPER_SPECS:
        for key, text in compiled(name).items():
            assert "STRATEGY:" not in text, f"{name}/{key} still asks for a STRATEGY: line"
            assert "Choose ONE" not in text, f"{name}/{key} still caps the step at one strategy"
            for sid in ("search_decompose_parallel", "verify_answer_targeted", "search_independent_diverse"):
                assert sid not in text, f"{name}/{key} leaks the canonical id {sid}"


def test_subagent_prompts_are_the_tracked_files():
    """One route to the subagent turns, not two: the shared files are what the harness sends.

    The compiled text must match the tracked files byte for byte, trailing whitespace included.
    """
    solve = (SRC / "harness" / "prompts" / "subagent_solve_prompt.txt").read_text()
    report = (SRC / "harness" / "prompts" / "subagent_report_prompt.txt").read_text()
    texts = compiled("l1_3step")
    # Deliberately NOT .strip(): trailing whitespace is the exact drift this pins, so normalising it
    # away would defeat the test.
    assert texts["subagent_solve"] == solve
    assert texts["subagent_report"] == report


def test_artifact_matches_the_tracked_compiler_at_its_own_declare_setting():
    """The RL drift guard, as a test.

    The shipped artifact is a `--no-declare` build and the default declare=True compiles a different
    prompt set, so the guard must recompute the hash at the variant recorded in provenance.
    """
    artifact = json.loads(ARTIFACT.read_text())
    prov = artifact["provenance"]
    assert "declare_strategy" in prov, "artifact does not record which declare variant it is"

    live = build_artifact.compute_compiler_prompt_hash(SRC / "meta_harness", declare=prov["declare_strategy"])
    assert live == prov["compiler_prompt_hash"], (
        "the tracked compiler no longer reproduces the artifact's stamped hash; rebuild it with "
        "`python3 rl/curriculum/build_artifact.py --no-declare`"
    )

    # And the wrong variant must NOT match, or the guard would pass on a drifted artifact.
    other = build_artifact.compute_compiler_prompt_hash(SRC / "meta_harness", declare=not prov["declare_strategy"])
    assert other != prov["compiler_prompt_hash"], "the declare flag no longer changes the prompts"


def test_artifact_carries_the_three_schedulable_specs():
    """The curriculum config names these; a missing one fails at the first rollout otherwise."""
    specs = json.loads(ARTIFACT.read_text())["specs"]
    for name in ("rl_l1_3step_sv", "rl_l2_3step_sv", "rl_l2_3step_ss"):
        assert name in specs, f"{name} missing from the compiled artifact"


def test_system_prompt_sidecar_matches_the_artifact():
    """The agent loop reads the .txt; the artifact carries the same string. They must agree."""
    artifact = json.loads(ARTIFACT.read_text())
    sidecar = ARTIFACT.with_name("curriculum_system_prompt_v4nd.txt").read_text()
    assert sidecar == artifact["system_prompt"]
