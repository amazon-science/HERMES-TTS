"""CPU tests for the digestion-training pipeline (rl/digestion, rl/scripts/digestion.py).

Each test guards a way the experiment could run cleanly and still be wrong:
  * train/eval turn-0 parity -- the trained `_digest` specs must render the eval's window-2 text;
  * the sidecar must address exactly the right rows through the REAL key resolver and prior_work_for;
  * selection must pair a right and a wrong prior inside every intermediate problem;
  * the frozen-digest set must re-serve exactly the digests the baseline's link 1 opened on;
  * contrasts must be paired (a model minus itself is exactly zero).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_RL = Path(__file__).resolve().parents[1] / "rl"
_STAGED = _RL.parent
sys.path.insert(0, str(_RL))
sys.path.insert(0, str(_STAGED / "harness"))
sys.path.insert(0, str(_STAGED / "meta_harness"))

from digestion import build as B  # noqa: E402
from digestion import pool as P  # noqa: E402
from digestion import score as S  # noqa: E402

ARTIFACT = _RL / "curriculum/artifacts/curriculum_prompts_v4nd.json"
PAIRS = {
    "rl_l1_3step_sv_digest": "l1_3step",
    "rl_l2_3step_sv_digest": "l2_3step_sv",
    "rl_l2_3step_ss_digest": "l2_3step_ss",
}


# ---- parity with the eval harness and the RL runtime ---------------------------------------------
@pytest.mark.parametrize("rl_name,lib_name", sorted(PAIRS.items()))
def test_digest_specs_render_the_eval_window2_prompt(rl_name, lib_name):
    """The trained `_digest` turn 0 (+ later turns + system prompt) is byte-identical to what the no-declare
    chain eval compiles, so a digest-trained row sees exactly the eval's window-2 opening."""
    import library
    from compiler import compile_spec
    from generate_meta import resolve_run_spec

    art = json.loads(ARTIFACT.read_text())
    spec = resolve_run_spec(
        argparse.Namespace(
            no_declare_strategy=True,
            max_subagents=3,
            digest_input_budget=5120,
            bare_start_context=False,
            start_context_path=None,
            chain_links=3,
            depth=None,
        ),
        library.SPECS[lib_name],
    )
    comp = compile_spec(spec)
    turns = art["specs"][rl_name]["turns"]
    tmpl = [t["template"] if isinstance(t, dict) else t for t in turns]
    assert art["system_prompt"] == comp.system_prompt
    assert tmpl == [t.template for t in comp.scheduled_turns]
    assert "### PRIOR WORK SUMMARY" in tmpl[0] and "{previous_attempts}" in tmpl[0]


def test_fill_and_placeholder_match_the_rl_and_eval_runtimes():
    import runner
    from curriculum import meta_curriculum as mc

    assert B.NO_PRIOR_WORK == mc.NO_PRIOR_WORK == runner.NO_PRIOR_WORK
    t = "A {problem} B \\boxed{} {previous_attempts} {other}"
    kw = {"problem": "x{y}", "previous_attempts": "p \\boxed{3}"}
    assert B.fill(t, **kw) == mc.fill(t, **kw) == runner.fill(t, **kw)


def test_sidecar_serves_only_digest_rows_through_prior_work_for():
    """Scratch rows must render "(none provided)" (missing key), digest rows their own text, validation none."""
    from curriculum.meta_curriculum import MetaCurriculumHarness

    side = {"dgt:p:right": "R \\boxed{1}", "dgt:p:wrong": "W \\boxed{2}"}
    h = SimpleNamespace(start_context_map=side)
    pw = MetaCurriculumHarness.prior_work_for
    assert pw(h, True, False, "dgt:p:scratch") == (B.NO_PRIOR_WORK, False)
    assert pw(h, True, False, "dgt:p:right") == ("R \\boxed{1}", True)
    assert pw(h, True, True, "dgt:p:right") == (B.NO_PRIOR_WORK, False)  # validation never injects
    assert pw(SimpleNamespace(start_context_map={}), True, False, "dgt:p:right") == (B.NO_PRIOR_WORK, False)


# ---- fixtures ------------------------------------------------------------------------------------
def _ep(seed, rid, reward, digest, correct):
    return {
        "seed": seed,
        "rollout_id": rid,
        "reward": reward,
        "digest": digest,
        "digest_answer": "a" if digest else None,
        "digest_correct": correct,
    }


def _prob(pid, k, row=0, problem=None):
    """k of 6 episodes correct; each episode's digest shares its correctness."""
    eps = []
    for i in range(6):
        seed, rid = f"s{42 + i // 2}", i % 2
        ok = i < k
        eps.append(_ep(seed, rid, float(ok), f"{pid} digest {i} \\boxed{{{int(ok)}}}", ok))
    return {"id": pid, "problem": problem or f"problem {pid}", "answer": "1", "source_row": row, "episodes": eps}


def _fits_all(p, prior):
    return True


# ---- selection -----------------------------------------------------------------------------------
def test_stratified_take_water_fills():
    strata = {1: list("abcdefgh"), 2: list("ij"), 3: list("klmnop")}
    got = P.stratified_take(strata, 9)
    assert len(got) == 9 and set("ij") <= set(got)  # the short stratum is exhausted
    assert sum(x in "abcdefgh" for x in got) in (3, 4) and sum(x in "klmnop" for x in got) in (3, 4)
    assert P.stratified_take(strata, 100) == list("abcdefgh") + list("ij") + list("klmnop")


def test_intermediate_selects_only_paired_band_problems_deterministically():
    probs = {f"p{k}_{j}": _prob(f"p{k}_{j}", k, row=10 * k + j) for k in range(7) for j in range(4)}
    sel = P.select(probs, "intermediate", 12, _fits_all, seed=7)
    assert len(sel) == 12
    assert all(1 <= P.k_of(probs[p]) <= 5 for p in sel)
    for p in sel:
        right, wrong = P.split_candidates(probs[p], _fits_all)
        assert right and wrong
    assert sel == P.select(probs, "intermediate", 12, _fits_all, seed=7)  # pure function of inputs
    assert sel != P.select(probs, "intermediate", 12, _fits_all, seed=8)
    excl = P.select(probs, "intermediate", 20, _fits_all, seed=7, exclude=["p1_0", "p2_0"])
    assert "p1_0" not in excl and "p2_0" not in excl


def test_budget_excludes_unservable_problems():
    probs = {"a": _prob("a", 3), "b": _prob("b", 3)}

    def fits(p, prior):  # in "b" no WRONG digest fits -> not paired -> not selectable
        return not (p["id"] == "b" and prior is not None and prior.endswith("{0}"))

    assert P.select(probs, "intermediate", 10, fits, seed=0) == ["a"]
    assert P.select(probs, "intermediate", 10, lambda p, x: x is not None, seed=0) == []  # scratch must fit


def test_hardest_and_mixture():
    probs = {f"p{k}_{j}": _prob(f"p{k}_{j}", k) for k in range(7) for j in range(3)}
    hard = P.select(probs, "hardest", 4, _fits_all, seed=1)
    assert [P.k_of(probs[p]) for p in hard] == [0, 0, 0, 1]
    mix = P.select(probs, "mixture", 10, _fits_all, seed=1, hard_frac=0.3)
    assert sum(P.k_of(probs[p]) == 0 for p in mix) == 3 and len(mix) == 10


def test_choose_priors_pairs_and_prefers_the_init_seed():
    p = _prob("x", 3)  # correct episodes: s42 r0, s42 r1, s43 r0
    pri = P.choose_priors(p, _fits_all, seed=0, prefer_seed="s42")
    assert [c for c, _ in pri] == ["right", "wrong"]
    assert pri[0][1]["seed"] == "s42" and pri[0][1]["digest_correct"] is True
    assert pri[1][1]["digest_correct"] is False
    alt = P.choose_priors(_prob("z", 0), _fits_all, seed=0)
    assert [c for c, _ in alt] == ["wrong", "wrong_alt"] and alt[0][1]["digest"] != alt[1][1]["digest"]


def test_near_duplicates_ignores_latex_delimiters():
    probs = {
        "a": {"problem": r"Let $x+y=10$ and \(xy=21\). Find $x^2+y^2$."},
        "b": {"problem": "A totally different combinatorics question about 7 colored beads."},
    }
    hits = P.near_duplicates(probs, [r"Let \(x+y=10\) and $xy=21$. Find \(x^2+y^2\)."], 0.6)
    assert set(hits) == {"a"} and hits["a"][0] == pytest.approx(1.0)


# ---- training rows -------------------------------------------------------------------------------
def _src_rows(probs):
    rows = [None] * (1 + max(int(p["source_row"]) for p in probs.values()))
    for p in probs.values():
        rows[int(p["source_row"])] = {
            "prompt": [{"role": "user", "content": p["problem"]}],
            "data_source": "ds",
            "ability": "reasoning",
            "reward_model": {"ground_truth": p["answer"], "mean_reward": 0.5},
        }
    return rows


def test_training_rows_three_per_problem_and_sidecar_only_on_digest_rows():
    probs = {"a": _prob("a", 2, row=0), "b": _prob("b", 4, row=1)}
    rows, side, table = B.build_training_rows(
        probs, ["a", "b"], lambda p: P.choose_priors(p, _fits_all, seed=0), _src_rows(probs)
    )
    assert len(rows) == 6 and len(side) == 4 and len(table) == 6
    keys = [r["extra_info"]["problem_key"] for r in rows]
    assert keys == ["dgt:a:scratch", "dgt:a:right", "dgt:a:wrong", "dgt:b:scratch", "dgt:b:right", "dgt:b:wrong"]
    assert set(side) == {k for k in keys if not k.endswith(":scratch")}
    for r in rows:  # the problem is copied verbatim; only the served prior differs
        assert B.problem_of_prompt(r["prompt"]) == probs[r["extra_info"]["pool_id"]]["problem"]
        assert r["reward_model"]["ground_truth"] == "1"
    assert side["dgt:a:right"].endswith("{1}") and side["dgt:a:wrong"].endswith("{0}")


def test_training_rows_refuse_a_misaligned_source_row():
    probs = {"a": _prob("a", 2, row=0)}
    src = _src_rows(probs)
    src[0]["prompt"][0]["content"] = "some other problem"
    with pytest.raises(ValueError, match="different problem"):
        B.build_training_rows(probs, ["a"], lambda p: P.choose_priors(p, _fits_all, seed=0), src)


def test_rows_resolve_to_their_own_key_in_the_real_agent_loop():
    """resolve_problem_key's precedence-1 branch must return OUR key for every row (else verl's index=0
    default collapses the sidecar). Runs in-process when verl imports, else in the verl venv."""
    probs = {"a": _prob("a", 2, row=0)}
    rows, _, _ = B.build_training_rows(probs, ["a"], lambda p: P.choose_priors(p, _fits_all, seed=0), _src_rows(probs))
    kwargs = [{"extra_info": r["extra_info"], "data_source": r["data_source"], "index": 0} for r in rows]
    want = [r["extra_info"]["problem_key"] for r in rows]
    try:
        from curriculum.agent_loop import resolve_problem_key
    except ImportError:
        py = _STAGED / ".venv_verl/bin/python"
        if not py.exists():
            pytest.skip("no verl venv to import curriculum.agent_loop")
        code = (
            "import json,sys;sys.path.insert(0,%r);from curriculum.agent_loop import resolve_problem_key;"
            "print(json.dumps([resolve_problem_key(k,'') for k in json.loads(sys.stdin.read())]))" % str(_RL)
        )
        out = subprocess.run(
            [str(py), "-c", code],
            input=json.dumps(kwargs),
            capture_output=True,
            text=True,
            check=True,
            cwd=str(_STAGED),
            env={**os.environ, "PYTHONWARNINGS": "ignore"},
        )
        assert json.loads(out.stdout.strip().splitlines()[-1]) == want
        return
    assert [resolve_problem_key(k, "") for k in kwargs] == want


class _WsTok:
    """Whitespace 'tokenizer' with a chat template: enough to test the budget arithmetic."""

    def apply_chat_template(self, msgs, add_generation_prompt, tokenize):
        text = " ".join(f"<{m['role']}> {m['content']}" for m in msgs)
        return text + (" <assistant>" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": text.split()}


def test_prompt_budget_takes_the_worst_spec_and_renders_the_placeholder():
    art = json.loads(ARTIFACT.read_text())
    bud = B.PromptBudget(_WsTok(), art, B.DIGEST_SPECS, max_prompt_len=10_000, margin=0)
    assert B.NO_PRIOR_WORK in bud.render(B.DIGEST_SPECS[0], "P", None)
    n_scratch = bud.tokens("two words", None)
    n_digest = bud.tokens("two words", "a b c d e f g h")
    assert n_digest > n_scratch
    per_spec = [len(bud.render(s, "two words", None).split()) for s in B.DIGEST_SPECS]
    assert n_scratch == max(per_spec)
    tight = B.PromptBudget(_WsTok(), art, B.DIGEST_SPECS, max_prompt_len=n_scratch, margin=0)
    # "(none provided)" is 2 whitespace tokens, so a 3-token prior is the smallest that must overflow
    assert tight.fits({"problem": "two words"}, None) and not tight.fits({"problem": "two words"}, "x y z")


# ---- frozen-digest eval --------------------------------------------------------------------------
def _chain(pid, rid, li, reward, digest_out, incoming):
    return {
        "problem_id": pid,
        "rollout_id": rid,
        "reward": reward,
        "chain": {"link_index": li, "incoming_digest": incoming, "ablate_digest": False},
        "digest": {"text": digest_out} if digest_out else None,
    }


def test_frozen_eval_reserves_exactly_the_link1_openings():
    eval_rows = [{"id": "q1", "problem": "Q1", "answer": "3", "answer_schema": "scalar_exact"}]
    recs = []
    for rid in range(2):
        d = f"digest {rid} \\boxed{{{rid}}}"
        recs += [_chain("q1", rid, 0, 0.0, d, ""), _chain("q1", rid, 1, 1.0, None, d)]
    rows, side, index = B.build_frozen_eval(recs, eval_rows, n=2)
    assert [r["id"] for r in rows] == ["q1#c0", "q1#c1"]
    assert rows[0]["answer_schema"] == "scalar_exact" and rows[0]["problem"] == "Q1"
    assert side == {"q1#c0": "digest 0 \\boxed{0}", "q1#c1": "digest 1 \\boxed{1}"}
    assert index["q1#c1"] == {"problem_id": "q1", "rollout_id": 1}
    bad = [dict(r) for r in recs]
    bad[3] = _chain("q1", 1, 1, 1.0, None, "something else")
    with pytest.raises(ValueError, match="did not open"):
        B.build_frozen_eval(bad, eval_rows, n=2)
    with pytest.raises(ValueError, match="coverage"):
        B.build_frozen_eval(recs[:2], eval_rows, n=2)


def test_frozen_key_matches_chain_link_keys():
    """chain.run_chain keys link>0 episodes as f"{pid}#c{ri}"; the frozen set must use the same."""
    src = (_STAGED / "meta_harness/chain.py").read_text()
    assert "key = f\"{p['problem_id']}#c{ri}\"" in src
    assert B.frozen_key("aime_2024:60", 7) == "aime_2024:60#c7"


# ---- scoring -------------------------------------------------------------------------------------
def test_paired_contrast_of_a_model_with_itself_is_zero_and_ratio_is_pooled():
    pids = [f"p{i}" for i in range(30)]
    bs = S.Bootstrap(pids, reps=500, seed=0)
    self_links = {li: {p: (i % 5) / 5 for i, p in enumerate(pids)} for li in range(3)}
    filler = {li: {p: 0.3 for p in pids} for li in range(3)}
    frozen = {
        p: {"sum": 8.0, "n": 16, "Rn": float(i % 3), "Rd": 4, "Kn": 3.0, "Kd": 4, "An": 1, "Ad": 4}
        for i, p in enumerate(pids)
    }
    a = S.model_stats(bs, self_links, filler, frozen)
    c = S.contrast(a, S.model_stats(bs, self_links, filler, frozen))
    assert all(v["point"] == 0 and v["lo"] == 0 and v["hi"] == 0 for v in c.values())
    assert a["F"][0] == pytest.approx(0.5)
    assert a["U"][0] == pytest.approx(0.5 - sum((i % 5) / 5 for i in range(30)) / 30)
    assert a["R"][0] == pytest.approx(sum(i % 3 for i in range(30)) / 120)  # pooled ratio, not a mean
    assert a["DiD1"][0] == pytest.approx(0.0)


def test_informative_group_probability():
    assert P.informative(0.0) == 0.0 and P.informative(1.0) == 0.0
    assert P.informative(0.5) == pytest.approx(1 - 2 / 256)


# ---- generate_meta: --emit_final_digest ----------------------------------------------------------
def test_emit_final_digest_enters_identity_only_when_set():
    import generate_meta

    base = argparse.Namespace(ablate_digest=False, subagent_solve_prompt_path=None, subagent_report_prompt_path=None)
    spec = SimpleNamespace(name="l1_3step", spec_id=lambda: "x", digest=SimpleNamespace(template_id="digest_v1"))
    off = generate_meta._spec_identity(base, spec, "b1", "sha", 1)
    assert "emit_final_digest" not in off  # existing manifests keep resuming
    on = generate_meta._spec_identity(argparse.Namespace(**vars(base), emit_final_digest=True), spec, "b1", "sha", 1)
    assert on["emit_final_digest"] is True
    # the flag must actually reach run_chain, and a one-window run must take the chain path when set
    src = (_STAGED / "meta_harness/generate_meta.py").read_text()
    assert "emit_final_digest=args.emit_final_digest" in src
    assert "use_chain = args.chain_links > 1 or args.emit_final_digest" in src
