"""PINS the action-protocol contract between the compiled curriculum prompts and the RL runtime.

WHY THIS SUITE EXISTS
=====================
The compiled curriculum prompts instruct TWO actions (shared system prompt, verified in
`test_instructed_contract_is_two_actions`):

    1. Delegate: `TASK: <self-contained task>` lines, 1-3 per step
    2. Return:   `### RETURN` on its own line ... "This ends the episode."

The RL runtime parses every root turn with `harness/fixed.py:parse_tasks` (imported by
`rl/harness/engine.py`) -- the LEGACY FIXED harness's parser, whose own prompts never mention
`### RETURN` at all. It implements action 1 only, and with looser task rules than
`meta_harness/runner.py` (which produced every offline rollout and the Stage I initializer).

The load-bearing distinctions this suite pins:

  * NOT a silent drop. `parse_tasks` reads the instructed `TASK:` format correctly on all three
    pre-registered specs -- so the arms are launchable (test_preregistered_specs_parse).
  * D1 IS a real RL-vs-meta parser divergence (skeleton echo), constructed and shown disagreeing.
  * D2 IS NOT. `runner._ingest_scheduled_turn` never calls `parse_return` either, so on the arms'
    SCHEDULED specs the offline generator ignores an early `### RETURN` exactly as the RL runtime
    does. RETURN-wins exists only on the DYNAMIC path (`runner._ingest_dynamic_turn`), which no
    artifact spec uses. `test_D2_is_symmetric_with_the_offline_scheduled_path` pins this, because
    enforcing RETURN-wins RL-side ALONE would make the RL runtime diverge FROM the corpus the Stage I
    initializer was trained on -- the opposite of parity.
  * A COMPILER RENAME MUST FAIL A TEST, not a rollout. If a future `meta_harness/compiler.py` edit
    changes the task marker, `action: "delegate"` stays put while every task becomes unparseable and
    every rollout silently delegates nothing. `test_renamed_task_marker_is_rejected` proves the
    preflight catches that; `test_marker_constants_match_meta_runner` proves the regexes have not
    drifted from `meta_harness/runner.py`.

RUNNING -- a PLAIN SCRIPT (.venv_verl has no pytest), from src/:

    python3 tests/test_curriculum_protocol.py

`check()` records a failure instead of raising, so one run reports every failed check. The script
exits non-zero on any failure; under pytest, an autouse fixture fails each test that recorded one.

Pure CPU: no verl, no ray, no model, no GPU. It imports `rl/curriculum/protocol.py` and
`harness/fixed.py` only.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# src/tests/test_curriculum_protocol.py -> parents[1] = src, so the package is src/rl
_RL = Path(__file__).resolve().parents[1] / "rl"
_STAGED = _RL.parent
sys.path.insert(0, str(_RL))
sys.path.insert(0, str(_STAGED / "harness"))
sys.path.insert(0, str(_STAGED / "meta_harness"))
os.chdir(_STAGED)

from curriculum import protocol as P  # noqa: E402
from fixed import parse_tasks as RUNTIME_PARSE  # noqa: E402  (the parser the RL runtime uses)

# The release ships the no-declare artifact (v4nd). Resolved rather than hardcoded so a rebuild
# under another version does not silently skip this guard.
_ARTS = sorted((_RL / "curriculum" / "artifacts").glob("curriculum_prompts_*.json"))
assert len(_ARTS) == 1, f"expected exactly one prompts artifact, found {[p.name for p in _ARTS]}"
ART_PATH = _ARTS[0]
ART = json.load(open(ART_PATH))

#: THE THREE PRE-REGISTERED SPECS: the specs the curriculum stages in rl/config/hermes_curriculum_grpo.yaml
#: draw from.
SV = "rl_l2_3step_sv"
SS = "rl_l2_3step_ss"
L1 = "rl_l1_3step_sv"
PREREG = (SV, SS, L1)

_FAILS: list = []
_CHECKS = [0]


def check(label: str, cond: bool, detail: object = "") -> bool:
    _CHECKS[0] += 1
    print(("  PASS  " if cond else "  FAIL  ") + label + (f"\n           :: {detail}" if detail else ""))
    if not cond:
        _FAILS.append(label)
    return bool(cond)


try:
    import pytest
except ImportError:  # .venv_verl has no pytest; the plain-script path does not need it
    pytest = None

if pytest is not None:

    @pytest.fixture(autouse=True)
    def _fail_on_failed_checks():
        n = len(_FAILS)
        yield
        assert not _FAILS[n:], f"failed checks: {_FAILS[n:]}"


def section(title: str) -> None:
    print("\n" + "-" * 96)
    print(title)
    print("-" * 96)


# ==============================================================================================
# 1. What the compiled prompts INSTRUCT
# ==============================================================================================


def test_instructed_contract_is_two_actions():
    """The shared system prompt instructs BOTH actions, with the exact literal markers."""
    section("1. the compiled prompts instruct a two-action contract")
    sp = ART["system_prompt"]
    check("system prompt instructs `TASK: <self-contained task>`", "TASK: <self-contained task>" in sp)
    check("system prompt instructs `### RETURN` on its own line", '"### RETURN" on its own line' in sp)
    check('system prompt says RETURN "ends the episode"', "ends the episode" in sp)
    # and the sibling .txt the agent loop actually reads is byte-identical to the artifact copy
    sib = ART_PATH.with_name(ART_PATH.stem.replace("_prompts", "_system_prompt") + ".txt")
    check(
        "sibling system_prompt .txt == artifact['system_prompt'] (the agent loop reads the .txt)",
        sib.is_file() and sib.read_text() == sp,
    )

    # per-spec: delegating turns instruct TASK:, the final turn instructs ### RETURN
    for name in PREREG:
        turns = ART["specs"][name]["turns"]
        fmts = [P.instructed_format(t["template"], t["action"]) for t in turns]
        deleg = [(i, f) for i, (t, f) in enumerate(zip(turns, fmts)) if t["action"] == "delegate"]
        ret = [(i, f) for i, (t, f) in enumerate(zip(turns, fmts)) if t["action"] == "return"]
        check(
            f"{name}: every delegating turn instructs marker {P.TASK_MARKER!r}",
            bool(deleg) and all(f["task_marker"] == P.TASK_MARKER for _i, f in deleg),
            [(i, f["task_marker"]) for i, f in deleg],
        )
        check(
            f"{name}: exactly one return turn, and it instructs {P.RETURN_MARKER!r}",
            len(ret) == 1 and ret[0][1]["return_marker"],
            [(i, f["return_marker"]) for i, f in ret],
        )
        check(
            f"{name}: every delegating turn instructs fanout 1-3 (min 1, so D3 is inert)",
            all(f["fanout_phrase"] in ("1–3", "1-3") for _i, f in deleg),
            [(i, f["fanout_phrase"]) for i, f in deleg],
        )


def test_marker_constants_match_meta_runner():
    """protocol.py's regexes are byte-identical to meta_harness/runner.py's -- no silent drift."""
    section("2. protocol.py mirrors meta_harness/runner.py byte-for-byte")
    import runner as R

    check(
        "PLACEHOLDER_RE pattern == runner._PLACEHOLDER_RE",
        P.PLACEHOLDER_RE.pattern == R._PLACEHOLDER_RE.pattern,
        (P.PLACEHOLDER_RE.pattern, R._PLACEHOLDER_RE.pattern),
    )
    check(
        "RETURN_LINE_RE pattern == runner.RETURN_LINE_RE",
        P.RETURN_LINE_RE.pattern == R.RETURN_LINE_RE.pattern,
        (P.RETURN_LINE_RE.pattern, R.RETURN_LINE_RE.pattern),
    )
    check("RETURN_LINE_RE flags == runner's", P.RETURN_LINE_RE.flags == R.RETURN_LINE_RE.flags)
    from compiler import RETURN_MARKER as CMPL_RETURN

    check(
        "RETURN_MARKER == meta_harness/compiler.py's RETURN_MARKER",
        P.RETURN_MARKER == CMPL_RETURN,
        (P.RETURN_MARKER, CMPL_RETURN),
    )
    # parse_return must agree with runner.parse_return on every probe
    probes = [
        "### RETURN\n\\boxed{4}",
        "  ### RETURN \\boxed{4}",
        "I will not write ### RETURN yet.",
        "text\n### RETURNS something",
        "no marker at all",
    ]
    agree = all(P.parse_return(t) == R.parse_return(t) for t in probes)
    check(
        "parse_return agrees with runner.parse_return on 5 probes",
        agree,
        [(t[:24], P.parse_return(t), R.parse_return(t)) for t in probes],
    )


# ==============================================================================================
# 3. THE PARSE MATRIX for the pre-registered specs -- is the instructed format readable?
# ==============================================================================================


def _realistic_reply(marker: str, n_tasks: int, *, echo=False, early_return=False) -> str:
    """A realistic root-turn reply that follows the compiled template's OUTPUT skeleton."""
    lines = []
    if early_return:
        lines += [P.RETURN_MARKER, "", "Subagents agree on 11050.", "\\boxed{11050}", ""]
    lines += [
        "I delegate these because each part is independently checkable.",
        "STRATEGY: search_decompose_parallel",
        "",
        "### TASKS",
        "",
    ]
    body = [
        "Compute 13% of 50000 rubles and report the number.",
        "Verify that 6500 + 3900 + 650 equals 11050.",
        "Independently re-solve the whole problem; report one number.",
    ]
    if echo:
        body = ["<self-contained task>"] + body
    lines += [f"{marker} {t}" for t in body[:n_tasks]]
    return "\n".join(lines) + "\n"


def test_preregistered_specs_parse():
    """THE MATRIX. For each pre-registered spec x turn, does the instructed format parse?"""
    section("3. parse matrix: does the RL runtime read what the prompt instructs?")
    print(f"  {'spec':26s} {'turn':>4s} {'action':9s} {'marker':7s} {'maxT':>4s} {'parsed':>6s}  verdict")
    all_ok = True
    for name in PREREG:
        for i, turn in enumerate(ART["specs"][name]["turns"]):
            action, maxt = turn["action"], int(turn["max_tasks"])
            fmt = P.instructed_format(turn["template"], action)
            marker = fmt["task_marker"]
            if action == "delegate":
                reply = _realistic_reply(marker, min(3, maxt or 3))
                got, none_found = RUNTIME_PARSE(reply, max_tasks=maxt)
                ok = (not none_found) and len(got) == min(3, maxt or 3)
                parsed = len(got)
            else:
                # the runtime never parses tasks on a non-delegating turn (rl/harness/engine.py)
                reply = f"{P.RETURN_MARKER}\n\nSubagents agree.\n\\boxed{{11050}}\n"
                got, none_found = [], False
                ok = fmt["return_marker"] and P.parse_return(reply) is not None
                parsed = 0
            all_ok = all_ok and ok
            print(
                f"  {name:26s} {i:>4d} {action:9s} {str(marker):7s} {maxt:>4d} {parsed:>6d}  {'OK' if ok else 'FAIL'}"
            )
    check(
        "every pre-registered (spec, turn) parses under the RUNTIME parser -> NO silent drop, "
        "so no spec is a launch blocker",
        all_ok,
    )

    # and the preflight agrees
    try:
        summary = P.assert_specs_parse(ART, PREREG)
        check("assert_specs_parse() accepts all three pre-registered specs", set(summary) == set(PREREG))
    except ValueError as e:
        check("assert_specs_parse() accepts all three pre-registered specs", False, e)

    # the whole artifact, not just the three arms (a future schedule may name others)
    try:
        P.assert_specs_parse(ART, sorted(ART["specs"]))
        check(f"assert_specs_parse() accepts ALL {len(ART['specs'])} artifact specs", True)
    except ValueError as e:
        check(f"assert_specs_parse() accepts ALL {len(ART['specs'])} artifact specs", False, e)


# ==============================================================================================
# 4. THE DIVERGENCES -- real in mechanism. Each is constructed and shown.
# ==============================================================================================


def test_divergence_D1_skeleton_echo():
    """D1: the runtime KEEPS a verbatim `TASK: <self-contained task>` echo; the contract drops it."""
    section("4a. D1 skeleton echo -- REAL divergence")
    import runner as R

    txt = "TASK: <self-contained task>\n"
    rt = RUNTIME_PARSE(txt, max_tasks=3)
    mt = R.parse_tasks(txt, max_tasks=3)
    check("runtime keeps the echo as a real task", rt == (["<self-contained task>"], False), rt)
    check("instructed contract drops it and reports a parse failure", mt == ([], True), mt)
    check("the two disagree (this is the divergence)", rt != mt)
    cl = P.classify_turn(txt, action="delegate", max_tasks=3)
    check("classify_turn flags echoes_dropped=1 and diverges", cl.echoes_dropped == 1 and cl.diverges, cl.as_dict())
    # mixed: echo + real task -> runtime spawns 2 subagents, contract spawns 1
    txt2 = _realistic_reply(P.TASK_MARKER, 3, echo=True)
    rt2 = RUNTIME_PARSE(txt2, max_tasks=3)[0]
    mt2 = R.parse_tasks(txt2, max_tasks=3)[0]
    check(
        "echo + real tasks: runtime's task LIST differs from the contract's",
        rt2 != mt2 and rt2[0] == "<self-contained task>" and "<self-contained task>" not in mt2,
        (rt2, mt2),
    )
    check(
        "D1 is a named ACCEPTED divergence in protocol.py",
        any(k == "D1_skeleton_echo" for k, _d in P.ACCEPTED_DIVERGENCES),
    )


def test_divergence_D2_early_return():
    """D2: `### RETURN` on a delegating turn ends the episode under the contract; inert to the RL."""
    section("4b. D2 early `### RETURN` on a delegating turn -- REAL divergence")
    txt = _realistic_reply(P.TASK_MARKER, 2, early_return=True)
    rt = RUNTIME_PARSE(txt, max_tasks=3)
    check("the runtime parses the turn's tasks and will SPAWN subagents", len(rt[0]) == 2, rt)
    check("the contract sees a line-anchored RETURN -> RETURN-WINS, tasks zeroed", P.parse_return(txt) is not None)
    cl = P.classify_turn(txt, action="delegate", max_tasks=3)
    check(
        "classify_turn: early_return + mixed_action, protocol_tasks empty, runtime_tasks not",
        cl.early_return and cl.mixed_action and cl.protocol_tasks == [] and len(cl.runtime_tasks) == 2,
        cl.as_dict(),
    )
    # a QUOTED marker must NOT count (line-anchored, not substring)
    quoted = "I should not write ### RETURN yet.\nTASK: Solve it two ways.\n"
    check(
        "a mid-sentence QUOTE of the marker is inert on both sides",
        P.parse_return(quoted) is None and RUNTIME_PARSE(quoted, max_tasks=3)[0] == ["Solve it two ways."],
    )
    check(
        "D2 is a named ACCEPTED divergence in protocol.py",
        any(k == "D2_early_return" for k, _d in P.ACCEPTED_DIVERGENCES),
    )
    # the CONSEQUENCE is bounded: no early termination, so trajectory length stays 3 turns
    check(
        "the RL runtime's plan is schedule-driven, so D2 cannot change #turns "
        "(meta_curriculum.plan loops the compiled turns)",
        len(ART["specs"][SV]["turns"]) == 3,
    )


def test_D2_is_symmetric_with_the_offline_scheduled_path():
    """On the arms' SCHEDULED specs the offline meta generator ignores an early `### RETURN` exactly
    as the RL runtime does, so D2 is a prompt-vs-BOTH-runtimes gap, not an RL-vs-meta divergence.
    Enforcing RETURN-wins RL-side alone would make the RL runtime diverge FROM the corpus the Stage I
    initializer was trained on.
    """
    section("4b'. D2 is SYMMETRIC: the offline SCHEDULED path ignores RETURN too")
    import inspect

    import runner as R

    src = inspect.getsource(R.MetaHarnessRolloutGenerator._ingest_scheduled_turn)
    check(
        "runner._ingest_scheduled_turn does NOT call parse_return (RETURN-wins is dynamic-path-only)",
        "parse_return" not in src,
        src[:200],
    )
    check("runner._ingest_scheduled_turn does NOT set mixed_action", "mixed_action" not in src)
    check(
        "runner._ingest_dynamic_turn DOES apply RETURN-wins (the asymmetry is by PATH, not parser)",
        "parse_return" in inspect.getsource(R.MetaHarnessRolloutGenerator._ingest_dynamic_turn)
        and "mixed_action" in inspect.getsource(R.MetaHarnessRolloutGenerator._ingest_dynamic_turn),
    )
    # Every pre-registered spec is SCHEDULED, so the dynamic path (the only one with RETURN-wins) is
    # unreachable for the arms. Proved by RECONSTRUCTING each spec through the builder that emitted it
    # (`_make_harness`, which is what `build_artifact._build_spec` calls) -- not by name lookup: the
    # artifact's `library_spec_name` is provenance only and L1 names do not exist in library.SPECS
    # (rl_l1_3step_sv -> "l1_3step_sv", while the library has "l1_3step").
    import library
    import spec as _spec_mod

    recon = {}
    for n in PREREG:
        s = ART["specs"][n]
        kinds = [t["label"] for t in s["turns"] if t["action"] == "delegate"]
        # L1 relabels turns "open"; _make_harness takes search/verify goals, so map back from shape_tag
        if s["level"] == "L1":
            kinds = [{"s": "search", "v": "verify"}[c] for c in s["shape_tag"]]
        recon[n] = library._make_harness(n, s["level"], kinds, depth=1, fanout=(1, 3))
    check(
        "all three pre-registered specs reconstruct to SCHEDULED HarnessSpecs "
        "-> the RETURN-wins (dynamic) path is unreachable for the arms",
        all(bool(recon[n].schedule) for n in PREREG),
        {n: (bool(recon[n].schedule), recon[n].max_turns) for n in PREREG},
    )
    check(
        "reconstructed turn counts match the artifact's compiled turn counts",
        all(len(recon[n].schedule) == len(ART["specs"][n]["turns"]) for n in PREREG),
        {n: (len(recon[n].schedule), len(ART["specs"][n]["turns"])) for n in PREREG},
    )
    # a DYNAMIC spec would have schedule=None; show the distinction is real in the library
    check(
        "library has NO dynamic (schedule=None) spec that the artifact emits",
        all(bool(library.SPECS[k].schedule) for k in ("l1_3step", "l1_4step", "l2_3step_sv", "l2_3step_ss")),
    )
    # and the two runtimes therefore return the SAME tasks on an early-RETURN turn
    txt = _realistic_reply(P.TASK_MARKER, 2, early_return=True)
    rl_tasks = RUNTIME_PARSE(txt, max_tasks=3)[0]
    meta_sched_tasks = R.parse_tasks(txt, max_tasks=3)[0]  # what _ingest_scheduled_turn calls
    check(
        "on an early-RETURN delegating turn the RL runtime and the offline SCHEDULED path spawn "
        "the SAME tasks (both ignore the marker)",
        rl_tasks == meta_sched_tasks,
        (rl_tasks, meta_sched_tasks),
    )
    check(
        "protocol.py's ACCEPTED_DIVERGENCES records that D2 is symmetric, not RL-specific",
        any(k == "D2_early_return" and "NOT an RL-vs-meta divergence" in d for k, d in P.ACCEPTED_DIVERGENCES),
    )


def test_divergence_D3_min_fanout_is_inert_here():
    """D3: only max_tasks is carried. Inert for these arms -- every spec is built with fanout=(1,3)."""
    section("4c. D3 min fanout -- real in the plan dataclass, INERT for the artifact")
    from harness.plan import RootTurn

    check(
        "harness.plan.RootTurn carries max_tasks and NO min_tasks",
        "max_tasks" in RootTurn.__dataclass_fields__ and "min_tasks" not in RootTurn.__dataclass_fields__,
        sorted(RootTurn.__dataclass_fields__),
    )
    res = P.check_specs_protocol(ART, PREREG)
    check(
        "no pre-registered spec instructs a minimum fanout above 1",
        all(not r["can_hit_D3_min_fanout"] for r in res.values()),
        {k: v["instructed_min_fanout"] for k, v in res.items()},
    )
    res_all = P.check_specs_protocol(ART, sorted(ART["specs"]))
    check(
        f"no spec in the artifact ({len(res_all)}) instructs a minimum fanout above 1 "
        f"-- build_artifact.py forces fanout=(1,3)",
        all(not r["can_hit_D3_min_fanout"] for r in res_all.values()),
        sorted({(k, v["instructed_min_fanout"]) for k, v in res_all.items() if v["can_hit_D3_min_fanout"]}),
    )
    # a SPIRAL-style (3,3) spec IS the case that would bite -- prove it is not in the artifact
    check(
        "a SPIRAL-style (3,3) spec is NOT schedulable from this artifact (no rl_spiral* spec exists)",
        not [n for n in ART["specs"] if "spiral" in n.lower()],
        sorted(ART["specs"])[:3],
    )


# ==============================================================================================
# 5. THE GUARD: a compiler change that alters the instructed format must FAIL A TEST
# ==============================================================================================


def test_renamed_task_marker_is_rejected():
    """Rename the marker, keep action='delegate' -> the preflight must REFUSE."""
    section("5. a compiler rename of the task marker is caught by the preflight")
    import copy

    bad = copy.deepcopy({"specs": {SV: ART["specs"][SV]}})
    t0 = bad["specs"][SV]["turns"][0]
    t0["template"] = (
        t0["template"]
        .replace('Begin each line with "TASK:".', 'Begin each line with "SUBTASK:".')
        .replace("TASK: <self-contained task>", "SUBTASK: <self-contained task>")
    )
    check(
        "the mutated template instructs SUBTASK:",
        P.instructed_format(t0["template"], "delegate")["task_marker"] == "SUBTASK:",
    )
    check(
        "the mutated turn still claims action='delegate' (spec_id/action cannot detect this)",
        t0["action"] == "delegate",
    )
    got, none_found = RUNTIME_PARSE("SUBTASK: compute 13% of 50000\n", max_tasks=3)
    check(
        "the RUNTIME parser reads ZERO tasks from the renamed format "
        "(-> every rollout would silently delegate nothing)",
        none_found and not got,
        (got, none_found),
    )
    try:
        P.assert_specs_parse(bad, [SV])
        check("assert_specs_parse REFUSES the renamed marker", False, "no exception raised")
    except ValueError as e:
        check(
            "assert_specs_parse REFUSES the renamed marker with a diagnostic naming the marker",
            "SUBTASK:" in str(e) and "SILENTLY DROPPED" in str(e),
            str(e)[:220],
        )


def test_dropped_return_marker_is_rejected():
    """A compiler edit that drops `### RETURN` from the final turn must also REFUSE."""
    section("5b. a dropped `### RETURN` on the return turn is caught")
    import copy

    bad = copy.deepcopy({"specs": {SV: ART["specs"][SV]}})
    tl = bad["specs"][SV]["turns"][-1]
    check("the return turn currently contains the marker", P.RETURN_MARKER in tl["template"])
    tl["template"] = tl["template"].replace(P.RETURN_MARKER, "Finish up")
    try:
        P.assert_specs_parse(bad, [SV])
        check("assert_specs_parse REFUSES a return turn with no terminal marker", False, "no exception raised")
    except ValueError as e:
        check(
            "assert_specs_parse REFUSES a return turn with no terminal marker",
            "no longer contains" in str(e),
            str(e)[:200],
        )


def test_missing_spec_is_rejected():
    section("5c. a typo'd spec name is refused, not silently skipped")
    try:
        P.assert_specs_parse(ART, ["rl_l2_3step_typo"])
        check("assert_specs_parse REFUSES an unknown spec name", False, "no exception raised")
    except ValueError as e:
        check("assert_specs_parse REFUSES an unknown spec name", "not in artifact" in str(e), str(e)[:160])


# ==============================================================================================
# 6. classify_turn is faithful to the RUNTIME (it must never claim behaviour the runtime lacks)
# ==============================================================================================


def test_classify_turn_matches_the_runtime_exactly():
    section("6. classify_turn.runtime_tasks == what engine.py._parse_turn produces")
    cases = [
        ("clean 3 tasks", _realistic_reply(P.TASK_MARKER, 3), "delegate", 3),
        ("1 task", _realistic_reply(P.TASK_MARKER, 1), "delegate", 3),
        ("4 tasks, capped", "TASK: a\nTASK: b\nTASK: c\nTASK: d\n", "delegate", 3),
        ("echo only", "TASK: <self-contained task>\n", "delegate", 3),
        ("early return", _realistic_reply(P.TASK_MARKER, 2, early_return=True), "delegate", 3),
        ("no tasks", "I will think about it.\n", "delegate", 3),
        ("return turn", f"{P.RETURN_MARKER}\n\\boxed{{4}}\n", "return", 0),
        ("return turn w/ TASK lines", f"{P.RETURN_MARKER}\nTASK: x\n\\boxed{{4}}\n", "return", 0),
    ]
    ok = True
    for label, text, action, maxt in cases:
        cl = P.classify_turn(text, action=action, max_tasks=maxt)
        want = RUNTIME_PARSE(text, max_tasks=maxt) if action == "delegate" else ([], False)
        same = (cl.runtime_tasks == want[0]) and (cl.runtime_parse_failed == want[1])
        ok = ok and same
        print(
            f"  {label:26s} action={action:9s} runtime={len(cl.runtime_tasks)} "
            f"protocol={len(cl.protocol_tasks)} diverges={cl.diverges}  "
            f"{'OK' if same else 'MISMATCH'}"
        )
    check(
        "classify_turn mirrors the runtime parse on all 8 cases (incl. the non-delegating turn, "
        "which the runtime never parses for tasks)",
        ok,
    )
    # the caps must match plan()'s: a return turn has max_tasks=0 in the artifact
    check(
        "return turns carry max_tasks=0 in the artifact, so the runtime cannot spawn on them",
        all(t["max_tasks"] == 0 for n in PREREG for t in ART["specs"][n]["turns"] if t["action"] == "return"),
    )


def test_protocol_metrics_shape():
    section("6b. protocol_metrics reduces a rollout to scalars")
    turns = [
        P.classify_turn(_realistic_reply(P.TASK_MARKER, 3, early_return=True), action="delegate", max_tasks=3),
        P.classify_turn("TASK: <self-contained task>\n", action="delegate", max_tasks=3),
        P.classify_turn(f"{P.RETURN_MARKER}\n\\boxed{{4}}\n", action="return", max_tasks=0),
    ]
    m = P.protocol_metrics(turns)
    check(
        "early_return=1, mixed_action=1, skeleton_echoes=1, diverging_turns=2, turns=3",
        m
        == {
            "protocol_early_return": 1.0,
            "protocol_mixed_action": 1.0,
            "protocol_skeleton_echoes": 1.0,
            "protocol_diverging_turns": 2.0,
            "protocol_turns": 3.0,
        },
        m,
    )
    check("all values are floats (wandb-reducible)", all(isinstance(v, float) for v in m.values()))


# ==============================================================================================
# 7. MEASURED BASE RATE -- the reason the residual is accepted rather than repaired
# ==============================================================================================


def test_measured_base_rate_on_real_rollouts():
    """Re-measure D1/D2 on the real 3-step rollouts IF they are present on this filesystem.

    Skips (does not fail) when the rollout tree is absent, so the suite stays runnable in a clean
    checkout. When present, it checks D1 = D2 = 0 and identical task lists from the two parsers.
    """
    section("7. measured D1/D2 base rate on real 3-step rollouts (skipped if absent)")
    import glob

    # `meta_harness/outputs/` is untracked bulk data. Try this checkout first, then $MH_OUTPUTS.
    roots = [_STAGED / "meta_harness/outputs"]
    if os.environ.get("MH_OUTPUTS"):
        roots.append(Path(os.environ["MH_OUTPUTS"]))
    files: list = []
    base = None
    for r in roots:
        base = r / "mh_w1_3step_eval"
        files = sorted(glob.glob(str(base / "*/*/*/shards/*.jsonl")))[:12]  # bounded sample
        if files:
            break
    if not files:
        print("  SKIP  rollout tree not present; tried: %s" % ", ".join(str(r) for r in roots))
        return
    print(f"  using {base}")
    n_rec = n_turn = n_deleg = d1 = d2 = diff = 0
    import runner as R

    for f in files:
        for line in open(f):
            rec = json.loads(line)
            asst = [m["content"] for m in rec.get("root", {}).get("messages", []) if m.get("role") == "assistant"]
            if len(asst) != 3:
                continue
            n_rec += 1
            for i, text in enumerate(asst):
                action = "return" if i == 2 else "delegate"
                maxt = 0 if action == "return" else 3
                n_turn += 1
                cl = P.classify_turn(text, action=action, max_tasks=maxt)
                if action == "delegate":
                    n_deleg += 1
                    d1 += 1 if cl.echoes_dropped else 0
                    d2 += 1 if cl.early_return else 0
                # the two PARSERS must agree on the task list
                rt = RUNTIME_PARSE(text, max_tasks=maxt)[0] if action == "delegate" else []
                mt = R.parse_tasks(text, max_tasks=maxt)[0] if action == "delegate" else []
                diff += 1 if rt != mt else 0
    print(f"  sampled {len(files)} shard files: {n_rec} records, {n_turn} root turns ({n_deleg} delegating)")
    check(f"D1 skeleton echoes = 0 of {n_deleg} delegating turns", d1 == 0, d1)
    check(f"D2 early returns   = 0 of {n_deleg} delegating turns", d2 == 0, d2)
    check(f"the two parsers returned IDENTICAL task lists on all {n_turn} turns", diff == 0, diff)


def main() -> int:
    print("=" * 96)
    print("curriculum ACTION-PROTOCOL contract  (plain script; no pytest, no GPU, no Ray)")
    print(f"  interpreter : {sys.executable}")
    print(f"  cwd         : {os.getcwd()}")
    print(f"  artifact    : {ART_PATH.relative_to(_STAGED)}  version={ART['version']}")
    print("  runtime parser : inference/fixed.py.parse_tasks (imported by rl/harness/engine.py:26)")
    print(f"  pre-registered : {', '.join(PREREG)}")
    print("=" * 96)

    tests = [
        test_instructed_contract_is_two_actions,
        test_marker_constants_match_meta_runner,
        test_preregistered_specs_parse,
        test_divergence_D1_skeleton_echo,
        test_divergence_D2_early_return,
        test_D2_is_symmetric_with_the_offline_scheduled_path,
        test_divergence_D3_min_fanout_is_inert_here,
        test_renamed_task_marker_is_rejected,
        test_dropped_return_marker_is_rejected,
        test_missing_spec_is_rejected,
        test_classify_turn_matches_the_runtime_exactly,
        test_protocol_metrics_shape,
        test_measured_base_rate_on_real_rollouts,
    ]
    errored = []
    for t in tests:
        try:
            t()
        except Exception as e:  # noqa: BLE001 - report every failure in one run
            import traceback

            print(f"  ERROR in {t.__name__}: {type(e).__name__}: {e}")
            traceback.print_exc()
            errored.append(t.__name__)

    print("\n" + "=" * 96)
    print(f"{_CHECKS[0]} checks, {len(_FAILS)} failed, {len(errored)} test function(s) errored")
    if _FAILS:
        print("\nFAILED CHECKS:")
        for f in _FAILS:
            print(f"  - {f}")
    if errored:
        print(f"\nERRORED: {errored}")
    print("=" * 96)
    print("ALL CHECKS PASSED" if not (_FAILS or errored) else "SUITE FAILED")
    return 1 if (_FAILS or errored) else 0


if __name__ == "__main__":
    raise SystemExit(main())
