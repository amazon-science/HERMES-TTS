"""The action protocol the compiled curriculum prompts instruct, checked curriculum-side.

The compiled curriculum prompts instruct a two-action contract in the shared system prompt:

    1. Delegate: write one or more lines of the form "TASK: <self-contained task>" (1-3 per step)
    2. Return:   when you are done, write "### RETURN" on its own line ... This ends the episode.

The RL runtime parses each root turn with the offline harness's `parse_tasks`, which implements only
action 1: it extracts `TASK:` lines, and `### RETURN` is inert text. The offline Hermes generator
(`meta_harness/runner.py`) also drops a verbatim skeleton echo (`TASK: <self-contained task>`) and
recognises a line-anchored `### RETURN`, but on the scheduled path, which every artifact spec uses,
it parses tasks only. So on an early `### RETURN` both runtimes ignore the marker and spawn the
turn's tasks: the gap is between the prompt and both runtimes, and the Stage I corpus already
carries it.

This module does not terminate the episode early. That would make the RL runtime diverge from the
data the Stage I checkpoint was trained on, would need an edit to `rl/harness/drivers.py` /
`engine.py` (shared with the fixed-harness recipes), and would make trajectory length
data-dependent, which changes the treatment. Instead it makes the gap visible, and fails closed where
it could silently break a run:

  * `classify_turn()` reports, per turn, what the RL runtime will do vs what the prompt instructs;
  * `assert_specs_parse()` is a preflight that refuses any spec whose instructed task-emission format
    `parse_tasks` cannot read at all, so a silent-drop defect fails startup rather than a rollout;
  * `check_specs_protocol()` reports which accepted residual gaps each spec can hit.

The residual gaps are accepted because they are rare to absent on the real corpus: the two task
parsers returned identical lists on every turn of the eval panels, and early `### RETURN`, while
nonzero corpus-wide, is symmetric across the two runtimes. `ACCEPTED_DIVERGENCES` records the rates.

`instructed_format()` reads the compiled template text (the `TASK:` / `### RETURN` skeletons the
compiler emits) rather than the artifact's `action` field: a compiler edit that renamed the task
marker would leave `action: "delegate"` untouched while making every task unparseable.
`main_curriculum._preflight` runs both checks on every schedulable spec at startup.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

# The RL runtime's parser -- imported from the SAME module `rl/harness/engine.py` imports, so this
# module can never disagree with the runtime about what the runtime does.
_INFERENCE = str(Path(__file__).resolve().parents[2] / "harness")
if _INFERENCE not in sys.path:
    sys.path.insert(0, _INFERENCE)
from fixed import parse_tasks as runtime_parse_tasks  # noqa: E402

__all__ = [
    "RETURN_MARKER",
    "TASK_MARKER",
    "PLACEHOLDER_RE",
    "RETURN_LINE_RE",
    "parse_return",
    "is_placeholder_echo",
    "classify_turn",
    "TurnProtocol",
    "instructed_format",
    "assert_specs_parse",
    "check_specs_protocol",
    "protocol_metrics",
]

#: the two literal markers the compiler emits. Kept as module constants so a test can assert the
#: compiled artifact still uses them (a compiler rename must fail a test, not a rollout).
RETURN_MARKER = "### RETURN"
TASK_MARKER = "TASK:"

#: a verbatim skeleton echo such as `<self-contained task>`. Byte-identical to the pattern in
#: `meta_harness/runner.py`; `test_curriculum_protocol.py` fails if the two diverge.
PLACEHOLDER_RE = re.compile(r"^<[^<>]*>$")

#: line-anchored `### RETURN`, byte-identical to `meta_harness/runner.py`'s. Line-anchored (not
#: substring) on purpose: a model QUOTING the marker mid-sentence while reasoning about its own
#: protocol must not count as returning.
RETURN_LINE_RE = re.compile(r"^[ \t]*### RETURN\b[ \t]*(.*)$", re.MULTILINE)


def parse_return(text: str) -> Optional[str]:
    """Everything after a line-anchored `### RETURN`, or None. Mirrors `meta_harness/runner.py`."""
    m = RETURN_LINE_RE.search(text or "")
    if not m:
        return None
    return (m.group(1) + text[m.end() :]).strip()


def is_placeholder_echo(task: str) -> bool:
    """True for a verbatim skeleton echo like `<self-contained task>` (the offline generator drops these)."""
    return bool(PLACEHOLDER_RE.match((task or "").strip()))


class TurnProtocol:
    """What the RL runtime does with one root turn, vs what the instructed protocol says.

    Fields:
      runtime_tasks      : the tasks the RL runtime WILL spawn subagents for (ground truth).
      protocol_tasks     : the tasks the instructed contract would spawn (echoes dropped;
                           zeroed entirely when `returned` and RETURN-wins applies).
      returned           : a line-anchored `### RETURN` is present.
      echoes_dropped     : count of skeleton echoes the runtime keeps and the protocol drops (D1).
      early_return       : `### RETURN` on a turn the schedule marks as delegating (D2).
      mixed_action       : both `### RETURN` and `TASK:` lines in the same turn.
      runtime_parse_failed : the runtime parser found no `TASK:` line on a delegating turn.
      diverges           : runtime_tasks != protocol_tasks (a property).
    """

    __slots__ = (
        "runtime_tasks",
        "protocol_tasks",
        "returned",
        "echoes_dropped",
        "early_return",
        "mixed_action",
        "runtime_parse_failed",
    )

    def __init__(
        self, runtime_tasks, protocol_tasks, returned, echoes_dropped, early_return, mixed_action, runtime_parse_failed
    ):
        self.runtime_tasks = list(runtime_tasks)
        self.protocol_tasks = list(protocol_tasks)
        self.returned = bool(returned)
        self.echoes_dropped = int(echoes_dropped)
        self.early_return = bool(early_return)
        self.mixed_action = bool(mixed_action)
        self.runtime_parse_failed = bool(runtime_parse_failed)

    @property
    def diverges(self) -> bool:
        return self.runtime_tasks != self.protocol_tasks

    def as_dict(self) -> Dict[str, Any]:
        return {
            "n_runtime_tasks": len(self.runtime_tasks),
            "n_protocol_tasks": len(self.protocol_tasks),
            "returned": self.returned,
            "echoes_dropped": self.echoes_dropped,
            "early_return": self.early_return,
            "mixed_action": self.mixed_action,
            "diverges": self.diverges,
            "runtime_parse_failed": self.runtime_parse_failed,
        }

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"TurnProtocol({self.as_dict()})"


def classify_turn(text: str, *, action: str, max_tasks: int) -> TurnProtocol:
    """Compare the RL runtime's parse of one root turn against the instructed protocol.

    `action` is the compiled turn's action ("delegate" | "return"); `max_tasks` its fanout ceiling.
    The runtime side calls the SAME `fixed.parse_tasks` with the SAME arguments
    `TurnEngine._parse_turn` uses: `delegates = action == "delegate"`, and a non-delegating turn is
    never parsed for tasks.
    """
    delegates = action == "delegate"
    if delegates:
        runtime_tasks, runtime_pf = runtime_parse_tasks(text, max_tasks=max_tasks)
    else:
        runtime_tasks, runtime_pf = [], False

    returned = parse_return(text) is not None
    # the instructed contract, per the offline generator: drop skeleton echoes, then RETURN wins.
    kept = [t for t in runtime_tasks if not is_placeholder_echo(t)]
    echoes = len(runtime_tasks) - len(kept)
    protocol_tasks = [] if (returned and delegates) else kept
    return TurnProtocol(
        runtime_tasks=runtime_tasks,
        protocol_tasks=protocol_tasks,
        returned=returned,
        echoes_dropped=echoes,
        early_return=bool(returned and delegates),
        mixed_action=bool(returned and runtime_tasks),
        runtime_parse_failed=runtime_pf,
    )


# --------------------------------------------------------------------------- instructed format


def instructed_format(template: str, action: str) -> Dict[str, Any]:
    """What the compiled template TEXT instructs, read from the text (not from `action`).

    Returns {"task_marker": str|None, "return_marker": bool, "fanout_phrase": str|None, "action": str}.

    Read from the text on purpose: the artifact's `action` field would stay "delegate" through a
    compiler edit that renamed the marker, so trusting it cannot detect the silent-drop failure this
    check exists for.
    """
    text = template or ""
    # the compiler's task-emission instruction is `Begin each line with "<marker>".` followed by a
    # skeleton line `<marker> <placeholder>`.
    m = re.search(r'Begin each line with "([^"]+)"', text)
    marker = m.group(1) if m else None
    if marker is None and re.search(r"^\s*TASK\s*:", text, re.MULTILINE):
        marker = TASK_MARKER  # skeleton present without the instruction sentence
    fan = re.search(r"Generate ([0-9]+(?:[–-][0-9]+)?) tasks", text)
    return {
        "task_marker": marker,
        "return_marker": RETURN_MARKER in text,
        "fanout_phrase": fan.group(1) if fan else None,
        "action": action,
    }


#: a synthetic, minimally-realistic emission for each instructed marker, used by the preflight to
#: prove the runtime parser can actually read what the prompt asks for.
_PROBE_TASKS = (
    "Compute 13% of 50000 rubles and report the number.",
    "Verify that 6500 + 3900 + 650 = 11050.",
    "Independently re-solve the whole problem and report a single number.",
)


def probe_emission(marker: str, n: int = 3) -> str:
    """A realistic model reply that follows `marker` for `n` tasks."""
    lines = ["I delegate these because each is independently checkable.", "STRATEGY: search_decompose_parallel", ""]
    lines += [f"{marker} {t}" for t in _PROBE_TASKS[:n]]
    return "\n".join(lines) + "\n"


def assert_specs_parse(artifact: Dict[str, Any], spec_names: Iterable[str]) -> Dict[str, Any]:
    """PREFLIGHT: refuse a spec whose instructed task format the RL runtime cannot parse.

    For every delegating turn of every named spec: read the marker the template instructs, build a
    realistic emission that follows it, and run it through the RUNTIME parser. If the runtime returns
    no tasks -- i.e. the prompt asks for a format whose tasks would be silently dropped and every
    rollout would delegate nothing -- raise. Also raises when the artifact's `action` says
    "delegate" but the template instructs no task marker at all, and when a return turn's template
    lost its `### RETURN` skeleton.

    Returns a summary {spec: {turns: [...]}} for logging. Raises ValueError on any failure.
    """
    specs = (artifact or {}).get("specs") or {}
    problems: List[str] = []
    summary: Dict[str, Any] = {}
    for name in spec_names:
        spec = specs.get(name)
        if spec is None:
            raise ValueError(f"curriculum protocol preflight: spec {name!r} not in artifact (have {len(specs)} specs)")
        rows = []
        for i, turn in enumerate(spec.get("turns") or ()):
            action = str(turn.get("action", ""))
            maxt = int(turn.get("max_tasks", 0) or 0)
            fmt = instructed_format(turn.get("template", ""), action)
            row = {"turn": i, "label": turn.get("label"), "action": action, "max_tasks": maxt, **fmt}
            if action == "delegate":
                marker = fmt["task_marker"]
                if not marker:
                    problems.append(
                        f"{name} turn {i} ({turn.get('label')}): action=delegate but the compiled "
                        f"template instructs NO task marker -- the runtime would parse zero tasks "
                        f"and every rollout would delegate nothing."
                    )
                    row["parsed"] = None
                else:
                    got, none_found = runtime_parse_tasks(
                        probe_emission(marker, n=max(1, min(3, maxt or 3))), max_tasks=maxt or 3
                    )
                    row["parsed"] = len(got)
                    if none_found or not got:
                        problems.append(
                            f"{name} turn {i} ({turn.get('label')}): the template instructs "
                            f"{marker!r} but inference/fixed.py.parse_tasks reads ZERO tasks from a "
                            f"reply that follows it -- every task would be SILENTLY DROPPED. "
                            f"The runtime regex is {TASK_MARKER!r}-anchored "
                            f"(inference/fixed.py:51) and cannot be changed from the curriculum "
                            f"side; rebuild the artifact or drop this spec."
                        )
                    elif maxt and len(got) > maxt:
                        problems.append(f"{name} turn {i}: parse returned {len(got)} tasks above max_tasks={maxt}")
            elif action == "return":
                if not fmt["return_marker"]:
                    problems.append(
                        f"{name} turn {i} ({turn.get('label')}): action=return but the compiled "
                        f"template no longer contains {RETURN_MARKER!r}; the final turn would "
                        f"instruct no terminal action."
                    )
                row["parsed"] = 0
            rows.append(row)
        summary[name] = {
            "turns": rows,
            "n_turns": len(rows),
            "level": spec.get("level"),
            "spec_id": spec.get("spec_id"),
        }
    if problems:
        raise ValueError("curriculum protocol preflight FAILED:\n  - " + "\n  - ".join(problems))
    return summary


#: the residual, accepted divergences between the instructed contract and the RL runtime; each has a
#: measured base rate of 0 on the arms' specs.
ACCEPTED_DIVERGENCES = (
    (
        "D1_skeleton_echo",
        "harness/fixed.py.parse_tasks keeps a verbatim `TASK: <self-contained task>` echo that "
        "meta_harness/runner.py drops (runner.py:52); the RL runtime would spawn a vague subagent "
        "instead of recording a parse failure.",
    ),
    (
        "D2_early_return",
        "a line-anchored `### RETURN` on a DELEGATING turn is promised to end the episode by the system "
        "prompt, but is inert text to the RL runtime, which still spawns that turn's tasks and runs the "
        "remaining scheduled turns. NOT an RL-vs-meta divergence: runner._ingest_scheduled_turn "
        "(runner.py:449-459) never calls parse_return either, so the offline generator that produced the "
        "meta-RFT initializer ignores it identically. RETURN-wins exists only on the DYNAMIC path "
        "(runner.py:531-545), which no artifact spec uses. Measured 0/124,992 turns on the arms' 3-step "
        "specs; ~0.26% across the wider 4/5-step corpus, symmetric in both runtimes.",
    ),
    (
        "D3_min_fanout",
        "the compiled turn carries only `max_tasks`; the spec's minimum fanout is not enforced. Inert "
        "for the pre-registered arms: every artifact spec is built with fanout=(1,3) "
        "(rl/curriculum/build_artifact.py:269), so the minimum is 1 and any single task satisfies it.",
    ),
)


def check_specs_protocol(artifact: Dict[str, Any], spec_names: Iterable[str]) -> Dict[str, Any]:
    """Non-fatal companion to `assert_specs_parse`: which accepted divergences each spec can hit.

    A spec can hit D1/D2 iff it has at least one delegating turn (both are properties of a
    delegating turn's text). D3 can bite only if some turn's instructed minimum fanout exceeds 1,
    which no artifact spec has -- reported per spec so a rebuilt artifact that changes it shows up.
    """
    specs = (artifact or {}).get("specs") or {}
    out: Dict[str, Any] = {}
    for name in spec_names:
        spec = specs.get(name) or {}
        turns = list(spec.get("turns") or ())
        deleg = [i for i, t in enumerate(turns) if str(t.get("action")) == "delegate"]
        mins = []
        for t in turns:
            fmt = instructed_format(t.get("template", ""), str(t.get("action", "")))
            ph = fmt["fanout_phrase"]
            if ph:
                lo = re.split(r"[–-]", ph)[0]
                try:
                    mins.append(int(lo))
                except ValueError:
                    pass
        out[name] = {
            "delegating_turns": deleg,
            "can_hit_D1_skeleton_echo": bool(deleg),
            "can_hit_D2_early_return": bool(deleg),
            "instructed_min_fanout": max(mins) if mins else None,
            "can_hit_D3_min_fanout": bool(mins and max(mins) > 1),
        }
    return out


def protocol_metrics(turn_protocols: Sequence[TurnProtocol]) -> Dict[str, float]:
    """Reduce per-turn classifications to scalar telemetry for one rollout."""
    n = len(turn_protocols) or 1
    return {
        "protocol_early_return": float(sum(1 for p in turn_protocols if p.early_return)),
        "protocol_mixed_action": float(sum(1 for p in turn_protocols if p.mixed_action)),
        "protocol_skeleton_echoes": float(sum(p.echoes_dropped for p in turn_protocols)),
        "protocol_diverging_turns": float(sum(1 for p in turn_protocols if p.diverges)),
        "protocol_turns": float(n),
    }
