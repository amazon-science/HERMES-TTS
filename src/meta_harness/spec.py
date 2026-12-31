"""HarnessSpec: the deterministic parameterization of a minimal delegation harness.

A spec fully determines a harness: `compiler.compile_spec(spec)` is a PURE function of the
spec (no RNG, no I/O), so the same spec always yields byte-identical prompts. `spec_id`
(sha1 of the canonical JSON) stamps every rollout record for reproducibility.

The two primitive actions are FIXED across all specs (we vary steering, never tools):
  - delegate:  ``TASK: <self-contained task>`` lines -> harness spawns subagents
  - return:    a ``### RETURN`` block -> episode ends

Ladder levels (per-step strategy menu width). All three share one system prompt (meta-agent + the
two actions + the deduplicated full strategy menu); the level sets how much each step narrows it:
  L3  the step prescribes exactly one strategy
  L2  the step prescribes one category (search|verify); the model picks one within it
  L1  the step offers the full menu; the model picks any strategy
L0 is vestigial — LEVELS still accepts it, but no spec in library.py uses it.

The digest is a context-window mechanism (DigestSpec): every spec is chainable, so a run is one
window or several bridged by digests. `depth` is the orthogonal RECURSION knob: at depth 1 a
subagent solves inline and reports; at depth d>1 it runs the same harness one level down
(compiler.derive_subspec) until the depth-1 leaves.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Dict, Optional, Tuple

LEVELS = ("L3", "L2", "L1", "L0")

# Actions a scheduled turn can prescribe.
TURN_ACTIONS = ("delegate", "return", "free")


@dataclass(frozen=True)
class TurnSpec:
    """One scheduled root turn (every library spec has a fixed schedule).

    action:    "delegate" (must emit TASK lines) or "return" (terminal; must answer, no tasks).
    strategy:  a tuple of strategy ids from strategies.py narrowing the shared menu for this
               turn (one id = L3 prescribes it; a category = L2 menu; the full menu = L1), OR
               None on the return turn (no steering).
    answering: this turn must state the current best answer (graded into reward_list).
    fanout:    (min, max) TASK lines parsed when delegating; None -> spec default.
    """

    action: str
    strategy: Optional[Tuple[str, ...]] = None  # () or 1+ strategy ids; None = unsteered
    answering: bool = False
    fanout: Optional[Tuple[int, int]] = None
    # Return turns after decompose-style delegation need an explicit license to combine
    # subagent results arithmetically — otherwise "do not introduce new derivations" makes
    # correct synthesis impossible (prompt-panel finding on rao_3step).
    synthesis_license: bool = False

    def __post_init__(self):
        assert self.action in TURN_ACTIONS, self.action


@dataclass(frozen=True)
class StartContextSpec:
    """Starting-context knob: seed the episode as if prior work already happened.

    kind="none":            episode starts from the bare problem (step 0).
    kind="prior_attempts":  turn 1's user message carries a ``### PREVIOUS ATTEMPTS`` block
                            with up to k compact prior results, loaded from a sidecar JSONL
                            mapping problem_id -> [attempt strings], supplied by the caller.
                            Simulates starting at step 1+ (k independent prior results).
    kind="rolling_cache":   turn 1's user message carries a ``### PRIOR WORK SUMMARY`` block
                            with ONE evolving digest (written by the DigestSpec pass of the
                            previous episode in a chain; see chain.py). This is the Reasoning
                            Cache state: a recursive summary that each episode's digest pass
                            folds forward, NOT k independent attempts.
    """

    kind: str = "none"  # "none" | "prior_attempts" | "rolling_cache"
    k: int = 0  # attempts included (prior_attempts only)
    source: str = ""  # sidecar path label (recorded, not read at compile time)

    def __post_init__(self):
        assert self.kind in ("none", "prior_attempts", "rolling_cache"), self.kind


@dataclass(frozen=True)
class DigestSpec:
    """The CONTEXT-WINDOW digest: a mechanistic harness component, not an agent action.

    A window is one bounded episode (root_context_length tokens, <= max_turns delegating steps).
    When it ends — by return, by the step ceiling, or because the root context would overflow — the
    harness automatically makes ONE fresh-context digester call over the previous window's ROOT
    context (the root's own turns plus the reports it received, NOT the subagents' internal traces),
    and feeds the result into the first user message of the next window (rolling_cache).

    The model never chooses to digest; the window boundary triggers it. Chaining W windows scales
    test-time compute ~ W x (window + digest) with no single context over root_context_length.
    `gen_cap` deliberately exceeds root_gen_cap so the summary is not clipped.
    """

    enabled: bool = False
    gen_cap: int = 2048  # RC's H_S
    input_context_budget: int = 24576  # transcript packing budget (pure function of the record)
    template_id: str = "digest_v1"  # versioned digester prompt (compiler.DIGEST_TEMPLATES)


@dataclass(frozen=True)
class HarnessSpec:
    """Full parameterization of one sampled harness. See DESIGN.md §4."""

    name: str
    level: str  # L3/L2/L1/L0
    # Schedule: tuple of TurnSpec => fixed script (L3/L2); None => dynamic (L1/L0).
    schedule: Optional[Tuple[TurnSpec, ...]] = None
    max_turns: int = 4  # hard ceiling (dynamic) / len(schedule) (fixed)
    min_turns_before_return: int = 1  # dynamic only; RETURN before floor is deferred
    depth: int = 1  # 0 = no delegation, 1 = subagents don't delegate
    fanout: Tuple[int, int] = (1, 3)  # default per-turn (min, max) TASK lines
    strategy_menu: Optional[Tuple[str, ...]] = None  # L2 menu / L1 guidance list (strategy ids)
    start_context: StartContextSpec = field(default_factory=StartContextSpec)
    digest: DigestSpec = field(default_factory=DigestSpec)  # stitching primitive (chain.py)
    answer_adapter: str = "math_boxed"
    # Compute parity (defaults = fixed-harness values; override only with a journal note).
    root_context_length: int = 8192
    subagent_context_length: int = 8192
    root_gen_cap: int = 1024
    subagent_solve_budget: int = 7680
    # Gates the compiler's shared-prompt path: one system prompt for all levels (intro + the two
    # actions + the deduplicated full menu), with the level controlling per-step narrowing only.
    shared_menu_prompt: bool = False
    # False => the compiler emits no declaration instruction, no `STRATEGY:` skeleton line, and menu
    # bullets without their canonical id prefix. The menu TEXT still renders (level identity IS menu
    # width) and the ids stay in the spec, so levels remain distinguishable, audits can reconstruct
    # the offered menu, and the LLM judge keeps a fixed label space.
    declare_strategy: bool = True
    # Cosmetic/provenance
    notes: str = ""

    # ------------------------------------------------------------------ validation
    def __post_init__(self):
        assert self.level in LEVELS, self.level
        assert self.depth >= 0, self.depth  # arbitrary depth; runner recurses via derive_subspec
        assert self.max_turns >= 1
        assert 1 <= self.fanout[0] <= self.fanout[1]
        if self.schedule is not None:
            assert len(self.schedule) >= 1
            assert len(self.schedule) == self.max_turns, "max_turns must equal len(schedule)"
            assert self.schedule[-1].action == "return", "fixed schedules must end with a return turn"
            assert self.schedule[-1].answering, "the final scheduled turn must answer"
            if self.depth == 0:
                assert all(t.action != "delegate" for t in self.schedule), "depth=0 cannot delegate"
        else:
            assert self.level in ("L1", "L0"), "dynamic schedule implies L1/L0"
            assert 1 <= self.min_turns_before_return <= self.max_turns

    # ------------------------------------------------------------------ identity
    def to_dict(self) -> dict:
        d = asdict(self)
        return d

    # Fields added after the first grid runs, excluded so every pre-existing legacy id stays
    # byte-identical (recorded results and on-disk output dirs are keyed on it). Append, never remove.
    #
    # ⚠️ Both excluded fields change the COMPILED PROMPT, so legacy_spec_id is NOT
    # behavior-identifying: two behaviourally distinct specs can share one legacy id. Use it only for
    # historical lookup and on-disk dir resolution; use behavior_id (below), which behavior_dict()
    # builds from every field, for new shard identity, merges, judge resume and result tables.
    _ID_EXCLUDE = ("shared_menu_prompt", "declare_strategy")

    # Versioned prefix on behavior_id so a future change to what "behavior" includes yields a
    # visibly different id namespace (never silently colliding with an old-scheme id).
    _BEHAVIOR_ID_VERSION = "b1"

    def spec_id(self) -> str:
        """Deterministic 8-hex id over the canonical JSON of the spec, excluding fields added
        after the grid runs (see _ID_EXCLUDE) so schema growth does not churn existing ids.

        This is the HUMAN-facing / historical id: downstream output dirs and recorded results
        depend on its value, so it must never change. It is an ALIAS of legacy_spec_id and does
        NOT uniquely identify model-visible behavior (see _ID_EXCLUDE note and H5). For anything
        that must not collapse behaviorally-different specs, use behavior_id."""
        return self.legacy_spec_id()

    def legacy_spec_id(self) -> str:
        """The original spec_id formula, kept UNCHANGED for historical lookup. Equal to spec_id()
        by construction so no existing shard dir / recorded result is orphaned."""
        d = {k: v for k, v in self.to_dict().items() if k not in self._ID_EXCLUDE}
        blob = json.dumps(d, sort_keys=True, separators=(",", ":"))
        return hashlib.sha1(blob.encode()).hexdigest()[:8]

    def behavior_dict(self) -> Dict:
        """The full behavior-affecting projection of the spec: EVERY field (including the ones
        _ID_EXCLUDE drops from the legacy id) plus the compiled prompt-template inputs that the
        compiler derives from those fields. Pure function of the spec, no I/O."""
        d = self.to_dict()  # every HarnessSpec field, incl. shared_menu_prompt
        d.pop("name", None)  # cosmetic: name does not change model-visible behavior
        d.pop("notes", None)  # cosmetic/provenance only
        return d

    def behavior_id(self) -> str:
        """Versioned id hashing EVERY behavior-affecting field, INCLUDING shared_menu_prompt and
        the compiled prompt templates. Two specs share a behavior_id iff they compile to the same
        prompts and run with the same knobs; flipping shared_menu_prompt (or any other behavior
        field) changes it. Use this for NEW shard identity, merges, judge resume, and result
        tables — NOT the legacy spec_id, which deliberately collapses shared_menu_prompt.

        Includes the compiled prompt texts (imported lazily to avoid a spec<->compiler import
        cycle) so any change to how a field drives prompt construction is reflected even if the
        field set itself is unchanged."""
        payload: Dict = {"version": self._BEHAVIOR_ID_VERSION, "fields": self.behavior_dict()}
        try:
            import compiler  # lazy: compiler imports spec, so import at call time only

            compiled = compiler.compile_spec(self)
            payload["prompts"] = {k: v for k, v in sorted(compiled.all_prompt_texts().items())}
        except Exception:
            # If the compiler is unavailable (e.g. spec imported in isolation), the field set still
            # uniquely identifies behavior for library specs; degrade to fields-only rather than
            # fail. Marked so a fields-only id never silently equals a full one.
            payload["prompts"] = None
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return f"{self._BEHAVIOR_ID_VERSION}_" + hashlib.sha1(blob.encode()).hexdigest()[:8]
