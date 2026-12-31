"""Harness-curriculum recipe: ALL curriculum-specific code lives in this one subpackage.

Why a separate package rather than edits to the shared files: verl resolves the agent-loop class from
a CONFIG POINTER -- `actor_rollout_ref.rollout.agent.agent_loop_config_path` names a yaml, and every
entry in it is registered into verl's agent-loop registry. So this recipe ships its OWN registry yaml
(`registry.yaml`) naming a SUBCLASS of `delegation_agent_loop.DelegationAgentLoop`, and no shared file
changes: not `rl/delegation_agent_loop.py`, not `rl/harness/*`, and nothing under `third_party/verl`
or `src/harness`. "Does this file affect a live run?" is answerable by path.

Contents (verl-free unless noted, so the scheduler is testable under a plain interpreter):
  meta_curriculum.py      the harness: staged weighted mixture over compiled specs, plus the
                          per-turn steering draw (registers "meta_curriculum").
  strategy_shaping.py     pure reward-shaping + steering-text helpers used by the harness.
  protocol.py             what the compiled prompts instruct vs what the runtime parser reads.
  build_artifact.py       offline prompt compiler + provenance hashing.
  stratified_advantage.py driver-side advantage patch for within-group steering.
  prefilter_metrics.py    driver-side pre-DAPO-filter reward/behaviour telemetry.
  agent_loop.py           CurriculumDelegationAgentLoop + the ContextVar seam and the driver
                          preflight. Imports verl, so NOT imported here.
  registry.yaml           the `agent_loop_config_path` target.
  artifacts/              the compiled prompt set Stage II trains on.

Importing this package registers the verl-free curriculum harness.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# Put rl/ on sys.path so the shared harness core imports absolutely (`from harness.base import ...`),
# exactly as rl/delegation_agent_loop.py does. Under verl this is already satisfied (the entrypoints
# prepend rl/ to the Ray runtime_env PYTHONPATH, which is what makes `curriculum` importable at all),
# but repeating it keeps the package importable from an arbitrary CWD for tests and tools.
_RL_DIR = str(_Path(__file__).resolve().parent.parent)
if _RL_DIR not in _sys.path:
    _sys.path.insert(0, _RL_DIR)

from .meta_curriculum import MetaCurriculumHarness  # noqa: E402,F401  (registers "meta_curriculum")

__all__ = ["MetaCurriculumHarness"]
