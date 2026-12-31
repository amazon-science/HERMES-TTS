"""Generalizable delegation-harness core for verl GRPO (and future harnesses).

A harness = a plan() generator (base.Harness). The TurnEngine runs it against an async LLM backend;
drivers.run_one_async is the sole entry point (verl, per sample). New harnesses register via
@register_harness and only implement plan(). The record schema + assistant-token masking + reward +
DAPO filtering are all shared and harness-agnostic.
"""

from . import fixed_harness  # noqa: F401  (registers "fixed")
from .base import HARNESS_REGISTRY, Harness, HarnessContext, register_harness
from .drivers import run_one_async
from .engine import TurnEngine
from .plan import RootTurn, Step, SubagentPhase

__all__ = [
    "Harness",
    "HarnessContext",
    "HARNESS_REGISTRY",
    "register_harness",
    "TurnEngine",
    "RootTurn",
    "SubagentPhase",
    "Step",
    "run_one_async",
]
