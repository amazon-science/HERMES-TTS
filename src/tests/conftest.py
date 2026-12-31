"""Shared fixtures. Modules import their siblings flatly, so the paths go on sys.path here.

`import harness` is ambiguous in this repo -- `src/harness/` (inference workers) has no
`__init__.py` and loses the `sys.path` scan to the regular package `src/rl/harness/`. So the
inference side is imported flat, the way `rl/reward.py` does it.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
# `rl` and `rl/curriculum` are here so the verl-free modules in them (`repo_paths`,
# `strategy_shaping`, `build_artifact`) import flatly like everything else, instead of each test
# hand-rolling an importlib loader. There is no module-name collision between src/harness and src/rl.
# `tests` is not listed: pytest's default import mode already prepends the conftest's own directory.
for _d in ("harness", "meta_harness", "rl", "rl/curriculum"):
    _p = str(SRC / _d)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pytest  # noqa: E402

#: A real tokenizer, because the harness budgets context in tokens and a fake one would not exercise
#: the truncation paths. Either a local directory or a Hub id; the paper's models are the natural
#: choices. Override with TEST_TOKENIZER.
TOKENIZER = os.environ.get("TEST_TOKENIZER", "Qwen/Qwen3-4B-Instruct-2507")


@pytest.fixture(scope="session")
def tokenizer():
    """Load TEST_TOKENIZER, and FAIL rather than skip if it cannot be loaded.

    Every mechanism test takes this fixture, so a skip would turn an unreachable tokenizer into a
    green run that executed none of the harness. Set ALLOW_MISSING_TOKENIZER=1 to downgrade to a
    skip when you deliberately want the tokenizer-free subset.
    """
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(TOKENIZER)
    except Exception as err:  # noqa: BLE001 - any load failure is the same problem for the caller
        msg = (
            f"could not load tokenizer {TOKENIZER!r}: {err}\n"
            "Set TEST_TOKENIZER to a local prepared model dir or a Hub id. The mechanism tests need a "
            "real tokenizer because the harness budgets context in tokens."
        )
        if os.environ.get("ALLOW_MISSING_TOKENIZER"):
            pytest.skip(msg)
        pytest.fail(msg, pytrace=False)


@pytest.fixture
def problems():
    """Two problems in the loader schema, with golds the scripted model can be pointed at."""
    return [
        {"problem_id": "t:1", "problem": "What is 6 times 7?", "label": "42"},
        {"problem_id": "t:2", "problem": "What is 20 plus 22?", "label": "42"},
    ]


@pytest.fixture
def base_config():
    """The paper's evaluation regime (App. B.2), shrunk to 2 samples so tests stay fast."""
    return {
        "n": 2,
        "root_context_length": 8192,
        "subagent_context_length": 8192,
        "root_gen_cap": 1024,
        "subagent_solve_budget": 7680,
        "max_subagents": 3,
        "eos_reserve": 2,
        "min_new_tokens": 16,
    }
