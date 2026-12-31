"""The inline-GRPO driver's two driver-side checks, which exist because both failures are silent.

The 56K arm is the reason these were written. Widening the recipe's window is one line of config, but
`rollout.max_model_len` is inert -- verl takes vLLM's window from the checkpoint's
`max_position_embeddings` -- so a recipe asking for 57,344 tokens against an 8K-prepared init trains and
evaluates at 8,192 and reports a complete run. Nothing in the logs says the experiment did not happen.

The second check is the dataloader-exhaustion arithmetic: DAPO refills a batch until enough groups are
non-degenerate, so a step can eat several generation batches, and the loader is `drop_last=True` inside a
plain epoch loop -- when it runs dry the epoch ends and training stops short, without an exception.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rl"))

from inline_preflight import preflight as _preflight  # noqa: E402

pq = pytest.importorskip("pyarrow.parquet")
pa = pytest.importorskip("pyarrow")


class _Cfg(dict):
    """Minimal stand-in for an OmegaConf node: attribute access plus `.get`."""

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e


def _model_dir(tmp_path: Path, max_pos: int) -> Path:
    d = tmp_path / f"init_{max_pos}"
    d.mkdir()
    (d / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen2",
                "architectures": ["Qwen2ForCausalLM"],
                "max_position_embeddings": max_pos,
                "hidden_size": 8,
                "num_attention_heads": 2,
                "num_hidden_layers": 1,
                "num_key_value_heads": 2,
                "intermediate_size": 16,
                "vocab_size": 32,
            }
        )
    )
    return d


def _parquet(tmp_path: Path, rows: int) -> Path:
    p = tmp_path / f"train_{rows}.parquet"
    pq.write_table(pa.table({"prompt": ["x"] * rows}), p)
    return p


def _config(model: Path, train: Path, *, prompt=512, response=7680, epochs=32, steps=8, gen_batch=48, refills=1):
    return _Cfg(
        data=_Cfg(
            max_prompt_length=prompt,
            max_response_length=response,
            train_files=str(train),
            train_batch_size=gen_batch,
            gen_batch_size=gen_batch,
        ),
        actor_rollout_ref=_Cfg(model=_Cfg(path=str(model))),
        trainer=_Cfg(total_epochs=epochs, total_training_steps=steps),
        algorithm=_Cfg(filter_groups=_Cfg(max_num_gen_batches=refills)),
    )


def test_matched_window_and_ample_loader_pass(tmp_path, capsys):
    cfg = _config(_model_dir(tmp_path, 8192), _parquet(tmp_path, 4800))
    _preflight(cfg)
    out = capsys.readouterr().out
    assert "init window: declares 8192 >= 8192" in out
    assert "dataloader:" in out


def test_a_narrow_init_is_refused_and_names_the_fix():
    """The 56K failure: the recipe asks for 57,344 against an 8K init. Silent without this check."""
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        cfg = _config(_model_dir(tmp, 8192), _parquet(tmp, 48000), prompt=512, response=56832)
        with pytest.raises(SystemExit) as e:
            _preflight(cfg)
        msg = str(e.value)
        assert "max_position_embeddings=8192" in msg
        assert "57344" in msg
        assert "--max_pos 57344" in msg, "the message must name the command that fixes it"


def test_a_wide_enough_init_passes_at_56k(tmp_path):
    cfg = _config(_model_dir(tmp_path, 57344), _parquet(tmp_path, 48000), prompt=512, response=56832)
    _preflight(cfg)


def test_exhaustible_loader_is_refused_with_the_epoch_count_to_use(tmp_path):
    # 480 rows / 48 = 10 batches per epoch; 1 epoch supplies 10, but 8 steps x 10 refills can need 80.
    cfg = _config(_model_dir(tmp_path, 8192), _parquet(tmp_path, 480), epochs=1, steps=8, refills=10)
    with pytest.raises(SystemExit) as e:
        _preflight(cfg)
    msg = str(e.value)
    assert "would exhaust" in msg or "exhaust" in msg
    assert "Raise trainer.total_epochs to 8" in msg


def test_a_null_step_budget_skips_the_loader_check(tmp_path):
    """verl's default is `total_training_steps: null` -- run to the epoch budget, nothing to outlast.

    Pinned with None rather than 0: at 0 the comparison `epochs*per_epoch < steps*refills` is false on
    its own, so the test would pass whether or not the guard exists. None exercises the `or 0` coercion,
    which is the thing that would actually break.
    """
    cfg = _config(_model_dir(tmp_path, 8192), _parquet(tmp_path, 48), epochs=1, steps=None)
    _preflight(cfg)


def test_the_preflight_is_actually_wired_into_the_entrypoint():
    """None of the above would notice if `preflight(config)` were deleted from the driver."""
    src = (Path(__file__).resolve().parents[1] / "rl" / "main_inline_grpo.py").read_text()
    assert "from inline_preflight import preflight" in src
    assert "preflight(config)" in src, "main_inline_grpo must call the preflight before Ray comes up"
