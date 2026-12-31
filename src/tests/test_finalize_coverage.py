"""The scaffold finalizer's coverage gate: a short cell must be refused, not reported.

`finalize.py` finalizes every inline, RSA and DSM cell -- the comparators the headline inline-vs-harness
numbers are differenced against. Re-reading its own output cannot see a chunk that never ran, and it
deletes the shards after merging, so without this gate a dead worker yields a SHORT cell carrying a clean
avg@k, with the evidence already removed. These tests pin the gate.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from finalize import check_coverage, load_expected_pids

PIDS = {"p1", "p2", "p3"}
N = 2


def recs(drop=(), dupe=(), pids=PIDS, n=N):
    rows = [{"problem_id": p, "rollout_id": r} for p in sorted(pids) for r in range(n) if (p, r) not in drop]
    rows += [{"problem_id": p, "rollout_id": r} for (p, r) in dupe]
    return rows


def test_exact_coverage_passes():
    v = check_coverage(recs(), PIDS, N)
    assert v["ok"]
    assert (v["missing"], v["extra"], v["duplicate"]) == (0, 0, 0)
    assert v["expected_rollouts"] == v["observed_rollouts"] == 6


def test_one_missing_rollout_fails():
    """The case that matters: a cell one rollout short still averages to a plausible number."""
    v = check_coverage(recs(drop={("p2", 1)}), PIDS, N)
    assert not v["ok"]
    assert v["missing"] == 1
    assert ["p2", 1] in v["missing_examples"]


def test_duplicate_rollout_fails():
    """`merge_shards` dedups by the raw (problem_id, rollout_id), so from `main()` this is unreachable.
    It is pinned for direct callers and because normalising `str()`/`int()` here can collapse two raw
    keys that the dedup saw as distinct -- an int 7 and a str "7" are one slot to the gate, two to the
    dedup."""
    v = check_coverage([{"problem_id": 7, "rollout_id": 0}, {"problem_id": "7", "rollout_id": "0"}], {"7"}, 1)
    assert not v["ok"]
    assert v["duplicate"] == 1


def test_unexpected_problem_fails():
    v = check_coverage(recs(pids=PIDS | {"intruder"}), PIDS, N)
    assert not v["ok"]
    assert v["extra"] == N


def test_wrong_n_fails_even_when_every_problem_is_present():
    """Every problem appears, so a per-problem presence check would pass; the rollout count is halved."""
    v = check_coverage(recs(n=1), PIDS, N)
    assert not v["ok"]
    assert v["missing"] == 3


def test_problem_ids_are_compared_as_strings():
    """`problem_id == str(row["id"])` in the generators, so an int id in a record must still match."""
    assert check_coverage([{"problem_id": 7, "rollout_id": 0}], {"7"}, 1)["ok"]


def test_load_expected_pids_rejects_duplicate_ids(tmp_path):
    ds = tmp_path / "ds.json"
    ds.write_text(json.dumps([{"id": "a"}, {"id": "a"}]))
    with pytest.raises(SystemExit, match="duplicate ids"):
        load_expected_pids(ds)


def test_load_expected_pids_stringifies(tmp_path):
    ds = tmp_path / "ds.json"
    ds.write_text(json.dumps([{"id": 1}, {"id": "2"}]))
    assert load_expected_pids(ds) == {"1", "2"}


# --- the safety property itself, which the unit tests above cannot see ------------------------------
# Everything above would stay green if a refactor moved `write_jsonl` above the gate. What has to hold
# is the ORDER: a short cell must leave no output, no sidecar, and its shards on disk to be re-run from.
# Driven through the real script, because that order only exists in `main()`.

FINALIZE = Path(__file__).resolve().parents[1] / "harness" / "finalize.py"


def _cell(tmp_path, n=2, drop=()):
    pids = ["p1", "p2", "p3"]
    (tmp_path / "shards").mkdir()
    (tmp_path / "ds.json").write_text(json.dumps([{"id": p, "problem": "x", "answer": "7"} for p in pids]))
    rows = [
        {
            "problem_id": p,
            "rollout_id": r,
            "answer": "7",
            "messages": [{"role": "assistant", "content": "\\boxed{7}"}],
            "turns": [{"role": "assistant", "content": "\\boxed{7}"}],
        }
        for p in pids
        for r in range(n)
        if (p, r) not in drop
    ]
    with (tmp_path / "shards" / "chunk_0.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return tmp_path


def _run(cell, gated=True, extra=()):
    cmd = [sys.executable, str(FINALIZE), "--shard_dir", str(cell / "shards"), "--output", str(cell / "merged.jsonl")]
    cmd += ["--keep_shards"]
    if gated:
        cmd += ["--dataset", str(cell / "ds.json"), "--n", "2"]
    cmd += list(extra)
    return subprocess.run(cmd, capture_output=True, text=True, cwd=str(FINALIZE.parent))


def test_short_cell_is_refused_and_leaves_the_shards(tmp_path):
    cell = _cell(tmp_path, drop={("p2", 1)})
    p = _run(cell)
    assert p.returncode != 0, p.stdout + p.stderr
    assert "COVERAGE GATE FAILED" in p.stdout + p.stderr
    assert not (cell / "merged.jsonl").exists(), "a rejected cell must not write output"
    assert not (cell / "merged.metrics.json").exists(), "a rejected cell must not write a sidecar"
    assert (cell / "shards" / "chunk_0.jsonl").is_file(), "shards must survive for the re-run"


def test_complete_cell_passes_and_records_the_verdict(tmp_path):
    cell = _cell(tmp_path)
    p = _run(cell)
    assert p.returncode == 0, p.stdout + p.stderr
    sidecar = json.loads((cell / "merged.metrics.json").read_text())
    assert sidecar["coverage_checked"] is True
    assert sidecar["coverage"]["ok"] is True


def test_ungated_run_says_it_was_unchecked(tmp_path):
    """Opt-in is only defensible if an unchecked cell is distinguishable from a checked one."""
    cell = _cell(tmp_path, drop={("p2", 1)})
    p = _run(cell, gated=False)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "coverage was NOT checked" in p.stdout
    assert json.loads((cell / "merged.metrics.json").read_text())["coverage_checked"] is False


def test_dataset_without_n_is_refused(tmp_path):
    cell = _cell(tmp_path)
    p = subprocess.run(
        [
            sys.executable,
            str(FINALIZE),
            "--shard_dir",
            str(cell / "shards"),
            "--output",
            str(cell / "m.jsonl"),
            "--dataset",
            str(cell / "ds.json"),
        ],
        capture_output=True,
        text=True,
        cwd=str(FINALIZE.parent),
    )
    assert p.returncode != 0
    assert "must be given together" in p.stdout + p.stderr
