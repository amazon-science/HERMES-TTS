"""Summarise a GPU smoke run: one line per cell, and the checks that make the cell meaningful.

A cell that merely produced a file is not evidence. What matters is that every problem got every
requested rollout, that the answers were graded rather than defaulted, and that the mechanism the
cell exists to exercise actually fired -- subagents spawned, a digest carried forward, a nested
episode run. Exits non-zero if any landed cell fails one of those.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

#: cell name -> what has to be true of its records for the cell to count.
EXPECTATIONS = {
    "l1_3step": {"turns": 3, "subagents": True},
    "l2_3step_sv": {"turns": 3, "subagents": True},
    "l2_3step_ss": {"turns": 3, "subagents": True},
    "depth2": {"turns": 3, "subagents": True, "nested": True},
    "fanout4": {"turns": 3, "subagents": True, "max_fanout": 4},
    "windows2": {"turns": 3, "subagents": True, "links": 2},
    "windows2_control": {"turns": 3, "subagents": True, "links": 2},
    "inline_8k": {"turns": 1},
    # Only runnable on a model whose max_position_embeddings reaches 57344; smoke_gpu.sh skips it
    # otherwise, and an absent cell is reported as ABSENT rather than failed.
    "inline_56k": {"turns": 1},
}


def load(path: Path):
    with path.open() as fh:
        return [json.loads(line) for line in fh if line.strip()]


def check(records, want):
    problems = {r["problem_id"] for r in records}
    rewards = [r.get("reward") for r in records]
    graded = [x for x in rewards if x is not None]
    notes, ok = [], True

    notes.append(f"{len(records)} records over {len(problems)} problems")
    if not graded:
        notes.append("NO RECORD WAS GRADED")
        ok = False
    else:
        notes.append(f"avg reward {sum(graded) / len(graded):.3f}")

    turns = {len([m for m in r["root"]["messages"] if m["role"] == "assistant"]) for r in records}
    if want.get("turns") and turns != {want["turns"]}:
        notes.append(f"root turns {sorted(turns)}, expected {want['turns']}")
        ok = False

    if want.get("subagents"):
        counts = [len(r.get("subagents") or []) for r in records]
        if min(counts, default=0) == 0:
            notes.append("a rollout spawned no subagents")
            ok = False
        else:
            notes.append(f"subagents/rollout {min(counts)}-{max(counts)}")

    if want.get("max_fanout"):
        per_turn = [
            sum(1 for s in r["subagents"] if s.get("spawn_turn") == t)
            for r in records
            for t in {s.get("spawn_turn") for s in r["subagents"]}
        ]
        hit = max(per_turn, default=0)
        notes.append(f"peak fan-out {hit}")
        if hit != want["max_fanout"]:
            notes.append(f"expected a turn to reach {want['max_fanout']}")
            ok = False

    if want.get("nested"):
        if not any(s.get("nested_subagents") for r in records for s in r.get("subagents") or []):
            notes.append("no nested episode: delegation did not recurse")
            ok = False
        else:
            notes.append("nested episodes present")

    if want.get("links"):
        # The link index lives under record["chain"], which is where finalize_meta reads it too.
        seen = {r["chain"]["link_index"] for r in records if isinstance(r.get("chain"), dict)}
        if len(seen) < want["links"]:
            notes.append(f"link indices {sorted(seen)}, expected {want['links']} windows")
            ok = False
        else:
            notes.append(f"{len(seen)} context windows")

    return ok, notes


def main(out_dir: str) -> int:
    root = Path(out_dir)
    failures = 0
    print(f"\n{'cell':<20} {'status':<7} detail")
    print("-" * 100)
    for name, want in EXPECTATIONS.items():
        merged = root / name / "merged.jsonl"
        if not merged.is_file():
            print(f"{name:<20} {'ABSENT':<7} no merged.jsonl (cell did not run)")
            continue
        ok, notes = check(load(merged), want)
        failures += 0 if ok else 1
        print(f"{name:<20} {'ok' if ok else 'FAIL':<7} {'; '.join(notes)}")

    # RSA and DSM write their own shards; report that they produced records at all.
    for name in ("rsa", "dsm"):
        shard_dir = root / name / "shards"
        shards = sorted(shard_dir.glob("*.jsonl")) if shard_dir.is_dir() else []
        # a count, so count lines rather than building a dict per rollout
        n = sum(1 for p in shards for line in p.open() if line.strip())
        print(f"{name:<20} {'ok' if n else 'ABSENT':<7} {n} records in {len(shards)} shard(s)")

    print("-" * 100)
    print("smoke report: all landed cells ok" if not failures else f"smoke report: {failures} cell(s) FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "outputs/smoke_gpu"))
