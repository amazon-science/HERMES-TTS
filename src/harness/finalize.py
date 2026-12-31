"""Finalize a sharded fixed-harness run into ONE graded JSONL per dataset.

Runs after the generation array completes (as a dependent Slurm job):
  1. merge all `chunk_*.jsonl` shards under --shard_dir,
  2. dedup by (problem_id, rollout_id) -- the steal phase can duplicate tail chunks,
  3. grade each rollout (assigns `reward_list` = one reward per answering turn [A2, A3], plus the
     trajectory-level `reward` = reward_list[-1]) via evaluation.grade_records,
  4. write ONE unified `<dataset>.jsonl` + a `<dataset>.metrics.json` sidecar,
  5. delete the intermediate chunk shards once the unified JSONL is verified complete
     (all rollouts aggregated); pass --keep_shards to retain them.

The unified JSONL (one rollout per line, see fixed.py `to_record`) is the single artefact consumers
use. SFT curation filters on reward and slices the accumulated root.messages to the training turns
it wants; the LLM judge streams it as-is, since every line is self-contained.

Usage:
  python finalize.py --shard_dir outputs/aime_2025_123_shards --output outputs/aime_2025.jsonl
"""

import argparse
import glob
import json
import os
import shutil
from collections import Counter
from pathlib import Path

from evaluation import compute_metrics, grade_records, read_jsonl, write_jsonl


def load_expected_pids(dataset_path: Path) -> set[str]:
    """Expected problem_ids from an eval dataset. `problem_id == str(row["id"])`, matching the
    generators' own `load_dataset`."""
    if not dataset_path.is_file():
        raise SystemExit(f"{dataset_path} not found; benchmark files are built by `python data_curation/fetch_data.py`")
    with dataset_path.open() as f:
        rows = json.load(f)
    pids = [str(row["id"]) for row in rows]
    if len(set(pids)) != len(pids):
        dup = sorted({p for p in pids if pids.count(p) > 1})
        raise SystemExit(f"{dataset_path} has duplicate ids: {dup[:5]}")
    return set(pids)


def check_coverage(records, expected_pids: set[str], n: int) -> dict:
    """Verify the merged records are EXACTLY expected_pids x {0..n-1}, once each.

    Worth its own gate because the check below it is a tautology: re-reading the output and counting
    what we just wrote cannot see a chunk that never ran. And the shards are deleted straight after,
    so a worker that died left a SHORT cell reporting a clean avg@k with the evidence already gone.
    `single_shot.py` makes that reachable: it takes whatever vLLM returned without checking it got n.

    ⚠️ ASSUMES rollout ids are exactly 0..n-1, which is true for inline and RSA cells but NOT for
    every caller of this script, so the gate is opt-in rather than always-on:
      * DSM pools are ragged BY DESIGN -- `dsm_agent.records_to_keep` emits pool_size or pool_size+1
        per problem (measured 8 or 9), so any single --n fails a healthy cell;
      * `generate.py --rollout_id_offset` shifts ids to offset..offset+n-1.
    Pass --dataset/--n only for the cells that satisfy the assumption.

    Deliberately simpler than `meta_harness/finalize_meta.py:check_exact_coverage`: there are no
    digest chains and no per-problem answer schemas on this path, so its extra conditions do not
    apply. Stdlib only. Returns a verdict dict whose `ok` is True iff coverage is exact.
    """
    expected = {(pid, r) for pid in expected_pids for r in range(n)}
    seen = Counter((str(rec.get("problem_id")), int(rec.get("rollout_id", -1))) for rec in records)
    missing = sorted(expected - set(seen))
    extra = sorted(set(seen) - expected)
    duplicate = sorted(k for k, c in seen.items() if c > 1)
    return {
        "ok": not missing and not extra and not duplicate,
        "num_problems": len(expected_pids),
        "n": n,
        "expected_rollouts": len(expected),
        "observed_rollouts": len(records),
        "missing": len(missing),
        "extra": len(extra),
        "duplicate": len(duplicate),
        "missing_examples": [list(k) for k in missing[:5]],
        "extra_examples": [list(k) for k in extra[:5]],
    }


def merge_shards(shard_dir: Path):
    """Read + concatenate all chunk_*.jsonl shards; dedup by (problem_id, rollout_id).

    Later duplicates (e.g. from a steal that raced the original) overwrite earlier ones;
    both are complete records so either is fine. Returns the deduped record list.
    """
    files = sorted(
        glob.glob(str(shard_dir / "chunk_*.jsonl")), key=lambda p: int(os.path.basename(p).split("_")[1].split(".")[0])
    )
    by_key = {}
    n_raw = 0
    for fp in files:
        with open(fp) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                n_raw += 1
                by_key[(r["problem_id"], r["rollout_id"])] = r
    records = list(by_key.values())
    records.sort(key=lambda r: (r["problem_id"], r["rollout_id"]))
    print(f"Merged {len(files)} shards: {n_raw} raw records -> {len(records)} deduped rollouts.")
    return records


def main():
    ap = argparse.ArgumentParser(description="Merge + grade shards into one unified JSONL.")
    ap.add_argument("--shard_dir", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True, help="unified <dataset>.jsonl")
    ap.add_argument("--metrics_output", type=Path, default=None, help="metrics JSON (default: <output>.metrics.json)")
    ap.add_argument("--timeout_seconds", type=float, default=8.0)
    ap.add_argument("--max_workers", type=int, default=16)
    ap.add_argument(
        "--keep_shards",
        action="store_true",
        help="keep the intermediate chunk shards + .claims dir (default: delete "
        "them once fully aggregated into the unified JSONL)",
    )
    ap.add_argument(
        "--dataset", type=Path, default=None, help="eval dataset json; enables exact coverage gating (needs --n)"
    )
    ap.add_argument("--n", type=int, default=None, help="expected rollouts per problem; enables exact coverage gating")
    args = ap.parse_args()
    # Paired, matching finalize_meta.py: one without the other cannot say what coverage to expect.
    if (args.dataset is None) != (args.n is None):
        raise SystemExit("--dataset and --n must be given together (both enable coverage gating)")

    records = merge_shards(args.shard_dir)
    if not records:
        raise SystemExit(f"No records found under {args.shard_dir}; nothing to finalize.")
    n_records = len(records)

    # Gate FIRST: it reads only ids, so grading a cell that is going to be rejected is pure waste --
    # on a full panel that is thousands of records through a process pool. Refusing here is also
    # before the cleanup below, so a failed cell keeps the shards it needs to be re-run. Not passing
    # --dataset/--n is allowed, but it is recorded, so an ungated cell says so in its own sidecar
    # instead of looking identical to a checked one.
    coverage = None
    if args.dataset is not None:
        coverage = check_coverage(records, load_expected_pids(args.dataset), args.n)
        print("=== coverage ===")
        for k, v in coverage.items():
            print(f"  {k}: {v}")
        if not coverage["ok"]:
            raise SystemExit(
                f"COVERAGE GATE FAILED: expected {coverage['expected_rollouts']} rollouts "
                f"({coverage['num_problems']} problems x n={coverage['n']}), observed "
                f"{coverage['observed_rollouts']} ({coverage['missing']} missing, {coverage['extra']} extra, "
                f"{coverage['duplicate']} duplicated). Shards KEPT at {args.shard_dir}; re-run the "
                f"generator to fill the gaps, then finalize again."
            )

    grade_records(records, args.timeout_seconds, args.max_workers)
    overall, per_problem = compute_metrics(records)

    write_jsonl(args.output, records)
    metrics_path = args.metrics_output or args.output.with_suffix(".metrics.json")
    metrics_path.write_text(
        json.dumps(
            {
                "overall": overall,
                "per_problem": per_problem,
                "coverage": coverage,
                "coverage_checked": args.dataset is not None,
            },
            indent=2,
        )
    )

    print("=== overall ===")
    for k, v in overall.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    if coverage is None:
        print("  NOTE: coverage was NOT checked (no --dataset/--n); a short cell would not be detected.")
    print(f"Saved unified rollouts -> {args.output}")
    print(f"Saved metrics          -> {metrics_path}")

    # Delete the intermediate shards ONLY after verifying every rollout is safely in the
    # unified JSONL (re-read it and confirm the count matches). This guarantees we never
    # drop un-aggregated data; if verification fails, shards are kept for a re-run.
    if not args.keep_shards:
        n_written = len(read_jsonl(args.output))
        if n_written == n_records:
            shutil.rmtree(args.shard_dir, ignore_errors=True)
            print(f"Cleaned up intermediate shards ({args.shard_dir}); unified JSONL holds all {n_written} rollouts.")
        else:
            print(
                f"WARNING: unified JSONL has {n_written} records but merged {n_records}; "
                f"KEEPING shards at {args.shard_dir} for inspection."
            )


if __name__ == "__main__":
    main()
