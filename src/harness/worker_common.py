"""Chunk-pull scaffolding shared by every rollout worker in this package.

One invocation = ONE worker. The dataset is split into fixed-size chunks; workers claim chunks
over the shared filesystem and each writes one JSONL shard, so many workers across many
GPUs/nodes run the same script against the same `--shard_dir` with no inter-worker
communication. `finalize.py` merges the shards and dedups by (problem_id, rollout_id).

`--chunk_size` defaults differ per worker on purpose (50 for the vLLM workers, 10 and 128 for
the Bedrock workers, 4 and 15 for the scaffolds). Shard granularity is the unit of resume and of
stealing, so nothing here unifies them.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path


def chunk_bounds(num_problems: int, chunk_size: int) -> list[tuple[int, int, int]]:
    """(chunk_idx, start, end) triples covering the dataset."""
    return [(c, s, min(s + chunk_size, num_problems)) for c, s in enumerate(range(0, num_problems, chunk_size))]


def write_jsonl_atomic(path: Path, records: Iterable[dict]) -> None:
    """Write JSONL to a temp file, then os.replace it into place.

    Crash-safe: the file is either absent or complete, which is what lets the claim loop below
    treat "a shard exists" as "that chunk is done".
    """
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with tmp.open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, path)


def count_tokens(text: str, tokenizer) -> int:
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def prepare_shard_dir(shard_dir: Path) -> Path:
    """Create the shard dir and its `.claims` subdir; return the claims dir."""
    claims_dir = shard_dir / ".claims"
    shard_dir.mkdir(parents=True, exist_ok=True)
    claims_dir.mkdir(parents=True, exist_ok=True)
    return claims_dir


def worker_order(num_chunks: int, worker_id: int, num_workers: int) -> list[int]:
    """Chunk visit order, rotated by worker so workers spread out instead of racing chunk 0."""
    order = list(range(num_chunks))
    if num_workers > 1 and num_chunks:
        off = worker_id % num_chunks
        order = order[off:] + order[:off]
    return order


def run_chunks(
    chunks: Sequence[tuple[int, int, int]],
    order: Sequence[int],
    shard_path: Callable[[int], Path],
    do_chunk: Callable[[int, int, int], None],
    claims_dir: Path,
    *,
    claim_steals: bool = False,
    should_stop: Callable[[], bool] | None = None,
) -> tuple[int, int]:
    """Run every chunk that has no shard yet, then steal the ones nobody finished.

    Returns (n_done, n_stolen). `do_chunk(chunk_idx, start, end)` runs one chunk and writes its
    shard; its return value is ignored.

    Phase 1 claims a chunk by atomically creating `<claims_dir>/chunk_<i>` -- os.mkdir is atomic
    on POSIX/FSx, so exactly one worker wins. Phase 2 re-scans for chunks that still have no
    shard, because a claimer can be dead or slow, and a resumed run therefore regenerates only
    what is missing.

    `should_stop()` is checked before each chunk and abandons the rest of the run: it is how the
    Bedrock workers' --max_requests cost fuse trips. It is a SEPARATE predicate rather than a
    `do_chunk` return value, because a return-value protocol must tell False from the None of a
    worker with no fuse, and a `do_chunk` that forgets to signal would silently disable the fuse.

    `claim_steals` decides whether phase 2 claims as well, and the workers differ on purpose:
      False  a tail chunk may run twice; finalize dedups it. Cheap when a chunk is one batched
             generate call.
      True   the RSA/DSM scaffold workers, where a chunk is minutes of GPU. Unclaimed, 8 chunks
             cost 15 executions, ~87% duplicate GPU time.
    """
    n_done = 0
    for ci in order:
        _, s, e = chunks[ci]
        if shard_path(ci).exists():
            continue
        if should_stop is not None and should_stop():
            return n_done, 0  # nothing was stolen yet
        try:
            os.mkdir(claims_dir / f"chunk_{ci}")
        except FileExistsError:
            continue  # another worker owns it
        do_chunk(ci, s, e)
        n_done += 1

    n_stolen = 0
    for ci in order:
        _, s, e = chunks[ci]
        if shard_path(ci).exists():
            continue
        if should_stop is not None and should_stop():
            break
        if claim_steals:
            try:
                os.mkdir(claims_dir / f"steal_chunk_{ci}")
            except FileExistsError:
                continue
        do_chunk(ci, s, e)
        n_stolen += 1
    return n_done, n_stolen
