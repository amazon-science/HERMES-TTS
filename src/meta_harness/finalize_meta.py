"""Merge + grade Hermes shards. Reuses harness/evaluation.py unchanged.

Differences from harness/finalize.py:
  - dedupe key includes spec and model: (spec_id, model, problem_id, rollout_id, link_index)
    so multi-spec or chained shard dirs cannot silently drop records;
  - metrics are computed PER (spec, model) group in addition to overall;
  - per-spec termination/delegation stats (n_turns, terminated_by, tasks/turn, mixed_action).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

_INFERENCE = Path(__file__).resolve().parent.parent / "harness"
sys.path.insert(0, str(_INFERENCE))

from evaluation import compute_metrics, grade_records  # harness/evaluation.py

REQUEST_SEED_SCHEMA_VERSION = 1
REQUEST_SEED_ALGORITHM = "sha256-canonical-json-63bit-v1"
REQUEST_SEED_BOUND_FIELDS = [
    "protocol",
    "base_seed",
    "dataset_sha256",
    "problem_id",
    "rollout_id",
    "harness",
    "start_context",
    "turn",
    "role",
    "spawn_index",
]
REQUEST_SEED_EXCLUDED_FIELDS = ["model", "worker", "shard", "scheduler"]


def _canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def _sha256_canonical(obj) -> str:
    return hashlib.sha256(_canonical(obj).encode()).hexdigest()


def _derive_request_seed(identity: dict) -> int:
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "big") & ((1 << 63) - 1)


def _manifest_request_seeding(manifest: dict | None) -> dict | None:
    if not manifest:
        return None
    generation = (manifest.get("identity") or {}).get("generation") or {}
    if "request_seeding" not in generation:
        return None
    request_seeding = generation["request_seeding"]
    if not isinstance(request_seeding, dict):
        raise ValueError("manifest request_seeding is not an object")
    return request_seeding


def _identity_hash_valid(identity: dict) -> bool:
    if not isinstance(identity, dict):
        return False
    identity_without_hash = dict(identity)
    claimed = identity_without_hash.pop("identity_sha256", None)
    return claimed == _sha256_canonical(identity_without_hash)


def _expected_request_coordinates(record: dict) -> list[tuple[int, str, int]]:
    n_turns = record.get("n_turns")
    if isinstance(n_turns, bool) or not isinstance(n_turns, int) or n_turns < 1:
        raise ValueError(f"record has invalid n_turns={n_turns!r}")
    root_messages = (record.get("root") or {}).get("messages")
    if not isinstance(root_messages, list):
        raise ValueError("record has no root.messages list")
    assistant_turns = sum(isinstance(message, dict) and message.get("role") == "assistant" for message in root_messages)
    if assistant_turns != n_turns:
        raise ValueError(f"record root assistant count {assistant_turns} != n_turns {n_turns}")

    by_turn: dict[int, list[dict]] = {}
    subagents = record.get("subagents") or []
    if not isinstance(subagents, list):
        raise ValueError("record subagents is not a list")
    for subagent in subagents:
        if not isinstance(subagent, dict):
            raise ValueError("record contains a non-object subagent")
        turn = subagent.get("spawn_turn")
        if isinstance(turn, bool) or not isinstance(turn, int) or not 1 <= turn <= n_turns:
            raise ValueError(f"subagent has invalid spawn_turn={turn!r}")
        returned = subagent.get("returned")
        if not isinstance(returned, bool):
            raise ValueError("subagent has no boolean returned field")
        messages = subagent.get("messages")
        if not isinstance(messages, list):
            raise ValueError("subagent has no messages list")
        assistant_messages = sum(
            isinstance(message, dict) and message.get("role") == "assistant" for message in messages
        )
        expected_assistant_messages = 1 if returned else 2
        if assistant_messages != expected_assistant_messages:
            raise ValueError(
                "subagent assistant-message count does not match returned state: "
                f"{assistant_messages} != {expected_assistant_messages}"
            )
        by_turn.setdefault(turn, []).append(subagent)

    coordinates = []
    for turn in range(1, n_turns + 1):
        coordinates.append((turn, "root", 0))
        turn_subagents = by_turn.get(turn, [])
        coordinates.extend((turn, "subagent_solve", spawn_index) for spawn_index in range(1, len(turn_subagents) + 1))
        coordinates.extend(
            (turn, "subagent_report", spawn_index)
            for spawn_index, subagent in enumerate(turn_subagents, start=1)
            if not subagent["returned"]
        )
    return coordinates


def _validate_request_seed_trace(record: dict, request_seeding: dict) -> str | None:
    if request_seeding.get("schema_version") != REQUEST_SEED_SCHEMA_VERSION:
        return "manifest request-seeding schema version mismatch"
    if request_seeding.get("algorithm") != REQUEST_SEED_ALGORITHM:
        return "manifest request-seeding algorithm mismatch"
    if request_seeding.get("bound_fields") != REQUEST_SEED_BOUND_FIELDS:
        return "manifest request-seeding bound fields mismatch"
    if request_seeding.get("excluded_fields") != REQUEST_SEED_EXCLUDED_FIELDS:
        return "manifest request-seeding excluded fields mismatch"
    if not _identity_hash_valid(request_seeding.get("harness")):
        return "manifest request-seeding harness identity hash mismatch"
    if not _identity_hash_valid(request_seeding.get("start_context")):
        return "manifest request-seeding start-context identity hash mismatch"

    trace = record.get("request_seed_trace")
    if not isinstance(trace, dict):
        return "missing request_seed_trace"
    if trace.get("schema_version") != REQUEST_SEED_SCHEMA_VERSION:
        return "request_seed_trace schema version mismatch"
    if trace.get("algorithm") != REQUEST_SEED_ALGORITHM:
        return "request_seed_trace algorithm mismatch"
    requests = trace.get("requests")
    if not isinstance(requests, list) or not requests:
        return "request_seed_trace requests must be a nonempty list"

    try:
        expected_coordinates = _expected_request_coordinates(record)
    except ValueError as exc:
        return str(exc)
    actual_coordinates = []
    seen_identities = set()
    seen_seeds = set()
    expected_identity_keys = {"schema_version", *REQUEST_SEED_BOUND_FIELDS}
    static_fields = (
        "protocol",
        "base_seed",
        "dataset_sha256",
        "harness",
        "start_context",
    )
    for request_index, entry in enumerate(requests):
        if not isinstance(entry, dict):
            return f"request_seed_trace request {request_index} is not an object"
        identity = entry.get("identity")
        if not isinstance(identity, dict):
            return f"request_seed_trace request {request_index} has no identity"
        if set(identity) != expected_identity_keys:
            return f"request_seed_trace request {request_index} identity fields mismatch"
        if identity.get("schema_version") != REQUEST_SEED_SCHEMA_VERSION:
            return f"request_seed_trace request {request_index} identity schema mismatch"
        for field in static_fields:
            if identity.get(field) != request_seeding.get(field):
                return f"request_seed_trace request {request_index} {field} does not match manifest"
        if str(identity.get("problem_id")) != str(record.get("problem_id")):
            return f"request_seed_trace request {request_index} problem_id mismatch"
        if identity.get("rollout_id") != record.get("rollout_id"):
            return f"request_seed_trace request {request_index} rollout_id mismatch"

        turn = identity.get("turn")
        role = identity.get("role")
        spawn_index = identity.get("spawn_index")
        if isinstance(turn, bool) or not isinstance(turn, int) or turn < 1:
            return f"request_seed_trace request {request_index} has invalid turn"
        if role not in {"root", "subagent_solve", "subagent_report"}:
            return f"request_seed_trace request {request_index} has invalid role"
        if isinstance(spawn_index, bool) or not isinstance(spawn_index, int) or spawn_index < 0:
            return f"request_seed_trace request {request_index} has invalid spawn_index"
        actual_coordinates.append((turn, role, spawn_index))

        identity_key = _canonical(identity)
        if identity_key in seen_identities:
            return f"request_seed_trace request {request_index} duplicates an identity"
        seen_identities.add(identity_key)
        seed = entry.get("seed")
        if isinstance(seed, bool) or not isinstance(seed, int):
            return f"request_seed_trace request {request_index} has invalid seed"
        if seed != _derive_request_seed(identity):
            return f"request_seed_trace request {request_index} seed derivation mismatch"
        if seed in seen_seeds:
            return f"request_seed_trace request {request_index} duplicates a seed"
        seen_seeds.add(seed)

    if actual_coordinates != expected_coordinates:
        return (
            "request_seed_trace request coordinates do not match record: "
            f"{actual_coordinates!r} != {expected_coordinates!r}"
        )
    return None


def enforce_confirmatory_provenance(
    records: list[dict],
    manifest: dict | None,
    required_protocol: str | None = None,
) -> dict | None:
    """Authenticate confirmatory traces before grading or publishing any merged record."""
    request_seeding = _manifest_request_seeding(manifest)
    if required_protocol is not None:
        if not required_protocol.strip():
            raise ValueError("required confirmatory protocol must be nonempty")
        if request_seeding is None:
            raise ValueError("confirmatory finalization requires a request-seeding manifest")
        if request_seeding.get("protocol") != required_protocol:
            raise ValueError(
                "confirmatory protocol does not match manifest: "
                f"{required_protocol!r} != {request_seeding.get('protocol')!r}"
            )
    if request_seeding is None:
        if any("request_seed_trace" in record for record in records):
            raise ValueError("request_seed_trace records cannot be finalized without a confirmatory manifest")
        return None

    identity = manifest.get("identity")
    if not isinstance(identity, dict):
        raise ValueError("confirmatory manifest has no identity object")
    if manifest.get("identity_hash") != _sha256_canonical(identity):
        raise ValueError("confirmatory manifest identity hash mismatch")
    errors = []
    for record_index, record in enumerate(records):
        error = _validate_request_seed_trace(record, request_seeding)
        if error is not None:
            errors.append(f"record {record_index}: {error}")
            if len(errors) >= 20:
                break
    if errors:
        raise ValueError("confirmatory request provenance failed:\n  " + "\n  ".join(errors))
    return {
        "schema_version": REQUEST_SEED_SCHEMA_VERSION,
        "algorithm": REQUEST_SEED_ALGORITHM,
        "protocol": request_seeding["protocol"],
        "request_seeding_identity_sha256": _sha256_canonical(request_seeding),
        "records_validated": len(records),
    }


def _valid_binary_reward(value) -> bool:
    """True iff `value` is a finite binary reward (0.0 or 1.0). Rejects None, bool (True/False are
    ints in Python and must not pass as 1/0), NaN/inf, non-binary numbers, and strings -- so a
    graded-but-garbage record fails closed instead of being published."""
    if isinstance(value, bool):
        return False
    if not isinstance(value, (int, float)):
        return False
    return math.isfinite(value) and value in (0.0, 1.0)


def load_expected(dataset_path: Path):
    """Return (expected_pids:set[str], schema_by_pid:dict) from the eval dataset. problem_id ==
    str(row["id"]), matching generate_meta.load_dataset(). The dataset is the source of truth for the
    declared schema; grading already applied it (threads answer_schema onto every record)."""
    if not dataset_path.is_file():
        raise SystemExit(f"{dataset_path} not found; benchmark files are built by `python data_curation/fetch_data.py`")
    with dataset_path.open() as f:
        rows = json.load(f)
    pids, schema_by_pid = [], {}
    for row in rows:
        pid = str(row["id"])
        pids.append(pid)
        schema_by_pid[pid] = row.get("answer_schema")
    if len(set(pids)) != len(pids):
        dupes = [p for p, c in Counter(pids).items() if c > 1]
        raise ValueError(f"dataset {dataset_path} has duplicate ids: {dupes[:10]}")
    return set(pids), schema_by_pid


def check_exact_coverage(records, expected_pids, n, schema_by_pid, n_links=1):
    """Verify the merged records are EXACTLY {expected_pids} x {0..n-1} x {0..n_links-1}, once each,
    every reward a finite binary {0.0,1.0}, and every record carrying the schema its dataset row
    declares (a record lacking it was graded schema-less -> untrustworthy). Stdlib only; returns a
    verdict dict whose `ok` is True iff all four hold.

    n_links > 1 is the CHAIN case: link_index must be in the key, or every rollout counts n_links
    times and the whole cell reads as duplicated. For a chain the gate additionally requires a
    `chain` block on every record and exactly num_problems*n chain_ids each carrying links
    {0..n_links-1} -- a degenerate chain_id would leave coverage looking perfect while
    chain_metrics' take_last silently pooled over every link instead of taking the last one.
    """
    expected_pairs = {(pid, r, li) for pid in expected_pids for r in range(n) for li in range(n_links)}
    seen = Counter()
    invalid_reward = 0
    schema_missing_pids = set()
    chain_block_missing = 0
    links_by_chain = defaultdict(set)
    for rec in records:
        pid = str(rec.get("problem_id"))
        rid = rec.get("rollout_id")
        ch = rec.get("chain") or {}
        if n_links > 1 and not ch:
            # A chain-less record would otherwise take the link-0 slot (`.get(..., 0)`), letting a
            # cell that LOST a real link-0 episode but gained an unchained one certify as exact.
            chain_block_missing += 1
        li = ch.get("link_index", 0)
        seen[(pid, rid, li)] += 1
        if n_links > 1:
            links_by_chain[ch.get("chain_id")].add(li)
        if not _valid_binary_reward(rec.get("reward")):
            invalid_reward += 1
        want = schema_by_pid.get(pid)
        if want is not None and rec.get("answer_schema") != want:
            schema_missing_pids.add(pid)
    present = set(seen)
    missing = sorted(expected_pairs - present)
    extra = sorted(present - expected_pairs)
    duplicate = sorted(k for k, c in seen.items() if c > 1)
    coverage_ok = not missing and not extra and not duplicate
    reward_ok = invalid_reward == 0
    schema_ok = not schema_missing_pids

    # CHAIN STRUCTURE. take_last -- the HEADLINE metric -- groups by chain_id and keeps the max-link
    # record per group. If chain_id were unique per record (or shared across chains), take_last would
    # silently degenerate from "last link per chain" into an average over ALL links, while the
    # (pid, rollout, link) coverage above still looked perfect. So assert the shape take_last needs:
    # exactly num_problems*n chains, each carrying exactly the links {0..n_links-1}.
    chain_ok = True
    chain_detail = {}
    if n_links > 1:
        want_links = set(range(n_links))
        bad_chains = sorted(str(cid) for cid, lis in links_by_chain.items() if lis != want_links)
        expected_chains = len(expected_pids) * n
        chain_ok = not bad_chains and len(links_by_chain) == expected_chains and chain_block_missing == 0
        chain_detail = {
            "n_chains": len(links_by_chain),
            "n_chains_expected": expected_chains,
            "chains_with_wrong_links": bad_chains[:50],
            "n_chains_with_wrong_links": len(bad_chains),
            "chain_block_missing_records": chain_block_missing,
        }

    return {
        "ok": coverage_ok and reward_ok and schema_ok and chain_ok,
        "coverage_ok": coverage_ok,
        "reward_ok": reward_ok,
        "schema_validated": schema_ok,
        "chain_ok": chain_ok,
        "n_expected": len(expected_pairs),
        "n_present_unique": len(present),
        "n_records": sum(seen.values()),
        "num_problems": len(expected_pids),
        "n_rollouts": n,
        "n_links": n_links,
        "missing": [list(m) for m in missing[:50]],
        "duplicate": [list(d) for d in duplicate[:50]],
        "extra": [list(e) for e in extra[:50]],
        "invalid_reward_records": invalid_reward,
        "schema_unvalidated_problems": len(schema_missing_pids),
        **chain_detail,
    }


def _record_identity(r):
    """Full identity for dedup. A shard dir may hold multiple specs/models/links."""
    return (
        r.get("harness", {}).get("spec_id", ""),
        r.get("model", ""),
        str(r["problem_id"]),
        r.get("rollout_id", 0),
        r.get("chain", {}).get("link_index", -1),
    )


def _content_hash(r):
    """Stable hash of a record for conflicting-duplicate detection. Excludes fields grading
    adds after merge (reward*, has_box*, answer extraction) so pre/post-grade copies match."""
    volatile = {"reward", "reward_list", "has_box", "has_box_list", "answering_turns"}
    core = {k: v for k, v in r.items() if k not in volatile}
    return hashlib.sha1(json.dumps(core, sort_keys=True, default=str).encode()).hexdigest()


def merge_shards(shard_dir: Path):
    """Merge chunk shards. Dedup by full identity; a same-identity record with DIFFERENT
    content is a conflict — keep the first, count it, and warn (never silent last-write-wins)."""
    shards = sorted(shard_dir.glob("chunk_*.jsonl"), key=lambda p: int(p.stem.split("_")[1]))
    seen = {}
    seen_hash = {}
    n_dup_identical = 0
    n_dup_conflict = 0
    for sp in shards:
        with sp.open() as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                key = _record_identity(r)
                if key in seen:
                    h = _content_hash(r)
                    if h == seen_hash[key]:
                        n_dup_identical += 1
                    else:
                        n_dup_conflict += 1
                        # keep the FIRST record (deterministic); do not overwrite
                    continue
                seen[key] = r
                seen_hash[key] = _content_hash(r)
    records = [seen[k] for k in sorted(seen)]
    print(
        f"merged {len(shards)} shards -> {len(records)} unique records "
        f"(dupes: {n_dup_identical} identical, {n_dup_conflict} CONFLICTING kept-first)"
    )
    if n_dup_conflict:
        print(
            f"WARNING: {n_dup_conflict} conflicting duplicate identities — kept first-seen. "
            f"This usually means a shard dir mixed two runs (see run_manifest.json)."
        )
    merge_shards.last_dupes = {"identical": n_dup_identical, "conflict": n_dup_conflict}
    return records


def _chain_key(r):
    """Identity of one chain (one rollout that advances link 0..N-1). Falls back to the
    per-record identity when a record carries no chain block (single-window runs)."""
    ch = r.get("chain") or {}
    cid = ch.get("chain_id")
    if cid:
        return cid
    # single-window / unchained: each record is its own terminal outcome
    return f"__nochain__:{_record_identity(r)}"


def take_last_records(records):
    """Reduce link records to ONE terminal record per chain (max link_index). This is the
    authoritative chain outcome under the declared `take_last` aggregation."""
    best = {}
    for r in records:
        k = _chain_key(r)
        li = (r.get("chain") or {}).get("link_index", 0)
        if k not in best or li > best[k][0]:
            best[k] = (li, r)
    return [rec for _, rec in best.values()]


def chain_metrics(records, expected_rollouts=None):
    """Emit the three chain metric views.

    - take_last: authoritative — max-link record per chain, grouped by problem_id.
    - per_link:  accuracy at each link_index (diagnostic: window1 vs window2 ...).
    - anytime:   a problem passes if ANY link of ANY of its chains is correct (upper bound).
    Also stamps a terminal-count assertion (soft): #terminal chains should == num_problems *
    n_rollouts; a mismatch is reported, not raised (partial cells are legitimately finalizable).
    """
    terminal = take_last_records(records)
    tl_overall, _ = compute_metrics(terminal)

    bylink = defaultdict(list)
    for r in records:
        bylink[(r.get("chain") or {}).get("link_index", 0)].append(r)
    per_link = {}
    for li in sorted(bylink):
        ov, _ = compute_metrics(bylink[li])
        per_link[str(li)] = {
            "avg@k": ov["avg@k"],
            "pass@k": ov["pass@k"],
            "num_problems": ov["num_problems"],
            "num_rollouts": ov["num_rollouts"],
        }

    by_problem_any = defaultdict(bool)
    for r in records:
        by_problem_any[r["problem_id"]] |= bool(r.get("reward", 0.0))
    n_any = len(by_problem_any) or 1
    anytime = {"num_problems": len(by_problem_any), "pass@k": sum(1.0 for v in by_problem_any.values() if v) / n_any}

    n_terminal = len(terminal)
    n_prob = tl_overall["num_problems"]
    complete = None
    note = ""
    if expected_rollouts is not None:
        expected_terminal = n_prob * expected_rollouts if n_prob else None
        if expected_terminal is not None:
            complete = n_terminal == expected_terminal
            if not complete:
                note = (
                    f"terminal chains {n_terminal} != num_problems*n_rollouts "
                    f"{n_prob}*{expected_rollouts}={expected_terminal}"
                )
    return {
        "take_last": tl_overall,  # <- HEADLINE
        "per_link": per_link,
        "anytime": anytime,
        "n_terminal_chains": n_terminal,
        "n_links": len(per_link),
        "completeness_note": note,
        "complete": complete,
    }


def read_run_manifest(shard_dir: Path):
    """Read <shard_dir>.parent/run_manifest.json if present (written by generate_meta).
    Returns (manifest_dict or None). Absent manifest -> None (glob fallback, NOT fail-closed), for
    runs that predate manifests."""
    mp = shard_dir.parent / "run_manifest.json"
    if not mp.exists():
        return None
    try:
        return json.loads(mp.read_text())
    except Exception as e:
        print(f"WARNING: run_manifest.json unreadable ({e}); proceeding glob-only")
        return None


def _expected_from_manifest(manifest):
    """Derive (expected_records_total, expected_rollouts_per_problem, identity_hash) from a
    run_manifest.json (schema: generate_meta.build_manifest). Best-effort; returns Nones on a
    shape we don't recognize."""
    if not manifest:
        return None, None, None
    ident = manifest.get("identity", {})
    gen = ident.get("generation", {})
    n = gen.get("n")
    chain_links = ident.get("spec", {}).get("chain_links", 1) or 1
    cov = manifest.get("coverage", {})
    chunks = cov.get("expected_chunks", [])
    exp_records = sum(c.get("expected_records", 0) for c in chunks) or None
    exp_rollouts = (n * chain_links) if n else None
    return exp_records, exp_rollouts, manifest.get("identity_hash")


def spec_stats(records):
    """Per-(spec, model) accuracy + behavior stats."""
    groups = defaultdict(list)
    for r in records:
        groups[(r.get("harness", {}).get("name", "?"), r.get("model", ""))].append(r)
    out = {}
    for (spec_name, model), recs in sorted(groups.items()):
        m, _ = compute_metrics(recs)
        n = len(recs)
        term = defaultdict(int)
        for r in recs:
            term[r.get("terminated_by", "?")] += 1
        tasks_per_rollout = [sum(len(s.get("messages", [])) > 0 for s in r.get("subagents", [])) for r in recs]
        out[f"{spec_name}|{model or 'untagged'}"] = {
            "spec_id": recs[0].get("harness", {}).get("spec_id", ""),
            "level": recs[0].get("harness", {}).get("level", ""),
            "n_records": n,
            "avg": m.get("avg@k"),
            "pass": m.get("pass@k"),
            "num_problems": m.get("num_problems"),
            "mean_turns": round(sum(r.get("n_turns", 0) for r in recs) / n, 2),
            "terminated_by": dict(term),
            "mean_subagents": round(sum(tasks_per_rollout) / n, 2),
            "parse_failed_rate": round(sum(bool(r.get("parse_failed")) for r in recs) / n, 3),
            "mixed_action_rate": round(sum(bool(r.get("mixed_action")) for r in recs) / n, 3),
            "no_box_rate": round(sum(not r.get("has_box", True) for r in recs) / n, 3),
        }
    return out


def _atomic_write_text(path: Path, text: str):
    """Write via a temp file in the same dir + os.replace so readers never see a partial file and a
    failed gate never leaves a half-published artifact behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard_dir", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--max_workers", type=int, default=16)
    ap.add_argument("--timeout_seconds", type=float, default=8.0)
    ap.add_argument("--keep_shards", action="store_true")
    ap.add_argument(
        "--confirmatory_protocol",
        type=str,
        default=None,
        help="require a matching confirmatory manifest and authenticated request seed traces",
    )
    # Opt-in: bind this shard dir to its eval dataset + rollout count. When both are
    # given, finalize grades ONCE (schema already threaded onto every record) and then FAILS CLOSED
    # unless the merged records are EXACTLY {dataset ids} x {0..n-1} with finite binary rewards and
    # every record carrying its dataset-declared schema. Nothing is published on failure. Omitting
    # them keeps the legacy glob-and-publish behavior for finalize's other callers.
    ap.add_argument(
        "--dataset", type=Path, default=None, help="eval dataset json; enables exact coverage gating (needs --n)"
    )
    ap.add_argument(
        "--n",
        type=int,
        default=None,
        help="expected rollouts per problem; enables exact coverage gating (needs --dataset)",
    )
    ap.add_argument(
        "--n_links",
        type=int,
        default=1,
        help="expected chain links per rollout (chain_links). >1 makes the coverage gate "
        "expect {ids} x {0..n-1} x {0..n_links-1} instead of failing every chained "
        "cell as duplicated.",
    )
    args = ap.parse_args()

    if (args.dataset is None) != (args.n is None):
        raise SystemExit(
            "--dataset and --n must be given together (both enable coverage gating, "
            "or neither for the legacy ungated path)"
        )

    manifest = read_run_manifest(args.shard_dir)
    records = merge_shards(args.shard_dir)
    if not records:
        raise SystemExit("no records found")

    # A CONFLICTING duplicate (same rollout identity, different content) means the shard dir
    # mixed two runs. merge_shards keeps the first deterministically, so coverage would then run on the
    # already-deduped records and could pass — masking the corruption. Fail closed BEFORE grading or
    # publication. Identical retry duplicates are harmless and stay deduplicated.
    n_conflict = getattr(merge_shards, "last_dupes", {}).get("conflict", 0)
    if n_conflict:
        raise SystemExit(
            f"{n_conflict} conflicting duplicate rollout identities (same id, different content) — "
            "refusing to grade or publish. The shard dir mixed two runs; use a fresh OUT_DIR or "
            "remove the offending shards (see run_manifest.json)."
        )

    try:
        confirmatory_provenance = enforce_confirmatory_provenance(
            records,
            manifest,
            required_protocol=args.confirmatory_protocol,
        )
    except ValueError as exc:
        raise SystemExit(f"confirmatory provenance gate FAILED -- not publishing: {exc}") from exc

    grade_records(records, timeout_seconds=args.timeout_seconds, max_workers=args.max_workers)

    # Gate BEFORE any artifact is written. grade_records already raised on an unknown
    # answer_schema (evaluation._validate_answer_schema fails closed), so surviving to here means
    # every schema is supported; the coverage check then proves completeness + reward validity.
    coverage = None
    if args.dataset is not None:
        expected_pids, schema_by_pid = load_expected(args.dataset)
        # Bind the declared depth to the RUN's own manifest. Without this the gate would certify
        # whatever depth the operator typed: `--n_links 2` on a chain_links=3 run would pass a cell
        # whose entire 3rd attempt never ran, and the per-attempt curve would be published as
        # complete. The (dataset, n) pair is already bound this way; chain depth must be too.
        _m = manifest
        _declared = (((_m or {}).get("identity") or {}).get("spec") or {}).get("chain_links")
        if _declared is not None and int(_declared) != int(args.n_links):
            raise SystemExit(
                f"--n_links {args.n_links} contradicts the run manifest's "
                f"identity.spec.chain_links={_declared}. Refusing to gate at the wrong depth "
                f"(a too-small --n_links would certify a cell whose later attempts never ran)."
            )
        coverage = check_exact_coverage(records, expected_pids, args.n, schema_by_pid, n_links=args.n_links)
        if not coverage["ok"]:
            print(json.dumps({"coverage_gate": coverage}, indent=1))
            raise SystemExit(
                f"coverage gate FAILED — not publishing. "
                f"coverage_ok={coverage['coverage_ok']} reward_ok={coverage['reward_ok']} "
                f"schema_validated={coverage['schema_validated']} "
                f"chain_ok={coverage['chain_ok']} "
                f"(missing={len(coverage['missing'])} extra={len(coverage['extra'])} "
                f"dup={len(coverage['duplicate'])} bad_reward={coverage['invalid_reward_records']} "
                f"schema_unvalidated={coverage['schema_unvalidated_problems']}"
                + (
                    f" bad_chains={coverage.get('n_chains_with_wrong_links', 0)}"
                    f" chainless_records={coverage.get('chain_block_missing_records', 0)}"
                    if args.n_links > 1
                    else ""
                )
                + ")"
            )
        _shape = (
            "problem_id x rollout"
            if args.n_links == 1
            else f"problem_id x rollout x link, n_links={coverage['n_links']}"
        )
        print(
            f"coverage gate PASSED: {coverage['n_present_unique']}/{coverage['n_expected']} "
            f"({_shape}) cells, all rewards binary, all schemas validated"
            + (f", {coverage['n_chains']} chains each carrying links 0..{args.n_links - 1}" if args.n_links > 1 else "")
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(args.output, "".join(json.dumps(r) + "\n" for r in records))

    # Read the run manifest (if present) for expected coverage + identity provenance.
    exp_records, exp_rollouts, identity_hash = _expected_from_manifest(manifest)

    # `overall` groups by problem_id and POOLS all links (kept for backward-compat only — NOT the
    # headline for chains). `chain` is the take_last headline + per_link + anytime.
    overall, _ = compute_metrics(records)
    # chains-per-problem = link-0 rollouts = n (NOT n*chain_links). take_last has one terminal
    # record per chain; assert against num_problems * n.
    n_per_problem = None
    if manifest:
        n_per_problem = manifest.get("identity", {}).get("generation", {}).get("n")
    chain = chain_metrics(records, expected_rollouts=n_per_problem)
    dupes = getattr(merge_shards, "last_dupes", {"identical": 0, "conflict": 0})
    metrics = {
        "headline": chain["take_last"],  # <- authoritative chain result
        "chain": chain,  # take_last + per_link + anytime + completeness
        "overall_pooled_links": overall,  # legacy pooled view (do NOT use for chains)
        "overall": overall,  # kept key so existing readers don't KeyError
        "per_spec": spec_stats(records),
        # The coverage verdict lives IN the metrics file. When gating is enabled, reaching
        # here means it passed (a fail SystemExits above, publishing nothing) -- so a reader can trust
        # `coverage.ok` from the metrics rather than re-running a separate gate script. None = the
        # legacy ungated path (no --dataset/--n); a reader that requires the gate must reject that.
        "coverage": coverage,
        "provenance": {
            "n_records": len(records),
            "expected_records": exp_records,
            "record_completeness": (None if exp_records is None else len(records) >= exp_records),
            "source_manifest_hash": identity_hash,
            "confirmatory_request_provenance": confirmatory_provenance,
            "duplicate_identical": dupes["identical"],
            "duplicate_conflict": dupes["conflict"],
        },
    }
    metrics_path = Path(str(args.output) + ".metrics.json")
    _atomic_write_text(metrics_path, json.dumps(metrics, indent=1))
    print(
        json.dumps(
            {
                "headline_take_last": chain["take_last"],
                "per_link": chain["per_link"],
                "complete": chain["complete"],
                "completeness_note": chain["completeness_note"],
            },
            indent=1,
        )
    )
    print(f"wrote {len(records)} records -> {args.output}\nmetrics -> {metrics_path}")

    if not args.keep_shards:
        n_written = sum(1 for _ in args.output.open())
        if n_written == len(records):
            import shutil

            shutil.rmtree(args.shard_dir)
            print(f"removed shard dir {args.shard_dir}")
        else:
            print(f"WARNING: wrote {n_written} != merged {len(records)}; keeping shards")


if __name__ == "__main__":
    main()
