"""Per-(problem, digest) harness selection + a unified emitter for both windows.

Three decoupled stages:

  1. UNITS    the (problem, digest) work items to collect, each with a VIRTUAL id:
                window 1 -> one (problem, None) per problem       -> id `<pid>`
                window 2 -> one (problem, digest) per digest       -> id `<pid>#<digest_id>`
              (a problem may have several digests, e.g. one from a correct and one from an
              incorrect window-1 rollout.)
  2. POLICY   unit_ids -> {unit_id: [harness, ...]}                (how to sample harnesses)
  3. EMITTER  assignment x units -> per-spec generate_meta datasets (+ digest sidecar)

Harnesses are assigned PER UNIT, keyed by the virtual id, from a per-(unit_id, slot) seeded RNG: a
unit always gets the same harnesses regardless of which other units are present, so a problem's
distinct digests are sampled independently and the manifest is append-stable.

The virtual id keeps a problem's digests separate even though generate_meta's start-context sidecar
keys by id only. `real_id()` recovers the problem_id downstream; the gold answer travels with each
row, so grading is unaffected.

The manifest is a flat `{unit_id: [spec, ...]}` with no scheme baked in: to sample differently,
register a new POLICY returning that shape (`--policy <name>`); units and emitter never change.

Outputs (into --out_dir):
  <spec>.json           generate_meta dataset [{id: <virtual_id>, problem, answer}] per harness
  <spec>.sidecar.json   exact-coverage {virtual_id: digest_text} for that harness (window 2 only)
  harness_manifest.json the policy assignment {unit_id: [spec,...]} (append-stable)
  sidecar.json          unified {virtual_id: digest_text} (window 2 only; provenance/compatibility)
  emission_manifest.json one row per emitted (problem, digest, harness) triple (provenance)

CLI: omit --digests for window 1; pass --digests <digest.py output> for window 2.
This script does NO generation and is importable. Subsampling, correct/incorrect digest selection,
and RFT filtering are separate concerns (pre-filter the inputs you pass in).
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import library

VID_SEP = "#"

# Bump when the manifest _meta schema changes in a way old manifests can't be compared against.
MANIFEST_META_VERSION = 1


def _canon_hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def write_text_atomic(path: Path, text: str) -> None:
    """Atomic single-file write (write to a pid-scoped temp, then os.replace)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)


def build_meta(
    policy: str, seed: int, pools: Dict[str, List[str]], window: int, unit_ids: List[str], dataset_sha: str
) -> dict:
    """The provenance block stored under `_meta`. `compat` holds the fields that MUST match on
    reuse (differing values would produce assignments under a different policy/seed/pools);
    `unit_set_hash` and counts are additive provenance (append-stable, not a hard gate)."""
    return {
        "meta_version": MANIFEST_META_VERSION,
        "compat": {"policy": policy, "seed": seed, "pools": {k: list(v) for k, v in pools.items()}},
        "window": window,
        "dataset_sha256": dataset_sha,
        "unit_set_hash": _canon_hash(sorted(unit_ids)),
        "n_units": len(unit_ids),
    }


def check_meta_compat(existing_meta: dict, new_meta: dict) -> None:
    """Gate: an existing manifest may be reused ONLY if its assignment-affecting metadata
    (policy, seed, pools) matches exactly. Otherwise fail closed — reusing old assignments under
    new settings misstates provenance. A legacy manifest with no `_meta.compat` (older writer)
    is allowed with a warning, since its assignments predate the check."""
    old = existing_meta.get("compat")
    if old is None:
        # Legacy manifest (no compat block): it stored policy/seed/pools flat, or nothing. Compare what we
        # can find; if the legacy top-level fields are present and differ, still fail closed.
        legacy = {k: existing_meta.get(k) for k in ("policy", "seed", "pools") if k in existing_meta}
        if legacy and legacy != {k: new_meta["compat"][k] for k in legacy}:
            raise SystemExit(
                "[select] existing manifest was built with different settings "
                f"{legacy} vs requested {new_meta['compat']}; reusing it would misstate "
                "provenance. Pass a new --manifest path or delete the old one."
            )
        print(
            "[select] WARNING: existing manifest predates the metadata-compat check; "
            "reusing its assignments and stamping current _meta."
        )
        return
    if old != new_meta["compat"]:
        diffs = {
            k: (old.get(k), new_meta["compat"].get(k))
            for k in set(old) | set(new_meta["compat"])
            if old.get(k) != new_meta["compat"].get(k)
        }
        raise SystemExit(
            "[select] existing manifest is INCOMPATIBLE (policy/seed/pools changed): "
            f"{diffs}. Reusing its assignments under new settings would misstate provenance. "
            "Pass a new --manifest path (or delete the old manifest) to start a fresh assignment."
        )


def virtual_id(problem_id: str, digest_id: Optional[str]) -> str:
    """`<pid>` for a no-digest (window-1) unit, `<pid>#<digest_id>` for a digest (window-2) unit."""
    return str(problem_id) if digest_id is None else f"{problem_id}{VID_SEP}{digest_id}"


def real_id(vid: str) -> str:
    """Recover the real problem_id from a virtual id (splits on '#'; passthrough when absent)."""
    return vid.split(VID_SEP, 1)[0]


# --------------------------------------------------------------------------- (1) units


def units_from_problems(problem_ids: List[str]) -> List[dict]:
    """Window-1 units: one (problem, no-digest) work item per problem."""
    return [{"problem_id": str(p), "digest_id": None, "digest_text": None, "source": None} for p in problem_ids]


def units_from_digests(records: List[dict], max_per_problem: Optional[int] = None) -> List[dict]:
    """Window-2 units: one work item per selected source rollout and its digest.

    New digest records carry ``source_key``, so two independently selected source trajectories
    remain distinct even if the digester happens to emit identical summary text. Legacy records
    without source provenance retain the prior content-digest identity and deduplication behavior.
    `max_per_problem` caps kept source/digest units per problem (first-seen); selecting WHICH
    sources to keep is a caller concern -- pre-filter the records passed in.
    """
    units: List[dict] = []
    seen: Dict[str, set] = {}
    counts: Dict[str, int] = {}
    for r in records:
        d = r.get("digest")
        if not d or not d.get("text"):
            continue  # skip un-digested / empty-digest records
        pid = str(r["problem_id"])
        did = d["digest_id"]
        source_key = r.get("source_key")
        unit_digest_id = f"{did}-{hashlib.sha256(source_key.encode()).hexdigest()[:16]}" if source_key else did
        seen.setdefault(pid, set())
        if unit_digest_id in seen[pid]:
            continue
        if max_per_problem is not None and counts.get(pid, 0) >= max_per_problem:
            continue
        seen[pid].add(unit_digest_id)
        counts[pid] = counts.get(pid, 0) + 1
        units.append(
            {
                "problem_id": pid,
                "digest_id": unit_digest_id,
                "content_digest_id": did,
                "digest_text": d["text"],
                "source": {
                    "rollout_id": r.get("rollout_id"),
                    "reward": r.get("reward"),
                    "rollout_model": r.get("model"),
                    "harness": (r.get("harness") or {}).get("name"),
                    "digest_model": d.get("model"),
                    "source_key": source_key,
                },
            }
        )
    return units


# --------------------------------------------------------------------------- (2) policies


def _steps(name: str) -> int:
    return sum(1 for t in library.get(name).schedule if t.action != "return")


def default_pools() -> Dict[str, List[str]]:
    """Four-slot pools for the broad uniform_slot policy, derived from the spec library."""
    l2_3 = [n for n in library.L2_SPECS if _steps(n) == 2]  # 2 delegating steps == "3-step"
    l2_4 = [n for n in library.L2_SPECS if _steps(n) == 3]  # 3 delegating steps == "4-step"
    return {
        "l2_3step": sorted(l2_3),  # uniform among these
        "l2_4step": sorted(l2_4),  # uniform among these
        "l1_3step": ["l1_3step"],  # fixed
        "l1_4step": ["l1_4step"],  # fixed
    }


def rft_3step_pools() -> Dict[str, List[str]]:
    """Two-slot RFT collection: one random L2 3-step spec and fixed L1 3-step."""
    broad = default_pools()
    return {
        "l2_3step": broad["l2_3step"],
        "l1_3step": broad["l1_3step"],
    }


def pools_for_policy(policy: str) -> Dict[str, List[str]]:
    if policy == "uniform_slot":
        return default_pools()
    if policy == "rft_3step":
        return rft_3step_pools()
    raise KeyError(policy)


def uniform_slot_policy(
    unit_ids: List[str],
    seed: int,
    existing: Optional[Dict[str, List[str]]] = None,
    pools: Optional[Dict[str, List[str]]] = None,
) -> Dict[str, List[str]]:
    """Default policy -> {unit_id: [spec, ...]}.

    For each UNIT (a (problem, digest) work item, identified by its virtual id), sample one spec
    uniformly from each slot pool (fixed pools pass through). Sampling uses a per-(unit_id, slot)
    seeded RNG, so each unit's harnesses are independent of dataset/unit order AND of other units
    — a problem's distinct digests get INDEPENDENT samples, and a given unit id always reproduces
    the same harnesses. `existing` assignments are preserved verbatim (append-stable)."""
    pools = pools or default_pools()
    slot_order = list(pools.keys())
    for slot, pool in pools.items():
        if not pool:
            raise ValueError(f"slot {slot!r} has an empty pool")
        bad = [s for s in pool if s not in library.SPECS]
        if bad:
            raise ValueError(f"slot {slot!r} pool has unknown specs: {bad}")
    out: Dict[str, List[str]] = {k: list(v) for k, v in (existing or {}).items()}
    for uid in unit_ids:
        if uid in out:
            continue
        harnesses: List[str] = []
        for slot in slot_order:
            pool = pools[slot]
            if len(pool) == 1:
                harnesses.append(pool[0])
            else:
                rng = random.Random(f"{seed}:{uid}:{slot}")  # stable, order-independent, per-unit
                harnesses.append(pool[rng.randrange(len(pool))])
        out[uid] = harnesses
    return out


# Policy registry: name -> callable(unit_ids, seed, existing, pools=...) -> {unit_id: [specs]}.
# Add a new entry here to make a different sampling scheme selectable via --policy.
POLICIES: Dict[str, Callable[..., Dict[str, List[str]]]] = {
    "uniform_slot": uniform_slot_policy,
    "rft_3step": uniform_slot_policy,
}


# --------------------------------------------------------------------------- (3) emitter


def expand(
    assignment: Dict[str, List[str]], units: List[dict], by_id: Dict[str, dict]
) -> Tuple[List[Tuple[str, str]], Dict[str, dict], Dict[str, str], List[dict]]:
    """assignment (keyed by UNIT id) x units -> (pairs, by_vid, sidecar, provenance).

    pairs:   [(virtual_id, harness_spec), ...]     for write_spec_datasets
    by_vid:  {virtual_id: {id, problem, answer}}   (problem/answer come from `by_id`)
    sidecar: {virtual_id: digest_text}             non-empty only for digest-bearing units
    prov:    one record per emitted (problem, digest, harness) triple
    Duplicate harnesses for a unit collapse (use --n for repeat rollouts, not duplicate rows).
    Units whose problem is absent from by_id, or whose unit id has no assignment, are skipped."""
    pairs: List[Tuple[str, str]] = []
    by_vid: Dict[str, dict] = {}
    sidecar: Dict[str, str] = {}
    prov: List[dict] = []
    for u in units:
        pid = str(u["problem_id"])
        vid = virtual_id(pid, u["digest_id"])
        if pid not in by_id or vid not in assignment:
            continue
        by_vid[vid] = {"id": vid, "problem": by_id[pid]["problem"], "answer": by_id[pid]["answer"]}
        if u.get("digest_text"):
            sidecar[vid] = u["digest_text"]
        uniq: List[str] = []
        for h in assignment[vid]:
            if h not in uniq:
                uniq.append(h)
        for h in uniq:
            pairs.append((vid, h))
            prov.append(
                {
                    "virtual_id": vid,
                    "problem_id": pid,
                    "harness": h,
                    "digest_id": u.get("content_digest_id") or u["digest_id"],
                    "digest_unit_id": u["digest_id"],
                    "source": u.get("source"),
                }
            )
    return pairs, by_vid, sidecar, prov


def write_spec_datasets(pairs: List[Tuple[str, str]], by_vid: Dict[str, dict], out_dir: Path) -> Dict[str, Path]:
    """Group (id, harness) pairs by harness and write one generate_meta dataset per spec.

    Each file is [{id, problem, answer}] — exactly generate_meta.load_dataset's schema — so a
    run is `generate_meta --spec <spec> --dataset_path <out_dir>/<spec>.json`. `id` may be a
    virtual id (window 2); the runner records it verbatim and real_id() recovers the problem."""
    per_spec: Dict[str, List[str]] = {}
    for vid, spec in pairs:
        per_spec.setdefault(spec, []).append(vid)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: Dict[str, Path] = {}
    for spec in sorted(per_spec):
        rows = [by_vid[vid] for vid in per_spec[spec]]
        out_file = out_dir / f"{spec}.json"
        write_text_atomic(
            out_file,
            json.dumps([{"id": r["id"], "problem": r["problem"], "answer": r["answer"]} for r in rows], indent=0),
        )
        written[spec] = out_file
    return written


def write_spec_sidecars(pairs: List[Tuple[str, str]], sidecar: Dict[str, str], out_dir: Path) -> Dict[str, Path]:
    """Write one exact-coverage start-context sidecar for each emitted harness dataset."""
    expected = {vid for vid, _ in pairs}
    actual = set(sidecar)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing or extra:
        raise SystemExit(
            "unified sidecar coverage differs from emitted datasets: "
            f"missing={len(missing)} {missing[:5]}, extra={len(extra)} {extra[:5]}"
        )
    per_spec: Dict[str, Dict[str, str]] = {}
    for vid, spec in pairs:
        per_spec.setdefault(spec, {})[vid] = sidecar[vid]
    written: Dict[str, Path] = {}
    for spec in sorted(per_spec):
        out_file = out_dir / f"{spec}.sidecar.json"
        write_text_atomic(
            out_file,
            json.dumps({vid: per_spec[spec][vid] for vid in sorted(per_spec[spec])}, indent=0),
        )
        written[spec] = out_file
    return written


# --------------------------------------------------------------------------- IO + CLI


def load_problem_set(dataset_path: Path) -> List[dict]:
    raw = json.loads(dataset_path.read_text())
    for r in raw:
        for k in ("id", "problem", "answer"):
            if k not in r:
                raise SystemExit(f"dataset rows need id/problem/answer; missing {k!r}")
    return raw


def load_jsonl(patterns: List[str]) -> List[dict]:
    paths: List[Path] = []
    for pat in patterns:
        paths += [Path(p) for p in sorted(glob.glob(pat))]
    if not paths:
        raise SystemExit(f"no files matched: {patterns}")
    recs: List[dict] = []
    for p in paths:
        with p.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    recs.append(json.loads(line))
    return recs


def load_restrict(path: Path, dataset: List[dict]) -> List[str]:
    """A restrict file is either a JSON list of problem ids (str/int) or of integer indices into
    the dataset (idx-file convention). Ints that are valid dataset positions are treated as
    indices; otherwise values are matched against string ids."""
    vals = json.loads(path.read_text())
    ids_in_ds = {str(r["id"]) for r in dataset}
    as_ids = {str(v) for v in vals}
    if all(isinstance(v, int) for v in vals) and not (as_ids & ids_in_ds):
        return [str(dataset[i]["id"]) for i in vals]
    unknown = as_ids - ids_in_ds
    if unknown:
        raise SystemExit(f"restrict_ids has {len(unknown)} ids not in the dataset, e.g. {sorted(unknown)[:5]}")
    return [str(v) for v in vals]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Assign per-(problem, digest) harnesses (policy) + emit "
        "per-spec generate_meta datasets (window 1: no digests; "
        "window 2: --digests)."
    )
    p.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="source dataset ({id, problem, answer}); the problem universe + answer key",
    )
    p.add_argument("--out_dir", type=Path, required=True, help="where per-spec <spec>.json go")
    p.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="harness assignment {unit_id: [specs]} (default <out_dir>/harness_manifest.json); "
        "reused if present (never re-randomized) — for resuming/appending within a window",
    )
    p.add_argument("--policy", choices=sorted(POLICIES), default="uniform_slot")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--digests",
        nargs="+",
        default=None,
        help="digest.py output JSONL(s) -> window-2 (problem, digest) units; omit for window-1 (problem, None) units",
    )
    p.add_argument(
        "--max_digests_per_problem",
        type=int,
        default=None,
        help="cap kept digests per problem (window 2; default: all)",
    )
    p.add_argument(
        "--restrict_ids",
        type=Path,
        default=None,
        help="JSON list of problem ids or dataset indices to include (default: all)",
    )
    p.add_argument("--l2_3step_pool", nargs="+", default=None, help="override the l2_3step pool")
    p.add_argument("--l2_4step_pool", nargs="+", default=None, help="override the l2_4step pool")
    p.add_argument("--l1_3step", type=str, default=None, help="override the l1_3step slot spec")
    p.add_argument("--l1_4step", type=str, default=None, help="override the l1_4step slot spec")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    dataset = load_problem_set(args.dataset)
    by_id = {str(r["id"]): r for r in dataset}
    all_ids = [str(r["id"]) for r in dataset]

    pools = pools_for_policy(args.policy)
    if args.l2_3step_pool:
        pools["l2_3step"] = list(args.l2_3step_pool)
    if args.l2_4step_pool and "l2_4step" in pools:
        pools["l2_4step"] = list(args.l2_4step_pool)
    if args.l1_3step:
        pools["l1_3step"] = [args.l1_3step]
    if args.l1_4step and "l1_4step" in pools:
        pools["l1_4step"] = [args.l1_4step]

    # (1) UNITS: window 1 = (problem, None); window 2 = (problem, digest) from digest.py output
    if args.digests:
        units = units_from_digests(load_jsonl(args.digests), max_per_problem=args.max_digests_per_problem)
        window = 2
    else:
        units = units_from_problems(all_ids)
        window = 1
    keep = None
    if args.restrict_ids:
        keep = set(load_restrict(args.restrict_ids, dataset))
        units = [u for u in units if str(u["problem_id"]) in keep]

    # (2) POLICY: assign harnesses PER UNIT (keyed by virtual id), merged onto any existing manifest
    unit_ids = [virtual_id(u["problem_id"], u["digest_id"]) for u in units]
    dataset_sha = _canon_hash([{k: r.get(k) for k in ("id", "problem", "answer")} for r in dataset])
    new_meta = build_meta(args.policy, args.seed, pools, window, unit_ids, dataset_sha)
    manifest_path = args.manifest or (args.out_dir / "harness_manifest.json")
    existing: Dict[str, List[str]] = {}
    if manifest_path.exists():
        loaded = json.loads(manifest_path.read_text())
        # Reuse only if assignment-affecting metadata matches EXACTLY; else fail closed.
        check_meta_compat(loaded.get("_meta", {}), new_meta)
        existing = {k: v for k, v in loaded.items() if k != "_meta"}
        print(f"[select] reusing {len(existing)} existing assignments from {manifest_path}")
    assignment = POLICIES[args.policy](unit_ids, args.seed, existing=existing, pools=pools)
    # Stamp the current unit-set hash/counts over the reused compat block (append-stable).
    new_meta["unit_set_hash"] = _canon_hash(sorted(assignment))
    new_meta["n_units"] = len(assignment)
    write_text_atomic(manifest_path, json.dumps({**assignment, "_meta": new_meta}, indent=2))

    # (3) EMITTER: expand to (id, harness) pairs, write per-spec datasets (+ sidecar if window 2)
    pairs, by_vid, sidecar, prov = expand(assignment, units, by_id)
    if not pairs:
        raise SystemExit(
            "no (problem, digest, harness) triples emitted: check that unit "
            "problem_ids overlap the dataset" + ("" if window == 1 else " and that digests carry non-empty text.")
        )
    written = write_spec_datasets(pairs, by_vid, args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_text_atomic(args.out_dir / "emission_manifest.json", json.dumps(prov, indent=2))
    sidecar_path = args.out_dir / "sidecar.json"
    if sidecar:
        write_text_atomic(sidecar_path, json.dumps(sidecar, indent=0))
        write_spec_sidecars(pairs, sidecar, args.out_dir)

    n_problems = len({real_id(v) for v, _ in pairs})
    print(
        f"[select] window={window} policy={args.policy} dataset={len(dataset)}; "
        f"{n_problems} problems, {len(by_vid)} (problem,digest) units, {len(pairs)} "
        f"(problem,digest,harness) triples; per-spec counts:"
    )
    for spec in sorted(written):
        n = sum(1 for _, s in pairs if s == spec)
        print(f"    {spec:16s} {n:5d}  -> {written[spec]}")
    if window == 2 and keep is not None:
        missing = sorted(keep - {real_id(v) for v in by_vid})
        if missing:
            print(f"[select] {len(missing)} requested problems had no digest and were skipped (e.g. {missing[:5]})")
    print(
        f"[select] manifest -> {manifest_path}"
        + (f" | sidecar -> {sidecar_path.resolve()}" if sidecar else " | (no sidecar: window 1)")
    )
    start = f"START_CONTEXT={args.out_dir.resolve()}/$spec.sidecar.json," if sidecar else ""
    print(
        f"[select] launch: for f in {args.out_dir}/*.json; do "
        f'case $(basename "$f") in *manifest.json|*sidecar.json) continue;; esac; '
        f'spec=$(basename "$f" .json); '
        f'sbatch --export=ALL,SPEC=$spec,DATASET=$(readlink -f "$f"),N=2,'
        f"{start}OUT_DIR=<out>/$spec <your launcher>; done"
    )


if __name__ == "__main__":
    main()
