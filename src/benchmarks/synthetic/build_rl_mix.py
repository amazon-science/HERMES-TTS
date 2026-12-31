"""Assemble the matched GRPO training parquets for the synthetic-data experiment.

Two subcommands, because the control has to be built FROM the treatment's selection:

    select    pick N items from the gated composite set; write the chosen ids + the seed list
    assemble  read that selection + a gated CONTROL set + the base parquet -> two parquets

    treatment = <base> + N synthetic COMPOSITE rows      (rephrased, solve-gated)
    control   = <base> + N single-problem rows           (rephrased, solve-gated, same seeds)

Both arms go through the same rewrite + solve gate, so prose is common and structure is the only
difference; `select` emits the seed list the control is generated from (`build_synthetic.py --verbatim-seeds`).
HONEST LIMITS: a composite is harder and longer than its parts, so structure covaries with difficulty;
and seeds are reused across composites, so the arms match on ROW COUNT, not on problem exposure.

Schema contracts:
  * `data_source` is copied VERBATIM and is not load-bearing for reward — `rl/reward.py` grades
    trajectories itself, so verl's `default_compute_score` router is never reached.
  * `reward_model.mean_reward` is read by NOTHING in the training path; set to the MINIMUM over the
    component seeds, because a k-part composite is only solvable if every part is.
  * No prompt-length filter, deliberately: the agent loop builds its own prompts, and filtering only
    the treatment would make the arms asymmetric.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

# Reuse the gate's pairing table rather than re-deriving it, so the halves of every paired family (C1,
# C2, C4) are selected together and keep the wrong/right contrast those families exist to create.
from rephrase import _PAIRED_HALVES, _TWIN, _index_key, _pair_index  # noqa: F401

COMPOSITE_PREFIXES = ("A_", "A4_", "B_", "B4_")


def is_composite(family: str) -> bool:
    return family.startswith(COMPOSITE_PREFIXES)


def select(items, n_total: int, composite_share: float, rng) -> list[dict]:
    """EXACTLY `n_total` items at the requested composite share, or raise.

    RAISES rather than returning fewer: the control always emits exactly N, and two parquets of different
    lengths mean a different `n_rows // gen_batch_size` and a different sampler permutation, which is
    exactly where the design needs the arms matched. Pairs are selected as UNITS, so a half never arrives
    alone.
    """
    comp = [i for i in items if is_composite(i["split"])]
    single = [i for i in items if not is_composite(i["split"])]

    def units(pool):
        """Group a pool into selectable units: a paired index is one unit of 2, everything else 1."""
        by_fam = defaultdict(dict)
        loose = []
        for it in pool:
            fam = it["split"]
            if fam in _TWIN:
                by_fam[fam][_pair_index(it["id"])] = it
            else:
                loose.append([it])
        out = list(loose)
        seen = set()
        for fam, by_idx in by_fam.items():
            twin = _TWIN[fam]
            if (twin, fam) in seen:
                continue
            seen.add((fam, twin))
            for idx, it in by_idx.items():
                partner = by_fam.get(twin, {}).get(idx)
                if partner is not None:
                    out.append([it, partner])
                # a half with no partner is dropped: shipping it would break the contrast
        return out

    def draw(pool, want, label):
        pool_units = units(pool)
        rng.shuffle(pool_units)
        # round-robin across families so the mix is not dominated by whichever family the gate
        # happened to favour
        by_fam = defaultdict(list)
        for u in pool_units:
            by_fam[u[0]["split"]].append(u)
        chosen, fams = [], sorted(by_fam)
        while len(chosen) < want and any(by_fam[f] for f in fams):
            for fam in fams:
                if len(chosen) >= want or not by_fam[fam]:
                    continue
                unit = by_fam[fam].pop()
                if len(chosen) + len(unit) > want:
                    continue  # a pair that would overshoot is skipped, never split
                chosen.extend(unit)
        if len(chosen) != want:
            raise SystemExit(
                f"REFUSING TO BUILD: asked for {want} {label} rows, could only select {len(chosen)}. "
                f"The pool holds {len(pool)} items in {len(pool_units)} selectable units. Lower --n or "
                "--composite-share, or gate more items -- do NOT ship mismatched arms."
            )
        return chosen

    want_comp = round(n_total * composite_share)
    return draw(comp, want_comp, "composite") + draw(single, n_total - want_comp, "single-problem")


def as_row(problem: str, gold: str, mean_reward: float, template: dict) -> dict:
    return {
        "prompt": [{"content": str(problem), "role": "user"}],
        "data_source": template["data_source"],
        "ability": template["ability"],
        "reward_model": {"ground_truth": str(gold), "mean_reward": float(mean_reward)},
    }


def _require_seeds(prov: dict, ids, seeds: dict, label: str) -> None:
    """Fail loudly on a seed-pool mismatch instead of degrading to mean_reward 0.0 then dividing by 0."""
    missing = sorted({s for i in ids for s in prov[i]["seed_ids"] if s not in seeds})
    if missing:
        raise SystemExit(
            f"REFUSING TO BUILD: {len(missing)} seed id(s) cited by the {label} set are absent from "
            f"--seeds. That means the wrong seed pool was passed. First: {missing[:5]}"
        )


def _mean_reward(prov_entry: dict, seeds: dict) -> float:
    vals = [float(seeds[s].get("upstream_mean_reward") or 0.0) for s in prov_entry["seed_ids"] if s in seeds]
    return min(vals) if vals else 0.0


def cmd_select(args) -> int:
    rng = random.Random(args.rng_seed)
    items = json.loads(Path(args.gated).read_text(encoding="utf-8"))
    prov = json.loads(Path(args.manifest).read_text(encoding="utf-8"))["items"]
    chosen = select(items, args.n, args.composite_share, rng)

    counts = Counter(i["split"] for i in chosen)
    n_comp = sum(v for k, v in counts.items() if is_composite(k))
    print(f"selected {len(chosen)} of {len(items)} gated items; composites {n_comp} ({n_comp / len(chosen):.1%})")
    for fam in sorted(counts):
        print(f"    {fam:24s} {counts[fam]}")
    for fam, twin in _PAIRED_HALVES:
        a = {_pair_index(i["id"]) for i in chosen if i["split"] == fam}
        b = {_pair_index(i["id"]) for i in chosen if i["split"] == twin}
        assert a == b, f"{fam}/{twin} halves unpaired: {a ^ b}"

    ids = [i["id"] for i in chosen]
    seed_ids = sorted({s for i in ids for s in prov[i]["seed_ids"]})
    print(f"\nthose items reference {len(seed_ids)} distinct seeds")
    if len(seed_ids) < args.n:
        print(
            f"  NOTE: fewer distinct seeds ({len(seed_ids)}) than rows ({args.n}); the control will "
            "cycle them so the row COUNT still matches."
        )

    out = {
        "kind": "grpo_mix_selection",
        "gated": str(args.gated),
        "rng_seed": args.rng_seed,
        "n": args.n,
        "composite_share_requested": args.composite_share,
        "composite_share_actual": n_comp / len(chosen),
        "family_counts": dict(counts),
        "item_ids": ids,
        "seed_ids": seed_ids,
    }
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    Path(args.out_seeds).write_text(json.dumps(seed_ids, indent=1) + "\n", encoding="utf-8")
    print(f"  -> {args.out}\n  -> {args.out_seeds}")
    return 0


def cmd_assemble(args) -> int:
    rng = random.Random(args.rng_seed)
    sel = json.loads(Path(args.selection).read_text(encoding="utf-8"))
    t_items = {i["id"]: i for i in json.loads(Path(args.gated).read_text(encoding="utf-8"))}
    t_prov = json.loads(Path(args.manifest).read_text(encoding="utf-8"))["items"]
    c_items = json.loads(Path(args.control_gated).read_text(encoding="utf-8"))
    c_prov = json.loads(Path(args.control_manifest).read_text(encoding="utf-8"))["items"]
    seeds = {r["id"]: r for r in json.loads(Path(args.seeds).read_text(encoding="utf-8"))}
    base = pd.read_parquet(args.base)
    template = {"data_source": base["data_source"].iloc[0], "ability": base["ability"].iloc[0]}
    print(f"base {len(base)} rows; data_source={template['data_source']!r}")

    missing = [i for i in sel["item_ids"] if i not in t_items]
    if missing:
        raise SystemExit(f"REFUSING TO BUILD: {len(missing)} selected ids absent from --gated: {missing[:5]}")
    _require_seeds(t_prov, sel["item_ids"], seeds, "treatment")

    n = len(sel["item_ids"])
    treat = [
        as_row(t_items[i]["problem"], t_items[i]["answer"], _mean_reward(t_prov[i], seeds), template)
        for i in sel["item_ids"]
    ]

    # Control: the gated single-problem items, restricted to the seeds the treatment used, cycled to
    # exactly n rows so the two arms have identical length.
    wanted = set(sel["seed_ids"])
    pool = [it for it in c_items if set(c_prov[it["id"]]["seed_ids"]) & wanted]
    print(
        f"control pool: {len(pool)} of {len(c_items)} gated single-problem items match the "
        f"treatment's {len(wanted)} seeds"
    )
    if not pool:
        raise SystemExit("REFUSING TO BUILD: no gated control item uses any treatment seed.")
    _require_seeds(c_prov, [i["id"] for i in pool], seeds, "control")
    rng.shuffle(pool)
    picked = [pool[i % len(pool)] for i in range(n)]
    recycled = max(0, n - len(pool))
    ctrl = [as_row(it["problem"], it["answer"], _mean_reward(c_prov[it["id"]], seeds), template) for it in picked]
    if recycled:
        print(f"  {recycled} control row(s) are repeats -- the pool is smaller than n")

    out_dir = Path(args.out_dir)
    written = {}
    for name, rows in (("treat", treat), ("ctrl", ctrl)):
        add = pd.DataFrame(rows)
        if list(add.columns) != list(base.columns):
            raise SystemExit(f"column mismatch: {list(add.columns)} vs {list(base.columns)}")
        merged = pd.concat([base, add], ignore_index=True)
        path = out_dir / f"{args.tag}_{name}.parquet"
        merged.to_parquet(path, index=False)
        written[name] = {
            "path": str(path),
            "rows": len(merged),
            "added": len(add),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        print(f"  -> {path}  {len(merged)} rows (+{len(add)})  sha {written[name]['sha256'][:16]}")
    if written["treat"]["rows"] != written["ctrl"]["rows"]:
        raise SystemExit("REFUSING TO BUILD: the two arms have different row counts.")

    manifest = {
        "kind": "grpo_synthetic_mix_pair",
        "base": {"path": str(args.base), "rows": len(base)},
        "selection": str(args.selection),
        "treatment_gated": str(args.gated),
        "control_gated": str(args.control_gated),
        "rng_seed": args.rng_seed,
        "n_added_each": n,
        "composite_share_actual": sel["composite_share_actual"],
        "family_counts": sel["family_counts"],
        "treatment_item_ids": sel["item_ids"],
        "control_item_ids": [it["id"] for it in picked],
        "control_rows_recycled": recycled,
        "distinct_seeds_referenced": len(wanted),
        "notes": {
            "prose": "both arms are Sonnet-rephrased and solve-gated; prose is common, structure differs",
            "mean_reward": "min(upstream_mean_reward) over component seeds; DERIVED, read by nothing",
            "data_source": "copied from the base parquet; rl/reward.py grades directly, verl's router is never reached",
            "limits": "a composite is longer and harder than its parts, so structure covaries with "
            "difficulty and length; and seed reuse means the treatment delivers more "
            "distinct problems per row than the control",
        },
        "outputs": written,
    }
    mpath = out_dir / f"{args.tag}.manifest.json"
    mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"  -> {mpath}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("select", help="pick the treatment rows and emit the seed list")
    s.add_argument("--gated", required=True)
    s.add_argument("--manifest", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--out-seeds", required=True, help="JSON seed-id list for generate.py --verbatim-seeds")
    s.add_argument("--n", type=int, default=500)
    s.add_argument("--composite-share", type=float, default=0.60)
    s.add_argument("--rng-seed", type=int, default=20260812)
    s.set_defaults(func=cmd_select)

    a = sub.add_parser("assemble", help="write both parquets from the selection + the gated control")
    a.add_argument("--selection", required=True)
    a.add_argument("--gated", required=True)
    a.add_argument("--manifest", required=True)
    a.add_argument("--control-gated", required=True)
    a.add_argument("--control-manifest", required=True)
    a.add_argument("--seeds", required=True)
    a.add_argument("--base", required=True)
    a.add_argument("--out-dir", required=True)
    a.add_argument("--tag", default="sstrain_v1")
    a.add_argument("--rng-seed", type=int, default=20260812)
    a.set_defaults(func=cmd_assemble)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
