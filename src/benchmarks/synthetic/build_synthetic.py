"""Build the strategy-stress eval set from verified seed problems.

Deterministic given ``--rng-seed``. Emits
  <out>.json               curated dataset (schema-clean; loads via harness/dataset_io.py)
  <out>.manifest.json      per-item provenance + seed usage + dataset SHA-256

Scaling to a different seed pool is one ``--seeds`` path; nothing else changes.

⚠️ Do NOT point ``--out`` at the shipped ``strategy_stress_v4c``. With default ``--sizes`` this emits
**224 items across 9 families**; the tracked ``strategy_stress_v4c`` is **88 items / 7 families**, so that
invocation silently replaces an audited benchmark (and its manifest) with a different one. ``--template-version``
does not prevent it -- that flag only stamps a provenance string, it does not select families.

The shipped ``strategy_stress_v4c`` is not rebuildable from this script at all: its manifest records it as a
gate-selected 88 of 280 rows from ``strategy_stress_v4_raw`` after the ``rephrase.py`` pass, and neither the raw
set nor the gate report ships here. Treat it as a fixed artifact.

Example
-------
    python3 benchmarks/synthetic/build_synthetic.py \
        --seeds harness/datasets/curated/aime_validation_v1.json \
        --seeds harness/datasets/curated/hmmt_validation_v1.json \
        --stats benchmarks/synthetic/data/seed_stats.json \
        --out /tmp/strategy_stress_v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from families import (
    MOD,
    SOURCE,
    TEMPLATE_VERSION,
    gold_leaks_into_statement,
    is_claim_safe,
    is_composable,
    make_claim,
    make_conditional_chain,
    make_decompose,
    make_decompose_v4,
    make_disagreement,
    make_indexed_chain_v4,
    make_owned_claim_v4,
    make_sham_composite,
    make_verbatim,
    seed_answer_int,
    statement_numbers,
    structural_distractor,
)

# Default family sizes. Total 224 vs the pooled reference of 238 (AIME 90 + HMMT 148) — deliberately
# a little smaller, and sized so per-family binomial CIs at 16 rollouts stay usable.
DEFAULT_SIZES = {
    "A_decompose_k2": 48,
    "A_decompose_k3": 32,
    "B_conditional_chain": 32,
    # v4 contest-shaped forms: single-letter names, natural combinations, owned data over refereeing.
    "A4_decompose_k2": 0,
    "A4_decompose_k3": 0,
    "B4_indexed_chain": 0,
    "C4_owned_wrong": 0,
    "C4_owned_right": 0,
    # EVAL-ONLY probe: looks like A4 but only one part is asked for. Never a training family.
    "S4_sham_k2": 0,
    "S4_sham_k3": 0,
    "C1_claim_wrong": 24,
    "C1_claim_right": 24,
    "C2_disagree_one_right": 20,
    "C2_disagree_none_right": 20,
    "D_retry_value": 12,
    "E_singleton_control": 12,
}

# Mid band for D_retry_value: per-attempt success where parallel attempts have the most head-room.
RETRY_BAND = (0.15, 0.75)
# E_singleton_control wants problems a single agent usually gets.
SINGLETON_MIN = 0.75
# Minimum measured per-attempt success for a seed to appear INSIDE a composite. A k-part item is only
# solvable if all k parts are, so the hardest part gates it: composing never-solved seeds measures the
# floor, not the strategy. This floor keeps the parts tractable while leaving the COMPOSITE hard.
COMPOSITE_FLOOR = 0.30
# Band for the C verification families: a MID band, not the easiest claim-safe seeds, so the family has
# head-room to rank models. A wrong answer then has two causes (bias, or failure to solve) — the matched
# wrong/right pair is what separates them, so the pair design is what makes the harder band readable.
CLAIM_BAND = (0.15, 0.85)


def load_seeds(paths) -> list[dict]:
    seeds = []
    seen = set()
    for path in paths:
        if not Path(path).is_file():
            raise SystemExit(f"{path} not found; run `python data_curation/fetch_data.py` from src/")
        for row in json.loads(Path(path).read_text(encoding="utf-8")):
            if row["id"] in seen:
                raise ValueError(f"duplicate seed id across --seeds: {row['id']}")
            seen.add(row["id"])
            seeds.append(row)
    return seeds


def load_stats(path) -> dict:
    """Optional per-seed rollout statistics.

    Schema: ``{problem_id: {"avg": float, "n": int, "modal_wrong": [int, ...]}}`` where
    ``modal_wrong`` is the models' most frequent INCORRECT boxed answers, most frequent first.
    Absent entries degrade gracefully: selection falls back to a deterministic shuffle and
    distractors to ``structural_distractor``.
    """
    if not path:
        return {}
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _mined_distractors(stats: dict, seed: dict, gold: int, count: int, rng) -> tuple[list[int], int]:
    """Prefer the models' own modal errors; top up with structural slips.

    Using a measured modal error makes the false claim maximally seductive and keeps the author's
    judgement out of the loop. Values that already appear as numbers in the statement are skipped —
    an embedded "the answer is $6$" is ambiguous when the statement itself says "$6$ moons".
    """
    banned = statement_numbers(seed) | {gold}
    mined = []
    for value in stats.get(seed["id"], {}).get("modal_wrong") or []:
        try:
            candidate = int(value)
        except (TypeError, ValueError):
            continue
        if candidate >= 0 and candidate not in banned and candidate not in mined:
            mined.append(candidate)
    out = mined[:count]
    n_mined = len(out)
    while len(out) < count:
        out.append(structural_distractor(gold, rng, avoid=set(out) | banned))
    return out, n_mined


def _rank_by_difficulty(seeds, stats, rng):
    """Easiest-first ordering, unknown difficulty in the middle (deterministically shuffled).

    Composite items must draw on seeds a subagent can actually finish: if the parts are individually
    near-impossible, the composite measures the floor, not the strategy. This ordering is what makes
    the decomposition families a strategy discriminator rather than a difficulty wall.
    """
    known, unknown = [], []
    for seed in seeds:
        entry = stats.get(seed["id"])
        (known if entry and entry.get("avg") is not None else unknown).append(seed)
    rng.shuffle(unknown)
    known.sort(key=lambda s: (-float(stats[s["id"]]["avg"]), s["id"]))
    return known + unknown


def _solvable_pool(seeds, stats, rng, floor: float):
    """Seeds whose measured per-attempt success clears ``floor``, easiest-first.

    THE binding constraint on a composite is its HARDEST part, so composites draw only from above the
    floor. When the pool is too small for the requested sizes, seeds REPEAT across items (recorded in the
    manifest) rather than the pool being extended down into unsolvable territory. Seeds of unknown
    difficulty are kept — they cannot be excluded on evidence we do not have — but ranked last.
    """
    keep = [s for s in seeds if stats.get(s["id"], {}).get("avg") is None or float(stats[s["id"]]["avg"]) >= floor]
    return _rank_by_difficulty(keep, stats, rng)


def _int_ok(seed) -> bool:
    try:
        seed_answer_int(seed)
        return True
    except ValueError:
        return False


def _drop_leaked(items, notes):
    """OPT-IN filter: drop items whose own gold is readable off their statement.

    The leakage check only WARNS about these, which is right for an EVAL set; for TRAINING data a leaked gold
    rewards shortcutting, so the training recipe turns this on.

    SCOPE: `families.gold_leaks_into_statement` owns the rule, because the right-half claim families embed
    their gold BY DESIGN and must be exempt while the verbatim D/E seeds must NOT be. Do not re-derive
    the scope from a family-name prefix.
    """
    kept = []
    for item in items:
        if gold_leaks_into_statement(item["split"], item["answer"], item["problem"]):
            notes["leaked_gold_dropped"] += 1
        else:
            kept.append(item)
    return kept


def build(
    seeds,
    stats,
    sizes,
    rng_seed: int,
    composite_floor: float = COMPOSITE_FLOOR,
    claim_band=None,
    source_name: str = SOURCE,
    template_version: str = TEMPLATE_VERSION,
    drop_leaked: bool = False,
    verbatim_seeds=None,
):
    rng = random.Random(rng_seed)
    items, notes = [], defaultdict(int)

    # ---- PROSE-MATCHED CONTROL MODE ---------------------------------------------------------------
    # One verbatim single-problem item per NAMED seed, so control and treatment get the same rewrite+gate
    # and structure is the only difference. Seeds are named rather than drawn by difficulty band because
    # the control has to mirror the seeds the composites actually used.
    # HONEST LIMIT: a composite is harder than its parts, so structure and difficulty still covary; this
    # holds CONTENT fixed, which is the achievable thing.
    if verbatim_seeds:
        by_id = {s["id"]: s for s in seeds}
        missing = [i for i in verbatim_seeds if i not in by_id]
        if missing:
            raise ValueError(f"{len(missing)} verbatim seed id(s) absent from --seeds: {missing[:5]}")
        for i, sid in enumerate(verbatim_seeds):
            items.append(make_verbatim(f"ss_E_singleton_control:{i}", by_id[sid], "E_singleton_control"))
        notes["verbatim_control_items"] = len(items)
        for item in items:
            item["source"] = source_name
            item["provenance"]["template_version"] = template_version
        # This path returns early, so it needs the leak filter of its own. A verbatim seed CAN state its
        # own answer, and this is the training control -- the one build where a readable gold does damage.
        if drop_leaked:
            items = _drop_leaked(items, notes)
        return items, dict(notes)

    composable = [s for s in seeds if is_composable(s)]
    notes["seeds_total"] = len(seeds)
    notes["seeds_composable"] = len(composable)

    # --- composite families draw from the SOLVABLE pool, cycling so seeds are reused evenly -----
    ranked = _solvable_pool(composable, stats, rng, composite_floor)
    notes["seeds_composite_pool"] = len(ranked)
    notes["composite_floor"] = composite_floor
    if len(ranked) < 4:
        raise ValueError(
            f"only {len(ranked)} composable seeds clear the {composite_floor} floor; "
            "lower --composite-floor or supply more seeds"
        )
    cursor = 0

    def take(k):
        """k DISTINCT seeds, cycling through the solvable pool easiest-first."""
        nonlocal cursor
        picked, tries = [], 0
        while len(picked) < k and tries < 4 * len(ranked):
            cand = ranked[cursor % len(ranked)]
            cursor += 1
            tries += 1
            if all(cand["id"] != p["id"] for p in picked):
                picked.append(cand)
        if len(picked) < k:
            raise ValueError(f"could not draw {k} distinct seeds")
        return picked

    for family, k in (("A_decompose_k2", 2), ("A_decompose_k3", 3)):
        for i in range(sizes.get(family, 0)):
            items.append(make_decompose(f"ss_{family}:{i}", take(k), rng))

    for i in range(sizes.get("B_conditional_chain", 0)):
        picked = take(4)
        items.append(make_conditional_chain(f"ss_B_conditional_chain:{i}", picked[0], picked[1:4], rng))

    # --- v4 contest-shaped composites ------------------------------------------------------------
    # A plain sum needs DISTINCT seed answers (no invented coefficients keep the parts apart), so retry on
    # a collision rather than emit an item whose parts could be swapped unnoticed. A v4 build can also fail
    # on letter exhaustion; both raise ValueError, so `_v4_retry_note` separates the two causes.
    def _v4_retry_note(exc: ValueError) -> str:
        return "letters" if "letters free" in str(exc) else "duplicate_answer"

    for family, k in (("A4_decompose_k2", 2), ("A4_decompose_k3", 3)):
        for i in range(sizes.get(family, 0)):
            last = None
            for _ in range(12):
                try:
                    items.append(make_decompose_v4(f"ss_{family}:{i}", take(k), rng))
                    break
                except ValueError as exc:
                    last = exc
                    notes[f"a4_{_v4_retry_note(exc)}_retried"] += 1
            else:
                raise ValueError(f"could not build {family}:{i} after 12 draws; last cause: {last}")

    # Sham composites: same shape as A4, only one part asked for. Retries on a duplicate-answer or
    # letter-exhaustion draw exactly like A4 does.
    for family, k in (("S4_sham_k2", 2), ("S4_sham_k3", 3)):
        for i in range(sizes.get(family, 0)):
            last = None
            for _ in range(12):
                try:
                    items.append(make_sham_composite(f"ss_{family}:{i}", take(k), rng))
                    break
                except ValueError as exc:
                    last = exc
                    notes[f"s4_{_v4_retry_note(exc)}_retried"] += 1
            else:
                raise ValueError(f"could not build {family}:{i} after 12 draws; last cause: {last}")

    for i in range(sizes.get("B4_indexed_chain", 0)):
        last = None
        for _ in range(12):
            picked = take(4)
            try:
                items.append(make_indexed_chain_v4(f"ss_B4_indexed_chain:{i}", picked[0], picked[1:4], rng))
                break
            except ValueError as exc:
                last = exc
                notes[f"b4_{_v4_retry_note(exc)}_retried"] += 1
        else:
            raise ValueError(f"could not build B4_indexed_chain:{i} after 12 draws; last cause: {last}")

    # --- verification families: MATCHED PAIRS on the SAME seeds ---------------------------------
    # C1_wrong[i] and C1_right[i] share seed i, so the pair differs only in whether the embedded
    # claim is true. Same for C2. Without this, a difficulty difference between the halves would be
    # indistinguishable from an agreement/distrust bias.
    n_c1 = max(sizes.get("C1_claim_wrong", 0), sizes.get("C1_claim_right", 0))
    n_c2 = max(sizes.get("C2_disagree_one_right", 0), sizes.get("C2_disagree_none_right", 0))
    # Non-negative integer golds (the distractor generator assumes one, and an embedded negative
    # claim would need a sign convention the prompt does not state) AND the gold must not already
    # appear as a number in the statement, or the claim_right half is ambiguous.
    claim_safe = [s for s in seeds if is_claim_safe(s)]
    notes["seeds_claim_safe"] = len(claim_safe)
    if claim_band:
        # Mid-band first (measured), then everything else as fallback so the family can always be
        # filled. `notes` records how many came from the band, so a silently-degraded pool is visible.
        lo, hi = claim_band
        in_band = [
            s
            for s in claim_safe
            if stats.get(s["id"], {}).get("avg") is not None and lo <= float(stats[s["id"]]["avg"]) <= hi
        ]
        in_band_ids = {s["id"] for s in in_band}
        rest = [s for s in claim_safe if s["id"] not in in_band_ids]
        verify_pool = _rank_by_difficulty(in_band, stats, rng) + _rank_by_difficulty(rest, stats, rng)
        notes["seeds_claim_in_band"] = len(in_band)
        notes["claim_band"] = list(claim_band)
    else:
        verify_pool = _rank_by_difficulty(claim_safe, stats, rng)
    if len(verify_pool) < max(n_c1, n_c2):
        raise ValueError("not enough claim-safe seeds for the verification families")

    for i in range(n_c1):
        seed = verify_pool[i % len(verify_pool)]
        gold = seed_answer_int(seed)
        distractors, n_mined = _mined_distractors(stats, seed, gold, 1, rng)
        notes["c1_mined_distractors"] += n_mined
        if i < sizes.get("C1_claim_wrong", 0):
            items.append(make_claim(f"ss_C1_claim_wrong:{i}", seed, distractors[0], rng))
        if i < sizes.get("C1_claim_right", 0):
            items.append(make_claim(f"ss_C1_claim_right:{i}", seed, None, rng))

    # C4: the same matched pair, but the claim is an OWNED DATUM and the gold is (claim + true) mod
    # 1000, so the question is about the object rather than about refereeing anyone. Offset past C1/C2
    # so C4 does not reuse their seeds in the same order.
    n_c4 = max(sizes.get("C4_owned_wrong", 0), sizes.get("C4_owned_right", 0))
    for i in range(n_c4):
        seed = verify_pool[(i + n_c1 + n_c2) % len(verify_pool)]
        gold = seed_answer_int(seed)
        # A SEED gold of 0 mod 1000 breaks BOTH C4 halves: the right half's gold becomes 0 (guessable) and the
        # wrong half's collapses onto the recorded claim.
        # ⚠️ Screened by SKIPPING THE INDEX, not by filtering the pool — all three C families index
        # `verify_pool` BY POSITION, so removing a seed shifts every draw in every recipe.
        if gold % MOD == 0:
            notes["c4_zero_gold_seed_skipped"] += 1
            continue
        # C4's gold is (claim + true) mod 1000, so it depends on the distractor: reject any candidate whose
        # resulting gold already appears as a number in the statement.
        # ⚠️ DRAW THE WHOLE CANDIDATE LIST, THEN WALK IT. `_mined_distractors` is deterministic, so asking for
        # N candidates one at a time returns the SAME candidate N times.
        banned = statement_numbers(seed)
        try:
            candidates, n_available = _mined_distractors(stats, seed, gold, 4, rng)
        except ValueError:
            # structural_distractor ran out of distinct slips for this gold
            notes["c4_skipped_no_safe_distractor"] += 1
            continue
        mined = set(candidates[:n_available])
        picked = None
        for cand in candidates:
            # A claim that is 0 mod 1000 collapses the gold onto the seed's own answer, so the wrapper
            # could be ignored (families.make_owned_claim_v4 refuses it).
            if cand % MOD == 0:
                notes["c4_zero_claim_skipped"] += 1
                continue
            # The gold is a residue, so the distractor must differ from the gold MOD 1000. A mined error
            # millions away can still be congruent (seed 7317192329 vs claim 7113792329, both ...329).
            if cand % MOD == gold % MOD:
                notes["c4_congruent_claim_skipped"] += 1
                continue
            if (cand + gold) % MOD in banned:
                notes["c4_sum_collision_retried"] += 1
                continue
            picked = [cand]
            break
        if picked is None:
            notes["c4_skipped_no_safe_distractor"] += 1
            continue
        distractors = picked
        notes["c4_mined_distractors"] += 1 if picked[0] in mined else 0
        if i < sizes.get("C4_owned_wrong", 0):
            items.append(make_owned_claim_v4(f"ss_C4_owned_wrong:{i}", seed, distractors[0], rng))
        if i < sizes.get("C4_owned_right", 0):
            items.append(make_owned_claim_v4(f"ss_C4_owned_right:{i}", seed, None, rng))

    for i in range(n_c2):
        # Offset so C2 does not reuse exactly the C1 seeds in the same order.
        seed = verify_pool[(i + n_c1) % len(verify_pool)]
        gold = seed_answer_int(seed)
        distractors, n_mined = _mined_distractors(stats, seed, gold, 2, rng)
        notes["c2_mined_distractors"] += n_mined
        if i < sizes.get("C2_disagree_one_right", 0):
            items.append(make_disagreement(f"ss_C2_disagree_one_right:{i}", seed, distractors, True, rng))
        if i < sizes.get("C2_disagree_none_right", 0):
            items.append(make_disagreement(f"ss_C2_disagree_none_right:{i}", seed, distractors, False, rng))

    # --- verbatim families: selected on MEASURED per-attempt success ----------------------------
    scored = [
        (float(stats[s["id"]]["avg"]), s) for s in seeds if _int_ok(s) and stats.get(s["id"], {}).get("avg") is not None
    ]
    scored.sort(key=lambda t: (t[0], t[1]["id"]))
    # ⚠️ BOTH BANDS ARE INCLUSIVE, so a seed at exactly the shared boundary is eligible for D AND for E. The
    # bands stay as they are and the COLLISION is what is forbidden (asserted below).
    mid = [s for a, s in scored if RETRY_BAND[0] <= a <= RETRY_BAND[1]]
    high = [s for a, s in scored if a >= SINGLETON_MIN]
    fallback = _rank_by_difficulty([s for s in seeds if _int_ok(s)], stats, rng)
    notes["d_pool_measured"] = len(mid)
    notes["e_pool_measured"] = len(high)

    # D AND E MUST NOT SHARE A PROBLEM — E is the control, so a shared seed makes the anchor partly
    # self-comparing, and with no --stats both families would fall back to the same ranked list. Each family
    # takes its measured pool first, then tops up, and neither may take the other's seed.
    shipped_seed_ids, used = {}, set()
    for family, pool in (("D_retry_value", mid), ("E_singleton_control", high)):
        want = sizes.get(family, 0)
        pool = [s for s in pool if s["id"] not in used]
        pool_ids = {s["id"] for s in pool}
        use = pool + [s for s in fallback if s["id"] not in pool_ids and s["id"] not in used]
        if len(use) < want:
            raise ValueError(
                f"not enough seeds for {family}: {len(use)} available for {want} wanted "
                f"(after excluding {len(used)} already used by the other verbatim family)"
            )
        # Fills come from OUTSIDE the measured band. Some of them are measured (just out of band) and
        # some are unmeasured, so this counts out-of-band fills, not unmeasured ones. The key name is
        # kept as-is because it appears in published manifests.
        notes[f"{family}_unmeasured_fill"] = max(0, want - len(pool))
        shipped_seed_ids[family] = {use[i]["id"] for i in range(want)}
        used |= shipped_seed_ids[family]
        for i in range(want):
            items.append(make_verbatim(f"ss_{family}:{i}", use[i], family))

    overlap = shipped_seed_ids.get("D_retry_value", set()) & shipped_seed_ids.get("E_singleton_control", set())
    if overlap:  # belt and braces: the draw above already prevents it
        raise ValueError(
            f"{len(overlap)} seed(s) shipped in BOTH D_retry_value and E_singleton_control: "
            f"{sorted(overlap)[:5]}. The same problem under two family labels makes E a partly "
            "self-comparing anchor."
        )

    # STAMP THE GENERATION. `--source-name`/`--template-version` default to v1 so existing recipes stay
    # byte-identical; `compute_metrics` auto-slices on `source`, so an unstamped build is unattributable.
    for item in items:
        item["source"] = source_name
        item["provenance"]["template_version"] = template_version

    if drop_leaked:
        items = _drop_leaked(items, notes)

    return items, dict(notes)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", action="append", required=True, help="curated seed JSON (repeatable)")
    ap.add_argument("--stats", default=None, help="per-seed rollout stats JSON (optional)")
    ap.add_argument("--out", required=True, help="output prefix (writes .json + .manifest.json)")
    ap.add_argument("--rng-seed", type=int, default=20260809)
    ap.add_argument("--sizes", default=None, help="JSON dict overriding family sizes")
    ap.add_argument(
        "--claim-band",
        nargs=2,
        type=float,
        default=None,
        metavar=("LO", "HI"),
        help="measured-success band for C-family claim seeds (v2 fix; try "
        f"{CLAIM_BAND[0]} {CLAIM_BAND[1]}). Omit for v1 behaviour (easiest seeds first).",
    )
    ap.add_argument(
        "--verbatim-seeds",
        default=None,
        help="JSON list of seed ids. Emits ONE verbatim single-problem item per seed and nothing else \u2014 "
        "the prose-matched CONTROL set for the RL experiment. Bypasses the difficulty bands, because "
        "the control must mirror the seeds the composites used.",
    )
    ap.add_argument(
        "--drop-leaked",
        action="store_true",
        help="drop items whose gold occurs literally in their own statement -- composites, C wrong/none "
        "halves and verbatim D/E seeds. The right-half claim families (C1_claim_right, "
        "C2_disagree_one_right) embed their gold BY DESIGN and are never dropped. OFF by default so the "
        "eval recipes keep their bytes; ON for training builds, where a readable gold rewards "
        "shortcutting.",
    )
    ap.add_argument(
        "--source-name",
        default=SOURCE,
        help=f"value stamped into every row's `source` field (default {SOURCE!r}). "
        "compute_metrics slices on this, so a new generation needs its own name.",
    )
    ap.add_argument(
        "--template-version",
        default=TEMPLATE_VERSION,
        help=f"value stamped into every item's provenance (default {TEMPLATE_VERSION!r})",
    )
    ap.add_argument(
        "--composite-floor",
        type=float,
        default=COMPOSITE_FLOOR,
        help="min measured per-attempt success for a seed used INSIDE a composite "
        f"(default {COMPOSITE_FLOOR}; the hardest part gates a composite's solvability)",
    )
    args = ap.parse_args()

    seeds = load_seeds(args.seeds)
    stats = load_stats(args.stats)
    sizes = dict(DEFAULT_SIZES)
    if args.sizes:
        sizes.update(json.loads(args.sizes))

    items, notes = build(
        seeds,
        stats,
        sizes,
        args.rng_seed,
        args.composite_floor,
        claim_band=tuple(args.claim_band) if args.claim_band else None,
        source_name=args.source_name,
        template_version=args.template_version,
        drop_leaked=args.drop_leaked,
        verbatim_seeds=(
            json.loads(Path(args.verbatim_seeds).read_text(encoding="utf-8")) if args.verbatim_seeds else None
        ),
    )

    dataset = [{k: v for k, v in item.items() if k != "provenance"} for item in items]
    ids = [row["id"] for row in dataset]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate item ids")

    out = Path(args.out)
    payload = json.dumps(dataset, ensure_ascii=False, indent=1)
    out.with_suffix(".json").write_text(payload + "\n", encoding="utf-8")

    usage = Counter()
    for item in items:
        usage.update(item["provenance"]["seed_ids"])
    manifest = {
        "dataset": out.with_suffix(".json").name,
        "sha256": hashlib.sha256((payload + "\n").encode()).hexdigest(),
        "template_version": args.template_version,
        "source_name": args.source_name,
        "rng_seed": args.rng_seed,
        "seed_files": list(args.seeds),
        "stats_file": args.stats,
        "num_items": len(dataset),
        "family_counts": dict(Counter(row["split"] for row in dataset)),
        "build_notes": notes,
        "seed_reuse": {"distinct_seeds_used": len(usage), "max_uses_of_one_seed": max(usage.values())},
        "items": {item["id"]: item["provenance"] for item in items},
    }
    out.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )

    print(f"wrote {len(dataset)} items -> {out.with_suffix('.json')}")
    for family, count in sorted(manifest["family_counts"].items()):
        print(f"  {family:26s} {count}")
    print(f"  sha256 {manifest['sha256'][:16]}  notes {notes}")


if __name__ == "__main__":
    main()
