"""Executed-strategy distribution per level and per teacher, and the diversity headline.

Answers: do the pooled AIME+HMMT eval problems, run through the L1/L2 3-step harnesses, elicit ANY
variety in executed solve strategy?

Reporting rules; each guards against a wrong conclusion:

  * The coarse partition is the quotable one. Against a human anchor, the
    same_solve-vs-different_methods boundary scored kappa 0.25-0.47 while search-vs-verify reached
    0.944; merging that one boundary lifts exact-set agreement from 58.3% to 77.8%. The fine split is
    printed as descriptive only.
  * `nent` normalizes entropy by log(reachable), not log(observed): a denominator that moves with the
    numerator scores 2 distinct answers identically to 8 and a single parse failure as perfect
    consensus. The per-cell table passes the cell's observed set count (at least 2) as `reachable`.
  * Step-2 shares are reported conditioned on whether the step-1 subagents disagreed. Unconditioned,
    a high verify share reads as pathology when it is the correct response to real conflict.
  * Diversity is pooled across teachers and arms (16 rollouts per problem) and reported both strictly
    (distinct label sets) and permissively (union size).
  * A noise-only null: if every rollout of a problem shared one true strategy and the judge merely
    flipped labels at its per-label error rate, how many problems would still show 2+ sets? Observed
    diversity inside that null is not evidence of real diversity.
"""

import argparse
import collections
import glob
import json
import math
import random

FINE = ["split_subproblems", "same_solve", "different_methods", "one_fresh_attempt", "verify"]
COARSE = ["split_subproblems", "whole_problem_solve", "one_fresh_attempt", "verify"]


def coarsen(labels):
    s = set(labels)
    if {"same_solve", "different_methods"} & s:
        s = (s - {"same_solve", "different_methods"}) | {"whole_problem_solve"}
    return s


def nent(counter, reachable):
    """Shannon entropy normalized by log(REACHABLE), not log(observed)."""
    n = sum(counter.values())
    if not n or reachable < 2:
        return None
    h = -sum((c / n) * math.log(c / n) for c in counter.values() if c)
    return h / math.log(reachable)


def key_of(row):
    return (row["teacher"], row["harness"], row["dataset"], row["problem_id"], row["rollout_id"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judged", action="append", required=True, help="judge output JSONL; repeat for more files")
    ap.add_argument("--conflict", default=None, help="optional JSONL from step1_conflict.py: key -> bool disagreement")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows = []
    for pat in args.judged:
        for path in sorted(glob.glob(pat)):
            for line in open(path):
                r = json.loads(line)
                if r.get("labels_by_turn"):
                    rows.append(r)
    print(f"judged rollouts: {len(rows)}")

    conflict = {}
    if args.conflict:
        for line in open(args.conflict):
            c = json.loads(line)
            conflict[tuple(c["key"])] = c["disagree"]

    # -------------------------------------------------- per (teacher, harness) x step distribution
    print("\n=== executed-strategy distribution, COARSE partition (quotable) ===")
    print("    step 1 = search step, step 2 = verify step; a step may carry several labels\n")
    dist = collections.defaultdict(collections.Counter)
    setdist = collections.defaultdict(collections.Counter)
    for r in rows:
        for t in r["labels_by_turn"]:
            cell = (r["teacher"], r["harness"], t["turn"])
            labs = coarsen(t["labels"])
            dist[cell].update(labs)
            setdist[cell]["+".join(sorted(labs))] += 1

    hdr = (
        f"{'teacher':9s} {'harness':12s} {'step':>4s} {'n':>5s} "
        + " ".join(f"{l[:13]:>14s}" for l in COARSE)
        + f" {'nEnt(sets)':>11s}"
    )
    print(hdr)
    for cell in sorted(dist):
        teacher, harness, step = cell
        c = dist[cell]
        n = sum(setdist[cell].values())
        shares = " ".join(f"{c[l] / n:>14.1%}" for l in COARSE)
        # entropy over label sets, normalized by the number of distinct sets observed in this cell (>= 2)
        e = nent(setdist[cell], reachable=max(2, len(setdist[cell])))
        print(f"{teacher:9s} {harness:12s} {step:>4d} {n:>5d} {shares} {(f'{e:.3f}' if e is not None else 'n/a'):>11s}")

    print(
        "\n=== same, FINE 5-class partition (DESCRIPTIVE ONLY -- the "
        "same_solve/different_methods boundary scored kappa 0.25-0.47 vs a human anchor) ==="
    )
    fdist = collections.defaultdict(collections.Counter)
    for r in rows:
        for t in r["labels_by_turn"]:
            fdist[(r["teacher"], r["harness"], t["turn"])].update(t["labels"])
    print(f"{'teacher':9s} {'harness':12s} {'step':>4s} " + " ".join(f"{l[:16]:>17s}" for l in FINE))
    for cell in sorted(fdist):
        c = fdist[cell]
        n = sum(
            1
            for r in rows
            if (r["teacher"], r["harness"]) == cell[:2]
            for t in r["labels_by_turn"]
            if t["turn"] == cell[2]
        )
        print(f"{cell[0]:9s} {cell[1]:12s} {cell[2]:>4d} " + " ".join(f"{c[l] / n:>17.1%}" for l in FINE))

    # ------------------------------------------------------ step 2 conditioned on real disagreement
    if conflict:
        print("\n=== step 2, CONDITIONED on whether step-1 subagents disagreed ===")
        print(
            "    (unconditioned step-2 shares are not interpretable -- a high verify share is the "
            "correct\n     response to real conflict, not a pathology)"
        )
        cond = collections.defaultdict(collections.Counter)
        tot = collections.Counter()
        for r in rows:
            k = key_of(r)
            if k not in conflict:
                continue
            for t in r["labels_by_turn"]:
                if t["turn"] != 2:
                    continue
                bucket = (r["teacher"], r["harness"], "conflict" if conflict[k] else "agreement")
                cond[bucket].update(coarsen(t["labels"]))
                tot[bucket] += 1
        print(f"{'teacher':9s} {'harness':12s} {'step1':>10s} {'n':>5s} " + " ".join(f"{l[:13]:>14s}" for l in COARSE))
        for b in sorted(cond):
            n = tot[b]
            print(f"{b[0]:9s} {b[1]:12s} {b[2]:>10s} {n:>5d} " + " ".join(f"{cond[b][l] / n:>14.1%}" for l in COARSE))

    # ----------------------------------------------------------------- THE HEADLINE: per-problem
    print("\n=== DIVERSITY: how many problems elicit 2+ distinct executed strategies? ===")
    for scope_name, keyfn in (
        ("pooled across teachers AND arms (16 rollouts/problem)", lambda r: (r["dataset"], r["problem_id"])),
        (
            "within (teacher, arm) (4 rollouts/problem)",
            lambda r: (r["dataset"], r["problem_id"], r["teacher"], r["harness"]),
        ),
    ):
        for step in (1, 2):
            groups = collections.defaultdict(list)
            for r in rows:
                for t in r["labels_by_turn"]:
                    if t["turn"] == step:
                        groups[keyfn(r)].append(frozenset(coarsen(t["labels"])))
            multi = sum(1 for v in groups.values() if len(set(v)) >= 2)
            union2 = sum(1 for v in groups.values() if len(set().union(*v)) >= 2)
            sizes = collections.Counter(len(set(v)) for v in groups.values())
            print(f"  step {step} | {scope_name}")
            print(
                f"      groups={len(groups)}  >=2 distinct label SETS: {multi} "
                f"({multi / len(groups):.1%})   union of labels >=2: {union2} "
                f"({union2 / len(groups):.1%})"
            )
            print(f"      distinct-set-count histogram: {dict(sorted(sizes.items()))}")

    # ------------------------------------------------------------------------- noise-only null
    print("\n=== noise-only null: could the observed diversity be judge noise alone? ===")
    # Per-label flip rate: a conservative 10%, the inter-judge disagreement observed on the validation sample.
    flip = 0.10
    rng = random.Random(args.seed)
    for step in (1, 2):
        groups = collections.defaultdict(list)
        for r in rows:
            for t in r["labels_by_turn"]:
                if t["turn"] == step:
                    groups[(r["dataset"], r["problem_id"])].append(frozenset(coarsen(t["labels"])))
        obs = sum(1 for v in groups.values() if len(set(v)) >= 2) / len(groups)
        # Null: every rollout of a problem truly shares the problem's MODAL set; the judge then
        # flips each label independently at `flip`.
        sims = []
        for _ in range(200):
            hits = 0
            for v in groups.values():
                modal = collections.Counter(v).most_common(1)[0][0]
                seen = set()
                for _ in v:
                    s = set(modal)
                    for lab in COARSE:
                        if rng.random() < flip:
                            s.symmetric_difference_update({lab})
                    seen.add(frozenset(s))
                if len(seen) >= 2:
                    hits += 1
            sims.append(hits / len(groups))
        sims.sort()
        lo, hi = sims[5], sims[194]
        verdict = (
            "INSIDE the null -- not evidence of real diversity"
            if lo <= obs <= hi
            else ("ABOVE the null" if obs > hi else "BELOW the null")
        )
        print(
            f"  step {step}: observed {obs:.1%}  vs null (flip={flip:.0%}) "
            f"mean {sum(sims) / len(sims):.1%} 95% [{lo:.1%}, {hi:.1%}]  -> {verdict}"
        )


if __name__ == "__main__":
    main()
