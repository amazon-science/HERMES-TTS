#!/usr/bin/env python3
"""Score a digest-scaling chain: pooled avg@16 / pass@16 PER ATTEMPT INDEX, with paired CIs.

A chained JSONL carries one record per (problem, rollout, window), so a single-window coverage gate
rejects it. This script slices the records by link index, checks each slice for exact coverage, and
scores it with problem-count-weighted pooling over the AIME+HMMT panel and the same paired
problem-bootstrap (`_bootstrap_ci`) as the single-window selection tables, so the numbers are comparable.

WHAT "ATTEMPT k" MEANS. link_index k == attempt k+1, having seen k prior attempts folded into ONE
recursive digest (chain.py overwrites the rolling state; it does not concatenate k blocks).

GRADERS. --grader lenient re-grades in-process with answer_schema forced to None (math_verify
equivalence), which is the "lenient AIME" the study asks for; HMMT's native schemas (scalar_exact and
the 3 structured rows) are the "standard HMMT" grader and are left ALONE unless --lenient_all is
given. Grading is re-run here rather than trusting the `reward` already on the record, because those
rewards were written under whichever schema the producing run happened to thread on.

Usage:
  digest_scaling_score.py --cell ARM:MODE:DATASET=PATH.jsonl [--cell ...] \
      [--n 16] [--n_links 3] [--grader lenient|native] [--reps 10000] [--seed 42] [--json out.json]

  ARM is any label (e.g. exp4_curric, and exp4_curric_ctrl for its ablated control);
  MODE is the harness (l1_3step);
  DATASET must be aime_validation_v1 or hmmt_validation_v1 so pooling can weight by problem count.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGED = HERE.parents[1]
sys.path.insert(0, str(STAGED / "harness"))


def _bootstrap_ci(rng_seed, arm_vals, keys, reps):
    """Paired problem-bootstrap. arm_vals: {arm: {key: avg}}. Resample `keys` indices ONCE per rep and
    apply to every arm (paired). Returns per-arm (mean, lo, hi) and pairwise diff (mean, lo, hi).

    A verbatim copy of the bootstrap behind the single-window selection tables, so CIs are comparable.
    """
    import random

    n = len(keys)
    arms = list(arm_vals)
    point = {a: sum(arm_vals[a][k] for k in keys) / n for a in arms}
    rng = random.Random(rng_seed)
    boot = {a: [] for a in arms}
    diffs = {(a, b): [] for i, a in enumerate(arms) for b in arms[i + 1 :]}
    for _ in range(reps):
        idx = [rng.randrange(n) for _ in range(n)]
        sk = [keys[j] for j in idx]
        means = {a: sum(arm_vals[a][k] for k in sk) / n for a in arms}
        for a in arms:
            boot[a].append(means[a])
        for a, b in diffs:
            diffs[(a, b)].append(means[a] - means[b])

    def ci(xs):
        s = sorted(xs)
        lo = s[int(0.025 * len(s))]
        hi = s[int(0.975 * len(s)) - 1] if int(0.975 * len(s)) > 0 else s[-1]
        return lo, hi

    arm_ci = {a: (point[a], *ci(boot[a])) for a in arms}
    diff_ci = {}
    for (a, b), xs in diffs.items():
        m = point[a] - point[b]
        lo, hi = ci(xs)
        diff_ci[(a, b)] = (m, lo, hi)
    return arm_ci, diff_ci


PANELS = ("aime_validation_v1", "hmmt_validation_v1")


def _valid_binary_reward(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) in (0.0, 1.0)


def load_dataset_schemas(dataset: str):
    """{problem_id: answer_schema} + the id set, from the curated eval dataset."""
    p = STAGED / "harness" / "datasets" / "curated" / f"{dataset}.json"
    if not p.is_file():
        raise SystemExit(f"{p} not found; run `python data_curation/fetch_data.py` from src/")
    rows = json.loads(p.read_text())
    rows = rows if isinstance(rows, list) else rows.get("problems", rows)
    ids = {str(r["id"]) for r in rows}
    if len(ids) != len(rows):
        raise SystemExit(f"{dataset}: duplicate ids")
    return ids, {str(r["id"]): r.get("answer_schema") for r in rows}


def regrade(records, schema_by_pid, grader: str, lenient_all: bool):
    """Grade every record ONCE under the requested policy. Mutates answer_schema then calls the
    shared grader so extraction/equivalence is byte-identical to every other table in this study."""
    import evaluation

    for r in records:
        pid = str(r.get("problem_id"))
        native = schema_by_pid.get(pid)
        if grader == "native":
            r["answer_schema"] = native
        else:  # lenient
            # AIME's aime_integer_3digit demands an exact zero-padded string ("25" != "025"); forcing
            # None routes to math_verify equivalence. HMMT's native schemas ARE the standard grader,
            # so leave them unless explicitly asked to relax everything.
            if lenient_all or native == "aime_integer_3digit":
                r["answer_schema"] = None
            else:
                r["answer_schema"] = native
    evaluation.grade_records(records)
    return records


def check_provenance(records, arm, mode, dataset):
    """Every record in a cell must come from ONE model and ONE ablation setting, and the arm label
    must not contradict them.

    Why: the arm label is operator-typed, and treatment/control differ only by an `_ctrl` suffix. A
    swapped label would otherwise produce a perfectly clean, completely inverted table. The records
    already carry both facts (`model` from --model_tag, `chain.ablate_digest` from the run), so the
    label can be checked rather than trusted. Reads the data; costs nothing.
    """
    models = {r.get("model") for r in records}
    ablations = {bool((r.get("chain") or {}).get("ablate_digest", False)) for r in records}
    where = f"{arm}:{mode}:{dataset}"
    if len(models) != 1:
        raise SystemExit(
            f"{where}: records span {len(models)} models {sorted(map(str, models))} -- one cell must be one model"
        )
    if len(ablations) != 1:
        raise SystemExit(
            f"{where}: records mix ablated and non-ablated rollouts {ablations} "
            "-- treatment and control must not share an OUT_DIR"
        )
    model = models.pop()
    ablated = ablations.pop()
    label_says_ctrl = arm.endswith("_ctrl") or arm.endswith("_control")
    if label_says_ctrl != ablated:
        raise SystemExit(
            f"{where}: arm label says {'CONTROL' if label_says_ctrl else 'TREATMENT'} but the records "
            f"say chain.ablate_digest={ablated} (model={model}). Refusing to score a mislabelled "
            "cell -- this is exactly the mistake that yields a clean-looking inverted result."
        )
    return {"model": model, "ablate_digest": ablated}


def slice_links(records, n_links):
    """{link_index: [records]}, validating the link index range."""
    by = defaultdict(list)
    for r in records:
        li = (r.get("chain") or {}).get("link_index", 0)
        if not isinstance(li, int) or li < 0 or li >= n_links:
            raise SystemExit(
                f"record {r.get('problem_id')}/{r.get('rollout_id')} has link_index {li!r}, outside 0..{n_links - 1}"
            )
        by[li].append(r)
    return by


def check_slice(records, expected_pids, n, label):
    """A single window's slice must be EXACTLY {ids} x {0..n-1}, once each, all rewards binary;
    an observed count is never trusted."""
    expected = {(pid, r) for pid in expected_pids for r in range(n)}
    seen = Counter()
    bad = 0
    for r in records:
        seen[(str(r.get("problem_id")), r.get("rollout_id"))] += 1
        if not _valid_binary_reward(r.get("reward")):
            bad += 1
    present = set(seen)
    missing = sorted(expected - present)
    extra = sorted(present - expected)
    dup = sorted(k for k, c in seen.items() if c > 1)
    ok = not missing and not extra and not dup and bad == 0
    if not ok:
        raise SystemExit(
            f"{label}: slice NOT coverage-exact -- refusing to score. "
            f"missing={len(missing)} extra={len(extra)} duplicate={len(dup)} "
            f"invalid_reward={bad} (first missing: {missing[:3]})"
        )
    return True


def per_problem(records):
    """{problem_id: (avg over rollouts, pass = any correct)}."""
    by = defaultdict(list)
    for r in records:
        by[str(r["problem_id"])].append(float(r["reward"]))
    return ({p: sum(v) / len(v) for p, v in by.items()}, {p: (1.0 if max(v) > 0 else 0.0) for p, v in by.items()})


def did_report(avg_vals, keys, seed, reps, n_links):
    """Difference-in-differences against the first window, the experiment's built-in placebo.

    This is the headline contrast, not treatment-minus-control. The first window is byte-identical in the
    two arms (the ablation acts only once a digest is carried forward), yet they are separate vLLM runs,
    so batch composition alone makes their scores differ: all 544 opening prompts matched but only 85.7%
    of first assistant turns, a per-cell bootstrap floor of about +/-0.018, the same order as the raw
    second-window effect (+0.017 to +0.028). The floor is common to every window of a pair of runs, so
    DiD(k) = (T_k - C_k) - (T_0 - C_0) removes it. Computed per problem before bootstrapping, so the
    resampling keeps the paired structure.
    """
    # {(base arm, mode): {(is_control, link_index): per-problem avg}}
    arms = {}
    for arm, mode, li in avg_vals:
        is_ctrl = arm.endswith(("_ctrl", "_control"))
        base = arm.rsplit("_", 1)[0] if is_ctrl else arm
        arms.setdefault((base, mode), {})[(is_ctrl, li)] = avg_vals[(arm, mode, li)]

    out = {}
    rows = []
    for (base, mode), by in sorted(arms.items()):
        have_t = {li for (is_c, li) in by if not is_c}
        have_c = {li for (is_c, li) in by if is_c}
        if 0 not in have_t or 0 not in have_c:
            continue  # no placebo available for this pair
        for li in sorted(have_t & have_c):
            if li == 0:
                continue
            # per-problem DiD, then one paired bootstrap over problems
            per = {}
            for k in keys:
                t_k, c_k = by[(False, li)].get(k), by[(True, li)].get(k)
                t_0, c_0 = by[(False, 0)].get(k), by[(True, 0)].get(k)
                if None in (t_k, c_k, t_0, c_0):
                    continue
                per[k] = (t_k - c_k) - (t_0 - c_0)
            if not per:
                continue
            ks = sorted(per)
            ci, _ = _bootstrap_ci(seed, {"did": per, "zero": {k: 0.0 for k in ks}}, ks, reps)
            m, lo, hi = ci["did"]
            rows.append((f"{base}|{mode}", li, m, lo, hi, len(ks)))
            out[f"{base}|{mode}|attempt{li + 1}"] = [m, lo, hi]

    if rows:
        print("\n  DIFFERENCE-IN-DIFFERENCES vs the link-0 placebo  (T_k - C_k) - (T_0 - C_0), 95% paired CI:")
        print("    this cancels the between-run nondeterminism floor that contaminates a raw T-C")
        for lab, li, m, lo, hi, n in rows:
            star = " *" if (lo > 0 or hi < 0) else ""
            print(f"    {lab:34s} attempt{li + 1}: {m:+.4f} [{lo:+.4f},{hi:+.4f}]  n={n}{star}")
    else:
        print("\n  (no DiD: needs both a treatment and an _ctrl cell, each with link 0)")
    return out


def placebo_report(avg_vals, keys, seed, reps):
    """The first-window T-C contrast itself: the measured size of the between-run floor.

    Should be ~0. Whatever it is, it is the noise any raw T-C claim at a later window must clear, so print
    it explicitly rather than letting a reader assume the arms are perfectly paired.
    """
    arms = {}
    for arm, mode, li in avg_vals:
        if li != 0:
            continue
        base = arm[:-5] if arm.endswith("_ctrl") else arm
        arms.setdefault((base, mode), {})[arm.endswith("_ctrl")] = avg_vals[(arm, mode, li)]
    rows = []
    for (base, mode), by in sorted(arms.items()):
        if set(by) != {False, True}:
            continue
        per = {k: by[False][k] - by[True][k] for k in keys if k in by[False] and k in by[True]}
        if not per:
            continue
        ks = sorted(per)
        ci, _ = _bootstrap_ci(seed, {"placebo": per, "zero": {k: 0.0 for k in ks}}, ks, reps)
        m, lo, hi = ci["placebo"]
        rows.append((f"{base}|{mode}", m, lo, hi, len(ks)))
    if rows:
        print("\n  PLACEBO (link-0 T - C; the ablation cannot act yet, so this measures pure between-run noise):")
        for lab, m, lo, hi, n in rows:
            flag = "  <-- NONZERO: raw T-C at link>0 must clear this" if (lo > 0 or hi < 0) else ""
            print(f"    {lab:34s} attempt1: {m:+.4f} [{lo:+.4f},{hi:+.4f}]  n={n}{flag}")
    return {lab: [m, lo, hi] for lab, m, lo, hi, _ in rows}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--cell",
        action="append",
        required=True,
        metavar="ARM:MODE:DATASET=PATH",
        help="one rollout JSONL per (arm, harness mode, panel); repeatable",
    )
    ap.add_argument("--n", type=int, default=16, help="rollouts per problem")
    ap.add_argument("--n_links", type=int, default=3, help="chain links == attempts")
    ap.add_argument(
        "--grader",
        choices=("lenient", "native"),
        default="lenient",
        help="lenient: force answer_schema=None for AIME (math_verify). "
        "native: use each row's declared schema (strict AIME).",
    )
    ap.add_argument(
        "--lenient_all",
        action="store_true",
        help="also relax HMMT's native schemas (NOT the study's standard HMMT grader)",
    )
    ap.add_argument("--reps", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args(argv)

    cells = {}
    for spec in args.cell:
        head, _, path = spec.partition("=")
        arm, mode, dataset = head.split(":")
        if dataset not in PANELS:
            raise SystemExit(f"dataset must be one of {PANELS}, got {dataset!r}")
        key = (arm, mode, dataset)
        # Treatment and control heads differ only by an `_ctrl` suffix, so a duplicated head would
        # silently drop a whole arm and print a clean-looking, possibly inverted result. Fail closed.
        if key in cells:
            raise SystemExit(
                f"duplicate --cell head {arm}:{mode}:{dataset}\n"
                f"  already: {cells[key]}\n"
                f"  again  : {path}\n"
                "Each (arm, mode, dataset) must appear exactly once; give treatment and control "
                "DIFFERENT arm labels (e.g. exp4_curric vs exp4_curric_ctrl)."
            )
        cells[key] = Path(path)

    schemas, id_sets = {}, {}
    for ds in PANELS:
        id_sets[ds], schemas[ds] = load_dataset_schemas(ds)

    # avg[(arm, mode, link)][ (dataset, pid) ] = per-problem avg ; same for pass
    avg_vals, pass_vals = defaultdict(dict), defaultdict(dict)
    present_panels = defaultdict(set)

    provenance = {}
    for (arm, mode, ds), path in sorted(cells.items()):
        recs = [json.loads(l) for l in path.open()]
        provenance[(arm, mode, ds)] = check_provenance(recs, arm, mode, ds)
        regrade(recs, schemas[ds], args.grader, args.lenient_all)
        for li, sl in sorted(slice_links(recs, args.n_links).items()):
            check_slice(sl, id_sets[ds], args.n, f"{arm}/{mode}/{ds} link{li}")
            a, p = per_problem(sl)
            for pid in a:
                avg_vals[(arm, mode, li)][(ds, pid)] = a[pid]
                pass_vals[(arm, mode, li)][(ds, pid)] = p[pid]
            present_panels[(arm, mode, li)].add(ds)

    # Pool = the union of both panels' problems, so the mean is automatically
    # problem-count-weighted (90 AIME + 148 HMMT = 238), matching the published tables. A cell that
    # is missing a panel would be scored on a DIFFERENT problem set than its peers, which would make
    # the paired bootstrap compare apples to oranges -- so drop it loudly rather than silently.
    incomplete = {}
    for cell, panels in present_panels.items():
        missing_panels = sorted(set(PANELS) - panels)
        if missing_panels:
            incomplete[cell] = missing_panels
    for cell, miss in sorted(incomplete.items()):
        print(f"WARNING: {cell} missing panel(s) {miss} -- excluded from pooled CIs", file=sys.stderr)
    scoreable = {c: v for c, v in avg_vals.items() if c not in incomplete}
    if not scoreable:
        raise SystemExit("no cell has BOTH panels; cannot pool")
    keys = sorted({k for c in scoreable for k in avg_vals[c]})

    labels = {c: f"{c[0]}|{c[1]}|attempt{c[2] + 1}" for c in scoreable}
    av = {labels[c]: avg_vals[c] for c in scoreable}
    pv = {labels[c]: pass_vals[c] for c in scoreable}
    avg_ci, avg_diff = _bootstrap_ci(args.seed, av, keys, args.reps)
    pass_ci, pass_diff = _bootstrap_ci(args.seed, pv, keys, args.reps)

    print(
        f"=== digest scaling: pooled avg@{args.n} / pass@{args.n} over {len(keys)} problems "
        f"(grader={args.grader}{'+lenient_all' if args.lenient_all else ''}, "
        f"reps={args.reps}, seed={args.seed}) ===\n"
    )
    for lab in sorted(av):
        m, lo, hi = avg_ci[lab]
        pm, plo, phi = pass_ci[lab]
        print(f"  {lab:44s} avg={m:.4f} [{lo:.4f},{hi:.4f}]   pass={pm:.4f} [{plo:.4f},{phi:.4f}]")

    print("\n  pairwise avg diffs (95% paired CI; excludes 0 => separation):")
    for (a, b), (m, lo, hi) in sorted(avg_diff.items()):
        star = " *" if (lo > 0 or hi < 0) else ""
        print(f"    {a} - {b}: {m:+.4f} [{lo:+.4f},{hi:+.4f}]{star}")

    # pass@k is a headline metric (an extra window can raise avg while lowering pass), so its paired
    # difference CIs are reported too, not just the per-arm intervals.
    print("\n  pairwise pass diffs (95% paired CI):")
    for (a, b), (m, lo, hi) in sorted(pass_diff.items()):
        star = " *" if (lo > 0 or hi < 0) else ""
        print(f"    {a} - {b}: {m:+.4f} [{lo:+.4f},{hi:+.4f}]{star}")

    placebo = placebo_report(avg_vals, keys, args.seed, args.reps)
    did = did_report(avg_vals, keys, args.seed, args.reps, args.n_links)

    if args.json:
        args.json.write_text(
            json.dumps(
                {
                    "n": args.n,
                    "n_links": args.n_links,
                    "grader": args.grader,
                    "lenient_all": bool(args.lenient_all),
                    "reps": args.reps,
                    "seed": args.seed,
                    "n_problems": len(keys),
                    "avg": {k: list(v) for k, v in avg_ci.items()},
                    "pass": {k: list(v) for k, v in pass_ci.items()},
                    "avg_diff": {f"{a}||{b}": list(v) for (a, b), v in avg_diff.items()},
                    "pass_diff": {f"{a}||{b}": list(v) for (a, b), v in pass_diff.items()},
                    "placebo_link0_t_minus_c": placebo,
                    "did_vs_link0": did,
                    "provenance": {f"{a}|{m}|{d}": v for (a, m, d), v in provenance.items()},
                },
                indent=1,
            )
        )
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
