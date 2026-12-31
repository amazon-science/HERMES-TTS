"""Paired bootstrap intervals on the harness-minus-inline contrast, per panel and per training stage.

THE PAIRED-BOOTSTRAP PROTOCOL, stated once for this directory: for one panel and one stage (base,
Stage I (RFT), Stage II (RL)) the statistic is a per-PROBLEM vector `d[p] = mean_over_seeds(harness
avg_p) - mean_over_seeds(inline avg_p)`, where `avg_p` is a cell's mean reward on problem p over its 16
rollouts and seeds enter as replicates. The reported figure is mean(d); the interval is a percentile
bootstrap over PROBLEMS resampled with replacement, PAIRED -- the same problem index is drawn from both
arms in every resample, so the between-problem variance the arms share cancels.

REFUSES to difference two cells graded differently: the judge rewrites `reward` in place, so an unjudged
FrontierScience or IMO-AnswerBench cell still carries math-verify's `avg@k`, and differencing it against a
judged cell compares graders, not harnesses. Such pairs are reported as skipped, with the reason. A
problem is used only if BOTH arms have it, and the intersection size is printed so a silently shrinking
panel is visible.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import build_table as bt  # noqa: E402  (reuse its path resolution, panels and models verbatim)

STAGES = [
    ("base", ["base_qwen3_4b"]),
    ("RFT", ["mh4_arm4_all_s0_ckpt684", "mh4_arm4_all_s1_ckpt684", "mh4_arm4_all_s2_ckpt684"]),
    (
        "RL",
        ["mhe_e6t_curric_treat_nd_s42_s492", "mhe_e6t_curric_treat_nd_s43_s492", "mhe_e6t_curric_treat_nd_s44_s492"],
    ),
]

# The four independent panels. `pooled` is AIME and HMMT concatenated by problem: pooled by problem
# count, never as the unweighted mean of two headlines.
PANEL_KEYS = ["pooled", "imo_ab", "beyondaime", "frontierscience"]


def split_ids(dataset: Path) -> set[str]:
    return set(bt.cell_reader.load_split_map(dataset)) if hasattr(bt, "cell_reader") else _ids(dataset)


def _ids(dataset: Path) -> set[str]:
    rows = json.load(open(dataset))
    out = set()
    for r in rows:
        pid = r.get("problem_id") or r.get("id")
        if pid is not None:
            out.add(str(pid))
    return out


def per_problem(path: Path, allowed: set[str]) -> tuple[dict[str, float], str]:
    """Mean reward per problem, plus which grader produced it.

    Same rule as cell_reader.summarise_cell: the record's own `reward` field, keyed on `problem_id`,
    problems outside the dataset excluded. Grader is detected from the records, not the filename.
    """
    sums: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    graders: set[str] = set()
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            pid = str(rec.get("problem_id"))
            if pid not in allowed:
                continue
            found = [k for k in rec if k.startswith("judge_official_") and rec[k] is not None]
            graders.add(found[0].replace("judge_official_", "official-") if found else "math-verify")
            sums[pid] += float(rec.get("reward") or 0.0)
            counts[pid] += 1
    if not counts:
        return {}, "empty"
    grader = "MIXED" if len(graders) > 1 else next(iter(graders))
    return {p: sums[p] / counts[p] for p in counts}, grader


def load_stage(panel_key: str, tags: list[str]) -> tuple[list[str], dict, dict, list[str]]:
    """Per-problem vectors for one stage: (problem ids used, harness means, inline means, notes)."""
    notes: list[str] = []
    if panel_key == "pooled":
        stems = ["aime_validation_v1", "hmmt_validation_v1"]
        datasets = [bt.PANEL_BY_KEY["aime"].dataset, bt.PANEL_BY_KEY["hmmt"].dataset]
        inline_stem = "pooled_aime_hmmt_238"
        inline_dataset = bt.POOLED_DATASET
    else:
        panel = bt.PANEL_BY_KEY[panel_key]
        stems = [panel.harness_stem]
        datasets = [panel.dataset]
        inline_stem = panel.harness_stem
        inline_dataset = panel.dataset

    allowed = set().union(*[_ids(d) for d in datasets])
    inline_allowed = _ids(inline_dataset)

    h_acc: dict[str, list[float]] = defaultdict(list)
    i_acc: dict[str, list[float]] = defaultdict(list)

    for tag in tags:
        # harness side: may be split across stems (pooled = aime + hmmt)
        h_vec: dict[str, float] = {}
        h_graders = set()
        ok = True
        for stem, ds in zip(stems, datasets):
            p = bt.first_existing(bt.harness_paths(tag, stem, "l1_3step"))
            if p is None:
                notes.append(f"{tag}: missing harness cell for {stem}")
                ok = False
                break
            vec, g = per_problem(p, _ids(ds))
            h_vec.update(vec)
            h_graders.add(g)
        if not ok:
            continue

        ip = bt.first_existing(bt.inline_paths(tag, inline_stem, 8192))
        if ip is None:
            notes.append(f"{tag}: missing inline cell for {inline_stem}")
            continue
        i_vec, i_grader = per_problem(ip, inline_allowed)

        h_grader = "MIXED" if len(h_graders) > 1 else next(iter(h_graders))
        if h_grader != i_grader:
            notes.append(
                f"{tag}: SKIPPED -- harness graded {h_grader}, inline graded {i_grader}; "
                "differencing them would compare graders, not harnesses"
            )
            continue
        if "MIXED" in (h_grader, i_grader):
            notes.append(f"{tag}: SKIPPED -- mixed graders within a cell")
            continue

        for p, v in h_vec.items():
            h_acc[p].append(v)
        for p, v in i_vec.items():
            i_acc[p].append(v)

    shared = sorted(set(h_acc) & set(i_acc) & allowed)
    h_mean = {p: sum(h_acc[p]) / len(h_acc[p]) for p in shared}
    i_mean = {p: sum(i_acc[p]) / len(i_acc[p]) for p in shared}
    return shared, h_mean, i_mean, notes


def bootstrap(diffs: list[float], draws: int, seed: int) -> tuple[float, float, float]:
    rng = random.Random(seed)
    n = len(diffs)
    point = sum(diffs) / n
    means = []
    for _ in range(draws):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo = means[int(0.025 * draws)]
    hi = means[min(draws - 1, int(0.975 * draws))]
    return point, lo, hi


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20260827)
    args = ap.parse_args()

    print(f"L1-3step minus inline 8K, paired bootstrap over problems ({args.draws} resamples, seed {args.seed})\n")
    print(f"  {'panel':<16}{'stage':<6}{'n':>5}{'seeds':>6}{'delta':>9}{'95% CI':>20}  verdict")
    all_notes: list[str] = []
    for pk in PANEL_KEYS:
        for stage, tags in STAGES:
            shared, h, i, notes = load_stage(pk, tags)
            all_notes += [f"{pk}/{stage}: {n}" for n in notes]
            if not shared:
                print(f"  {pk:<16}{stage:<6}{'--':>5}{'--':>6}{'no comparable pair':>29}")
                continue
            diffs = [h[p] - i[p] for p in shared]
            point, lo, hi = bootstrap(diffs, args.draws, args.seed)
            excl = (lo > 0) or (hi < 0)
            n_seeds = len(tags) - sum(1 for n in notes if n.startswith(tuple(tags)))
            print(
                f"  {pk:<16}{stage:<6}{len(shared):>5}{n_seeds:>6}{point:>+9.4f}"
                f"{f'[{lo:+.4f}, {hi:+.4f}]':>20}  "
                f"{'excludes 0' if excl else 'includes 0'}"
            )
    if all_notes:
        print("\nnotes:")
        for n in all_notes:
            print(f"  - {n}")


if __name__ == "__main__":
    main()
