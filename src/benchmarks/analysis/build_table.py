"""Build the expansion results table from whatever cells exist, and say plainly what is missing.

The grid is ten model rows (base; Stage I (RFT) at three SFT seeds; Stage II (RL) at three data seeds;
the inline GRPO baseline at three seeds) x four arms (inline at 8K, the L1 3-step harness, the L2
3-step-SV harness, and a base-only inline at 56K) x six panels. Cells arrive over days, so this reads
what is on disk, reports it, and lists the gaps rather than failing. Nothing here launches anything.

The harness runs AIME and HMMT as SEPARATE cells while the inline arm runs the pooled 238 as ONE. Their
union is exactly the pooled panel -- same ids, same golds, same order -- so harness pooled figures are
pooled from the two parts BY PROBLEM COUNT, never as the unweighted mean of two cell headlines.

The maj@k columns are the budget-matched inline control, not a second accuracy metric: a harness rollout
generates roughly nine 8K windows against inline's one, so maj@4 and maj@6 are what the same inline model
does with a comparable budget and a vote. They cost no GPU.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

from cell_reader import CellSummary, pool, summarise_cell

MAIN = Path(__file__).resolve().parents[2]
CURATED = MAIN / "harness" / "datasets" / "curated"
# Where the harness and inline workers write their shard dirs, and where build_benchmarks.py writes
# the three extra panels. Override with RESULTS_DIR when results live outside the checkout.
E6ARM = MAIN / "meta_harness" / "outputs" / "mh_e6arm_nd"
SINGLE = MAIN / "harness" / "outputs" / "single_shot"
EXPANSION = Path(os.environ.get("RESULTS_DIR", MAIN / "benchmarks"))
NEW_CELLS = EXPANSION / "cells"
NEW_DATASETS = EXPANSION / "datasets"

# Only used to count tokens for the budget-matched maj@k control (--with_lengths), so any tokenizer
# for the evaluated model family works. A Hub id by default, since `rl/prepared/` is gitignored.
# Override with BASE_TOKENIZER.
BASE_TOKENIZER = os.environ.get("BASE_TOKENIZER", "Qwen/Qwen3-4B-Instruct-2507")

# Model rows, in the order the table should read.
MODELS = [
    ("base", "base_qwen3_4b"),
    ("RFT s0", "mh4_arm4_all_s0_ckpt684"),
    ("RFT s1", "mh4_arm4_all_s1_ckpt684"),
    ("RFT s2", "mh4_arm4_all_s2_ckpt684"),
    ("RL s42", "mhe_e6t_curric_treat_nd_s42_s492"),
    ("RL s43", "mhe_e6t_curric_treat_nd_s43_s492"),
    ("RL s44", "mhe_e6t_curric_treat_nd_s44_s492"),
    # The inline GRPO baseline at its final step: GRPO with no harness, inside one 8K window. Unlike the
    # RL rows above, it is not harness-trained.
    ("inlRL s42", "inline_grpo_base_dapo_drgrpo_fixedkl_s42_s328"),
    ("inlRL s43", "inline_grpo_base_dapo_drgrpo_fixedkl_s43_s328"),
    ("inlRL s44", "inline_grpo_base_dapo_drgrpo_fixedkl_s44_s328"),
]


# Panels. `harness_stem` is the dataset the harness cell is keyed on; the inline arm reads the
# pooled panel for AIME+HMMT and the same stem elsewhere.
@dataclass(frozen=True)
class Panel:
    key: str
    harness_stem: str
    dataset: Path
    grader: str
    note: str = ""


PANELS = [
    Panel("aime", "aime_validation_v1", CURATED / "aime_validation_v1.json", "math-verify (aime_integer_3digit)"),
    Panel(
        "hmmt", "hmmt_validation_v1", CURATED / "hmmt_validation_v1.json", "math-verify (scalar_exact, 3 structured)"
    ),
    Panel(
        "synthetic",
        "strategy_stress_v4c",
        CURATED / "strategy_stress_v4c.json",
        "math-verify (scalar_exact)",
        "derived from AIME/HMMT-family seeds; NOT an independent benchmark",
    ),
    Panel(
        "imo_ab",
        "imo_answerbench_400",
        NEW_DATASETS / "imo_answerbench_400.json",
        "official AnswerAutoGrader protocol (Sonnet 5)",
    ),
    Panel("beyondaime", "beyondaime_2025", NEW_DATASETS / "beyondaime_2025.json", "math-verify (scalar_exact)"),
    Panel(
        "frontierscience",
        "frontierscience_olympiad_strip",
        NEW_DATASETS / "frontierscience_olympiad_strip.json",
        "official FrontierScience-Olympiad judge protocol (Sonnet 5)",
        "the benchmark's own FINAL ANSWER instruction was removed; not comparable to published FrontierScience numbers",
    ),
]
PANEL_BY_KEY = {p.key: p for p in PANELS}

POOLED_DATASET = CURATED / "pooled_aime_hmmt_238.json"
HARNESS_SPECS = ["l1_3step", "l2_3step_sv"]


def harness_paths(tag: str, stem: str, spec: str) -> list[Path]:
    """Where a harness cell may live: the reused wave first, then this study's own output root."""
    return [
        E6ARM / tag / f"{stem}_{spec}" / f"{stem}.{spec}.jsonl",
        NEW_CELLS / tag / f"{stem}_{spec}" / f"{stem}.{spec}.jsonl",
    ]


def inline_paths(tag: str, stem: str, ctx: int) -> list[Path]:
    """Inline cells: the historical single_shot layout, then this study's own root."""
    name = f"{stem}_ctx{ctx}_seed0.jsonl"
    return [
        SINGLE / f"{tag}_curated" / name,
        NEW_CELLS / tag / f"inline_ctx{ctx}" / name,
    ]


def first_existing(paths: list[Path]) -> Path | None:
    for path in paths:
        if path.is_file():
            return path
    return None


def fmt(value: float | None, width: int = 6) -> str:
    return "  --  " if value is None else f"{value:.4f}".rjust(width)


# Panels whose designated grader is the benchmark's own LLM judge. A finalized but unjudged cell on
# one of these still has math-verify's avg@k, which can flip a conclusion (0.0900 unjudged vs 0.2512
# judged on one cell), so such cells are reported as pending, never as a number.
JUDGE_PANELS = {"imo_ab": "official-imo_answerbench", "frontierscience": "official-frontierscience"}


def usable(cell: dict | None, panel_key: str) -> dict | None:
    """The cell's numbers, or None if its grader is not the one this panel is reported with."""
    if cell is None:
        return None
    want = JUDGE_PANELS.get(panel_key)
    if want is None:
        # An integer panel. It must NOT have been judged, or it is not comparable to its siblings.
        return cell if cell.get("grader") == "math-verify" else None
    return cell if cell.get("grader") == want else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=EXPANSION / "analysis" / "table.json")
    parser.add_argument(
        "--with_lengths",
        action="store_true",
        help="tokenize the graded text to report length and at-cap fractions (slower; inline cells only)",
    )
    parser.add_argument("--maj_draws", type=int, default=400)
    args = parser.parse_args()

    results: dict[str, dict] = {}
    missing: list[str] = []

    for row_label, tag in MODELS:
        for panel in PANELS:
            # --- harness arms ---
            for spec in HARNESS_SPECS:
                label = f"{row_label} | {spec} | {panel.key}"
                path = first_existing(harness_paths(tag, panel.harness_stem, spec))
                if path is None:
                    missing.append(label)
                    continue
                results[label] = summarise_cell(
                    label,
                    path,
                    panel.dataset,
                    maj_draws=args.maj_draws,
                ).to_dict()

            # --- inline arm (8K) ---
            label = f"{row_label} | inline8k | {panel.key}"
            if panel.key in {"aime", "hmmt"}:
                # One pooled inline cell serves both; summarise it once under the pooled key.
                pass
            else:
                path = first_existing(inline_paths(tag, panel.harness_stem, 8192))
                if path is None:
                    missing.append(label)
                else:
                    results[label] = summarise_cell(
                        label,
                        path,
                        panel.dataset,
                        maj_draws=args.maj_draws,
                        tokenizer_path=BASE_TOKENIZER if args.with_lengths else None,
                    ).to_dict()

        # The pooled inline cell, which carries the AIME and HMMT per-year splits.
        label = f"{row_label} | inline8k | pooled238"
        path = first_existing(inline_paths(tag, "pooled_aime_hmmt_238", 8192))
        if path is None:
            missing.append(label)
        else:
            results[label] = summarise_cell(
                label,
                path,
                POOLED_DATASET,
                maj_draws=args.maj_draws,
                tokenizer_path=BASE_TOKENIZER if args.with_lengths else None,
            ).to_dict()

        # The base-only 56K inline control, on every inline panel, so the truncation cost is not
        # generalised from the pooled panel alone.
        if tag == "base_qwen3_4b":
            for key, stem, dataset in [("pooled238", "pooled_aime_hmmt_238", POOLED_DATASET)] + [
                (p.key, p.harness_stem, p.dataset) for p in PANELS if p.key not in {"aime", "hmmt"}
            ]:
                label = f"{row_label} | inline56k | {key}"
                path = first_existing(inline_paths(tag, stem, 57344))
                if path is None:
                    missing.append(label)
                    continue
                results[label] = summarise_cell(
                    label,
                    path,
                    dataset,
                    maj_draws=args.maj_draws,
                    tokenizer_path=BASE_TOKENIZER if args.with_lengths else None,
                ).to_dict()

    # --- pooled harness figures, weighted by problem count ---
    pooled_harness: dict[str, dict] = {}
    for row_label, _tag in MODELS:
        for spec in HARNESS_SPECS:
            parts = []
            for key in ("aime", "hmmt"):
                cell = results.get(f"{row_label} | {spec} | {key}")
                if cell:
                    parts.append(
                        CellSummary(
                            label=key,
                            path="",
                            n_problems=cell["n_problems"],
                            n_rollouts=cell["n_rollouts"],
                            avg_at_k=cell["avg@k"],
                            pass_at_k=cell["pass@k"],
                        )
                    )
            if len(parts) == 2:
                pooled_harness[f"{row_label} | {spec} | pooled238"] = pool(parts)

    payload = {
        "cells": results,
        "pooled_harness": pooled_harness,
        "missing": missing,
        "panels": {
            p.key: {"harness_stem": p.harness_stem, "dataset": str(p.dataset), "grader": p.grader, "note": p.note}
            for p in PANELS
        },
        "conventions": {
            "metric": "avg@16 and pass@16 on the FINAL answering turn (reward = reward_list[-1])",
            "pooling": "problem-count weighted (AIME 90 + HMMT 148), never the unweighted mean",
            "maj@k": "budget-matched inline control from the same 16 samples; unboxed rollouts "
            "abstain, ties broken uniformly with a fixed seed",
            "sampling": "temp 0.7 / top_p 0.8 / top_k 20 / min_p 0, 8K windows, thinking off",
            "harness_condition": "behavior_id b1_8c3487a9 (l1_3step) / b1_1c9e5499 (l2_3step_sv), "
            "bare start context, training-spliced subagent prompts",
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1), encoding="utf-8")

    # --- readable summary ---
    print("=" * 108)
    print("POOLED AIME+HMMT (238 problems), avg@16 / pass@16")
    print("=" * 108)
    print(f"{'model':10s} {'inline8k':>17s} {'maj@4':>8s} {'maj@6':>8s} {'L1-3step':>17s} {'L2-3step-SV':>17s}")
    for row_label, _tag in MODELS:
        inline = results.get(f"{row_label} | inline8k | pooled238")
        l1 = pooled_harness.get(f"{row_label} | l1_3step | pooled238")
        l2 = pooled_harness.get(f"{row_label} | l2_3step_sv | pooled238")

        def cell(d, avg_key="avg@k", pass_key="pass@k"):
            if not d:
                return "      --       "
            return f"{d[avg_key]:.4f}/{d[pass_key]:.4f}"

        maj = inline.get("maj", {}) if inline else {}
        print(
            f"{row_label:10s} {cell(inline):>17s} {fmt(maj.get('maj@4')):>8s} "
            f"{fmt(maj.get('maj@6')):>8s} {cell(l1):>17s} {cell(l2):>17s}"
        )
    base56 = results.get("base | inline56k | pooled238")
    if base56:
        print(
            f"{'base':10s} {'inline@56K':>17s} -> {base56['avg@k']:.4f}/{base56['pass@k']:.4f}"
            f"   has_box={base56['has_box_rate']:.4f}"
        )

    print()
    print("=" * 108)
    print("DISAGGREGATED BY CONTEST (avg@16), from the same rollouts")
    print("=" * 108)
    splits = [
        "aime_2024",
        "aime_2025",
        "aime_2026",
        "hmmt_feb_2023",
        "hmmt_feb_2024",
        "hmmt_feb_2025",
        "hmmt_nov_2025",
        "hmmt_feb_2026",
    ]
    header = f"{'model / arm':26s}" + "".join(s.replace("hmmt_", "h_").replace("aime_", "a_").rjust(10) for s in splits)
    print(header)
    for row_label, _tag in MODELS:
        for arm, lookup in (
            ("inline8k", [f"{row_label} | inline8k | pooled238"]),
            ("L1", [f"{row_label} | l1_3step | aime", f"{row_label} | l1_3step | hmmt"]),
            ("L2-SV", [f"{row_label} | l2_3step_sv | aime", f"{row_label} | l2_3step_sv | hmmt"]),
        ):
            per: dict[str, float] = {}
            for key in lookup:
                cell = results.get(key)
                if cell:
                    for name, v in cell["per_split"].items():
                        per[name] = v["avg@k"]
            if not per:
                continue
            line = f"{row_label + ' / ' + arm:26s}"
            line += "".join(fmt(per.get(s), 10) for s in splits)
            print(line)

    print()
    print("=" * 108)
    print("OTHER PANELS (avg@16 / pass@16)")
    print("=" * 108)
    other = ["synthetic", "imo_ab", "beyondaime", "frontierscience"]
    print(
        "  a cell reads 'pend-judge' when it has generated but its panel's own judge has not run "
        "yet;\n  its math-verify number is NOT shown, because on these panels the two disagree "
        "enough to flip a conclusion."
    )
    print(f"{'model / arm':26s}" + "".join(k[:15].rjust(18) for k in other))
    pending_judge = []
    for row_label, _tag in MODELS:
        for arm in ("inline8k", "l1_3step", "l2_3step_sv"):
            raw = {k: results.get(f"{row_label} | {arm} | {k}") for k in other}
            if not any(raw.values()):
                continue
            line = f"{row_label + ' / ' + arm:26s}"
            for k in other:
                cell = usable(raw[k], k)
                if cell:
                    line += f"{cell['avg@k']:.4f}/{cell['pass@k']:.4f}".rjust(18)
                elif raw[k] is not None:
                    line += "pend-judge".rjust(18)
                    pending_judge.append(f"{row_label} | {arm} | {k}")
                else:
                    line += "--".rjust(18)
            print(line)
    if pending_judge:
        print(f"\n  {len(pending_judge)} cell(s) generated but awaiting their panel's judge:")
        for label in pending_judge:
            print(f"    - {label}")

    print()
    print(f"cells present: {len(results)}   cells missing: {len(missing)}")
    if missing:
        print("missing (these need generating):")
        for label in missing:
            print(f"  - {label}")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
