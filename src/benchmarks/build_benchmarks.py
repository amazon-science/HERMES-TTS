"""Build IMO-AnswerBench (400), BeyondAIME (100) and FrontierScience-Olympiad (100) in the curated
loader schema: `id`, `problem`, `answer`, plus the optional `answer_schema`/`source`/`split`/`topic`.

Two load-bearing choices, both also recorded in the emitted manifests:

`answer_schema` selects the grader. `aime_integer_3digit` REJECTS any gold that is not exactly three
ASCII digits, and BeyondAIME golds run to eight, so BeyondAIME gets `scalar_exact` instead.
IMO-AnswerBench and FrontierScience get NO schema: their golds are free-form, math-verify is not
authoritative on them, and each benchmark's own published judge is the primary grader.

⚠️ The FrontierScience strip. All 100 released problems end with the same 329-char "FINAL ANSWER"
instruction, which conflicts with our prompts' `\\boxed{}` request, so it is removed. The result is
therefore NOT the published set and must not be compared to published numbers -- hence its own name.

Usage:
    python build_benchmarks.py --out_dir datasets
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

# The instruction block appended to every released FrontierScience-Olympiad problem. Verified
# present exactly once, as the final paragraph, in all 100 rows.
FS_INSTRUCTION = (
    "Think step by step and solve the problem below. At the end of your response, write your "
    "final answer on a new line starting with “FINAL ANSWER”. It should be an answer to "
    "the question such as providing a number, mathematical expression, formula, or entity name, "
    "without any extra commentary or providing multiple answer attempts."
)

# A Hugging Face cache OUTSIDE any checkout, so the default only resolves on the machine that downloaded
# it. Resolved through the same environment variables `datasets` itself honours, rather than assuming
# ~/.cache: on a shared-home cluster those are not the same directory, and hard-coding either one gives a
# default that resolves for exactly one person. Override the whole path with IMO_ANSWERBENCH_ARROW.
_HF_DATASETS_CACHE = os.environ.get("HF_DATASETS_CACHE") or os.path.join(
    os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface"), "datasets"
)
IMO_ARROW = os.environ.get(
    "IMO_ANSWERBENCH_ARROW",
    os.path.join(
        _HF_DATASETS_CACHE,
        "Hwilner___imo-answerbench",
        "default/0.0.0/0258becbd00fc07d34862bc8539e61c8742f0d14/imo-answerbench-train.arrow",
    ),
)
# Optional cross-check on the arrow read, never the source of truth: the same 400 rows exported to
# JSON. Unset skips the cross-check.
IMO_ARCHIVE = os.environ.get("IMO_ANSWERBENCH_JSON", "")
SRC = Path(__file__).resolve().parents[1]
# Where the upstream copies land. BeyondAIME and FrontierScience are read from a local JSON export of
# the released set rather than the Hub, so this directory is a download step, not a repo artifact.
RAW_DATASETS = Path(os.environ.get("BENCHMARK_RAW_DIR", SRC / "benchmarks" / "raw"))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_dataset(out_dir: Path, stem: str, rows: list[dict], manifest: dict) -> None:
    """Write the dataset and a manifest recording exactly how it was derived."""
    path = out_dir / f"{stem}.json"
    # indent=1 + ensure_ascii=False matches how harness/datasets/curated files are serialised, so
    # a byte-level diff against those is meaningful.
    path.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    manifest["output"] = {"path": str(path), "rows": len(rows), "sha256": sha256_file(path)}
    (out_dir / f"{stem}.manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {path}  rows={len(rows)}  sha256={manifest['output']['sha256']}")


def read_arrow(path: str) -> list[dict]:
    import pyarrow as pa
    import pyarrow.ipc as ipc

    with pa.memory_map(path, "rb") as src:
        try:
            table = ipc.open_stream(src).read_all()
        except Exception:  # noqa: BLE001 - the two IPC framings are tried in order
            src.seek(0)
            table = ipc.open_file(src).read_all()
    return table.to_pylist()


def build_imo_answerbench(out_dir: Path) -> None:
    """The full 400-problem IMO-AnswerBench, from the HF arrow, cross-checked against the archive."""
    raw = read_arrow(IMO_ARROW)
    if len(raw) != 400:
        raise SystemExit(f"expected 400 IMO-AnswerBench rows, arrow has {len(raw)}")

    rows = [
        {
            "id": r["Problem ID"],
            "problem": r["Problem"],
            "answer": r["Short Answer"],
            # No answer_schema: free-form golds, judged by the official AnswerAutoGrader protocol.
            "source": r["Source"],
            # `split` is what the analysis groups by, so the four official categories become free
            # per-category breakdowns without a second generation pass.
            "split": r["Category"],
            "topic": r["Subcategory"],
        }
        for r in raw
    ]

    # Cross-check: the archived JSON should carry the same ids and golds. A mismatch means one of
    # the two copies drifted and the provenance claim in the paper would be wrong.
    mismatches = []
    if IMO_ARCHIVE:
        archive = json.loads(Path(IMO_ARCHIVE).read_text(encoding="utf-8"))
        if len(archive) != len(rows):
            mismatches.append(f"row count {len(archive)} vs {len(rows)}")
        else:
            by_id = {r["id"]: r for r in archive}
            for row in rows:
                other = by_id.get(row["id"])
                if other is None:
                    mismatches.append(f"{row['id']}: absent from archive")
                elif str(other["answer"]).strip() != str(row["answer"]).strip():
                    mismatches.append(f"{row['id']}: gold differs")
                elif other["problem"].strip() != row["problem"].strip():
                    mismatches.append(f"{row['id']}: problem text differs")
        print(f"IMO-AnswerBench archive cross-check: {len(mismatches)} mismatch(es)")
        for m in mismatches[:10]:
            print(f"  {m}")
    else:
        print("IMO-AnswerBench archive cross-check: skipped (IMO_ANSWERBENCH_JSON unset)")

    write_dataset(
        out_dir,
        "imo_answerbench_400",
        rows,
        {
            "name": "imo_answerbench_400",
            "format_version": 1,
            "benchmark": "IMO-AnswerBench (IMO-Bench, Google DeepMind; arXiv 2511.01846)",
            "source": {
                "kind": "hf_arrow",
                "repo": "Hwilner/imo-answerbench",
                "split": "train",
                "path": IMO_ARROW,
                "rows": len(raw),
            },
            "cross_check": {
                "against": IMO_ARCHIVE,
                "mismatches": mismatches,
                "verdict": (
                    "not performed" if not IMO_ARCHIVE else "identical" if not mismatches else "DRIFT - investigate"
                ),
            },
            "transformations": [
                "renamed columns to the curated loader schema (Problem ID->id, Problem->problem, "
                "Short Answer->answer, Source->source, Category->split, Subcategory->topic)",
                "problem text and gold answers copied verbatim, no edits",
            ],
            "answer_schema": None,
            "answer_schema_rationale": (
                "Golds are free-form (LaTeX expressions, sets, intervals, parameterised families, "
                "phrases). math-verify is not authoritative; the primary grader is the official "
                "AnswerAutoGrader protocol. An absent schema keeps math-verify available as a "
                "secondary column without making it the headline."
            ),
            "official_protocol": {
                "paper": "arXiv 2511.01846 (Towards Robust Mathematical Reasoning), Appendix A.5",
                "judge_model": "Gemini 2.5 Pro",
                "judge_output": "chain-of-thought in <thinking></thinking>, then only "
                "\\boxed{Correct} or \\boxed{Incorrect}",
                "partial_credit": False,
                "unextractable_answer": "graded incorrect",
                "metric": "accuracy averaged over 8 runs",
                "judge_human_agreement": "98.9% on the correct class",
            },
        },
    )


def build_beyondaime(out_dir: Path) -> None:
    """BeyondAIME, 100 problems, positive-integer golds."""
    src = RAW_DATASETS / "beyondaime_2025.json"
    raw = json.loads(src.read_text(encoding="utf-8"))
    if len(raw) != 100:
        raise SystemExit(f"expected 100 BeyondAIME rows, got {len(raw)}")

    non_integer = [r["id"] for r in raw if not str(r["answer"]).strip().lstrip("-").isdigit()]
    widths = sorted({len(str(r["answer"]).strip()) for r in raw})
    print(f"BeyondAIME: {len(non_integer)} non-integer gold(s), gold digit widths {widths}")

    rows = [
        {
            # Namespaced. Upstream ids are bare "0".."99" and FrontierScience uses the same range,
            # so an un-namespaced merge or cross-dataset per-problem join would silently collide on
            # 100 ids. The prefix also matches the pooled panels' `split:index` convention.
            "id": f"beyondaime_2025:{r['id']}",
            "problem": r["problem"],
            "answer": r["answer"],
            # scalar_exact routes to math-verify, the same path already used by 145/148 of
            # hmmt_validation_v1 and all of strategy_stress_v4c. aime_integer_3digit is not usable:
            # its validator rejects any gold that is not exactly three digits.
            "answer_schema": "scalar_exact",
            "source": r.get("source", "ByteDance-Seed/BeyondAIME"),
            "split": "beyondaime_2025",
            "topic": "competition_math",
        }
        for r in raw
    ]
    write_dataset(
        out_dir,
        "beyondaime_2025",
        rows,
        {
            "name": "beyondaime_2025",
            "format_version": 1,
            "benchmark": "BeyondAIME (ByteDance-Seed)",
            "source": {"kind": "json", "path": str(src), "rows": len(raw), "sha256": sha256_file(src)},
            "transformations": [
                "added answer_schema=scalar_exact, split, topic",
                "problem text and gold answers copied verbatim, no edits",
            ],
            "gold_shape": {"non_integer_golds": non_integer, "gold_digit_widths": widths},
            "answer_schema": "scalar_exact",
            "answer_schema_rationale": (
                "Golds are positive integers, but they run well past AIME's 0-999 range (up to "
                "eight digits), so aime_integer_3digit's validator would reject them. scalar_exact "
                "falls through to math-verify, matching the other integer panels."
            ),
            "official_protocol": {
                "paper": "dataset card only; no evaluation protocol is published",
                "judge_model": None,
                "metric": "not specified by the benchmark",
                "note": (
                    "The card states every answer is a positive integer 'allowing for an "
                    "unambiguous and 100% accurate automated verification', but names no checker "
                    "and fixes no k, temperature or metric. Our settings therefore come from the "
                    "study, not the benchmark, and are documented as such."
                ),
            },
        },
    )


def build_frontierscience(out_dir: Path) -> None:
    """FrontierScience-Olympiad with the benchmark's own FINAL ANSWER instruction removed."""
    src = RAW_DATASETS / "frontierscience_olympiad.json"
    raw = json.loads(src.read_text(encoding="utf-8"))
    if len(raw) != 100:
        raise SystemExit(f"expected 100 FrontierScience rows, got {len(raw)}")

    rows, missing, still_present = [], [], []
    for r in raw:
        problem = r["problem"]
        if FS_INSTRUCTION not in problem:
            missing.append(r["id"])
            stripped = problem
        else:
            stripped = problem.replace(FS_INSTRUCTION, "").rstrip()
        if "FINAL ANSWER" in stripped:
            still_present.append(r["id"])
        rows.append(
            {
                # Namespaced by subject so the id is unique against BeyondAIME (which shares the
                # bare "0".."99" range) and so `split` is recoverable from the id prefix, matching
                # the pooled AIME/HMMT convention.
                "id": f"{r.get('subject', 'unknown')}:{r['id']}",
                "problem": stripped,
                "answer": r["answer"],
                # No answer_schema: free-form science answers, judged by the official FS protocol.
                "source": r.get("source", "openai/frontierscience (olympiad)"),
                # The three official subjects become free per-subject breakdowns.
                "split": r.get("subject", "unknown"),
                "topic": r.get("subject", "unknown"),
            }
        )

    if missing:
        raise SystemExit(f"instruction block absent from {len(missing)} row(s): {missing[:5]}")
    if still_present:
        raise SystemExit(f"'FINAL ANSWER' survived the strip in {len(still_present)} row(s): {still_present[:5]}")
    print(f"FrontierScience: stripped the instruction block from all {len(rows)} problems")

    write_dataset(
        out_dir,
        "frontierscience_olympiad_strip",
        rows,
        {
            "name": "frontierscience_olympiad_strip",
            "format_version": 1,
            "benchmark": "FrontierScience-Olympiad (OpenAI; arXiv 2601.21165)",
            "source": {"kind": "json", "path": str(src), "rows": len(raw), "sha256": sha256_file(src)},
            "transformations": [
                "REMOVED the benchmark's own 329-character output instruction from every problem "
                "(see instruction_removed below); the block is byte-identical across all 100 rows "
                "and is always the final paragraph, so the removal is exact",
                "gold answers copied verbatim, no edits",
                "added split/topic from the official subject field",
            ],
            "instruction_removed": FS_INSTRUCTION,
            "deviation_warning": (
                "This file is NOT the released FrontierScience-Olympiad set. Its problem text "
                "differs from the published text by the removed instruction block, so numbers "
                "measured on it must not be compared to published FrontierScience numbers. The "
                "removal exists so that the model receives exactly one output-format instruction "
                "(our \\boxed{} request) instead of two conflicting ones, keeping the prompt "
                "condition identical to the other five datasets in this study."
            ),
            "answer_schema": None,
            "answer_schema_rationale": (
                "Free-form science answers: LaTeX expressions, chemical formulae, values with "
                "units. math-verify is known to undercount these by 3-4x; the primary grader is "
                "the official FrontierScience-Olympiad judge protocol."
            ),
            "official_protocol": {
                "paper": "arXiv 2601.21165 (FrontierScience), Appendix B",
                "judge_model": "GPT-5 at high reasoning effort",
                "judge_output": "step-by-step reasoning, then exactly 'VERDICT: CORRECT' or "
                "'VERDICT: INCORRECT' as the last line with no other text or formatting",
                "tolerance": (
                    "equivalent algebraic expression; a numerical value within 1 decimal place "
                    "rounding of the reference; an equivalent name for a compound/formula; "
                    "equivalence after accounting for units"
                ),
                "metric": "accuracy averaged over 20 independent trials, without browsing",
            },
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out_dir", type=Path, default=SRC / "benchmarks" / "datasets")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    build_imo_answerbench(args.out_dir)
    build_beyondaime(args.out_dir)
    build_frontierscience(args.out_dir)


if __name__ == "__main__":
    main()
