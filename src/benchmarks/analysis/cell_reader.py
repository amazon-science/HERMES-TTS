"""Read one evaluation cell and report every number the expansion table needs from it.

One module, so harness and inline cells are summarised by the same code. HAND-MAINTAINED INVARIANT:
avg@k and pass@k are RE-IMPLEMENTED here in ``_summarise``, while the authoritative estimator lives in
``harness/evaluation._summarize_records`` -- change one and change the other, or this table and the
shipped metrics files will silently disagree.

What it adds beyond those metrics files:

* per-split breakdowns for BOTH arms, by joining ``problem_id`` back to the dataset (harness records
  carry no ``split`` field, inline records do).
* ``maj@k``, the budget-matched inline control: a harness rollout spends roughly nine 8K windows to
  inline's one, so avg@16 under-credits inline. It costs no GPU, the samples are already on disk.
* ``has_box`` rate and length stats: an unboxed rollout scores exactly 0.0 and the two arms box at very
  different rates, so a reader must be able to see a formatting artefact as such.

Pooling rule: a pooled figure is the problem-count weighted mean of its parts, never the unweighted
mean of two cell headlines.
"""

from __future__ import annotations

import json
import os
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

INFER = os.environ.get(
    "INFER_DIR",
    str(Path(__file__).resolve().parents[2] / "harness"),
)
if INFER not in sys.path:
    sys.path.insert(0, INFER)
from evaluation import answering_turn_texts, extract_boxed  # noqa: E402


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


@lru_cache(maxsize=8)
def _tokenizer(path: str):
    """One tokenizer per path per process. build_table asks for the same one on every cell."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path)


@lru_cache(maxsize=16)
def load_split_map(dataset_path: Path) -> dict[str, str]:
    """problem_id -> split, from the dataset. The authoritative disaggregation key.

    Raises on duplicate ids: a duplicate makes the join ambiguous, and an ambiguous join would
    quietly assign rollouts to the wrong contest year.
    """
    if not dataset_path.is_file():
        raise FileNotFoundError(f"{dataset_path} not found; run `python data_curation/fetch_data.py` from src/")
    rows = json.loads(dataset_path.read_text(encoding="utf-8"))
    ids = [str(r["id"]) for r in rows]
    dupes = [pid for pid, c in Counter(ids).items() if c > 1]
    if dupes:
        raise ValueError(f"{dataset_path.name}: duplicate ids make the split join ambiguous: {dupes[:5]}")
    return {str(r["id"]): str(r.get("split") or "all") for r in rows}


@dataclass
class CellSummary:
    """Everything the table needs about one (model, arm, panel) cell."""

    label: str
    path: str
    # Which grader produced avg@k / pass@k for this cell. The judge rewrites `reward` in place, so one
    # JSONL yields math-verify numbers before judging and judge numbers after; on one FrontierScience
    # cell they read 0.0900 and 0.2512, enough to flip a conclusion.
    grader: str = "math-verify"
    n_problems: int = 0
    n_rollouts: int = 0
    k: int = 0
    ragged_k: dict = field(default_factory=dict)
    avg_at_k: float = 0.0
    pass_at_k: float = 0.0
    has_box_rate: float = 0.0
    per_split: dict = field(default_factory=dict)
    maj: dict = field(default_factory=dict)
    length: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "path": self.path,
            "grader": self.grader,
            "n_problems": self.n_problems,
            "n_rollouts": self.n_rollouts,
            "k": self.k,
            "ragged_k": self.ragged_k,
            "avg@k": self.avg_at_k,
            "pass@k": self.pass_at_k,
            "has_box_rate": self.has_box_rate,
            "per_split": self.per_split,
            "maj": self.maj,
            "length": self.length,
            "notes": self.notes,
        }


def _summarise(rewards_by_problem: dict[str, list[float]]) -> tuple[float, float]:
    """avg@k and pass@k, matching harness/evaluation._summarize_records exactly.

    Macro-mean over problems of the per-problem hit rate, and the fraction of problems with at
    least one hit. Equal weight per problem, not per rollout.
    """
    if not rewards_by_problem:
        return 0.0, 0.0
    avgs, passes = [], []
    for rewards in rewards_by_problem.values():
        hits = [bool(r) for r in rewards]
        avgs.append(sum(hits) / len(hits) if hits else 0.0)
        passes.append(1.0 if any(hits) else 0.0)
    return sum(avgs) / len(avgs), sum(passes) / len(passes)


def _majority_at_k(
    answers_by_problem: dict[str, list[tuple[str | None, float]]],
    k: int,
    draws: int,
    seed: int,
) -> float:
    """Self-consistency accuracy at budget k: draw k of the rollouts, vote, score the winner.

    This is the budget-matched inline control. Two conventions, both deliberate:

    * an unboxed rollout ABSTAINS rather than voting for a wrong answer -- it has no answer to cast.
      If every drawn rollout abstained, the draw scores 0.
    * ties among modal answers are broken uniformly at random, which is what self-consistency does
      in practice; a fixed seed keeps the number reproducible.

    Correctness needs no re-grading: two rollouts with byte-identical boxed answers necessarily got
    the same verdict from the grader, so the extracted string carries its own reward.
    """
    rng = random.Random(seed)
    per_problem = []
    for rollouts in answers_by_problem.values():
        if len(rollouts) < k:
            continue
        wins = 0
        for _ in range(draws):
            sample = rng.sample(rollouts, k)
            votes = Counter(ans for ans, _ in sample if ans is not None)
            if not votes:
                continue
            top = max(votes.values())
            tied = [ans for ans, c in votes.items() if c == top]
            choice = tied[0] if len(tied) == 1 else rng.choice(tied)
            reward = next(r for ans, r in sample if ans == choice)
            wins += 1 if bool(reward) else 0
        per_problem.append(wins / draws)
    return sum(per_problem) / len(per_problem) if per_problem else 0.0


def summarise_cell(
    label: str,
    jsonl_path: Path,
    dataset_path: Path,
    expect_k: int = 16,
    maj_ks: tuple[int, ...] = (4, 6),
    maj_draws: int = 400,
    maj_seed: int = 12345,
    tokenizer_path: str | None = None,
) -> CellSummary:
    """Summarise one cell, failing loudly on the things that would misreport it."""
    summary = CellSummary(label=label, path=str(jsonl_path))
    records = read_jsonl(jsonl_path)
    split_of = load_split_map(dataset_path)

    # Detect the grader from the records themselves rather than from a filename. A cell that has been
    # judged carries a judge_official_<protocol> block on every record and its `reward` field is the
    # judge's verdict; an unjudged cell's `reward` is math-verify's. Mixed is a bug and is reported.
    judged_fields: Counter = Counter()

    rewards: dict[str, list[float]] = defaultdict(list)
    answers: dict[str, list[tuple[str | None, float]]] = defaultdict(list)
    boxed_hits = 0
    unresolved_ids: set[str] = set()
    texts: list[str] = []

    for rec in records:
        pid = str(rec.get("problem_id"))
        if pid not in split_of:
            unresolved_ids.add(pid)
            continue
        found = [k for k in rec if k.startswith("judge_official_") and rec[k] is not None]
        judged_fields[found[0] if found else "math-verify"] += 1
        reward = float(rec.get("reward") or 0.0)
        rewards[pid].append(reward)
        # Grade the FINAL answering turn -- the turn avg@k and pass@k are defined on. The harness
        # can box twice per rollout; taking anything but the last would read every cell low.
        turn_texts = answering_turn_texts(rec)
        final_text = turn_texts[-1] if turn_texts else ""
        box = extract_boxed(final_text)
        answers[pid].append((box.strip() if box else None, reward))
        if box is not None:
            boxed_hits += 1
        texts.append(final_text)

    if unresolved_ids:
        summary.notes.append(
            f"{len(unresolved_ids)} problem_id(s) in the rollouts are absent from "
            f"{dataset_path.name} and were EXCLUDED: {sorted(unresolved_ids)[:5]}"
        )

    ks = Counter(len(v) for v in rewards.values())
    summary.n_problems = len(rewards)
    summary.n_rollouts = sum(len(v) for v in rewards.values())
    summary.k = max(ks) if ks else 0
    summary.ragged_k = {pid: len(v) for pid, v in rewards.items() if len(v) != expect_k}
    if summary.ragged_k:
        summary.notes.append(
            f"{len(summary.ragged_k)} problem(s) do not have exactly {expect_k} rollouts; "
            f"avg@{expect_k} is not well defined for them"
        )
    if len(split_of) != summary.n_problems:
        summary.notes.append(f"coverage: {summary.n_problems} problems present, dataset declares {len(split_of)}")

    if len(judged_fields) > 1:
        summary.grader = "MIXED-" + "+".join(sorted(judged_fields))
        summary.notes.append(
            f"MIXED GRADERS in one cell: {dict(judged_fields)}. Some records were judged and some "
            "were not, so avg@k averages two different measurements. Re-run the judge to completion."
        )
    elif judged_fields:
        only = next(iter(judged_fields))
        summary.grader = "math-verify" if only == "math-verify" else only.replace("judge_official_", "official-")

    summary.avg_at_k, summary.pass_at_k = _summarise(rewards)
    summary.has_box_rate = boxed_hits / summary.n_rollouts if summary.n_rollouts else 0.0

    by_split: dict[str, dict[str, list[float]]] = defaultdict(dict)
    for pid, rws in rewards.items():
        by_split[split_of[pid]][pid] = rws
    for split_name, group in sorted(by_split.items()):
        avg, pas = _summarise(group)
        summary.per_split[split_name] = {
            "n_problems": len(group),
            "n_rollouts": sum(len(v) for v in group.values()),
            "avg@k": avg,
            "pass@k": pas,
        }

    for k in maj_ks:
        summary.maj[f"maj@{k}"] = _majority_at_k(answers, k, maj_draws, maj_seed)

    if tokenizer_path:
        summary.length = _length_stats(texts, tokenizer_path)
    return summary


def _length_stats(texts: list[str], tokenizer_path: str) -> dict:
    """Token-length distribution of the graded text, plus the at-cap fraction.

    ``single_shot.py`` records neither ``finish_reason`` nor a token count, so truncation is inferred
    from length; the at-cap fractions are estimates, not the engine's own report.
    """
    try:
        tok = _tokenizer(tokenizer_path)
    except Exception as exc:  # noqa: BLE001
        return {"error": f"tokenizer unavailable: {type(exc).__name__}: {exc}"}
    lengths = sorted(len(ids) for ids in tok(texts, add_special_tokens=False)["input_ids"])
    if not lengths:
        return {}

    def pct(p: float) -> int:
        return lengths[min(len(lengths) - 1, int(len(lengths) * p))]

    return {
        "n": len(lengths),
        "mean": sum(lengths) / len(lengths),
        "p50": pct(0.50),
        "p90": pct(0.90),
        "max": lengths[-1],
        "frac_ge_7800": sum(1 for x in lengths if x >= 7800) / len(lengths),
        "frac_ge_8100": sum(1 for x in lengths if x >= 8100) / len(lengths),
    }


def pool(summaries: list[CellSummary]) -> dict:
    """Pool cells by PROBLEM COUNT, never by unweighted mean of headlines.

    The unweighted shortcut on AIME (90) + HMMT (148) is wrong by up to 0.029 on avg@16 and 0.033 on
    pass@16 -- larger than the paired threshold at which a difference on this panel means anything.
    """
    total = sum(s.n_problems for s in summaries)
    if not total:
        return {"n_problems": 0, "avg@k": 0.0, "pass@k": 0.0}
    return {
        "n_problems": total,
        "n_rollouts": sum(s.n_rollouts for s in summaries),
        "avg@k": sum(s.avg_at_k * s.n_problems for s in summaries) / total,
        "pass@k": sum(s.pass_at_k * s.n_problems for s in summaries) / total,
        "parts": [s.label for s in summaries],
    }
