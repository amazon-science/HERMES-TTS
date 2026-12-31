"""Pooled avg@6 difficulty, candidate priors, and the selection rules for the digestion stage.

INPUT. Three seeds' single-window pool-eval cells (README step 4: generate_meta.py with `--chain_links 1`,
`--emit_final_digest`, `--n 2`): per (problem, seed) two graded window-1 episodes, each carrying `digest.text`
-- the digest a second window would open on, written by the checkpoint that ran the window under the
eval-time `digest_v1` template. Pooled over the three seeds that is 6 outcomes per problem.

A CANDIDATE PRIOR is one of those digests. Its condition is read off the TEXT THE MODEL WILL SEE -- is
the digest's own last \\boxed{} answer right or wrong -- not off the episode reward: the two disagree
whenever the digester restates a different answer than the window's final turn. A digest with no
boxed answer is not a candidate.

SELECTION RULES:
  intermediate  k in `band` (default 1..5 of 6), stratified uniformly over k, and the problem must supply
                BOTH a right and a wrong prior that fit the prompt budget -> within-problem paired
                conditions, so prior correctness is balanced AND difficulty-matched by construction.
  hardest       lowest k first (every k=0 problem before any k=1, ...); needs only a wrong prior.
  mixture       `hard_frac` of k=0 problems, the rest drawn by `intermediate`.
Every rule is a pure function of (outcomes, budget, seed): the same inputs always select the same set.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

RULES = ("intermediate", "hardest", "mixture")

# fits(problem_row, prior_text_or_None) -> bool; None means the scratch "(none provided)" opening.
Fits = Callable[[dict, Optional[str]], bool]


def _h(*parts) -> str:
    return hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()


def load_pool_dataset(path: Path) -> Dict[str, dict]:
    """The generate_meta JSON the pool eval ran on ({id, problem, answer, source_row, ...})."""
    out: Dict[str, dict] = {}
    for row in json.loads(Path(path).read_text()):
        pid = str(row["id"])
        if pid in out:
            raise ValueError(f"duplicate pool id {pid}")
        out[pid] = row
    return out


def iter_jsonl(paths: Iterable[Path]):
    for p in paths:
        with open(p) as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def _binary(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) in (0.0, 1.0)


def load_outcomes(dataset: Dict[str, dict], cells: Dict[str, Sequence[Path]], n: int) -> Dict[str, dict]:
    """{pid: {**dataset_row, "episodes": [...]}} with EXACT coverage: every dataset id has exactly `n`
    graded window-1 episodes (rollout ids 0..n-1) under every seed tag. Anything else fails closed --
    a silently missing seed would turn avg@6 into avg@4 for exactly the problems whose cell crashed."""
    probs = {pid: {**row, "episodes": []} for pid, row in dataset.items()}
    expected = {(pid, r) for pid in dataset for r in range(n)}
    for tag, paths in cells.items():
        seen: Counter = Counter()
        for rec in iter_jsonl(paths):
            pid = str(rec["problem_id"])
            if pid not in probs:
                raise ValueError(f"{tag}: record for a problem not in the pool dataset: {pid}")
            li = (rec.get("chain") or {}).get("link_index", 0)
            if li != 0:
                raise ValueError(f"{tag}: pool cells must be single-window; got link_index {li}")
            if not _binary(rec.get("reward")):
                raise ValueError(f"{tag}: {pid} has non-binary reward {rec.get('reward')!r}")
            rid = int(rec["rollout_id"])
            seen[(pid, rid)] += 1
            d = rec.get("digest") or {}
            probs[pid]["episodes"].append(
                {
                    "seed": tag,
                    "rollout_id": rid,
                    "reward": float(rec["reward"]),
                    "digest": d.get("text") or None,
                    "digest_gen_tokens": d.get("gen_tokens"),
                }
            )
        missing, extra = expected - set(seen), set(seen) - expected
        dup = [k for k, v in seen.items() if v > 1]
        if missing or extra or dup:
            raise ValueError(
                f"{tag}: coverage is not exact -- missing={len(missing)} extra={len(extra)} "
                f"duplicated={len(dup)} (e.g. {sorted(missing)[:3]})"
            )
    return probs


def grade_confirmatory(pseudo: List[dict], max_workers: int = 16) -> None:
    """grade_records in CONFIRMATORY mode: a timeout or grader error leaves reward None instead of the
    legacy 0.0, so a correct digest can never be mislabelled as a WRONG prior."""
    from evaluation import UnresolvedGradingError, grade_records

    try:
        grade_records(pseudo, max_workers=max_workers, confirmatory=True)
    except UnresolvedGradingError:
        pass  # every record is annotated first; unresolved ones carry reward None


def grade_digests(probs: Dict[str, dict], max_workers: int = 16) -> None:
    """Set `digest_answer` and `digest_correct` (True/False, or None without a boxed answer or when
    grading could not resolve) on every episode, grading the digest's last \\boxed{} with the SAME grader
    and schema as the training reward (the pool rows carry no answer_schema -> math_verify)."""
    from evaluation import extract_boxed  # harness/ must be on sys.path

    pseudo, where = [], []
    for p in probs.values():
        for e in p["episodes"]:
            e["digest_answer"] = extract_boxed(e["digest"]) if e["digest"] else None
            e["digest_correct"] = None
            if e["digest_answer"] is None:
                continue
            pseudo.append(
                {
                    "answer": str(p["answer"]),
                    "answer_schema": p.get("answer_schema"),
                    "root": {"messages": [{"role": "assistant", "content": e["digest"]}]},
                }
            )
            where.append(e)
    if pseudo:
        grade_confirmatory(pseudo, max_workers=max_workers)
    for rec, e in zip(pseudo, where):
        e["digest_correct"] = None if rec.get("reward") is None else rec["reward"] == 1.0


def k_of(p: dict) -> int:
    return int(sum(e["reward"] for e in p["episodes"]))


def category(k: int, n: int) -> str:
    """The three outcome classes the selection is reported against."""
    if k == 0:
        return "consistently_missed"
    if k == n:
        return "consistently_solved"
    return "inconsistently_solved"


# ---- contamination -------------------------------------------------------------------------------
_TOK = re.compile(r"[a-z0-9]+")


def _tokset(s: str) -> set:
    return set(_TOK.findall(str(s).lower()))


def near_duplicates(
    probs: Dict[str, dict], panel_problems: Sequence[str], threshold: float = 0.6
) -> Dict[str, Tuple[float, int]]:
    """{pid: (jaccard, panel_index)} for pool problems whose alphanumeric token set overlaps an eval-panel
    problem by >= threshold. Token sets ignore LaTeX delimiters, which is exactly how the one known leak
    (sstrain row 1789 == hmmt_feb_2024:22, Jaccard 0.78) evades the exact-text contamination checks."""
    panel = [_tokset(t) for t in panel_problems]
    hits = {}
    for pid, p in probs.items():
        a = _tokset(p["problem"])
        best, bi = 0.0, -1
        for i, b in enumerate(panel):
            if not a or not b:
                continue
            j = len(a & b) / len(a | b)
            if j > best:
                best, bi = j, i
        if best >= threshold:
            hits[pid] = (best, bi)
    return hits


# ---- candidates + selection ------------------------------------------------------------------------
def split_candidates(p: dict, fits: Fits) -> Tuple[List[dict], List[dict]]:
    """(right, wrong) candidate priors of one problem that fit the prompt budget."""
    right = [e for e in p["episodes"] if e.get("digest_correct") is True and fits(p, e["digest"])]
    wrong = [e for e in p["episodes"] if e.get("digest_correct") is False and fits(p, e["digest"])]
    return right, wrong


def servable(right: List[dict], wrong: List[dict]) -> bool:
    """choose_priors can fill both digest rows: a right+wrong pair, or two distinct same-condition texts."""
    if right and wrong:
        return True
    same = right or wrong
    return len({e["digest"] for e in same}) >= 2


def _order(pids: Iterable[str], seed: int, salt: str) -> List[str]:
    return sorted(pids, key=lambda pid: _h(seed, salt, pid))


def stratified_take(strata: Dict[int, List[str]], max_n: int) -> List[str]:
    """Equal quota per stratum, water-filled: a stratum that runs short hands its remainder to the
    others. Each stratum list is already in its (seeded) draw order."""
    take = {k: 0 for k in strata}
    remaining = max_n
    while remaining > 0:
        open_ = [k for k in sorted(strata) if take[k] < len(strata[k])]
        if not open_:
            break
        share = max(1, remaining // len(open_))
        for k in open_:
            add = min(share, len(strata[k]) - take[k], remaining)
            take[k] += add
            remaining -= add
            if remaining == 0:
                break
    return [pid for k in sorted(strata) for pid in strata[k][: take[k]]]


def select(
    probs: Dict[str, dict],
    rule: str,
    max_n: int,
    fits: Fits,
    *,
    seed: int,
    band: Tuple[int, int] = (1, 5),
    hard_frac: float = 0.3,
    exclude: Iterable[str] = (),
) -> List[str]:
    if rule not in RULES:
        raise ValueError(f"unknown selection rule {rule!r}; choose from {RULES}")
    excl = set(exclude)
    info = {}
    for pid, p in probs.items():
        if pid in excl or not fits(p, None):  # the scratch row must fit too
            continue
        right, wrong = split_candidates(p, fits)
        info[pid] = (k_of(p), right, wrong)

    if rule == "intermediate":
        strata: Dict[int, List[str]] = defaultdict(list)
        for pid, (k, right, wrong) in info.items():
            if band[0] <= k <= band[1] and right and wrong:
                strata[k].append(pid)
        return stratified_take({k: _order(v, seed, f"k{k}") for k, v in strata.items()}, max_n)
    if rule == "hardest":
        pool = [pid for pid, (_, right, wrong) in info.items() if wrong and servable(right, wrong)]
        return sorted(pool, key=lambda pid: (info[pid][0], _h(seed, "hard", pid)))[:max_n]
    # mixture
    n_hard = int(round(hard_frac * max_n))
    hard = _order(
        [pid for pid, (k, right, wrong) in info.items() if k == 0 and wrong and servable(right, wrong)], seed, "hard"
    )[:n_hard]
    rest = select(probs, "intermediate", max_n - len(hard), fits, seed=seed, band=band, exclude=excl | set(hard))
    return hard + rest


def choose_priors(p: dict, fits: Fits, *, seed: int, prefer_seed: Optional[str] = None) -> List[Tuple[str, dict]]:
    """The two served priors of one problem: [("right", ep), ("wrong", ep)] when both exist -- the paired
    design every `intermediate` pick satisfies -- else two DISTINCT same-condition priors (`*_alt`).

    Preference: a digest written by `prefer_seed` (the initialisation, i.e. the most on-policy writer),
    then a seeded hash, so the pick is deterministic and independent of record order."""
    right, wrong = split_candidates(p, fits)

    def rank(e):
        return (e["seed"] != prefer_seed, _h(seed, p["id"], e["seed"], e["rollout_id"]))

    right, wrong = sorted(right, key=rank), sorted(wrong, key=rank)
    if right and wrong:
        return [("right", right[0]), ("wrong", wrong[0])]
    same = right or wrong
    cond = "right" if right else "wrong"
    if not same:
        raise ValueError(f"{p['id']}: no candidate prior fits the budget")
    alt = next((e for e in same[1:] if e["digest"] != same[0]["digest"]), None)
    if alt is None:
        raise ValueError(f"{p['id']}: only one distinct {cond} prior; cannot fill two digest rows")
    return [(cond, same[0]), (f"{cond}_alt", alt)]


def informative(q: float, group_n: int = 8) -> float:
    """P(a GRPO group of `group_n` Bernoulli(q) rollouts is not all-equal) -- i.e. carries gradient
    under DAPO's zero-variance filter."""
    return 1.0 - q**group_n - (1.0 - q) ** group_n


def rule_report(
    probs: Dict[str, dict],
    fits: Fits,
    *,
    seed: int,
    max_n: int,
    n_outcomes: int = 6,
    synthetic_from_row: int = 5239,
    transition: Optional[Callable[[float, str], Optional[float]]] = None,
    exclude: Iterable[str] = (),
    **select_kw,
) -> Dict[str, dict]:
    """Compare every rule on the REAL pool: what it selects, and how much GRPO signal its rows would
    carry. `transition(p_unaided, cond)` -> predicted window-2 success given a prior of `cond`, measured
    on the untrained model (score.transition_table); without it only the scratch rows are predicted."""
    out = {}
    for rule in RULES:
        sel = select(probs, rule, max_n, fits, seed=seed, exclude=exclude, **select_kw)
        ks = [k_of(probs[pid]) for pid in sel]
        scratch, digest = [], []
        paired = 0
        for pid in sel:
            p = probs[pid]
            pk = k_of(p) / n_outcomes
            scratch.append(informative(pk))
            pri = choose_priors(p, fits, seed=seed)
            paired += {c for c, _ in pri} == {"right", "wrong"}
            if transition is not None:
                for cond, _ in pri:
                    q = transition(pk, cond.replace("_alt", ""))
                    if q is not None:
                        digest.append(informative(q))
        out[rule] = {
            "n": len(sel),
            "k_hist": dict(sorted(Counter(ks).items())),
            "mean_avg6": sum(ks) / max(len(ks), 1) / n_outcomes,
            "synthetic": sum(int(probs[pid].get("source_row", -1)) >= synthetic_from_row for pid in sel),
            "paired_right_wrong": paired,
            "pred_informative_scratch": sum(scratch) / max(len(scratch), 1),
            "pred_informative_digest": (sum(digest) / len(digest)) if digest else None,
        }
    return out
