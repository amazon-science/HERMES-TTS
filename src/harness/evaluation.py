"""Grade delegation-synthesis rollouts with math-verify, on the unified record schema.

Each record is one rollout (see fixed.py `to_record`): the graded text is the root's
final assistant turn (`root.messages[-1].content`, i.e. the report / A3), math-verified
against the gold `answer`. Grading assigns `reward_list` = one reward per answering turn (the
fixed harness's [A2, A3]) and the trajectory-level `reward` = reward_list[-1], in place per record.

  - Grading extracts the last balanced \\boxed{...}. Legacy/scalar answers use math_verify;
    curated schemas add AIME integer-value and structured pair/set comparison.
    Unknown schemas raise before worker scheduling. No box => reward 0.0.
  - Grading runs in a Pebble ProcessPool with a PER-TASK timeout. This is load-bearing:
    math_verify's own timeouts are disabled (parsing_timeout=None/timeout_seconds=None),
    so a hung sympy parse can only be killed by Pebble terminating the worker. Plain
    concurrent.futures cannot kill a hung call — one bad expression would wedge the pool.
  - Aggregates avg@k (mean reward) and pass@k (>=1 correct) grouped by problem_id.

`grade_records` is importable (the finalize step calls it); `main` grades a JSONL
file in place for standalone use.

Usage:
  python evaluation.py --input outputs/aime_2025.jsonl        # grades in place
  python evaluation.py --input in.jsonl --output graded.jsonl # separate output
"""

import argparse
import json
import logging
import re
import unicodedata
import warnings
from collections import defaultdict
from pathlib import Path

from math_verify import parse, verify

warnings.filterwarnings("ignore", message=".*Timeout is disabled.*")
logging.getLogger("math_verify").setLevel(logging.ERROR)

_AIME_INTEGER_RE = re.compile(r"[0-9]{3}")
_AIME_CANDIDATE_RE = re.compile(r"[0-9]{1,3}")
_SIZING_COMMAND_RE = re.compile(r"\\(?:left|right|bigg|Bigg|bigl|bigr|Bigl|Bigr|big|Big)\s*")
_SUPPORTED_ANSWER_SCHEMAS = frozenset(
    {
        "aime_integer_3digit",
        "inequality_order",
        "ordered_pair",
        "scalar_exact",
        "text_exact",
        "unordered_set",
    }
)
_INEQUALITY_OPERATOR_RE = re.compile(r"(\\(?:lt|gt|le|leq|ge|geq)|<=|>=|≤|≥|<|>|=)")
_UNRESOLVED_GRADING_STATUSES = frozenset({"parse_error", "timeout", "worker_error"})


class UnresolvedGradingError(RuntimeError):
    """Raised after confirmatory grading annotates one or more unresolved turns."""

    def __init__(self, unresolved):
        self.unresolved = unresolved
        counts = defaultdict(int)
        for item in unresolved:
            counts[item["status"]] += 1
        summary = ", ".join(f"{status}={count}" for status, count in sorted(counts.items()))
        super().__init__(f"confirmatory grading has {len(unresolved)} unresolved turn(s): {summary}")


def _is_escaped(text: str, index: int) -> bool:
    backslashes = 0
    index -= 1
    while index >= 0 and text[index] == "\\":
        backslashes += 1
        index -= 1
    return backslashes % 2 == 1


def extract_boxed(text: str):
    """Return the LAST balanced ``\\boxed{...}`` content, or None."""
    text = text or ""
    matches = []
    search_from = 0
    marker = r"\boxed{"
    while (start := text.find(marker, search_from)) != -1:
        content_start = start + len(marker)
        depth = 1
        for index in range(content_start, len(text)):
            char = text[index]
            if char == "{" and not _is_escaped(text, index):
                depth += 1
            elif char == "}" and not _is_escaped(text, index):
                depth -= 1
                if depth == 0:
                    matches.append(text[content_start:index])
                    search_from = index + 1
                    break
        else:
            search_from = content_start
    return matches[-1] if matches else None


def _add_boxed(text: str) -> str:
    return f"\\boxed{{{text}}}"


def _messages(record) -> list:
    return record.get("root", {}).get("messages", [])


def answering_turn_texts(record) -> list:
    """The root's answering-turn texts to grade, in turn order.

    A record may declare which assistant turns carry a boxed answer via `answering_turns` (a list
    of message indices; the fixed harness sets [A2, A3], dropping the search turn A1 which has no
    answer). If absent (e.g. single-shot's 1-turn [user, assistant]), fall back to the single last
    assistant turn. The root writes the boxed answer itself, so these are exactly what we grade —
    no subagent text is ever graded."""
    msgs = _messages(record)
    idxs = record.get("answering_turns")
    if idxs is not None:
        return [msgs[i].get("content", "") or "" for i in idxs if 0 <= i < len(msgs)]
    for m in reversed(msgs):
        if m.get("role") == "assistant":
            return [m.get("content", "") or ""]
    return []


def final_answer_text(record) -> str:
    """The graded text for the FINAL, trajectory-level answer: the LAST answering turn."""
    texts = answering_turn_texts(record)
    return texts[-1] if texts else ""


def _math_equivalent(candidate: str, gold: str) -> bool:
    parsed_candidate = parse(_add_boxed(candidate), parsing_timeout=None)
    parsed_gold = parse(_add_boxed(str(gold)), parsing_timeout=None)
    return bool(verify(parsed_gold, parsed_candidate, timeout_seconds=None))


def _strip_structured_wrapper(text: str) -> str:
    text = text.strip()
    if len(text) >= 2 and text.startswith("$") and text.endswith("$"):
        text = text[1:-1].strip()
    elif (text.startswith(r"\(") and text.endswith(r"\)")) or (text.startswith(r"\[") and text.endswith(r"\]")):
        text = text[2:-2].strip()

    text = _SIZING_COMMAND_RE.sub("", text).strip()
    text = text.replace(r"\{", "{").replace(r"\}", "}")
    if len(text) < 2 or (text[0], text[-1]) not in {("(", ")"), ("[", "]"), ("{", "}")}:
        return text

    stack = []
    pairs = {")": "(", "]": "[", "}": "{"}
    for index, char in enumerate(text):
        if char in "([{":
            stack.append(char)
        elif char in ")]}":
            if not stack or stack.pop() != pairs[char]:
                return text
            if not stack:
                return text[1:-1].strip() if index == len(text) - 1 else text
    return text


def _split_structured_answer(text: str) -> list[str] | None:
    """Split one comma-separated pair/set while respecting nested LaTeX delimiters."""
    text = _strip_structured_wrapper(str(text))
    if not text:
        return []

    parts = []
    start = 0
    stack = []
    pairs = {")": "(", "]": "[", "}": "{"}
    for index, char in enumerate(text):
        if char in "([{":
            stack.append(char)
        elif char in ")]}":
            if not stack or stack.pop() != pairs[char]:
                return None
        elif char == "," and not stack and not _is_escaped(text, index):
            part = text[start:index].strip()
            if not part:
                return None
            parts.append(part)
            start = index + 1
    if stack:
        return None
    final_part = text[start:].strip()
    if not final_part:
        return None
    parts.append(final_part)
    return parts


def _ordered_pair_equivalent(candidate: str, gold: str) -> bool:
    candidate_parts = _split_structured_answer(candidate)
    gold_parts = _split_structured_answer(gold)
    if candidate_parts is None or gold_parts is None:
        return False
    if len(candidate_parts) != 2 or len(gold_parts) != 2:
        return False
    return all(
        _math_equivalent(candidate_part, gold_part) for candidate_part, gold_part in zip(candidate_parts, gold_parts)
    )


def _has_perfect_matching(candidate_parts: list[str], gold_parts: list[str]) -> bool:
    if len(candidate_parts) != len(gold_parts):
        return False
    matches = [
        [gold_index for gold_index, gold_part in enumerate(gold_parts) if _math_equivalent(candidate_part, gold_part)]
        for candidate_part in candidate_parts
    ]
    if any(not options for options in matches):
        return False

    matches.sort(key=len)

    def search(index: int, used: set[int]) -> bool:
        if index == len(matches):
            return True
        return any(gold_index not in used and search(index + 1, used | {gold_index}) for gold_index in matches[index])

    return search(0, set())


def _expand_bounded_plus_minus(parts: list[str]) -> list[str] | None:
    r"""Expand one finite ``\pm`` expression into its positive and negative members."""
    expanded = []
    for part in parts:
        if r"\mp" in part:
            return None
        count = part.count(r"\pm")
        if count == 0:
            expanded.append(part)
            continue
        if count != 1:
            return None
        prefix, suffix = part.split(r"\pm")
        if not suffix.strip():
            return None
        expanded.extend((f"{prefix}+{suffix}", f"{prefix}-{suffix}"))
    return expanded


def _unordered_set_equivalent(candidate: str, gold: str) -> bool:
    candidate_parts = _split_structured_answer(candidate)
    gold_parts = _split_structured_answer(gold)
    if candidate_parts is None or gold_parts is None:
        return False
    candidate_parts = _expand_bounded_plus_minus(candidate_parts)
    gold_parts = _expand_bounded_plus_minus(gold_parts)
    if candidate_parts is None or gold_parts is None:
        return False
    return _has_perfect_matching(candidate_parts, gold_parts)


def _normalize_inequality_operand(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value)
    for token in (
        r"\left",
        r"\right",
        r"\,",
        r"\!",
        r"\;",
        r"\:",
        r"\quad",
        r"\qquad",
        r"\cdot",
    ):
        normalized = normalized.replace(token, "")
    normalized = re.sub(r"\\(?:mathrm|operatorname)\{([^{}]+)\}", r"\1", normalized)
    normalized = normalized.replace("*", "")
    return "".join(character for character in normalized if not character.isspace())


def _inequality_relations(value: str) -> frozenset[tuple[str, str, str]] | None:
    cleaned = value.strip().strip("$")
    for token in (
        r"\left",
        r"\right",
        r"\,",
        r"\!",
        r"\;",
        r"\:",
        r"\quad",
        r"\qquad",
    ):
        cleaned = cleaned.replace(token, "")
    while len(cleaned) >= 2 and (cleaned[0], cleaned[-1]) in {
        ("(", ")"),
        ("[", "]"),
        ("{", "}"),
    }:
        cleaned = cleaned[1:-1].strip()
    parts = _INEQUALITY_OPERATOR_RE.split(cleaned)
    if len(parts) < 3 or len(parts) % 2 == 0:
        return None
    operands = [_normalize_inequality_operand(part) for part in parts[::2]]
    operators = parts[1::2]
    if any(not operand for operand in operands):
        return None
    relations = set()
    for left, operator, right in zip(operands[:-1], operators, operands[1:], strict=True):
        if operator in {">", r"\gt", r"\ge", r"\geq", ">=", "≥"}:
            left, right = right, left
        if operator in {r"\le", r"\leq", r"\ge", r"\geq", "<=", ">=", "≤", "≥"}:
            relation = "<="
        elif operator in {"<", ">", r"\lt", r"\gt"}:
            relation = "<"
        else:
            relation = "="
            left, right = sorted((left, right))
        relations.add((left, relation, right))
    return frozenset(relations)


def _inequality_order_equivalent(candidate: str, gold: str) -> bool:
    candidate_relations = _inequality_relations(candidate)
    gold_relations = _inequality_relations(gold)
    return candidate_relations is not None and gold_relations is not None and candidate_relations == gold_relations


def _validate_answer_schema(answer_schema: str | None, gold: str) -> None:
    if answer_schema is None:
        return
    if answer_schema not in _SUPPORTED_ANSWER_SCHEMAS:
        supported = ", ".join(sorted(_SUPPORTED_ANSWER_SCHEMAS))
        raise ValueError(f"unsupported answer_schema {answer_schema!r}; expected one of: {supported}")
    if answer_schema == "aime_integer_3digit" and _AIME_INTEGER_RE.fullmatch(str(gold)) is None:
        raise ValueError(f"aime_integer_3digit gold must be exactly three ASCII digits, got {gold!r}")
    if answer_schema in {"ordered_pair", "unordered_set"}:
        parts = _split_structured_answer(gold)
        invalid_size = not parts or (answer_schema == "ordered_pair" and len(parts) != 2)
        if parts is None or invalid_size:
            raise ValueError(f"malformed {answer_schema} gold: {gold!r}")
    if answer_schema == "inequality_order" and _inequality_relations(gold) is None:
        raise ValueError(f"malformed inequality_order gold: {gold!r}")


def _grade_one_detailed(candidate_text: str, gold: str, answer_schema: str | None = None) -> dict:
    """Grade one answer and preserve unresolved parser/evaluator failures."""
    _validate_answer_schema(answer_schema, gold)
    extracted = extract_boxed(candidate_text)
    if extracted is None:
        return {"correct": False, "status": "no_box", "error": None}
    try:
        if answer_schema == "aime_integer_3digit":
            candidate = extracted.strip()
            correct = _AIME_CANDIDATE_RE.fullmatch(candidate) is not None and int(candidate) == int(str(gold))
        elif answer_schema == "ordered_pair":
            correct = _ordered_pair_equivalent(extracted, str(gold))
        elif answer_schema == "unordered_set":
            correct = _unordered_set_equivalent(extracted, str(gold))
        elif answer_schema == "inequality_order":
            correct = _inequality_order_equivalent(extracted, str(gold))
        elif answer_schema == "text_exact":
            correct = " ".join(extracted.casefold().split()) == " ".join(str(gold).casefold().split())
        else:
            correct = _math_equivalent(extracted, str(gold))
    except Exception as exc:  # noqa: BLE001 - confirmatory mode must preserve the failure
        return {
            "correct": None,
            "status": "parse_error",
            "error": f"{type(exc).__name__}: {exc}",
        }
    return {
        "correct": bool(correct),
        "status": "correct" if correct else "incorrect",
        "error": None,
    }


def grade_one(candidate_text: str, gold: str, answer_schema: str | None = None) -> bool:
    """Grade the last boxed answer according to ``answer_schema``.

    Module-level (picklable) so it runs in a Pebble worker. Constructs nothing
    stateful; math_verify internal timeouts disabled (Pebble owns the timeout).
    Schema-less legacy rows retain the original scalar ``math_verify`` behavior.
    Parser/evaluator failures retain the legacy ``False`` result; use
    ``grade_records(..., confirmatory=True)`` to fail closed on those failures.
    """
    return _grade_one_detailed(candidate_text, gold, answer_schema)["correct"] is True


def grade_records(records, timeout_seconds=8.0, max_workers=8, confirmatory=False):
    """Grade every rollout record in place.

    Grades EACH answering turn (see `answering_turn_texts`) into `reward_list` (1.0/0.0, in turn
    order) with a parallel `has_box_list`. Trajectory-level correctness is the LAST turn, so
    `reward` = reward_list[-1] and `has_box` = has_box_list[-1] are also set as convenience scalars
    (single-shot's one answering turn gives a length-1 list, so reward == reward_list[-1]).

    The graded text is always the ROOT's own boxed answer; no subagent text is ever graded. Uses
    Pebble for per-task kill-on-timeout. Legacy mode maps any timeout/error to 0.0. Confirmatory
    mode records per-turn grading statuses/errors, represents unresolved rewards as None, and
    raises UnresolvedGradingError after annotating all records. Returns the same list (mutated)
    when every turn is resolved.
    """
    from concurrent.futures import TimeoutError as FuturesTimeoutError

    from pebble import ProcessExpired, ProcessPool

    # Flat task list: one grading task per (record, answering-turn). `spans[i]` = the slice of
    # `jobs` belonging to record i, so results regroup into per-record reward_lists.
    jobs = []  # (candidate_text, gold, answer_schema)
    spans = []  # (start, end) into jobs, per record
    for r in records:
        gold = str(r["answer"])
        answer_schema = r.get("answer_schema")
        _validate_answer_schema(answer_schema, gold)
        texts = answering_turn_texts(r)
        start = len(jobs)
        jobs.extend((t, gold, answer_schema) for t in texts)
        spans.append((start, len(jobs)))
    if not jobs:
        return records

    results = [False] * len(jobs)
    detailed_results = [None] * len(jobs) if confirmatory else None
    worker = _grade_one_detailed if confirmatory else grade_one
    # One worker per job at most: a pool of 8 to grade 4 answers costs more in fork than it saves,
    # and small shards are the common case at the tail of a run.
    with ProcessPool(max_workers=max(1, min(max_workers, len(jobs)))) as pool:
        futures = {pool.schedule(worker, args=job, timeout=timeout_seconds): k for k, job in enumerate(jobs)}
        for done, fut in enumerate(list(futures.keys()), start=1):
            k = futures[fut]
            try:
                result = fut.result()
                if confirmatory:
                    expected_correctness = {
                        "correct": True,
                        "incorrect": False,
                        "no_box": False,
                        "parse_error": None,
                    }
                    status = result.get("status") if isinstance(result, dict) else None
                    if (
                        not isinstance(status, str)
                        or status not in expected_correctness
                        or result.get("correct") is not expected_correctness[status]
                        or "error" not in result
                    ):
                        result = {
                            "correct": None,
                            "status": "worker_error",
                            "error": f"invalid worker result: {result!r}",
                        }
                    detailed_results[k] = result
                else:
                    results[k] = bool(result)
            except FuturesTimeoutError as exc:
                if confirmatory:
                    detailed_results[k] = {
                        "correct": None,
                        "status": "timeout",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                else:
                    results[k] = False
            except ProcessExpired as exc:
                if confirmatory:
                    detailed_results[k] = {
                        "correct": None,
                        "status": "worker_error",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                else:
                    results[k] = False
            except Exception as exc:  # noqa: BLE001 - confirmatory mode preserves worker failures
                if confirmatory:
                    detailed_results[k] = {
                        "correct": None,
                        "status": "worker_error",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                else:
                    results[k] = False
            if done % 500 == 0:
                print(f"  graded {done}/{len(jobs)}")

    unresolved = []
    for record_index, (r, (start, end)) in enumerate(zip(records, spans)):
        if confirmatory:
            record_results = detailed_results[start:end]
            reward_list = [
                1.0 if result["correct"] is True else 0.0 if result["correct"] is False else None
                for result in record_results
            ]
            status_list = [result["status"] for result in record_results]
            error_list = [result["error"] for result in record_results]
            r["grading_status_list"] = status_list
            r["grading_error_list"] = error_list
            r["grading_status"] = status_list[-1] if status_list else None
            r["grading_error"] = error_list[-1] if error_list else None
            for turn_index, result in enumerate(record_results):
                if result["status"] in _UNRESOLVED_GRADING_STATUSES:
                    unresolved.append(
                        {
                            "record_index": record_index,
                            "turn_index": turn_index,
                            "status": result["status"],
                            "error": result["error"],
                        }
                    )
        else:
            reward_list = [1.0 if results[k] else 0.0 for k in range(start, end)]
        has_box_list = [extract_boxed(jobs[k][0]) is not None for k in range(start, end)]
        r["reward_list"] = reward_list
        r["has_box_list"] = has_box_list
        # trajectory-level convenience scalars = last answering turn (0.0/False if no turns)
        r["reward"] = reward_list[-1] if reward_list else 0.0
        r["has_box"] = has_box_list[-1] if has_box_list else False
    if unresolved:
        raise UnresolvedGradingError(unresolved)
    return records


def _summarize_records(records):
    by_problem = defaultdict(list)
    for r in records:
        by_problem[r["problem_id"]].append(bool(r.get("reward", 0.0)))

    per_problem = {}
    for pid, cs in by_problem.items():
        k = len(cs)
        per_problem[pid] = {
            "n": k,
            "avg@k": sum(cs) / k if k else 0.0,
            "pass@k": 1.0 if any(cs) else 0.0,
        }
    n_prob = len(per_problem) or 1
    overall = {
        "num_problems": len(per_problem),
        "num_rollouts": sum(v["n"] for v in per_problem.values()),
        "avg@k": sum(v["avg@k"] for v in per_problem.values()) / n_prob,
        "pass@k": sum(v["pass@k"] for v in per_problem.values()) / n_prob,
    }
    return overall, per_problem


def compute_metrics(records):
    """Return overall, per-problem, and available provenance-sliced metrics."""
    overall, per_problem = _summarize_records(records)
    slices = {}
    for field in ("source", "split", "topic"):
        values = sorted({record[field] for record in records if record.get(field) is not None})
        if not values:
            continue
        slices[field] = {
            str(value): _summarize_records([record for record in records if record.get(field) == value])[0]
            for value in values
        }
    if slices:
        overall["slices"] = slices
    return overall, per_problem


def read_jsonl(path: Path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def main():
    ap = argparse.ArgumentParser(description="Grade delegation-synthesis rollouts (unified JSONL).")
    ap.add_argument("--input", type=Path, required=True, help="rollouts JSONL from generate.py")
    ap.add_argument("--output", type=Path, default=None, help="graded JSONL (default: in place)")
    ap.add_argument(
        "--metrics_output",
        type=Path,
        default=None,
        help="metrics JSON (default: <output>.metrics.json)",
    )
    ap.add_argument("--timeout_seconds", type=float, default=8.0)
    ap.add_argument("--max_workers", type=int, default=8)
    ap.add_argument(
        "--confirmatory",
        action="store_true",
        help="fail closed on parser, timeout, or worker grading failures",
    )
    args = ap.parse_args()

    records = read_jsonl(args.input)
    grade_records(
        records,
        args.timeout_seconds,
        args.max_workers,
        confirmatory=args.confirmatory,
    )
    overall, per_problem = compute_metrics(records)

    out_path = args.output or args.input
    write_jsonl(out_path, records)
    metrics_path = args.metrics_output or out_path.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps({"overall": overall, "per_problem": per_problem}, indent=2))

    print("=== overall ===")
    for k, v in overall.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    print(f"Saved graded records -> {out_path}")
    print(f"Saved metrics        -> {metrics_path}")


if __name__ == "__main__":
    main()
