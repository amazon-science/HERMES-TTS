"""Build a hash-pinned, reviewed math dataset from JSON sources.

The policy file makes every correction, exclusion, and quality-flag decision
explicit. Unreviewed quality flags, duplicate prompts, source hash drift, and
reference-dataset leakage fail the build.

The release does not ship the JSON sources; `data_curation/fetch_data.py` downloads
them and calls `curate_dataset` with `check_references=False`, because the reference
parquets are not released and each shipped manifest records the leakage check.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

QUALITY_PATTERNS = {
    "control_character": re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]"),
    "missing_visual": re.compile(
        r"!\[[^\]]*\]\([^)]+\)|"
        r"\[(?:asy|image|figure)\]|"
        r"</?asy>|"
        r"\\begin\{(?:asy|tikzpicture)\}|"
        r"\b(?:figure|diagram)\s+(?:above|below)\b|"
        r"\bshown\s+(?:above|below)\b",
        re.IGNORECASE,
    ),
    "replacement_character": re.compile("\ufffd"),
}


def normalize_prompt(prompt: str) -> str:
    """Return the conservative prompt key used for automatic deduplication."""
    return " ".join(unicodedata.normalize("NFKC", prompt).casefold().split())


def loose_prompt_fingerprint(prompt: str) -> str:
    """Return a punctuation-insensitive key used for reviewed leakage checks."""
    normalized = unicodedata.normalize("NFKC", prompt).casefold()
    return "".join(character for character in normalized if character.isalnum())


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def answer_review_content_sha256(problem: str, answer: str) -> str:
    """Bind an answer review to the exact canonical problem and answer strings."""
    payload = json.dumps(
        {"answer": answer, "problem": problem},
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _load_json_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, list) or not all(isinstance(row, Mapping) for row in value):
        raise ValueError(f"expected a JSON list of objects: {path}")
    return [dict(row) for row in value]


def _prompt_from_parquet_row(row: Mapping[str, Any]) -> str:
    prompt = row.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        return prompt.strip()
    if not isinstance(prompt, Sequence) or isinstance(prompt, (str, bytes)):
        raise TypeError("parquet reference row has no supported prompt")
    user_messages = [
        str(message["content"]).strip()
        for message in prompt
        if isinstance(message, Mapping)
        and str(message.get("role", "")).casefold() == "user"
        and str(message.get("content", "")).strip()
    ]
    if not user_messages:
        raise ValueError("parquet reference row has no user prompt")
    return user_messages[-1]


def quality_flags(problem: str, answer: str) -> list[str]:
    """Return deterministic review flags; flags do not imply automatic exclusion."""
    flags = [name for name, pattern in QUALITY_PATTERNS.items() if pattern.search(problem)]
    if problem.count("$") % 2:
        flags.append("unmatched_dollar")
    if problem.count("{") != problem.count("}"):
        flags.append("brace_imbalance")
    if not problem.strip():
        flags.append("empty_problem")
    if not answer.strip():
        flags.append("empty_answer")
    return sorted(flags)


def _policy_index(
    entries: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]],
    *,
    name: str,
) -> dict[tuple[str, str], Mapping[str, Any]]:
    if isinstance(entries, Mapping):
        flattened = []
        for source, source_entries in entries.items():
            if not isinstance(source_entries, Mapping):
                raise TypeError(f"{name} mapping for {source} must be an object")
            for row_id, entry in source_entries.items():
                if not isinstance(entry, Mapping):
                    raise TypeError(f"{name} entry for {source}:{row_id} must be an object")
                flattened.append({"source": str(source), "id": str(row_id), **dict(entry)})
        entries = flattened
    indexed = {}
    for entry in entries:
        source = str(entry.get("source", ""))
        row_id = str(entry.get("id", ""))
        key = (source, row_id)
        if not source or not row_id:
            raise ValueError(f"{name} entry requires source and id: {entry}")
        if key in indexed:
            raise ValueError(f"duplicate {name} entry for {source}:{row_id}")
        indexed[key] = entry
    return indexed


def _load_reference_prompts(
    references: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    by_loose_prompt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    files = []
    for reference in references:
        path = Path(str(reference["path"]))
        expected_hash = str(reference["sha256"])
        actual_hash = file_sha256(path)
        if actual_hash != expected_hash:
            raise ValueError(f"reference hash mismatch for {path}: {actual_hash} != {expected_hash}")
        kind = str(reference.get("kind", path.suffix.removeprefix(".")))
        if kind == "json":
            prompts = [str(row["problem"]) for row in _load_json_rows(path)]
        elif kind == "parquet":
            prompts = [_prompt_from_parquet_row(row) for row in pq.read_table(path).to_pylist()]
        else:
            raise ValueError(f"unsupported reference kind {kind!r}: {path}")
        for index, prompt in enumerate(prompts):
            by_loose_prompt[loose_prompt_fingerprint(prompt)].append({"path": str(path), "row_index": index})
        files.append(
            {
                "path": str(path),
                "kind": kind,
                "rows": len(prompts),
                "sha256": actual_hash,
            }
        )
    return by_loose_prompt, files


def curate_dataset(
    policy_path: str | Path,
    output_path: str | Path,
    manifest_path: str | Path,
    *,
    check_references: bool = True,
) -> dict[str, Any]:
    """Apply a curation policy and write canonical JSON plus a manifest."""
    policy_file = Path(policy_path)
    output_file = Path(output_path)
    manifest_file = Path(manifest_path)
    with policy_file.open(encoding="utf-8") as handle:
        policy = json.load(handle)
    if policy.get("format_version") != 1:
        raise ValueError("policy format_version must be 1")

    corrections = list(policy.get("corrections", []))
    exclusions = _policy_index(policy.get("exclusions", []), name="exclusion")
    reviews = _policy_index(policy.get("quality_reviews", []), name="quality review")
    annotations = _policy_index(policy.get("annotations", []), name="annotation")
    required_annotations = [str(field) for field in policy.get("required_annotations", [])]
    supported_annotations = {"answer_schema", "topic"}
    unsupported_annotations = sorted(set(required_annotations) - supported_annotations)
    if unsupported_annotations:
        raise ValueError(f"unsupported required annotations: {unsupported_annotations}")
    correction_keys = set()
    correction_counts: Counter[str] = Counter()
    source_files = []
    answer_review_file = None
    output_rows = []
    source_row_counts: Counter[str] = Counter()
    excluded_counts: Counter[str] = Counter()

    for source in policy.get("sources", []):
        alias = str(source["name"])
        path = Path(str(source["path"]))
        expected_hash = str(source["sha256"])
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found; run `python data_curation/fetch_data.py` from src/")
        actual_hash = file_sha256(path)
        if actual_hash != expected_hash:
            raise ValueError(f"source hash mismatch for {path}: {actual_hash} != {expected_hash}")
        rows = _load_json_rows(path)
        expected_rows = int(source["rows"])
        if len(rows) != expected_rows:
            raise ValueError(f"source row mismatch for {path}: {len(rows)} != {expected_rows}")
        source_files.append(
            {
                "name": alias,
                "path": str(path),
                "rows": len(rows),
                "sha256": actual_hash,
            }
        )
        seen_source_ids = set()
        for source_index, raw_row in enumerate(rows):
            source_id = str(raw_row.get("id", "")).strip()
            if not source_id:
                raise ValueError(f"{alias} row {source_index} has no id")
            if source_id in seen_source_ids:
                raise ValueError(f"duplicate source id {alias}:{source_id}")
            seen_source_ids.add(source_id)
            source_row_counts[alias] += 1
            key = (alias, source_id)
            if key in exclusions:
                excluded_counts[str(exclusions[key]["reason"])] += 1
                continue

            row = dict(raw_row)
            for correction_index, correction in enumerate(corrections):
                correction_key = (
                    str(correction.get("source", "")),
                    str(correction.get("id", "")),
                )
                if correction_key != key:
                    continue
                field = str(correction["field"])
                if field not in {"problem", "answer", "answer_type", "problem_type"}:
                    raise ValueError(f"unsupported correction field: {field}")
                current_value = row.get(field)
                if "edits" in correction:
                    # Several substring edits applied in order, each to a substring that occurs once.
                    if not isinstance(current_value, str):
                        raise TypeError(f"substring correction requires string field {field}")
                    for edit in correction["edits"]:
                        find = str(edit["find"])
                        if current_value.count(find) != 1:
                            raise ValueError(
                                f"correction substring count is not one for {alias}:{source_id} field {field}"
                            )
                        current_value = current_value.replace(find, str(edit["replacement"]), 1)
                    row[field] = current_value
                elif "find" in correction:
                    if not isinstance(current_value, str):
                        raise TypeError(f"substring correction requires string field {field}")
                    find = str(correction["find"])
                    if current_value.count(find) != 1:
                        raise ValueError(f"correction substring count is not one for {alias}:{source_id} field {field}")
                    row[field] = current_value.replace(find, str(correction["replacement"]), 1)
                elif "truncate_at" in correction:
                    if not isinstance(current_value, str):
                        raise TypeError(f"truncate correction requires string field {field}")
                    marker = str(correction["truncate_at"])
                    if current_value.count(marker) != 1:
                        raise ValueError(f"truncate marker count is not one for {alias}:{source_id} field {field}")
                    row[field] = current_value.split(marker, 1)[0].rstrip()
                else:
                    if current_value != correction["expected"]:
                        raise ValueError(f"correction precondition failed for {alias}:{source_id} field {field}")
                    row[field] = correction["replacement"]
                correction_keys.add(correction_index)
                correction_counts[field] += 1

            problem = str(row.get("problem", "")).strip()
            answer = str(row.get("answer", "")).strip()
            flags = quality_flags(problem, answer)
            review = reviews.get(key)
            if flags:
                if review is None:
                    raise ValueError(f"unreviewed quality flags for {alias}:{source_id}: {flags}")
                expected_flags = sorted(str(flag) for flag in review.get("flags", []))
                if flags != expected_flags:
                    raise ValueError(f"quality flags changed for {alias}:{source_id}: {flags} != {expected_flags}")
                if review.get("disposition") != "keep":
                    raise ValueError(f"quality review for retained row {alias}:{source_id} must have disposition=keep")
            elif review is not None:
                raise ValueError(f"stale quality review for unflagged row {alias}:{source_id}")

            canonical_id = f"{alias}:{source_id}"
            annotation = annotations.get(key, {})
            missing_annotations = [field for field in required_annotations if not annotation.get(field)]
            if missing_annotations:
                raise ValueError(f"missing annotations for {alias}:{source_id}: {missing_annotations}")
            answer_schema = str(annotation.get("answer_schema", "scalar_exact"))
            if "," in answer and "answer_schema" not in annotation:
                raise ValueError(f"non-scalar answer requires answer_schema for {alias}:{source_id}")
            problem_type = row.get("problem_type")
            output_rows.append(
                {
                    "id": canonical_id,
                    "source_id": source_id,
                    "source": str(row.get("source") or alias),
                    "split": alias,
                    "problem": problem,
                    "answer": answer,
                    "answer_type": str(row.get("answer_type", "math")),
                    "answer_schema": answer_schema,
                    **(
                        {
                            "problem_type": (
                                [str(value) for value in problem_type]
                                if isinstance(problem_type, list)
                                else str(problem_type)
                            )
                        }
                        if problem_type is not None
                        else {}
                    ),
                    **({"topic": str(annotation["topic"])} if annotation.get("topic") is not None else {}),
                }
            )

    unused_corrections = sorted(set(range(len(corrections))) - correction_keys)
    if unused_corrections:
        raise ValueError(f"unused corrections at indices: {unused_corrections}")

    present_keys = {(row["split"], row["source_id"]) for row in output_rows}
    stale_reviews = sorted(set(reviews) - present_keys)
    if stale_reviews:
        raise ValueError(f"unused quality reviews: {stale_reviews}")
    stale_annotations = sorted(set(annotations) - present_keys)
    if stale_annotations:
        raise ValueError(f"unused annotations: {stale_annotations}")

    answer_reviews = {}
    answer_review_spec = policy.get("answer_reviews")
    if answer_review_spec is not None:
        if not isinstance(answer_review_spec, Mapping):
            raise TypeError("answer_reviews must be an object")
        review_path = Path(str(answer_review_spec["path"]))
        expected_review_hash = str(answer_review_spec["sha256"])
        actual_review_hash = file_sha256(review_path)
        if actual_review_hash != expected_review_hash:
            raise ValueError(
                f"answer review hash mismatch for {review_path}: {actual_review_hash} != {expected_review_hash}"
            )
        with review_path.open(encoding="utf-8") as handle:
            answer_review_value = json.load(handle)
        if not isinstance(answer_review_value, Mapping):
            raise TypeError("answer review file must contain an object")
        answer_reviews = _policy_index(answer_review_value, name="answer review")
        answer_review_file = {
            "path": str(review_path),
            "sha256": actual_review_hash,
        }
    if policy.get("require_answer_reviews") and not answer_review_spec:
        raise ValueError("require_answer_reviews needs an answer_reviews file")

    for row in output_rows:
        key = (row["split"], row["source_id"])
        review = answer_reviews.get(key)
        # Without require_answer_reviews, a missing review skips ALL the review checks below, not just this one.
        if policy.get("require_answer_reviews") and review is None:
            raise ValueError(f"missing answer review for {row['id']}")
        if review is None:
            continue
        missing_review_fields = [
            field for field in ("content_sha256", "status") if not str(review.get(field, "")).strip()
        ]
        if missing_review_fields:
            raise ValueError(f"incomplete answer review for {row['id']}: {missing_review_fields}")
        if review["status"] != "verified":
            raise ValueError(f"answer review is not verified for {row['id']}: {review['status']}")
        expected_content_hash = str(review["content_sha256"])
        if not re.fullmatch(r"[0-9a-f]{64}", expected_content_hash):
            raise ValueError(f"invalid answer review content_sha256 for {row['id']}: {expected_content_hash!r}")
        actual_content_hash = answer_review_content_sha256(row["problem"], row["answer"])
        if actual_content_hash != expected_content_hash:
            raise ValueError(
                f"answer review content mismatch for {row['id']}: {actual_content_hash} != {expected_content_hash}"
            )
        row["answer_verified"] = True
    stale_answer_reviews = sorted(set(answer_reviews) - present_keys)
    if stale_answer_reviews:
        raise ValueError(f"unused answer reviews: {stale_answer_reviews}")

    normalized_groups: dict[str, list[str]] = defaultdict(list)
    loose_groups: dict[str, list[str]] = defaultdict(list)
    for row in output_rows:
        normalized_groups[normalize_prompt(row["problem"])].append(row["id"])
        loose_groups[loose_prompt_fingerprint(row["problem"])].append(row["id"])
    normalized_duplicates = [ids for ids in normalized_groups.values() if len(ids) > 1]
    loose_duplicates = [ids for ids in loose_groups.values() if len(ids) > 1]
    if normalized_duplicates or loose_duplicates:
        raise ValueError(f"duplicate prompts remain: normalized={normalized_duplicates}, loose={loose_duplicates}")

    reference_prompts, reference_files = (
        _load_reference_prompts(policy.get("references", [])) if check_references else ({}, [])
    )
    leakage = [
        {
            "id": row["id"],
            "references": reference_prompts[loose_prompt_fingerprint(row["problem"])],
        }
        for row in output_rows
        if loose_prompt_fingerprint(row["problem"]) in reference_prompts
    ]
    if leakage:
        raise ValueError(f"reference leakage remains: {leakage}")

    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(
        json.dumps(output_rows, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    manifest: dict[str, Any] = {
        "format_version": 1,
        "name": str(policy["name"]),
        "policy": {
            "path": str(policy_file),
            "sha256": file_sha256(policy_file),
        },
        "sources": source_files,
        "references": reference_files,
        "answer_reviews": answer_review_file,
        "settings": {
            "canonical_id": "SOURCE_NAME:SOURCE_ID",
            "deduplication": ("reject NFKC/case/whitespace or reviewed alphanumeric prompt matches"),
            "source_order_preserved": True,
            "unreviewed_quality_flags": "error",
            "reference_leakage": "error" if check_references else "not checked",
        },
        "summary": {
            "input_rows": sum(source_row_counts.values()),
            "output_rows": len(output_rows),
            "excluded_rows": sum(excluded_counts.values()),
            "corrections": sum(correction_counts.values()),
            "quality_reviews": len(reviews),
            "annotations": len(annotations),
            "answer_reviews": len(answer_reviews),
            "normalized_duplicate_groups": 0,
            "loose_duplicate_groups": 0,
            "reference_leakage_rows": 0,
        },
        "counts": {
            "input_by_source": dict(sorted(source_row_counts.items())),
            "excluded_by_reason": dict(sorted(excluded_counts.items())),
            "corrections_by_field": dict(sorted(correction_counts.items())),
            "output_by_split": dict(sorted(Counter(row["split"] for row in output_rows).items())),
            "output_by_topic": dict(sorted(Counter(row["topic"] for row in output_rows if "topic" in row).items())),
        },
        "output": {
            "path": str(output_file),
            "rows": len(output_rows),
            "sha256": file_sha256(output_file),
        },
    }
    manifest_file.parent.mkdir(parents=True, exist_ok=True)
    manifest_file.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        manifest = curate_dataset(args.policy, args.output, args.manifest)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"Wrote {manifest['summary']['output_rows']} reviewed rows to {manifest['output']['path']}")
    print(f"Manifest: {args.manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
