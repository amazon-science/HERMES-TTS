"""Build the final reviewed Reasoning Cache training release.

The source is train.parquet of the published Stage-I split, pinned in
rl/data/reasoning_cache_stage1_official.manifest.json. The decisions index first
drops duplicate, leaked and review-excluded source rows. It then restores a
systematic-conflict row when two reviews verify its gold or a tiebreak approves
it, unless the restoration sample audit rejects it. Validation prompt aliases
are removed before a difficulty-stratified subset is selected.

Run from src/. --download first fetches the pinned train and test parquet into
rl/data/ and checks their sha256. Each output must match its pinned
content_sha256, a digest of schema and rows that no pyarrow version changes.
The file sha256 differs by pyarrow version; the pyarrow 23.0.1 values are kept
as provenance and a mismatch is only reported.

    python data_curation/build_reasoning_cache_release.py --download \\
        --validation-json harness/datasets/curated/aime_validation_v1.json \\
        --validation-json harness/datasets/curated/hmmt_validation_v1.json \\
        --validation-json harness/datasets/curated/acereason60_indomain_v2.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import tempfile
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
STAGED_TRAINING = REPOSITORY_ROOT / "src"

SOURCE_MANIFEST = STAGED_TRAINING / "rl/data/reasoning_cache_stage1_official.manifest.json"
SOURCE_NAME = "reasoning_cache_stage1_train_official.parquet"
DEFAULT_SOURCE_DIR = STAGED_TRAINING / "rl/data"
DEFAULT_DECISIONS = STAGED_TRAINING / "data_curation/decisions/reasoning_cache_stage1.decisions.json"
DEFAULT_OUTPUT = STAGED_TRAINING / "rl/data/reasoning_cache_stage1_train_release.parquet"
DEFAULT_SUBSET_OUTPUT = STAGED_TRAINING / "rl/data/reasoning_cache_stage1_train_release_1k.parquet"
DEFAULT_AUDIT = DEFAULT_OUTPUT.with_suffix(".audit.json")
DEFAULT_EXPECTED_HASHES = {
    "source": "65554af08989824859fabb74145efd91f451bf0ad80a08e03edfc13e34a767bd",
    "decisions": "2581c82f82385cf2743c68f87bd70bb76be4ffa0390b365085f384abc0ba5f21",
    "validation_0": "f2d1a137ea842a7a7a764426a77a5c9d9afd0c1ec508f92d2aa1fed40373c010",
    "validation_1": "efcbc2b96b2978c6b55fe4f7142917dab2da681f304ba5e315878f2524922494",
    "validation_2": "29bf62605ee3aefdce14da8e39ce47152770359418c944a3b1c44b14ab880c52",
}
# content_sha256 of each output. The build fails on a mismatch.
EXPECTED_CONTENT_HASHES = {
    "maximal": "9db059d41025b43d5b42f89d018d39264156cbca27e467143587c90cd699ecba",
    "subset": "7070db1204ba81f89834c7015370140e0a953c21b8febeb9da7e4b8bf9fd8158",
}
# Provenance only: the file bytes pyarrow 23.0.1 wrote. Other versions differ in created_by.
REFERENCE_WRITER = "pyarrow 23.0.1"
REFERENCE_FILE_HASHES = {
    "maximal": "da4083df821e58180d63cc9409e5277994c2d2efca12662dd5e209e48d2bd0c5",
    "subset": "b84da2ef0768e342727d2912aec731467ce51d9587634094f8355b2ec0a9253d",
}
VERIFIED = "verified_gold"
NON_VERIFIED = {
    "confirmed_wrong_gold",
    "unusable_or_ambiguous",
    "unresolved_after_review",
}
FIRST_CLASSIFICATIONS = NON_VERIFIED | {VERIFIED}
CROSSCHECK_CLASSIFICATIONS = NON_VERIFIED | {
    "unresolved_after_crosscheck",
    VERIFIED,
}
TIEBREAK_CLASSIFICATIONS = NON_VERIFIED | {VERIFIED}
DROP_REASONS = {"duplicate", "eval_leakage", "reference_leakage", "review_exclusion"}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def text_sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _canonical_line(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode(
        "ascii"
    )


def content_sha256(table: pa.Table) -> str:
    """sha256 of the schema, its metadata and every row in order; the parquet writer does not enter it."""
    digest = hashlib.sha256()
    metadata = table.schema.metadata or {}
    digest.update(
        _canonical_line(
            {
                "fields": [[field.name, str(field.type), field.nullable] for field in table.schema],
                "metadata": {key.decode("utf-8"): value.decode("utf-8") for key, value in metadata.items()},
            }
        )
    )
    for row in table.to_pylist():
        digest.update(_canonical_line(row))
    return digest.hexdigest()


def normalize_prompt(prompt: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", prompt).casefold().split())


def loose_prompt_fingerprint(prompt: str) -> str:
    normalized = unicodedata.normalize("NFKC", prompt).casefold()
    return "".join(character for character in normalized if character.isalnum())


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPOSITORY_ROOT.resolve()))
    except ValueError:
        return str(path)


def _load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def download_source(destination: Path, manifest_path: Path = SOURCE_MANIFEST) -> None:
    """Fetch every file in the source manifest at its pinned revision and check its sha256."""
    from huggingface_hub import hf_hub_download

    manifest = _load_json(manifest_path)
    destination.mkdir(parents=True, exist_ok=True)
    for name, entry in manifest["files"].items():
        target = destination / name
        if target.exists() and file_sha256(target) == entry["sha256"]:
            continue
        cached = Path(
            hf_hub_download(
                manifest["dataset"],
                entry["source_filename"],
                repo_type="dataset",
                revision=manifest["revision"],
            )
        )
        actual = file_sha256(cached)
        if actual != entry["sha256"]:
            raise ValueError(f"{manifest['dataset']}/{entry['source_filename']} sha256 {actual} != {entry['sha256']}")
        shutil.copyfile(cached, target)


def _extract_problem(row: Mapping[str, Any]) -> str:
    prompt = row.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        return prompt
    if not isinstance(prompt, Sequence) or isinstance(prompt, (str, bytes)):
        raise TypeError("row has no supported prompt")
    user_messages = [
        str(message["content"])
        for message in prompt
        if isinstance(message, Mapping)
        and str(message.get("role", "")).casefold() == "user"
        and isinstance(message.get("content"), str)
    ]
    if not user_messages:
        raise ValueError("row has no user prompt")
    return user_messages[-1]


def _extract_reward(row: Mapping[str, Any]) -> float:
    reward_model = row.get("reward_model")
    if not isinstance(reward_model, Mapping) or "mean_reward" not in reward_model:
        raise ValueError("row has no reward_model.mean_reward")
    reward = float(reward_model["mean_reward"])
    if not math.isfinite(reward):
        raise ValueError(f"non-finite reward_model.mean_reward: {reward}")
    return reward


def _validation_problem(row: Any, path: Path, index: int) -> str:
    if isinstance(row, str) and row.strip():
        return row
    if not isinstance(row, Mapping):
        raise TypeError(f"{path}: validation row {index} is not an object or string")
    for key in ("problem", "question"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value
    try:
        return _extract_problem(row)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{path}: validation row {index} has no supported prompt") from error


def _validate_input_hashes(
    paths: Mapping[str, Path],
    expected_hashes: Mapping[str, str] | None,
    required_expected_names: set[str],
) -> dict[str, str]:
    actual = {name: file_sha256(path) for name, path in paths.items()}
    if expected_hashes is None:
        return actual
    missing = sorted(required_expected_names - set(expected_hashes))
    if missing:
        raise ValueError(f"missing expected hashes for inputs: {missing}")
    for name, expected in expected_hashes.items():
        if name in actual and actual[name] != expected:
            raise ValueError(f"input hash mismatch for {name}: {actual[name]} != {expected}")
    return actual


def _row_index(record: Mapping[str, Any], field: str, rows: int) -> int:
    index = record.get(field)
    if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < rows:
        raise ValueError(f"decision record {dict(record)} has no valid {field} in [0, {rows})")
    return index


def _category(record: Mapping[str, Any], field: str, allowed: set[str]) -> str:
    value = record.get(field)
    if value not in allowed:
        raise ValueError(f"decision record {dict(record)} has an unknown {field} category")
    return value


def _kept_source_rows(decisions: Mapping[str, Any], source_rows: int) -> list[int]:
    if decisions.get("format_version") != 1:
        raise ValueError("decisions format_version must be 1")
    if decisions.get("source_rows") != source_rows:
        raise ValueError(f"decisions index {decisions.get('source_rows')} source rows; source has {source_rows}")
    dropped = set()
    for record in decisions["dropped"]:
        row = _row_index(record, "source_row", source_rows)
        reasons = record.get("reasons")
        if not isinstance(reasons, list) or not reasons or not set(reasons) <= DROP_REASONS:
            raise ValueError(f"source row {row} has unknown drop reasons: {reasons}")
        if row in dropped:
            raise ValueError(f"duplicate drop for source row {row}")
        dropped.add(row)
    return [row for row in range(source_rows) if row not in dropped]


def _apply_decisions(
    records: Sequence[Mapping[str, Any]],
    clean_rows: int,
    *,
    expected_conflicts: int | None,
    expected_initial_verified: int | None,
    expected_jointly_verified: int | None,
    expected_verified_tiebreak_restored: int | None,
    expected_adverse_review_exclusions: int | None,
    expected_tiebreak_verified: int | None,
) -> tuple[set[int], set[int], dict[str, Any]]:
    """Re-derive every conflict decision from its review categories; return conflict and restored rows."""
    if expected_conflicts is not None and len(records) != expected_conflicts:
        raise ValueError(f"decisions index has {len(records)} conflicts; expected {expected_conflicts}")
    first: dict[int, str] = {}
    second: dict[int, str] = {}
    third: dict[int, str] = {}
    sample: dict[int, str] = {}
    for record in records:
        row = _row_index(record, "clean_row", clean_rows)
        if row in first:
            raise ValueError(f"duplicate conflict for clean row {row}")
        first[row] = _category(record, "first", FIRST_CLASSIFICATIONS)
        second[row] = _category(record, "second", CROSSCHECK_CLASSIFICATIONS)
        # A tiebreak exists exactly when the first two reviews disagree on verified_gold.
        disputed = (first[row] == VERIFIED) != (second[row] == VERIFIED)
        if disputed != ("third" in record):
            raise ValueError(f"clean row {row}: third review present iff the first two disagree")
        if disputed:
            third[row] = _category(record, "third", TIEBREAK_CLASSIFICATIONS)
        if "sample" in record:
            if first[row] != VERIFIED:
                raise ValueError(f"clean row {row}: the sample audit covers first-pass verified rows only")
            sample[row] = _category(record, "sample", TIEBREAK_CLASSIFICATIONS)

    initial_verified = {row for row, classification in first.items() if classification == VERIFIED}
    if expected_initial_verified is not None and len(initial_verified) != expected_initial_verified:
        raise ValueError(f"first pass has {len(initial_verified)} verified rows; expected {expected_initial_verified}")
    jointly_verified = {row for row in initial_verified if second[row] == VERIFIED}
    if expected_jointly_verified is not None and len(jointly_verified) != expected_jointly_verified:
        raise ValueError(
            f"two reviews verify {len(jointly_verified)} initially verified rows; expected {expected_jointly_verified}"
        )
    verified_disagreements = initial_verified - jointly_verified
    verified_tiebreak_restored = {row for row in verified_disagreements if third[row] == VERIFIED}
    if (
        expected_verified_tiebreak_restored is not None
        and len(verified_tiebreak_restored) != expected_verified_tiebreak_restored
    ):
        raise ValueError(
            "verified-disagreement tiebreaks approve "
            f"{len(verified_tiebreak_restored)} rows; expected "
            f"{expected_verified_tiebreak_restored}"
        )
    disputed_promotions = {
        row for row, classification in second.items() if classification == VERIFIED and row not in initial_verified
    }
    tiebreak_verified = {row for row in disputed_promotions if third[row] == VERIFIED}
    if expected_tiebreak_verified is not None and len(tiebreak_verified) != expected_tiebreak_verified:
        raise ValueError(f"tiebreaks approve {len(tiebreak_verified)} rows; expected {expected_tiebreak_verified}")

    initial_restored = jointly_verified | verified_tiebreak_restored
    restored_conflicts = initial_restored | tiebreak_verified
    adverse_sample_indices = {row for row, verdict in sample.items() if verdict != VERIFIED}
    adverse_review_exclusions = restored_conflicts & adverse_sample_indices
    restored_conflicts -= adverse_sample_indices
    initial_restored -= adverse_sample_indices
    agreement_restored = jointly_verified - adverse_sample_indices
    verified_tiebreak_restored_after_adverse = verified_tiebreak_restored - adverse_sample_indices
    if (
        expected_adverse_review_exclusions is not None
        and len(adverse_review_exclusions) != expected_adverse_review_exclusions
    ):
        raise ValueError(
            f"adverse sample reviews exclude {len(adverse_review_exclusions)} "
            f"restorations; expected {expected_adverse_review_exclusions}"
        )
    for record in records:
        expected = "restore" if record["clean_row"] in restored_conflicts else "drop"
        if record.get("decision") != expected:
            raise ValueError(f"clean row {record['clean_row']}: decision {record.get('decision')!r} != {expected!r}")

    conflict_rows = set(first)
    excluded_classifications = Counter(first[row] for row in conflict_rows - restored_conflicts)
    review_summary = {
        "ledger_conflicts": len(records),
        "initial_verified": len(initial_verified),
        "initial_verified_restored": len(initial_restored),
        "initial_verified_restored_by_agreement": len(agreement_restored),
        "initial_verified_restored_by_tiebreak": len(verified_tiebreak_restored_after_adverse),
        "initial_verified_excluded_after_crosscheck": len(initial_verified) - len(initial_restored),
        "verified_crosscheck_classification_counts": dict(
            sorted(Counter(second[row] for row in initial_verified).items())
        ),
        "verified_tiebreak_classification_counts": dict(
            sorted(Counter(third[row] for row in verified_disagreements).items())
        ),
        "restoration_sample_reviewed": len(sample),
        "restoration_sample_adverse": len(adverse_sample_indices),
        "adverse_review_exclusions": len(adverse_review_exclusions),
        "crosscheck_only_promotions": len(disputed_promotions),
        "tiebreak_verified_restored": len(tiebreak_verified),
        "restored_conflicts": len(restored_conflicts),
        "excluded_conflicts": len(records) - len(restored_conflicts),
        "excluded_initial_classifications": dict(sorted(excluded_classifications.items())),
    }
    return conflict_rows, restored_conflicts, review_summary


def _load_validation_prompts(
    paths: Sequence[Path],
) -> tuple[list[str], list[dict[str, Any]]]:
    prompts = []
    inputs = []
    for path in paths:
        value = _load_json(path)
        if not isinstance(value, list):
            raise TypeError(f"expected a JSON list in validation input: {path}")
        file_prompts = [_validation_problem(row, path, index) for index, row in enumerate(value)]
        prompts.extend(file_prompts)
        inputs.append(
            {
                "path": _display_path(path),
                "sha256": file_sha256(path),
                "rows": len(file_prompts),
            }
        )
    if not prompts:
        raise ValueError("validation JSON inputs contain no prompts")
    return prompts, inputs


def _exclude_validation_aliases(
    clean_rows: Sequence[Mapping[str, Any]],
    release_indices: Sequence[int],
    validation_prompts: Sequence[str],
) -> tuple[list[int], dict[str, Any]]:
    exact: dict[str, list[int]] = defaultdict(list)
    normalized: dict[str, list[int]] = defaultdict(list)
    loose: dict[str, list[int]] = defaultdict(list)
    row_normalized = {}
    for row_index in release_indices:
        problem = _extract_problem(clean_rows[row_index])
        normalized_problem = normalize_prompt(problem)
        loose_problem = loose_prompt_fingerprint(problem)
        if not loose_problem:
            raise ValueError(f"clean row {row_index} has an empty loose prompt fingerprint")
        exact[problem].append(row_index)
        normalized[normalized_problem].append(row_index)
        loose[loose_problem].append(row_index)
        row_normalized[row_index] = normalized_problem

    validation_loose: dict[str, set[str]] = defaultdict(set)
    for problem in validation_prompts:
        loose_key = loose_prompt_fingerprint(problem)
        if not loose_key:
            raise ValueError("validation prompt has an empty loose fingerprint")
        validation_loose[loose_key].add(normalize_prompt(problem))
    ambiguous_validation = {key: values for key, values in validation_loose.items() if len(values) > 1}
    if ambiguous_validation:
        key = min(ambiguous_validation)
        raise ValueError(f"ambiguous loose collision among validation prompts: {key}")

    matches: dict[int, set[str]] = defaultdict(set)
    for problem in validation_prompts:
        exact_key = problem
        normalized_key = normalize_prompt(problem)
        loose_key = loose_prompt_fingerprint(problem)
        loose_candidates = loose.get(loose_key, [])
        candidate_normalizations = {row_normalized[index] for index in loose_candidates}
        if len(candidate_normalizations) > 1:
            raise ValueError(
                f"ambiguous loose collision for validation fingerprint {loose_key}: "
                f"{len(candidate_normalizations)} training prompts"
            )
        for row_index in exact.get(exact_key, []):
            matches[row_index].add("exact")
        for row_index in normalized.get(normalized_key, []):
            matches[row_index].add("nfkc_case_whitespace")
        for row_index in loose_candidates:
            matches[row_index].add("loose")

    excluded = set(matches)
    kept = [index for index in release_indices if index not in excluded]
    exclusive_counts = Counter()
    for modes in matches.values():
        if "exact" in modes:
            exclusive_counts["exact"] += 1
        elif "nfkc_case_whitespace" in modes:
            exclusive_counts["nfkc_case_whitespace"] += 1
        else:
            exclusive_counts["loose"] += 1
    summary = {
        "prompts": len(validation_prompts),
        "unique_exact_prompts": len(set(validation_prompts)),
        "unique_nfkc_case_whitespace_prompts": len({normalize_prompt(prompt) for prompt in validation_prompts}),
        "unique_loose_prompts": len({loose_prompt_fingerprint(prompt) for prompt in validation_prompts}),
        "excluded_alias_closure_rows": len(excluded),
        "exclusive_match_counts": {
            key: exclusive_counts.get(key, 0) for key in ("exact", "nfkc_case_whitespace", "loose")
        },
        "excluded_clean_row_indices": sorted(excluded),
    }
    return kept, summary


def _decile_bins(rewards: Sequence[float]) -> list[int]:
    if not rewards:
        raise ValueError("cannot bin an empty release")
    bins = [0] * len(rewards)
    for rank, index in enumerate(sorted(range(len(rewards)), key=lambda item: (rewards[item], item))):
        bins[index] = min(9, rank * 10 // len(rewards))
    return bins


def _largest_remainder_allocations(bin_counts: Sequence[int], subset_size: int) -> list[int]:
    total = sum(bin_counts)
    if not 0 < subset_size <= total:
        raise ValueError(f"subset size {subset_size} is invalid for {total} release rows")
    allocations = [subset_size * count // total for count in bin_counts]
    remaining = subset_size - sum(allocations)
    order = sorted(
        range(len(bin_counts)),
        key=lambda index: (-(subset_size * bin_counts[index] % total), index),
    )
    for index in order[:remaining]:
        allocations[index] += 1
    if any(allocation > count for allocation, count in zip(allocations, bin_counts, strict=True)):
        raise AssertionError("largest-remainder allocation exceeded a stratum")
    return allocations


def _ks_statistic(left: Sequence[float], right: Sequence[float]) -> float:
    left_sorted = sorted(left)
    right_sorted = sorted(right)
    left_index = right_index = 0
    distance = 0.0
    for value in sorted(set(left_sorted) | set(right_sorted)):
        while left_index < len(left_sorted) and left_sorted[left_index] <= value:
            left_index += 1
        while right_index < len(right_sorted) and right_sorted[right_index] <= value:
            right_index += 1
        distance = max(
            distance,
            abs(left_index / len(left_sorted) - right_index / len(right_sorted)),
        )
    return distance


def _select_subset(
    clean_rows: Sequence[Mapping[str, Any]],
    release_indices: Sequence[int],
    subset_size: int,
    seed: str,
) -> tuple[list[int], dict[str, Any]]:
    rewards = [_extract_reward(clean_rows[index]) for index in release_indices]
    bins = _decile_bins(rewards)
    bin_counts = [bins.count(index) for index in range(10)]
    allocations = _largest_remainder_allocations(bin_counts, subset_size)
    selected_positions = []
    for bin_index, allocation in enumerate(allocations):
        candidates = [position for position, value in enumerate(bins) if value == bin_index]
        ranked = sorted(
            candidates,
            key=lambda position: (
                text_sha256(
                    f"{seed}\0"
                    f"{text_sha256(_extract_problem(clean_rows[release_indices[position]]))}\0"
                    f"{release_indices[position]}"
                ),
                release_indices[position],
            ),
        )
        selected_positions.extend(ranked[:allocation])
    selected_positions.sort()
    if len(selected_positions) != subset_size:
        raise AssertionError("deterministic subset selection returned the wrong size")
    subset_indices = [release_indices[position] for position in selected_positions]
    subset_rewards = [rewards[position] for position in selected_positions]
    subset_bin_counts = [sum(bins[position] == index for position in selected_positions) for index in range(10)]
    bin_tv = 0.5 * sum(
        abs(full_count / len(rewards) - subset_count / len(subset_rewards))
        for full_count, subset_count in zip(bin_counts, subset_bin_counts, strict=True)
    )
    full_mean = math.fsum(rewards) / len(rewards)
    subset_mean = math.fsum(subset_rewards) / len(subset_rewards)
    metrics = {
        "field": "reward_model.mean_reward",
        "decile_definition": "stable empirical rank by (mean_reward, release_position)",
        "selection": "largest-remainder allocation; SHA-256 rank within decile",
        "seed": seed,
        "full_mean": full_mean,
        "subset_mean": subset_mean,
        "mean_shift_subset_minus_full": subset_mean - full_mean,
        "ks_statistic": _ks_statistic(rewards, subset_rewards),
        "bin_total_variation": bin_tv,
        "full_decile_counts": bin_counts,
        "subset_decile_counts": subset_bin_counts,
        "largest_remainder_allocations": allocations,
    }
    return subset_indices, metrics


def _write_json_temp(path: Path, value: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            json.dump(value, handle, ensure_ascii=True, indent=2, sort_keys=True)
            handle.write("\n")
    except Exception:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise
    assert temp_path is not None
    return temp_path


def _write_parquet_temp(path: Path, table: pa.Table) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temp_path = Path(handle.name)
    try:
        pq.write_table(
            table,
            temp_path,
            compression="snappy",
            version="2.6",
            use_dictionary=True,
            write_statistics=True,
            data_page_version="1.0",
        )
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise
    return temp_path


def build_reasoning_cache_release(
    source_path: str | Path,
    decisions_path: str | Path,
    validation_json_paths: Sequence[str | Path],
    output_path: str | Path,
    subset_output_path: str | Path,
    audit_path: str | Path,
    *,
    expected_hashes: Mapping[str, str] | None = None,
    expected_content_hashes: Mapping[str, str] | None = None,
    reference_file_hashes: Mapping[str, str] | None = None,
    expected_clean_rows: int | None = None,
    expected_conflicts: int | None = None,
    expected_initial_verified: int | None = None,
    expected_jointly_verified: int | None = None,
    expected_verified_tiebreak_restored: int | None = None,
    expected_adverse_review_exclusions: int | None = None,
    expected_tiebreak_verified: int | None = None,
    expected_pre_validation_rows: int | None = None,
    subset_size: int = 1000,
    subset_seed: str = "reasoning-cache-release-v1",
) -> dict[str, Any]:
    """Apply the decisions index and atomically write the maximal and subset releases."""
    if not validation_json_paths:
        raise ValueError("at least one validation JSON is required before release outputs")

    source_file = Path(source_path)
    decisions_file = Path(decisions_path)
    validation_files = tuple(Path(path) for path in validation_json_paths)
    output_file = Path(output_path)
    subset_output_file = Path(subset_output_path)
    audit_file = Path(audit_path)

    required_paths = {"source": source_file, "decisions": decisions_file}
    all_paths = {
        **required_paths,
        **{f"validation_{index}": path for index, path in enumerate(validation_files)},
    }
    input_hashes = _validate_input_hashes(all_paths, expected_hashes, set(all_paths))

    source_table = pq.read_table(source_file)
    decisions = _load_json(decisions_file)
    kept_source_rows = _kept_source_rows(decisions, source_table.num_rows)
    table = source_table.take(pa.array(kept_source_rows, type=pa.int64()))
    clean_rows = table.to_pylist()
    if expected_clean_rows is not None and len(clean_rows) != expected_clean_rows:
        raise ValueError(f"clean input has {len(clean_rows)} rows; expected {expected_clean_rows}")
    conflict_clean_indices, restored_indices, review_summary = _apply_decisions(
        decisions["conflicts"],
        len(clean_rows),
        expected_conflicts=expected_conflicts,
        expected_initial_verified=expected_initial_verified,
        expected_jointly_verified=expected_jointly_verified,
        expected_verified_tiebreak_restored=expected_verified_tiebreak_restored,
        expected_adverse_review_exclusions=expected_adverse_review_exclusions,
        expected_tiebreak_verified=expected_tiebreak_verified,
    )

    pre_validation_indices = [
        index for index in range(len(clean_rows)) if index not in conflict_clean_indices or index in restored_indices
    ]
    if expected_pre_validation_rows is not None and len(pre_validation_indices) != expected_pre_validation_rows:
        raise ValueError(
            f"pre-validation release has {len(pre_validation_indices)} rows; expected {expected_pre_validation_rows}"
        )

    validation_prompts, validation_inputs = _load_validation_prompts(validation_files)
    release_indices, validation_summary = _exclude_validation_aliases(
        clean_rows, pre_validation_indices, validation_prompts
    )
    subset_indices, difficulty = _select_subset(clean_rows, release_indices, subset_size, subset_seed)

    maximal_table = table.take(pa.array(release_indices, type=pa.int64()))
    subset_table = table.take(pa.array(subset_indices, type=pa.int64()))
    if maximal_table.schema != table.schema or subset_table.schema != table.schema:
        raise AssertionError("output schema drift")

    input_manifest = {
        name: {"path": _display_path(path), "sha256": input_hashes[name]} for name, path in required_paths.items()
    }
    input_manifest["validation_json"] = validation_inputs
    audit: dict[str, Any] = {
        "format_version": 1,
        "builder": _display_path(Path(__file__)),
        "release_label": "no-known-audited-errors",
        "correctness_scope": (
            "Rows retained after the documented review policy; this is not a claim of exhaustive correctness."
        ),
        "policy": {
            "restore": [
                "first-pass verified_gold confirmed by a second verified_gold review",
                "first-pass verified_gold restored by a third verified_gold tiebreak",
                "crosscheck-only promotion with tiebreak verified_gold",
            ],
            "adverse_review_override": ("exclude any restoration rejected by the pinned deterministic sample audit"),
            "exclude": "all other systematic conflicts and validation prompt aliases",
            "validation_alias_keys": [
                "exact",
                "NFKC/case/whitespace",
                "loose alphanumeric",
            ],
            "ambiguous_loose_collision": "fail",
        },
        "inputs": input_manifest,
        "reviews": review_summary,
        "validation": validation_summary,
        "summary": {
            "clean_rows": len(clean_rows),
            "pre_validation_rows": len(pre_validation_indices),
            "validation_excluded_rows": len(pre_validation_indices) - len(release_indices),
            "maximal_rows": len(release_indices),
            "subset_rows": len(subset_indices),
        },
        "difficulty_stratification": difficulty,
        "outputs": {},
    }

    maximal_temp = subset_temp = audit_temp = None
    try:
        maximal_temp = _write_parquet_temp(output_file, maximal_table)
        subset_temp = _write_parquet_temp(subset_output_file, subset_table)
        temps = {"maximal": maximal_temp, "subset": subset_temp}
        # Digest what was written, read back, so the check covers the writer too.
        content_hashes = {name: content_sha256(pq.read_table(path)) for name, path in temps.items()}
        file_hashes = {name: file_sha256(path) for name, path in temps.items()}
        for name, expected in (expected_content_hashes or {}).items():
            if content_hashes[name] != expected:
                raise ValueError(f"{name} output content_sha256 {content_hashes[name]} != pinned {expected}")
        writer = f"pyarrow {pa.__version__}"
        audit["outputs"] = {
            "maximal": {
                "path": _display_path(output_file),
                "sha256": file_hashes["maximal"],
                "written_by": writer,
                "content_sha256": content_hashes["maximal"],
                "rows": maximal_table.num_rows,
                "columns": maximal_table.column_names,
                "schema": str(maximal_table.schema),
                "clean_row_indices_sha256": text_sha256(json.dumps(release_indices, separators=(",", ":"))),
            },
            "subset": {
                "path": _display_path(subset_output_file),
                "sha256": file_hashes["subset"],
                "written_by": writer,
                "content_sha256": content_hashes["subset"],
                "rows": subset_table.num_rows,
                "columns": subset_table.column_names,
                "schema": str(subset_table.schema),
                "clean_row_indices_sha256": text_sha256(json.dumps(subset_indices, separators=(",", ":"))),
            },
        }
        differing = [name for name, expected in (reference_file_hashes or {}).items() if file_hashes[name] != expected]
        if differing:
            checked = "; content_sha256 matches its pin" if expected_content_hashes else ""
            print(
                f"note: {', '.join(differing)} file sha256 differs from the {REFERENCE_WRITER} reference "
                f"(written by {writer}){checked}"
            )
        audit_temp = _write_json_temp(audit_file, audit)
        os.replace(maximal_temp, output_file)
        maximal_temp = None
        os.replace(subset_temp, subset_output_file)
        subset_temp = None
        os.replace(audit_temp, audit_file)
        audit_temp = None
    finally:
        for temp_path in (maximal_temp, subset_temp, audit_temp):
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
    return audit


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=DEFAULT_SOURCE_DIR,
        help=f"directory holding {SOURCE_NAME}",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="first fetch the manifest's pinned train and test parquet into --source-dir",
    )
    parser.add_argument("--decisions", type=Path, default=DEFAULT_DECISIONS)
    parser.add_argument(
        "--validation-json",
        action="append",
        type=Path,
        required=True,
        help="repeat for each held-out validation JSON",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--subset-output", type=Path, default=DEFAULT_SUBSET_OUTPUT)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.download:
        download_source(args.source_dir)
    audit = build_reasoning_cache_release(
        args.source_dir / SOURCE_NAME,
        args.decisions,
        args.validation_json,
        args.output,
        args.subset_output,
        args.audit,
        expected_hashes=DEFAULT_EXPECTED_HASHES,
        expected_content_hashes=EXPECTED_CONTENT_HASHES,
        reference_file_hashes=REFERENCE_FILE_HASHES,
        expected_clean_rows=5496,
        expected_conflicts=590,
        expected_initial_verified=319,
        expected_jointly_verified=272,
        expected_verified_tiebreak_restored=4,
        expected_adverse_review_exclusions=1,
        expected_tiebreak_verified=58,
        expected_pre_validation_rows=5239,
        subset_size=1000,
    )
    print(
        f"wrote {audit['summary']['maximal_rows']} maximal rows and "
        f"{audit['summary']['subset_rows']} subset rows; "
        f"excluded {audit['summary']['validation_excluded_rows']} validation aliases"
    )


if __name__ == "__main__":
    main()
