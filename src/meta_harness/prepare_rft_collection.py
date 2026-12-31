"""Prepare, select, audit, and release the RC-1K Hermes RFT collection.

The commands in this module are deterministic and fail closed:

  export       release Parquet -> generate_meta.py dataset JSON + provenance manifest
  select-w2    choose one correct and one incorrect W1 source for 100 sampled problems
  audit        prove exact emission-manifest x N rollout coverage
  audit-digest prove every selected W1 source has exactly one digest made with the RFT recipe
  build-rft    pool correct delegated W1/W2 root trajectories for RFT
  rebuild-bundle
               reproduce and verify a bundled release without external files

Generation and digesting remain in generate_meta.py and digest.py. This module deliberately does
not call a model or infer missing results.
"""

from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

RC1K_SHA256 = "b84da2ef0768e342727d2912aec731467ce51d9587634094f8355b2ec0a9253d"
RC1K_ROWS = 1000
FORMAT_VERSION = 1
RFT_DIGEST_MODEL_ID = "deepseek.v3.2"
RFT_DIGEST_TOKENIZER = "Qwen/Qwen3-4B-Instruct-2507"
RFT_DIGEST_TEMPLATE_ID = "digest_v1"
RFT_DIGEST_GEN_CAP = 2048
RFT_DIGEST_INPUT_CONTEXT_BUDGET = 24576
RFT_DIGEST_EOS_RESERVE = 2


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_sha256(value: Any) -> str:
    blob = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


def rank_key(seed: str, *parts: Any) -> str:
    payload = "\0".join([seed, *(str(p) for p in parts)])
    return hashlib.sha256(payload.encode()).hexdigest()


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)


def write_json(path: Path, value: Any, *, indent: int | None = 2) -> None:
    write_text_atomic(path, json.dumps(value, indent=indent, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    materialized = list(rows)
    text = serialize_jsonl(materialized)
    write_text_atomic(path, text)
    return len(materialized)


def serialize_jsonl(rows: Iterable[dict]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def _display_path(path: Path, root: Path | None) -> str:
    resolved = path.resolve()
    if root is None:
        return str(resolved)
    try:
        return resolved.relative_to(root.resolve()).as_posix()
    except ValueError as exc:
        raise SystemExit(f"{resolved} is outside source root {root.resolve()}") from exc


def load_jsonl_with_locations(
    patterns: Sequence[str],
    *,
    source_root: Path | None = None,
    window: str | None = None,
) -> tuple[list[dict], list[dict], list[dict]]:
    paths: list[Path] = []
    seen: set[Path] = set()
    for pattern in patterns:
        for raw in sorted(glob.glob(pattern)):
            path = Path(raw).resolve()
            if path not in seen:
                seen.add(path)
                paths.append(path)
    if not paths:
        raise SystemExit(f"no JSONL files matched: {list(patterns)}")

    records: list[dict] = []
    sources: list[dict] = []
    locations: list[dict] = []
    for path in paths:
        n = 0
        with path.open() as f:
            for line_no, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise SystemExit(f"{path}:{line_no}: invalid JSON: {exc}") from exc
                records.append(record)
                n += 1
                locations.append(
                    {
                        "source_path": _display_path(path, source_root),
                        "source_row": n,
                        "source_line": line_no,
                        "source_line_sha256": hashlib.sha256(line.encode()).hexdigest(),
                        "source_record_sha256": canonical_sha256(record),
                        "window": window,
                    }
                )
        sources.append(
            {
                "path": _display_path(path, source_root),
                "sha256": file_sha256(path),
                "rows": n,
            }
        )
    return records, sources, locations


def load_jsonl(patterns: Sequence[str]) -> tuple[list[dict], list[dict]]:
    records, sources, _ = load_jsonl_with_locations(patterns)
    return records, sources


def _extract_release_row(row: dict, index: int) -> tuple[str, str, float]:
    prompt = row.get("prompt")
    if not isinstance(prompt, list) or len(prompt) != 1:
        raise ValueError(f"row {index}: expected exactly one prompt message")
    message = prompt[0]
    if message.get("role") != "user" or not isinstance(message.get("content"), str):
        raise ValueError(f"row {index}: expected one string-valued user prompt")
    problem = message["content"].strip()
    reward_model = row.get("reward_model") or {}
    answer = reward_model.get("ground_truth")
    mean_reward = reward_model.get("mean_reward")
    if not problem or not isinstance(answer, str) or not answer.strip():
        raise ValueError(f"row {index}: empty problem or ground truth")
    if not isinstance(mean_reward, (int, float)):
        raise TypeError(f"row {index}: missing numeric mean_reward")
    return problem, answer.strip(), float(mean_reward)


def export_release(parquet_path: Path, output: Path, manifest_path: Path) -> dict:
    import pyarrow.parquet as pq

    source_sha = file_sha256(parquet_path)
    if source_sha != RC1K_SHA256:
        raise SystemExit(
            f"RC-1K hash mismatch: {source_sha}; expected {RC1K_SHA256}. Refusing to export an unpinned dataset."
        )
    table = pq.read_table(parquet_path)
    if table.num_rows != RC1K_ROWS:
        raise SystemExit(f"RC-1K row mismatch: {table.num_rows}; expected {RC1K_ROWS}")

    dataset: list[dict] = []
    metadata: list[dict] = []
    seen_ids: set[str] = set()
    seen_problems: set[str] = set()
    for index, row in enumerate(table.to_pylist()):
        problem, answer, mean_reward = _extract_release_row(row, index)
        problem_sha = hashlib.sha256(problem.encode()).hexdigest()
        problem_id = f"rc1k-{index:04d}-{problem_sha[:16]}"
        if problem_id in seen_ids or problem in seen_problems:
            raise SystemExit(f"row {index}: duplicate generated id or exact problem")
        seen_ids.add(problem_id)
        seen_problems.add(problem)
        dataset.append({"id": problem_id, "problem": problem, "answer": answer})
        metadata.append(
            {
                "id": problem_id,
                "release_row": index,
                "problem_sha256": problem_sha,
                "mean_reward": mean_reward,
            }
        )

    write_json(output, dataset, indent=2)
    output_sha = file_sha256(output)
    manifest = {
        "format_version": FORMAT_VERSION,
        "kind": "rc1k_meta_harness_export",
        "source": {
            "path": str(parquet_path.resolve()),
            "sha256": source_sha,
            "rows": table.num_rows,
            "schema": str(table.schema),
        },
        "id_algorithm": "rc1k-{zero_based_release_row:04d}-{sha256(problem_utf8)[:16]}",
        "output": {
            "path": str(output.resolve()),
            "sha256": output_sha,
            "rows": len(dataset),
        },
        "rows": metadata,
    }
    write_json(manifest_path, manifest)
    return manifest


def record_identity(record: dict) -> tuple[str, str, str, str, int, int]:
    harness = record.get("harness") or {}
    chain = record.get("chain") or {}
    return (
        str(harness.get("behavior_id") or harness.get("spec_id") or ""),
        str(harness.get("name") or ""),
        str(record.get("model") or ""),
        str(record.get("problem_id")),
        int(record.get("rollout_id", 0)),
        int(chain.get("link_index", -1)),
    )


def record_content_hash(record: dict) -> str:
    return canonical_sha256(
        {
            "problem": record.get("problem"),
            "answer": record.get("answer"),
            "root": record.get("root"),
            "subagents": record.get("subagents"),
            "reward": record.get("reward"),
            "reward_list": record.get("reward_list"),
        }
    )


def record_full_hash(record: dict) -> str:
    return canonical_sha256(record)


def record_duplicate_accounting(records: Sequence[dict]) -> dict[str, int]:
    groups: dict[tuple, list[str]] = collections.defaultdict(list)
    for record in records:
        groups[record_identity(record)].append(record_full_hash(record))

    duplicate_groups = {identity: hashes for identity, hashes in groups.items() if len(hashes) > 1}
    identical = 0
    conflicting = 0
    for hashes in duplicate_groups.values():
        if len(set(hashes)) == 1:
            identical += len(hashes) - 1
        else:
            conflicting += len(hashes) - 1
    return {
        "raw_records": len(records),
        "unique_records": len(groups),
        "duplicate_identities": len(duplicate_groups),
        "identical_duplicates": identical,
        "conflicting_duplicates": conflicting,
    }


def require_unique_records(
    records: Sequence[dict],
) -> tuple[list[dict], dict[str, int]]:
    accounting = record_duplicate_accounting(records)
    if accounting["duplicate_identities"]:
        raise SystemExit(
            "duplicate record identities rejected: " + ", ".join(f"{key}={value}" for key, value in accounting.items())
        )
    return sorted(records, key=record_identity), accounting


def dedupe_records(records: Sequence[dict]) -> list[dict]:
    """Compatibility name: duplicate identities are now always fatal, never deduplicated."""
    unique, _ = require_unique_records(records)
    return unique


def digest_source_key(record: dict) -> str:
    harness = record.get("harness") or {}
    chain = record.get("chain") or {}
    identity = {
        "run_id": str(record.get("run_id", "")),
        "behavior_id": str(harness.get("behavior_id", "")),
        "spec_id": str(harness.get("spec_id", "")),
        "spec_name": str(harness.get("name", "")),
        "model": str(record.get("model", "")),
        "problem_id": str(record.get("problem_id")),
        "rollout_id": record.get("rollout_id", 0),
        "chain_id": str(chain.get("chain_id", "")),
        "link_index": chain.get("link_index", ""),
    }
    return json.dumps(identity, sort_keys=True, separators=(",", ":"))


def digest_source_content_hash(record: dict) -> str:
    view = {
        "problem": record.get("problem"),
        "root": record.get("root"),
        "subagents": record.get("subagents"),
        "reward_list": record.get("reward_list"),
    }
    return hashlib.sha1(json.dumps(view, sort_keys=True).encode()).hexdigest()[:16]


def audit_digests(
    source_records: Sequence[dict],
    digest_records: Sequence[dict],
    source_files: Sequence[dict],
    digest_files: Sequence[dict],
    model_tag: str,
    total_context_length: int,
    tokenizer: Any | None = None,
) -> dict:
    expected_records = {digest_source_key(record): record for record in dedupe_records(source_records)}
    expected = {key: digest_source_content_hash(record) for key, record in expected_records.items()}
    expected_manifest_sources = {(str(Path(source["path"]).resolve()), source["sha256"]) for source in source_files}
    actual: dict[str, dict] = {}
    violations: list[str] = []
    run_manifests: list[dict] = []
    for digest_file in digest_files:
        output_path = Path(digest_file["path"])
        manifest_path = output_path.with_suffix(output_path.suffix + ".run_manifest.json")
        if not manifest_path.exists():
            violations.append(f"missing digest run manifest: {manifest_path}")
            continue
        try:
            run_manifest = json.loads(manifest_path.read_text())
        except json.JSONDecodeError as exc:
            violations.append(f"invalid digest run manifest {manifest_path}: {exc}")
            continue
        identity = run_manifest.get("identity") or {}
        model = identity.get("model") or {}
        budget = identity.get("digest") or {}
        if identity.get("backend") != "bedrock":
            violations.append(f"{manifest_path}: backend is not bedrock")
        if model.get("model_tag") != model_tag:
            violations.append(f"{manifest_path}: model_tag differs from {model_tag}")
        if model.get("model_id") != RFT_DIGEST_MODEL_ID:
            violations.append(f"{manifest_path}: model_id differs from {RFT_DIGEST_MODEL_ID}")
        if model.get("tokenizer_estimator") != RFT_DIGEST_TOKENIZER:
            violations.append(f"{manifest_path}: tokenizer_estimator differs from {RFT_DIGEST_TOKENIZER}")
        if (
            model.get("thinking") != "none"
            or model.get("send_sampling") is not False
            or model.get("use_think_tags") is not False
        ):
            violations.append(f"{manifest_path}: digest generation mode differs from the RFT recipe")
        if (
            budget.get("template_id") != RFT_DIGEST_TEMPLATE_ID
            or budget.get("gen_cap") != RFT_DIGEST_GEN_CAP
            or budget.get("input_context_budget") != RFT_DIGEST_INPUT_CONTEXT_BUDGET
            or budget.get("total_context_length") != total_context_length
            or budget.get("eos_reserve") != RFT_DIGEST_EOS_RESERVE
        ):
            violations.append(f"{manifest_path}: digest budget differs from the RFT recipe")
        manifest_sources = {
            (str(Path(source.get("path", "")).resolve()), source.get("sha256"))
            for source in identity.get("sources") or []
        }
        if manifest_sources != expected_manifest_sources:
            violations.append(f"{manifest_path}: source paths/hashes differ from the selected W1 sources")
        canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"))
        if run_manifest.get("identity_hash") != hashlib.sha256(canonical.encode()).hexdigest():
            violations.append(f"{manifest_path}: identity_hash is inconsistent")
        run_manifests.append({"path": str(manifest_path), "sha256": file_sha256(manifest_path)})
    for record in digest_records:
        key = record.get("source_key")
        if not key:
            violations.append("digest record is missing source_key")
            continue
        if key in actual:
            violations.append(f"duplicate digest source_key: {key[:160]}")
            continue
        actual[key] = record
        if record.get("source_content_hash") != expected.get(key):
            violations.append(f"digest source content hash differs for source_key: {key[:160]}")
        digest = record.get("digest") or {}
        text = digest.get("text")
        if not isinstance(text, str) or not text:
            violations.append(f"empty digest text for source_key: {key[:160]}")
            continue
        expected_digest_id = hashlib.sha1(text.encode()).hexdigest()[:12]
        if digest.get("digest_id") != expected_digest_id:
            violations.append(f"digest_id is inconsistent for source_key: {key[:160]}")
        if digest.get("model") != model_tag:
            violations.append(f"digest model {digest.get('model')!r} != {model_tag!r}")
        if digest.get("template_id") != RFT_DIGEST_TEMPLATE_ID:
            violations.append(f"digest template_id differs from {RFT_DIGEST_TEMPLATE_ID}")
        if digest.get("total_context_length") != total_context_length:
            violations.append(
                f"digest total_context_length={digest.get('total_context_length')!r}, expected {total_context_length}"
            )
        prompt_tokens = digest.get("prompt_tokens")
        output_tokens = digest.get("output_tokens")
        gen_cap = digest.get("gen_cap")
        eos_reserve = digest.get("eos_reserve")
        if not all(
            isinstance(value, int) and value > 0 for value in (prompt_tokens, output_tokens, gen_cap, eos_reserve)
        ):
            violations.append(f"digest has missing/non-positive token accounting: {digest!r}")
            continue
        if gen_cap != 2048 or eos_reserve != 2:
            violations.append(f"digest budget differs from RFT recipe: gen_cap={gen_cap}, eos_reserve={eos_reserve}")
        reserved = prompt_tokens + gen_cap + eos_reserve
        actual_total = prompt_tokens + output_tokens + eos_reserve
        if digest.get("reserved_total_tokens") != reserved:
            violations.append("digest reserved_total_tokens is inconsistent")
        if digest.get("actual_total_tokens") != actual_total:
            violations.append("digest actual_total_tokens is inconsistent")
        if reserved > total_context_length:
            violations.append(f"digest reserved request budget {reserved} exceeds {total_context_length}")
        if actual_total > total_context_length:
            violations.append(f"digest actual request budget {actual_total} exceeds {total_context_length}")
        if digest.get("tokenizer_estimator") != RFT_DIGEST_TOKENIZER:
            violations.append(f"digest tokenizer_estimator differs from {RFT_DIGEST_TOKENIZER}")
        prompt_sha256 = digest.get("prompt_sha256")
        if (
            not isinstance(prompt_sha256, str)
            or len(prompt_sha256) != 64
            or any(character not in "0123456789abcdef" for character in prompt_sha256)
        ):
            violations.append("digest is missing a valid prompt_sha256")
        if tokenizer is not None and key in expected_records:
            from digest import _digest_prompt
            from spec import DigestSpec

            source = expected_records[key]
            previous_digest = (source.get("chain") or {}).get("incoming_digest", "")
            reconstructed_prompt, reconstructed = _digest_prompt(
                source,
                previous_digest,
                DigestSpec(
                    enabled=True,
                    template_id=RFT_DIGEST_TEMPLATE_ID,
                    gen_cap=RFT_DIGEST_GEN_CAP,
                    input_context_budget=RFT_DIGEST_INPUT_CONTEXT_BUDGET,
                ),
                tokenizer,
                False,
                total_context_length=total_context_length,
                eos_reserve=RFT_DIGEST_EOS_RESERVE,
            )
            reconstructed_prompt_tokens = len(tokenizer(reconstructed_prompt, add_special_tokens=False)["input_ids"])
            reconstructed_output_tokens = len(tokenizer(text, add_special_tokens=False)["input_ids"])
            reconstructed_prompt_sha256 = hashlib.sha256(reconstructed_prompt.encode()).hexdigest()
            if prompt_tokens != reconstructed_prompt_tokens:
                violations.append(f"digest prompt_tokens is not reproducible for source_key: {key[:160]}")
            if output_tokens != reconstructed_output_tokens:
                violations.append(f"digest output_tokens is not reproducible for source_key: {key[:160]}")
            if prompt_sha256 != reconstructed_prompt_sha256:
                violations.append(f"digest prompt_sha256 is not reproducible for source_key: {key[:160]}")
            for field in ("truncated_input", "transcript_budget"):
                if digest.get(field) != reconstructed[field]:
                    violations.append(f"digest {field} is not reproducible for source_key: {key[:160]}")
        backend_input = digest.get("backend_input_tokens")
        backend_output = digest.get("backend_output_tokens")
        if not all(isinstance(value, int) and value > 0 for value in (backend_input, backend_output)):
            violations.append("digest is missing Bedrock input/output token accounting")
        else:
            backend_total = backend_input + backend_output + eos_reserve
            if digest.get("backend_total_tokens") != backend_total:
                violations.append("digest backend_total_tokens is inconsistent")
            if backend_total > total_context_length:
                violations.append(f"digest Bedrock request budget {backend_total} exceeds {total_context_length}")

    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    if missing:
        violations.append(f"{len(missing)} selected W1 sources have no digest")
    if extra:
        violations.append(f"{len(extra)} digests do not correspond to selected W1 sources")
    if violations:
        raise SystemExit("digest audit failed:\n- " + "\n- ".join(violations[:30]))

    return {
        "format_version": FORMAT_VERSION,
        "kind": "offline_digest_audit",
        "source_files": list(source_files),
        "digest_files": list(digest_files),
        "run_manifests": run_manifests,
        "model_tag": model_tag,
        "total_context_length": total_context_length,
        "expected_records": len(expected),
        "actual_records": len(actual),
        "truncated_inputs": sum(bool((r.get("digest") or {}).get("truncated_input")) for r in actual.values()),
        "max_prompt_tokens": max(
            (int((r.get("digest") or {}).get("prompt_tokens") or 0) for r in actual.values()),
            default=0,
        ),
        "complete": True,
    }


def select_uniform_problem_ids(dataset: Sequence[dict], count: int, seed: str) -> list[str]:
    if not 0 < count <= len(dataset):
        raise ValueError(f"sample count {count} is invalid for {len(dataset)} rows")
    ids = [str(row["id"]) for row in dataset]
    if len(ids) != len(set(ids)):
        raise ValueError("dataset ids are not unique")
    return sorted(sorted(ids, key=lambda pid: (rank_key(seed, pid), pid))[:count])


def select_w2_sources(
    dataset: Sequence[dict],
    records: Sequence[dict],
    count: int,
    problem_seed: str,
    rollout_seed: str,
    expected_w1_per_problem: int,
) -> tuple[list[dict], dict]:
    unique = dedupe_records(records)
    by_problem: dict[str, list[dict]] = collections.defaultdict(list)
    for record in unique:
        by_problem[str(record.get("problem_id"))].append(record)

    dataset_ids = {str(row["id"]) for row in dataset}
    unknown = sorted(set(by_problem) - dataset_ids)
    if unknown:
        raise SystemExit(f"W1 records contain {len(unknown)} ids outside the dataset: {unknown[:5]}")
    missing = sorted(dataset_ids - set(by_problem))
    if missing:
        raise SystemExit(f"W1 coverage misses {len(missing)} dataset ids: {missing[:5]}")
    wrong_counts = {pid: len(rows) for pid, rows in by_problem.items() if len(rows) != expected_w1_per_problem}
    if wrong_counts:
        raise SystemExit(
            f"W1 per-problem coverage is not exactly {expected_w1_per_problem}: {sorted(wrong_counts.items())[:5]}"
        )

    sampled_ids = select_uniform_problem_ids(dataset, count, problem_seed)
    selected: list[dict] = []
    selections: list[dict] = []
    class_counts = collections.Counter()
    for pid in sampled_ids:
        groups = {"correct": [], "incorrect": []}
        for record in by_problem[pid]:
            label = "correct" if float(record.get("reward", 0.0)) >= 0.5 else "incorrect"
            groups[label].append(record)
        present = tuple(label for label in ("correct", "incorrect") if groups[label])
        if present == ("correct", "incorrect"):
            class_counts["both"] += 1
        elif present:
            class_counts[f"{present[0]}_only"] += 1
        else:
            class_counts["neither"] += 1

        for label in ("correct", "incorrect"):
            candidates = groups[label]
            if not candidates:
                continue
            chosen = min(
                candidates,
                key=lambda r: (
                    rank_key(rollout_seed, pid, label, *record_identity(r)),
                    record_content_hash(r),
                ),
            )
            selected.append(chosen)
            selections.append(
                {
                    "problem_id": pid,
                    "class": label,
                    "source_identity": list(record_identity(chosen)),
                    "source_content_sha256": record_content_hash(chosen),
                }
            )

    manifest = {
        "format_version": FORMAT_VERSION,
        "kind": "window2_source_selection",
        "problem_sampling": {
            "method": "lowest SHA-256 ranks over all dataset ids",
            "seed": problem_seed,
            "requested": count,
            "selected_ids": sampled_ids,
        },
        "rollout_sampling": {
            "method": "lowest independent SHA-256 rank within each problem and correctness class",
            "seed": rollout_seed,
            "correctness_rule": "reward >= 0.5",
            "expected_w1_rollouts_per_problem": expected_w1_per_problem,
        },
        "class_counts": dict(sorted(class_counts.items())),
        "selected_rollouts": len(selected),
        "selections": selections,
    }
    return selected, manifest


def _expected_rollout_keys(emission: Sequence[dict], n: int) -> set[tuple[str, str, int]]:
    expected: set[tuple[str, str, int]] = set()
    for row in emission:
        uid = str(row["virtual_id"])
        harness = str(row["harness"])
        for rollout_id in range(n):
            key = (uid, harness, rollout_id)
            if key in expected:
                raise SystemExit(f"duplicate emission identity: {key}")
            expected.add(key)
    return expected


def _validate_rft_context_provenance(record: dict, key: tuple) -> list[str]:
    """Allow only the explicit solve-tail replay truncation; root prompts remain fail-closed."""
    violations: list[str] = []
    events = record.get("truncation_events")
    context_truncated = record.get("context_truncated")
    subagents = record.get("subagents") or []
    report_contexts = [
        (index, subagent.get("report_context") or {})
        for index, subagent in enumerate(subagents)
        if (subagent.get("report_context") or {}).get("solve_truncated")
    ]

    if context_truncated is False:
        if events not in (None, []):
            violations.append(f"{key}: context_truncated=false but truncation_events is nonempty")
        if report_contexts:
            violations.append(f"{key}: unreported subagent report-context truncation")
    elif context_truncated is True:
        if not isinstance(events, list) or not events:
            violations.append(f"{key}: context_truncated=true without truncation_events")
            return violations
        if len(events) != len(report_contexts):
            violations.append(
                f"{key}: {len(events)} truncation events != {len(report_contexts)} truncated subagent report contexts"
            )
        events_by_subagent: dict[int, dict] = {}
        for event in events:
            if event.get("kind") != "subagent_report_solve_tail" or event.get("policy") != "truncate_solve_tail":
                violations.append(f"{key}: unsupported truncation event {event!r}")
                continue
            subagent_index = event.get("subagent_index")
            if not isinstance(subagent_index, int) or subagent_index in events_by_subagent:
                violations.append(f"{key}: invalid/duplicate truncation subagent index")
                continue
            events_by_subagent[subagent_index] = event
            budget = event.get("budget")
            before = event.get("u1_plus_solve_tokens_before")
            after = event.get("u1_plus_solve_tokens_after")
            solve_before = event.get("solve_tokens_before")
            solve_after = event.get("solve_tokens_after")
            if budget != 7680:
                violations.append(f"{key}: solve-tail truncation budget={budget!r}, expected 7680")
            if not all(isinstance(value, int) for value in (budget, before, after, solve_before, solve_after)):
                violations.append(f"{key}: truncation event has non-integer token metadata")
            elif not (before > budget and after <= budget and solve_after < solve_before):
                violations.append(f"{key}: invalid solve-tail truncation accounting {event!r}")
        for subagent_index, report_context in report_contexts:
            event = events_by_subagent.get(subagent_index)
            if event is None:
                violations.append(f"{key}: subagent {subagent_index} has no matching truncation event")
                continue
            for field in (
                "policy",
                "budget",
                "u1_plus_solve_tokens_before",
                "u1_plus_solve_tokens_after",
                "solve_tokens_before",
                "solve_tokens_after",
            ):
                if event.get(field) != report_context.get(field):
                    violations.append(
                        f"{key}: subagent {subagent_index} truncation {field} differs between event and report_context"
                    )
    else:
        violations.append(f"{key}: context_truncated must be explicitly true or false for RFT provenance")

    for index, subagent in enumerate(subagents):
        messages = subagent.get("messages") or []
        roles = [message.get("role") for message in messages]
        if len(messages) != 4 or roles != ["user", "assistant", "user", "assistant"]:
            violations.append(f"{key}: subagent {index} lacks the required solve/report message sequence")
            continue
        if not isinstance(messages[-1].get("content"), str) or not messages[-1]["content"].strip():
            violations.append(f"{key}: subagent {index} has an empty report")
        report_context = subagent.get("report_context")
        if report_context:
            if report_context.get("policy") != "truncate_solve_tail":
                violations.append(f"{key}: subagent {index} has unsupported report_context policy")
            visible = report_context.get("solve_visible_to_report")
            if not isinstance(visible, str) or not visible.strip():
                violations.append(f"{key}: subagent {index} lacks its model-visible solve replay")
            elif messages[1].get("content") != visible:
                violations.append(f"{key}: subagent {index} messages do not match its model-visible solve replay")
            raw_solve = subagent.get("raw_solve_output")
            if not isinstance(raw_solve, str) or not raw_solve.strip():
                violations.append(f"{key}: subagent {index} lacks its full raw solve output")
    return violations


def audit_collection(
    emission_path: Path,
    records: Sequence[dict],
    sources: Sequence[dict],
    n: int,
    model_tag: str,
    expected_total: int | None,
) -> dict:
    emission = json.loads(emission_path.read_text())
    expected = _expected_rollout_keys(emission, n)
    unique, duplicate_accounting = require_unique_records(records)
    actual: set[tuple[str, str, int]] = set()
    violations: list[str] = []
    for record in unique:
        harness = record.get("harness") or {}
        key = (
            str(record.get("problem_id")),
            str(harness.get("name") or ""),
            int(record.get("rollout_id", 0)),
        )
        if key in actual:
            violations.append(f"duplicate rollout key {key}")
        actual.add(key)
        spec = harness.get("spec") or {}
        if record.get("model") != model_tag:
            violations.append(f"{key}: model={record.get('model')!r}, expected {model_tag!r}")
        if not harness.get("behavior_id"):
            violations.append(f"{key}: missing behavior_id")
        if spec.get("depth") != 1 or spec.get("max_turns") != 3:
            violations.append(f"{key}: expected depth=1 and max_turns=3")
        if (
            spec.get("root_context_length") != 8192
            or spec.get("root_gen_cap") != 1024
            or spec.get("subagent_context_length") != 8192
            or spec.get("subagent_solve_budget") != 7680
        ):
            violations.append(f"{key}: generation budgets differ from the pinned RFT recipe")
        if "reward" not in record:
            violations.append(f"{key}: record is not graded")
        if record.get("backend_error"):
            violations.append(f"{key}: backend_error={record['backend_error']!r}")
        if not (record.get("root") or {}).get("messages"):
            violations.append(f"{key}: empty root trajectory")
        violations.extend(_validate_rft_context_provenance(record, key))

    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if expected_total is not None and len(expected) != expected_total:
        violations.append(f"emission expects {len(expected)} rollouts, configured expected_total={expected_total}")
    if missing:
        violations.append(f"{len(missing)} expected rollout keys are missing; first={missing[:3]}")
    if extra:
        violations.append(f"{len(extra)} unexpected rollout keys exist; first={extra[:3]}")
    if violations:
        raise SystemExit("collection audit failed:\n- " + "\n- ".join(violations[:30]))

    return {
        "format_version": FORMAT_VERSION,
        "kind": "meta_harness_collection_audit",
        "emission_manifest": {
            "path": str(emission_path.resolve()),
            "sha256": file_sha256(emission_path),
            "triples": len(emission),
        },
        "n_per_triple": n,
        "expected_records": len(expected),
        "actual_records": len(actual),
        "duplicate_accounting": duplicate_accounting,
        "model_tag": model_tag,
        "sources": list(sources),
        "counts": {
            "by_level": dict(
                sorted(collections.Counter((r.get("harness") or {}).get("level") for r in unique).items())
            ),
            "by_spec": dict(sorted(collections.Counter((r.get("harness") or {}).get("name") for r in unique).items())),
            "correct": sum(float(r.get("reward", 0.0)) >= 0.5 for r in unique),
            "delegated": sum(any(s.get("messages") for s in (r.get("subagents") or [])) for r in unique),
            "context_truncated": sum(bool(r.get("context_truncated")) for r in unique),
        },
        "complete": True,
    }


def _source_signature(source: dict) -> tuple[str, int]:
    return (
        str(source.get("sha256", "")),
        int(source.get("rows", -1)),
    )


def _source_paths_match(stored: dict, current: dict) -> bool:
    stored_parts = Path(str(stored.get("path", ""))).parts
    current_parts = Path(str(current.get("path", ""))).parts
    if not stored_parts or not current_parts:
        return False
    shorter, longer = sorted((stored_parts, current_parts), key=len)
    return tuple(longer[-len(shorter) :]) == tuple(shorter)


def _sources_match_audit(stored_sources: Sequence[dict], current_sources: Sequence[dict]) -> bool:
    unmatched = list(stored_sources)
    for current in current_sources:
        for index, stored in enumerate(unmatched):
            if _source_signature(stored) == _source_signature(current) and _source_paths_match(stored, current):
                unmatched.pop(index)
                break
        else:
            return False
    return not unmatched


def verify_collection_audit(
    audit_path: Path,
    emission_path: Path,
    records: Sequence[dict],
    sources: Sequence[dict],
) -> dict:
    try:
        stored = json.loads(audit_path.read_text())
    except json.JSONDecodeError as exc:
        raise SystemExit(f"{audit_path}: invalid collection audit: {exc}") from exc

    if stored.get("kind") != "meta_harness_collection_audit" or stored.get("complete") is not True:
        raise SystemExit(f"{audit_path}: collection audit is not complete")
    if stored.get("expected_records") != stored.get("actual_records"):
        raise SystemExit(f"{audit_path}: collection audit record totals differ")

    stored_emission = stored.get("emission_manifest") or {}
    current_emission_sha = file_sha256(emission_path)
    if stored_emission.get("sha256") != current_emission_sha:
        raise SystemExit(
            f"{audit_path}: stale collection audit emission hash "
            f"{stored_emission.get('sha256')} != {current_emission_sha}"
        )

    if not _sources_match_audit(stored.get("sources") or [], sources):
        raise SystemExit(f"{audit_path}: collection audit source hashes/rows differ from current shards")

    replayed = audit_collection(
        emission_path,
        records,
        sources,
        int(stored.get("n_per_triple", 0)),
        str(stored.get("model_tag", "")),
        int(stored.get("expected_records", -1)),
    )
    comparable_fields = (
        "n_per_triple",
        "expected_records",
        "actual_records",
        "duplicate_accounting",
        "model_tag",
        "counts",
        "complete",
    )
    for field in comparable_fields:
        stored_value = stored.get(field)
        if field == "duplicate_accounting" and stored_value is None:
            stored_value = {
                "raw_records": stored.get("actual_records"),
                "unique_records": stored.get("actual_records"),
                "duplicate_identities": 0,
                "identical_duplicates": 0,
                "conflicting_duplicates": 0,
            }
        if stored_value != replayed.get(field):
            raise SystemExit(
                f"{audit_path}: stale collection audit field {field}: {stored_value!r} != {replayed.get(field)!r}"
            )
    return {
        "path": str(audit_path.resolve()),
        "sha256": file_sha256(audit_path),
        "emission_path": str(emission_path.resolve()),
        "emission_sha256": current_emission_sha,
        "expected_records": replayed["expected_records"],
        "sources": list(sources),
    }


def _default_record_locations(records: Sequence[dict]) -> list[dict]:
    return [
        {
            "source_path": "<memory>",
            "source_row": index,
            "source_line": index,
            "source_line_sha256": None,
            "source_record_sha256": record_full_hash(record),
            "window": "w2" if "#" in str(record.get("problem_id")) else "w1",
        }
        for index, record in enumerate(records, start=1)
    ]


def _ledger_source(record: dict, location: dict) -> dict:
    source_record_sha256 = record_full_hash(record)
    if location.get("source_record_sha256") != source_record_sha256:
        raise SystemExit(
            f"source locator hash differs for {record_identity(record)}: "
            f"{location.get('source_record_sha256')} != {source_record_sha256}"
        )
    return {
        "source_path": location.get("source_path"),
        "source_row": location.get("source_row"),
        "source_line": location.get("source_line"),
        "source_line_sha256": location.get("source_line_sha256"),
        "source_record_sha256": source_record_sha256,
        "source_identity": list(record_identity(record)),
        "source_content_sha256": record_content_hash(record),
        "window": location.get("window") or ("w2" if "#" in str(record.get("problem_id")) else "w1"),
        "level": (record.get("harness") or {}).get("level"),
        "context_truncated": bool(record.get("context_truncated")),
    }


def validate_release_alignment(train_rows: Sequence[dict], accepted_ledger: Sequence[dict]) -> None:
    if len(train_rows) != len(accepted_ledger):
        raise SystemExit(
            f"release row alignment differs: train={len(train_rows)}, accepted_ledger={len(accepted_ledger)}"
        )
    for index, (row, ledger) in enumerate(zip(train_rows, accepted_ledger, strict=True)):
        expected_hash = canonical_sha256(row)
        if ledger.get("output_row") != index or ledger.get("output_row_sha256") != expected_hash:
            raise SystemExit(
                f"release row alignment failed at row {index}: "
                f"ledger_row={ledger.get('output_row')}, "
                f"ledger_hash={ledger.get('output_row_sha256')}, expected={expected_hash}"
            )


def build_rft_release(
    records: Sequence[dict],
    sources: Sequence[dict],
    seed: str,
    record_locations: Sequence[dict] | None = None,
) -> tuple[list[dict], list[dict], list[dict], dict]:
    if record_locations is None:
        record_locations = _default_record_locations(records)
    if len(records) != len(record_locations):
        raise ValueError("record locations must align one-to-one with records")

    unique, duplicate_accounting = require_unique_records(records)
    locations_by_identity = {
        record_identity(record): location for record, location in zip(records, record_locations, strict=True)
    }
    accepted: list[tuple[dict, dict]] = []
    rejected_ledger: list[dict] = []
    rejected = collections.Counter()
    by_window_level = collections.Counter()
    for record in unique:
        context_violations = _validate_rft_context_provenance(record, record_identity(record))
        if context_violations:
            raise SystemExit("RFT release context audit failed:\n- " + "\n- ".join(context_violations[:30]))
        source = _ledger_source(record, locations_by_identity[record_identity(record)])
        if float(record.get("reward", 0.0)) < 0.5:
            rejected["not_correct"] += 1
            rejected_ledger.append(
                {
                    **source,
                    "disposition": "rejected",
                    "rejection_reason": "not_correct",
                    "output_row": None,
                    "output_row_sha256": None,
                }
            )
            continue
        if not any(s.get("messages") for s in (record.get("subagents") or [])):
            rejected["no_delegation"] += 1
            rejected_ledger.append(
                {
                    **source,
                    "disposition": "rejected",
                    "rejection_reason": "no_delegation",
                    "output_row": None,
                    "output_row_sha256": None,
                }
            )
            continue
        messages = (record.get("root") or {}).get("messages")
        if not messages:
            raise SystemExit(f"accepted record has no root messages: {record_identity(record)}")
        accepted.append(({"messages": messages}, {**source, "disposition": "accepted"}))
        by_window_level[(source["window"], source["level"])] += 1

    accepted.sort(
        key=lambda item: (
            rank_key(seed, *item[1]["source_identity"]),
            item[1]["source_content_sha256"],
        )
    )
    train_rows = [row for row, _ in accepted]
    accepted_ledger = []
    for index, (row, source) in enumerate(accepted):
        accepted_ledger.append(
            {
                **source,
                "output_row": index,
                "output_row_sha256": canonical_sha256(row),
            }
        )
    rejected_ledger.sort(
        key=lambda row: (
            tuple(row["source_identity"]),
            row["source_record_sha256"],
        )
    )
    validate_release_alignment(train_rows, accepted_ledger)
    manifest = {
        "format_version": 2,
        "kind": "meta_harness_rft_release",
        "eligibility": {
            "correct": "reward >= 0.5",
            "delegated": "at least one subagent has a non-empty messages list",
            "additional_protocol_quality_filters": False,
        },
        "order": {"method": "SHA-256 rank", "seed": seed},
        "source_files": list(sources),
        "duplicate_accounting": duplicate_accounting,
        "seen_unique_records": len(unique),
        "accepted_rows": len(train_rows),
        "rejected": dict(sorted(rejected.items())),
        "accepted_by_window_level": {
            f"{window}_{level}": count for (window, level), count in sorted(by_window_level.items())
        },
        "accepted_context_truncated": sum(row["context_truncated"] for row in accepted_ledger),
    }
    return train_rows, accepted_ledger, rejected_ledger, manifest


def build_rft(
    records: Sequence[dict],
    sources: Sequence[dict],
    seed: str,
) -> tuple[list[dict], list[dict], dict]:
    """Backward-compatible in-memory wrapper; production uses build_rft_release."""
    train, accepted, _, manifest = build_rft_release(records, sources, seed)
    return train, accepted, manifest


def _jsonl_entry(path: Path, logical_path: str, rows: Sequence[dict]) -> dict:
    return {
        "path": logical_path,
        "sha256": file_sha256(path),
        "rows": len(rows),
    }


def _release_manifest(
    manifest: dict,
    collection_audits: Sequence[dict],
    source_root: Path,
    artifacts: dict[str, dict],
    builder_sha256: str,
) -> dict:
    return {
        **manifest,
        "path_base": "provenance_bundle_root",
        "builder": {
            "path": "tools/prepare_rft_collection.py",
            "sha256": builder_sha256,
        },
        "collection_audits": [
            {
                "window": audit["window"],
                "path": _display_path(Path(audit["path"]), source_root),
                "sha256": audit["sha256"],
                "emission_path": _display_path(Path(audit["emission_path"]), source_root),
                "emission_sha256": audit["emission_sha256"],
                "expected_records": audit["expected_records"],
            }
            for audit in collection_audits
        ],
        **artifacts,
    }


def write_rft_release(
    output_path: Path,
    accepted_path: Path,
    rejected_path: Path,
    manifest_path: Path,
    train_rows: Sequence[dict],
    accepted_ledger: Sequence[dict],
    rejected_ledger: Sequence[dict],
    manifest: dict,
    collection_audits: Sequence[dict],
    source_root: Path,
) -> dict:
    validate_release_alignment(train_rows, accepted_ledger)
    write_jsonl(output_path, train_rows)
    write_jsonl(accepted_path, accepted_ledger)
    write_jsonl(rejected_path, rejected_ledger)

    source_root = source_root.resolve()
    logical_output = _display_path(output_path, source_root)
    logical_accepted = _display_path(accepted_path, source_root)
    logical_rejected = _display_path(rejected_path, source_root)
    release_manifest = _release_manifest(
        manifest,
        collection_audits,
        source_root,
        {
            "output": _jsonl_entry(output_path, logical_output, train_rows),
            "accepted_ledger": _jsonl_entry(accepted_path, logical_accepted, accepted_ledger),
            "rejected_ledger": _jsonl_entry(rejected_path, logical_rejected, rejected_ledger),
        },
        file_sha256(Path(__file__)),
    )
    write_json(manifest_path, release_manifest)

    written_train, _ = load_jsonl([str(output_path)])
    written_accepted, _ = load_jsonl([str(accepted_path)])
    validate_release_alignment(written_train, written_accepted)
    return release_manifest


def _bundle_logical_path(path: Path, source_root: Path) -> Path:
    try:
        return path.resolve().relative_to(source_root.resolve())
    except ValueError:
        return Path("upstream") / path.name


def _expand_paths(patterns: Sequence[str]) -> list[Path]:
    paths: list[Path] = []
    seen: set[Path] = set()
    for pattern in patterns:
        matches = [Path(value).resolve() for value in sorted(glob.glob(pattern))]
        if not matches:
            raise SystemExit(f"bundle evidence pattern matched no files: {pattern}")
        for path in matches:
            if not path.is_file():
                raise SystemExit(f"bundle evidence is not a file: {path}")
            if path not in seen:
                seen.add(path)
                paths.append(path)
    return paths


def _copy_bundle_file(
    source: Path,
    logical_path: Path,
    bundle_root: Path,
    copied: dict[Path, Path],
) -> None:
    if logical_path.is_absolute() or ".." in logical_path.parts:
        raise SystemExit(f"unsafe bundle-relative path: {logical_path}")
    destination = bundle_root / logical_path
    previous = copied.get(logical_path)
    if previous is not None:
        if previous != source.resolve():
            raise SystemExit(f"bundle path collision for {logical_path}: {previous} and {source}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    copied[logical_path] = source.resolve()


def _file_inventory(bundle_root: Path, paths: Iterable[Path]) -> list[dict]:
    inventory = []
    for logical_path in sorted(set(paths), key=lambda value: value.as_posix()):
        path = bundle_root / logical_path
        entry = {
            "path": logical_path.as_posix(),
            "sha256": file_sha256(path),
            "bytes": path.stat().st_size,
        }
        if path.suffix == ".jsonl":
            with path.open() as f:
                entry["rows"] = sum(bool(line.strip()) for line in f)
        inventory.append(entry)
    return inventory


def create_offline_bundle(
    bundle_dir: Path,
    source_root: Path,
    audited_groups: Sequence[dict],
    release_paths: Sequence[Path],
    evidence_patterns: Sequence[str],
) -> dict:
    bundle_dir = bundle_dir.resolve()
    if bundle_dir.exists():
        raise SystemExit(f"offline bundle already exists; refusing to overwrite: {bundle_dir}")
    bundle_dir.parent.mkdir(parents=True, exist_ok=True)
    source_root = source_root.resolve()

    with tempfile.TemporaryDirectory(prefix=f".{bundle_dir.name}.tmp.", dir=bundle_dir.parent) as temporary:
        temporary_root = Path(temporary)
        copied: dict[Path, Path] = {}
        bundle_groups = []
        for group in audited_groups:
            source_entries = []
            for source_path, source in zip(group["source_paths"], group["sources"], strict=True):
                logical = Path(str(source["path"]))
                _copy_bundle_file(source_path, logical, temporary_root, copied)
                source_entries.append(logical.as_posix())
            audit_logical = _bundle_logical_path(group["audit_path"], source_root)
            emission_logical = _bundle_logical_path(group["emission_path"], source_root)
            _copy_bundle_file(group["audit_path"], audit_logical, temporary_root, copied)
            _copy_bundle_file(group["emission_path"], emission_logical, temporary_root, copied)
            bundle_groups.append(
                {
                    "window": group["window"],
                    "audit": audit_logical.as_posix(),
                    "emission": emission_logical.as_posix(),
                    "sources": source_entries,
                }
            )

        for path in release_paths:
            logical = _bundle_logical_path(path, source_root)
            _copy_bundle_file(path, logical, temporary_root, copied)
        for path in _expand_paths(evidence_patterns):
            logical = _bundle_logical_path(path, source_root)
            _copy_bundle_file(path, logical, temporary_root, copied)

        builder_logical = Path("tools/prepare_rft_collection.py")
        _copy_bundle_file(Path(__file__), builder_logical, temporary_root, copied)
        inventory = _file_inventory(temporary_root, copied)
        release_logical = [_bundle_logical_path(path, source_root).as_posix() for path in release_paths]
        bundle_manifest = {
            "format_version": 1,
            "kind": "meta_harness_rft_offline_bundle",
            "path_policy": "all manifest paths are relative to this bundle root",
            "builder": {
                "path": builder_logical.as_posix(),
                "sha256": file_sha256(temporary_root / builder_logical),
            },
            "audited_sources": bundle_groups,
            "release_files": release_logical,
            "files": inventory,
            "rebuild": {
                "command": ("python tools/prepare_rft_collection.py rebuild-bundle --bundle . --output-dir rebuilt")
            },
        }
        write_json(temporary_root / "bundle_manifest.json", bundle_manifest)
        os.replace(temporary_root, bundle_dir)
    return bundle_manifest


def _bundle_path(bundle_root: Path, value: Any, label: str) -> tuple[Path, str]:
    relative = Path(str(value))
    if relative == Path(".") or relative.is_absolute() or ".." in relative.parts:
        raise SystemExit(f"unsafe {label} path in offline bundle: {relative}")
    path = (bundle_root / relative).resolve()
    try:
        normalized = path.relative_to(bundle_root).as_posix()
    except ValueError as exc:
        raise SystemExit(f"unsafe {label} path in offline bundle: {relative}") from exc
    return path, normalized


def _verify_bundle_inventory(bundle_root: Path, manifest: dict) -> dict[str, dict]:
    inventory: dict[str, dict] = {}
    for entry in manifest.get("files") or []:
        path, relative = _bundle_path(bundle_root, entry.get("path", ""), "inventory")
        if relative in inventory:
            raise SystemExit(f"duplicate path in offline bundle inventory: {relative}")
        if not path.is_file():
            raise SystemExit(f"offline bundle file is missing: {relative}")
        actual = file_sha256(path)
        if actual != entry.get("sha256"):
            raise SystemExit(f"offline bundle hash mismatch for {relative}: {actual} != {entry.get('sha256')}")
        inventory[relative] = entry
    return inventory


def _bundle_reference(
    bundle_root: Path,
    value: Any,
    inventory: dict[str, dict],
    label: str,
) -> Path:
    path, relative = _bundle_path(bundle_root, value, label)
    if relative not in inventory:
        raise SystemExit(f"{label} is not hash-pinned in the offline bundle inventory: {relative}")
    return path


def rebuild_offline_bundle(bundle_root: Path, output_dir: Path | None = None) -> dict:
    bundle_root = bundle_root.resolve()
    bundle_manifest_path = bundle_root / "bundle_manifest.json"
    try:
        bundle_manifest = json.loads(bundle_manifest_path.read_text())
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        raise SystemExit(f"invalid offline bundle manifest: {exc}") from exc
    if bundle_manifest.get("kind") != "meta_harness_rft_offline_bundle":
        raise SystemExit("offline bundle manifest has the wrong kind")
    inventory = _verify_bundle_inventory(bundle_root, bundle_manifest)
    builder = bundle_manifest.get("builder") or {}
    builder_path = _bundle_reference(
        bundle_root,
        builder.get("path", ""),
        inventory,
        "builder",
    )
    builder_sha256 = file_sha256(builder_path)
    if builder.get("sha256") != builder_sha256:
        raise SystemExit("offline bundle builder hash differs from its inventory")

    all_records: list[dict] = []
    all_sources: list[dict] = []
    all_locations: list[dict] = []
    audit_entries = []
    for group in bundle_manifest.get("audited_sources") or []:
        source_paths = [
            _bundle_reference(bundle_root, value, inventory, "audited source") for value in group["sources"]
        ]
        records, sources, locations = load_jsonl_with_locations(
            [str(path) for path in source_paths],
            source_root=bundle_root,
            window=group["window"],
        )
        sources = [{**source, "window": group["window"]} for source in sources]
        audit_path = _bundle_reference(bundle_root, group["audit"], inventory, "collection audit")
        emission_path = _bundle_reference(bundle_root, group["emission"], inventory, "emission manifest")
        audit = verify_collection_audit(audit_path, emission_path, records, sources)
        audit["window"] = group["window"]
        audit_entries.append(audit)
        all_records.extend(records)
        all_sources.extend(sources)
        all_locations.extend(locations)

    release_paths = [
        _bundle_reference(bundle_root, value, inventory, "release file")
        for value in bundle_manifest.get("release_files") or []
    ]
    release_manifests = [path for path in release_paths if path.name == "release_manifest.json"]
    if len(release_manifests) != 1:
        raise SystemExit("offline bundle does not name release_manifest.json")
    release_manifest_path = release_manifests[0]
    expected_manifest = json.loads(release_manifest_path.read_text())
    seed = str((expected_manifest.get("order") or {}).get("seed", ""))
    train, accepted, rejected, base_manifest = build_rft_release(
        all_records,
        all_sources,
        seed,
        all_locations,
    )

    generated = {
        "output": serialize_jsonl(train).encode(),
        "accepted_ledger": serialize_jsonl(accepted).encode(),
        "rejected_ledger": serialize_jsonl(rejected).encode(),
    }
    expected_paths = {
        key: _bundle_reference(
            bundle_root,
            expected_manifest[key]["path"],
            inventory,
            key,
        )
        for key in generated
    }
    for key, payload in generated.items():
        actual_sha = hashlib.sha256(payload).hexdigest()
        if actual_sha != expected_manifest[key]["sha256"]:
            raise SystemExit(f"offline rebuild {key} hash mismatch: {actual_sha} != {expected_manifest[key]['sha256']}")
        if file_sha256(expected_paths[key]) != actual_sha:
            raise SystemExit(f"bundled release file differs from manifest: {key}")

    artifact_entries = {
        key: {
            "path": expected_manifest[key]["path"],
            "sha256": hashlib.sha256(payload).hexdigest(),
            "rows": len(
                {
                    "output": train,
                    "accepted_ledger": accepted,
                    "rejected_ledger": rejected,
                }[key]
            ),
        }
        for key, payload in generated.items()
    }
    regenerated_manifest = _release_manifest(
        base_manifest,
        audit_entries,
        bundle_root,
        artifact_entries,
        builder_sha256,
    )
    if regenerated_manifest != expected_manifest:
        raise SystemExit("offline rebuild release manifest differs from bundled manifest")
    regenerated_manifest_text = json.dumps(regenerated_manifest, indent=2, ensure_ascii=False) + "\n"
    if regenerated_manifest_text.encode() != release_manifest_path.read_bytes():
        raise SystemExit("offline rebuild release manifest bytes differ from bundled manifest")

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=False)
        names = {
            "output": "train_rft_root.jsonl",
            "accepted_ledger": "accepted_sources.jsonl",
            "rejected_ledger": "rejected_sources.jsonl",
        }
        for key, payload in generated.items():
            write_text_atomic(output_dir / names[key], payload.decode())
        write_text_atomic(output_dir / "release_manifest.json", regenerated_manifest_text)
    return {
        "accepted_rows": len(train),
        "rejected_rows": len(rejected),
        "duplicate_accounting": base_manifest["duplicate_accounting"],
        "collection_audits": len(audit_entries),
        "verified_hashes": {key: hashlib.sha256(payload).hexdigest() for key, payload in generated.items()}
        | {"release_manifest": hashlib.sha256(regenerated_manifest_text.encode()).hexdigest()},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    export = sub.add_parser("export")
    export.add_argument("--parquet", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--manifest", type=Path, required=True)

    select = sub.add_parser("select-w2")
    select.add_argument("--dataset", type=Path, required=True)
    select.add_argument("--glob", action="append", required=True)
    select.add_argument("--output", type=Path, required=True)
    select.add_argument("--manifest", type=Path, required=True)
    select.add_argument("--count", type=int, default=100)
    select.add_argument("--problem-seed", default="rc1k-rft-w2-problems-v1")
    select.add_argument("--rollout-seed", default="rc1k-rft-w2-rollouts-v1")
    select.add_argument("--expected-w1-per-problem", type=int, default=8)

    audit = sub.add_parser("audit")
    audit.add_argument("--emission-manifest", type=Path, required=True)
    audit.add_argument("--glob", action="append", required=True)
    audit.add_argument("--output", type=Path, required=True)
    audit.add_argument("--n", type=int, default=4)
    audit.add_argument("--model-tag", default="deepseek-v3.2")
    audit.add_argument("--expected-total", type=int, default=None)

    digest_audit = sub.add_parser("audit-digest")
    digest_audit.add_argument("--source", action="append", required=True)
    digest_audit.add_argument("--digests", action="append", required=True)
    digest_audit.add_argument("--output", type=Path, required=True)
    digest_audit.add_argument("--model-tag", default="deepseek-v3.2")
    digest_audit.add_argument("--total-context-length", type=int, default=8192)
    digest_audit.add_argument("--tokenizer-path", default=RFT_DIGEST_TOKENIZER)

    release = sub.add_parser("build-rft")
    release.add_argument(
        "--audited-source",
        action="append",
        nargs=4,
        required=True,
        metavar=("WINDOW", "AUDIT", "EMISSION", "GLOB"),
        help="bind one window's current shards to its collection audit and emission manifest",
    )
    release.add_argument("--source-root", type=Path, required=True)
    release.add_argument("--output", type=Path, required=True)
    release.add_argument(
        "--accepted-ledger",
        "--provenance",
        dest="accepted_ledger",
        type=Path,
        required=True,
    )
    release.add_argument("--rejected-ledger", type=Path, required=True)
    release.add_argument("--manifest", type=Path, required=True)
    release.add_argument("--bundle-dir", type=Path, required=True)
    release.add_argument("--bundle-evidence", action="append", default=[])
    release.add_argument("--seed", default="rc1k-meta-rft-release-v1")

    rebuild = sub.add_parser("rebuild-bundle")
    rebuild.add_argument("--bundle", type=Path, required=True)
    rebuild.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "rebuild-bundle":
        result = rebuild_offline_bundle(args.bundle, args.output_dir)
        print(
            f"PASS: offline bundle rebuilt {result['accepted_rows']} accepted and "
            f"{result['rejected_rows']} rejected rows"
        )
        return

    if args.command == "export":
        manifest = export_release(args.parquet, args.output, args.manifest)
        print(f"exported {manifest['output']['rows']} rows -> {args.output} (sha256={manifest['output']['sha256']})")
        return

    if args.command == "audit-digest":
        from transformers import AutoTokenizer

        source_records, source_files = load_jsonl(args.source)
        digest_records, digest_files = load_jsonl(args.digests)
        tokenizer = AutoTokenizer.from_pretrained(
            args.tokenizer_path,
            trust_remote_code=True,
        )
        manifest = audit_digests(
            source_records,
            digest_records,
            source_files,
            digest_files,
            args.model_tag,
            args.total_context_length,
            tokenizer,
        )
        write_json(args.output, manifest)
        print(f"PASS: exact {manifest['actual_records']} digest coverage -> {args.output}")
        return

    if args.command == "select-w2":
        records, sources = load_jsonl(args.glob)
        dataset = json.loads(args.dataset.read_text())
        selected, manifest = select_w2_sources(
            dataset,
            records,
            args.count,
            args.problem_seed,
            args.rollout_seed,
            args.expected_w1_per_problem,
        )
        write_jsonl(args.output, selected)
        manifest["source_files"] = sources
        manifest["output"] = {
            "path": str(args.output.resolve()),
            "sha256": file_sha256(args.output),
            "rows": len(selected),
        }
        write_json(args.manifest, manifest)
        print(f"selected {len(selected)} W1 trajectories for digesting -> {args.output}")
        return

    if args.command == "audit":
        records, sources = load_jsonl(args.glob)
        manifest = audit_collection(
            args.emission_manifest,
            records,
            sources,
            args.n,
            args.model_tag,
            args.expected_total,
        )
        write_json(args.output, manifest)
        print(f"PASS: exact {manifest['actual_records']} record coverage -> {args.output}")
        return

    all_records: list[dict] = []
    all_sources: list[dict] = []
    all_locations: list[dict] = []
    audited_groups = []
    collection_audits = []
    seen_windows: set[str] = set()
    for window, audit_raw, emission_raw, pattern in args.audited_source:
        if not window or window in seen_windows:
            raise SystemExit(f"audited source window is empty or duplicated: {window!r}")
        seen_windows.add(window)
        source_paths = [Path(value).resolve() for value in sorted(glob.glob(pattern))]
        records, sources, locations = load_jsonl_with_locations(
            [pattern],
            source_root=args.source_root,
            window=window,
        )
        sources = [{**source, "window": window} for source in sources]
        audit_path = Path(audit_raw).resolve()
        emission_path = Path(emission_raw).resolve()
        verified = verify_collection_audit(
            audit_path,
            emission_path,
            records,
            sources,
        )
        verified["window"] = window
        collection_audits.append(verified)
        audited_groups.append(
            {
                "window": window,
                "audit_path": audit_path,
                "emission_path": emission_path,
                "source_paths": source_paths,
                "sources": sources,
            }
        )
        all_records.extend(records)
        all_sources.extend(sources)
        all_locations.extend(locations)

    train, accepted, rejected, manifest = build_rft_release(
        all_records,
        all_sources,
        args.seed,
        all_locations,
    )
    if args.bundle_dir.exists():
        raise SystemExit(f"offline bundle already exists; refusing to modify release outputs: {args.bundle_dir}")
    for path in (
        args.output,
        args.accepted_ledger,
        args.rejected_ledger,
        args.manifest,
    ):
        _display_path(path, args.source_root)
    _expand_paths(args.bundle_evidence)
    write_rft_release(
        args.output,
        args.accepted_ledger,
        args.rejected_ledger,
        args.manifest,
        train,
        accepted,
        rejected,
        manifest,
        collection_audits,
        args.source_root,
    )
    create_offline_bundle(
        args.bundle_dir,
        args.source_root,
        audited_groups,
        [args.output, args.accepted_ledger, args.rejected_ledger, args.manifest],
        args.bundle_evidence,
    )
    print(
        f"built {len(train)} exact-rule RFT rows and {len(rejected)} rejected-row "
        f"records -> {args.output}; offline bundle -> {args.bundle_dir}"
    )


if __name__ == "__main__":
    main()
