"""Export a reviewed JSON validation panel to verl's RLHFDataset parquet schema."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SUPPORTED_ANSWER_SCHEMAS = frozenset(
    {
        "aime_integer_3digit",
        "inequality_order",
        "ordered_pair",
        "scalar_exact",
        "text_exact",
        "unordered_set",
    }
)

VERL_SCHEMA = pa.schema(
    [
        pa.field("data_source", pa.string(), nullable=False),
        pa.field(
            "prompt",
            pa.list_(
                pa.struct(
                    [
                        pa.field("role", pa.string(), nullable=False),
                        pa.field("content", pa.string(), nullable=False),
                    ]
                )
            ),
            nullable=False,
        ),
        pa.field("ability", pa.string(), nullable=False),
        pa.field(
            "reward_model",
            pa.struct(
                [
                    pa.field("style", pa.string(), nullable=False),
                    pa.field("ground_truth", pa.string(), nullable=False),
                ]
            ),
            nullable=False,
        ),
        pa.field(
            "extra_info",
            pa.struct(
                [
                    pa.field("index", pa.int64(), nullable=False),
                    pa.field("problem_id", pa.string(), nullable=False),
                    pa.field("answer", pa.string(), nullable=False),
                    pa.field("answer_schema", pa.string(), nullable=False),
                    pa.field("answer_verified", pa.bool_(), nullable=False),
                    pa.field("source", pa.string(), nullable=False),
                    pa.field("source_id", pa.string(), nullable=False),
                    pa.field("split", pa.string(), nullable=False),
                    pa.field("topic", pa.string(), nullable=False),
                    pa.field("curation_name", pa.string(), nullable=False),
                    pa.field("curation_manifest_sha256", pa.string(), nullable=False),
                    pa.field("curation_panel_sha256", pa.string(), nullable=False),
                ]
            ),
            nullable=False,
        ),
    ]
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPOSITORY_ROOT.resolve()))
    except ValueError:
        return str(path)


def _load_object(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, Mapping):
        raise TypeError(f"expected a JSON object: {path}")
    return dict(value)


def _load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, list) or not all(isinstance(row, Mapping) for row in value):
        raise TypeError(f"expected a JSON list of objects: {path}")
    return [dict(row) for row in value]


def _required_text(row: Mapping[str, Any], field: str, row_index: int) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"row {row_index} has no nonempty {field}")
    return value.strip()


def export_verl_dataset(
    input_path: str | Path,
    curation_manifest_path: str | Path,
    output_path: str | Path,
    output_manifest_path: str | Path,
) -> dict[str, Any]:
    """Validate and export a curated panel, returning its parquet manifest."""
    input_file = Path(input_path)
    curation_manifest_file = Path(curation_manifest_path)
    output_file = Path(output_path)
    output_manifest_file = Path(output_manifest_path)

    if not input_file.is_file():
        raise SystemExit(f"{input_file} not found; run `python data_curation/fetch_data.py` from src/")
    rows = _load_rows(input_file)
    curation_manifest = _load_object(curation_manifest_file)
    curation_name = str(curation_manifest.get("name", "")).strip()
    if not curation_name:
        raise ValueError("curation manifest has no name")

    declared_output = curation_manifest.get("output")
    if not isinstance(declared_output, Mapping):
        raise TypeError("curation manifest has no output object")
    input_hash = file_sha256(input_file)
    if input_hash != str(declared_output.get("sha256", "")):
        raise ValueError(f"curated JSON hash mismatch: {input_hash} != {declared_output.get('sha256')}")
    if len(rows) != int(declared_output.get("rows", -1)):
        raise ValueError(f"curated JSON row mismatch: {len(rows)} != {declared_output.get('rows')}")

    curation_manifest_hash = file_sha256(curation_manifest_file)
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    answer_schema_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    verl_rows = []
    for index, row in enumerate(rows):
        problem_id = _required_text(row, "id", index)
        source_id = _required_text(row, "source_id", index)
        source = _required_text(row, "source", index)
        split = _required_text(row, "split", index)
        problem = _required_text(row, "problem", index)
        answer = _required_text(row, "answer", index)
        answer_schema = _required_text(row, "answer_schema", index)
        topic = _required_text(row, "topic", index)

        if problem_id in seen_ids:
            raise ValueError(f"duplicate curated id: {problem_id}")
        seen_ids.add(problem_id)
        if problem in seen_prompts:
            raise ValueError(f"duplicate curated prompt at row {index}: {problem_id}")
        seen_prompts.add(problem)
        if row.get("answer_verified") is not True:
            raise ValueError(f"unverified answer at row {index}: {problem_id}")
        if answer_schema not in SUPPORTED_ANSWER_SCHEMAS:
            raise ValueError(f"unsupported answer_schema at row {index}: {answer_schema!r}")

        answer_schema_counts[answer_schema] += 1
        split_counts[split] += 1
        verl_rows.append(
            {
                # Per-source labels preserve contest/year slices in validation logs.
                "data_source": split,
                "prompt": [{"role": "user", "content": problem}],
                "ability": "math",
                "reward_model": {"style": "rule", "ground_truth": answer},
                "extra_info": {
                    "index": index,
                    "problem_id": problem_id,
                    "answer": answer,
                    "answer_schema": answer_schema,
                    "answer_verified": True,
                    "source": source,
                    "source_id": source_id,
                    "split": split,
                    "topic": topic,
                    "curation_name": curation_name,
                    "curation_manifest_sha256": curation_manifest_hash,
                    "curation_panel_sha256": input_hash,
                },
            }
        )

    output_file.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(verl_rows, schema=VERL_SCHEMA)
    pq.write_table(
        table,
        output_file,
        compression="zstd",
        data_page_version="1.0",
        row_group_size=max(len(verl_rows), 1),
        use_dictionary=False,
        version="2.6",
        write_statistics=True,
    )

    output_manifest: dict[str, Any] = {
        "format_version": 1,
        "name": curation_name,
        "curated_json": {
            "path": _display_path(input_file),
            "rows": len(rows),
            "sha256": input_hash,
        },
        "curation_manifest": {
            "path": _display_path(curation_manifest_file),
            "sha256": curation_manifest_hash,
        },
        "output": {
            "path": _display_path(output_file),
            "rows": len(verl_rows),
            "sha256": file_sha256(output_file),
        },
        "counts": {
            "by_answer_schema": dict(sorted(answer_schema_counts.items())),
            "by_split": dict(sorted(split_counts.items())),
        },
        "settings": {
            "data_source": "curated split name",
            "source_order_preserved": True,
            "unverified_answer": "error",
            "unsupported_answer_schema": "error",
        },
    }
    output_manifest_file.parent.mkdir(parents=True, exist_ok=True)
    output_manifest_file.write_text(
        json.dumps(output_manifest, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return output_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="curated JSON panel")
    parser.add_argument("--curation-manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--output-manifest", required=True, type=Path)
    args = parser.parse_args()
    manifest = export_verl_dataset(
        args.input,
        args.curation_manifest,
        args.output,
        args.output_manifest,
    )
    print(
        f"wrote {manifest['output']['rows']} rows -> {manifest['output']['path']} "
        f"(sha256={manifest['output']['sha256']})"
    )


if __name__ == "__main__":
    main()
