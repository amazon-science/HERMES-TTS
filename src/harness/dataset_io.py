"""Shared JSON dataset loading for inference entrypoints."""

from __future__ import annotations

import json
from pathlib import Path

OPTIONAL_RECORD_FIELDS = ("answer_schema", "source", "split", "topic")


def load_dataset(dataset_path: str | Path) -> list[dict]:
    """Load required math fields without discarding curation metadata."""
    path = Path(dataset_path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; benchmark files are built by `python data_curation/fetch_data.py`")
    with path.open(encoding="utf-8") as handle:
        rows = json.load(handle)
    return [
        {
            "problem": row["problem"],
            "problem_id": str(row["id"]),
            "label": row["answer"],
            **{field: row[field] for field in OPTIONAL_RECORD_FIELDS if field in row},
        }
        for row in rows
    ]
