"""Download the third-party benchmark data this release does not redistribute, and rebuild its files.

Every source is a Hugging Face dataset at a pinned commit, listed in `fetch_data.lock.json` with the
sha256 of the file read from it. Run from `src/`, the script writes:

  harness/datasets/{aime,hmmt}_*.json             the contest files, converted from parquet
  harness/datasets/subsample/acereason_1k.json     AceReason-Math rows at subsample/subsample_1k.idx.json
  harness/datasets/acereason_eval_60.json          AceReason-Math rows at acereason_eval_60.idx.json
  harness/datasets/curated/{aime,hmmt}_validation_v1.json   curate_math_dataset.py with its policy
  harness/datasets/curated/pooled_aime_hmmt_238.json        benchmarks/make_pooled_manifest.py
  harness/datasets/curated/acereason60_indomain_v2.json     AceReason-Math rows at its .idx.json

Each file must match the sha256 that already pins it: a policy's `sources` entry, the `output` of the
file's `.manifest.json`, or the lock's `outputs` where nothing else does. A file is moved into place
only on a match, and the first mismatch stops the build. Downloads stay in the Hugging Face cache
(`HF_HOME`), outside the repository.

Usage (from src/):
    python data_curation/fetch_data.py           # download, build and verify every file
    python data_curation/fetch_data.py --check   # verify the files on disk; no network
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC / "data_curation"))
sys.path.insert(0, str(SRC / "benchmarks"))

LOCK = "data_curation/fetch_data.lock.json"
POLICIES = (
    "data_curation/policies/aime_validation_v1.policy.json",
    "data_curation/policies/hmmt_validation_v1.policy.json",
)
CURATED = {
    "harness/datasets/curated/aime_validation_v1.json": POLICIES[0],
    "harness/datasets/curated/hmmt_validation_v1.json": POLICIES[1],
}
POOLED = "harness/datasets/curated/pooled_aime_hmmt_238.json"
INDOMAIN = "harness/datasets/curated/acereason60_indomain_v2.json"
ACEREASON = "nvidia/AceReason-Math"
# AceReason-Math subsets: output -> row-index file
ACEREASON_SUBSETS = {
    "harness/datasets/subsample/acereason_1k.json": "harness/datasets/subsample/subsample_1k.idx.json",
    "harness/datasets/acereason_eval_60.json": "harness/datasets/acereason_eval_60.idx.json",
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load(rel: str):
    return json.loads((SRC / rel).read_text(encoding="utf-8"))


def _sibling(rel: str, suffix: str) -> str:
    path = Path(rel)
    return str(path.with_name(path.stem + suffix))


def expected_hashes(lock: dict) -> dict[str, str]:
    """sha256 of every file this script writes, read from the file that already pins it."""
    want = dict(lock["outputs"])
    for policy in POLICIES:
        for source in _load(policy)["sources"]:
            want[source["path"]] = source["sha256"]
    for panel in (*CURATED, POOLED, INDOMAIN):
        want[panel] = _load(_sibling(panel, ".manifest.json"))["output"]["sha256"]
    unpinned = [s["output"] for s in lock["sources"] if "output" in s and s["output"] not in want]
    if unpinned:
        raise SystemExit(f"no policy pins {unpinned}")
    return want


def contest_rows(parquet: Path, repo: str) -> list[dict]:
    """A contest parquet in the harness schema: id, problem, answer, answer_type, source[, problem_type]."""
    import pyarrow.parquet as pq

    rows = []
    for record in pq.read_table(parquet).to_pylist():
        row = {
            "id": str(record["id"] if "id" in record else record["problem_idx"]),
            "problem": record["problem"],
            "answer": str(record["answer"]),
            "answer_type": "math",
            "source": repo,
        }
        if record.get("problem_type") is not None:
            row["problem_type"] = record["problem_type"]
        rows.append(row)
    return rows


def acereason_rows(jsonl: Path) -> dict[int, dict]:
    """AceReason-Math rows keyed by line number, the row id every index here uses."""
    with jsonl.open(encoding="utf-8") as handle:
        return {number: json.loads(line) for number, line in enumerate(handle) if line.strip()}


def acereason_subset(rows: dict[int, dict], index: list[int]) -> bytes:
    subset = [{"id": str(i), "problem": rows[i]["problem"], "answer": rows[i]["answer"]} for i in index]
    return json.dumps(subset, indent=2).encode()


def indomain_panel(rows: dict[int, dict], index: list[dict]) -> bytes:
    """acereason60_indomain_v2: statements and golds stripped, annotations from the index."""
    panel = [
        {
            "answer": str(rows[int(entry["source_id"])]["answer"]).strip(),
            "answer_schema": entry["answer_schema"],
            "answer_type": "math",
            "answer_verified": True,
            "id": f"acereason_indomain_v2:{entry['source_id']}",
            "problem": str(rows[int(entry["source_id"])]["problem"]).strip(),
            "source": ACEREASON,
            "source_id": entry["source_id"],
            "split": "acereason60_indomain_v2",
            "topic": entry["topic"],
        }
        for entry in index
    ]
    return (json.dumps(panel, ensure_ascii=True, indent=2, sort_keys=True) + "\n").encode()


def place(rel: str, data: bytes, want: dict[str, str]) -> None:
    """Write `data` to `rel` atomically, only if its sha256 is the pinned one."""
    actual = sha256(data)
    if actual != want[rel]:
        raise SystemExit(f"{rel}: built sha256 {actual} != pinned {want[rel]}; not written")
    path = SRC / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    print(f"wrote {rel}")


def download(source: dict) -> Path:
    """The pinned file of one source, from the Hugging Face cache, checked against the lock."""
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(source["repo"], source["file"], repo_type="dataset", revision=source["revision"]))
    actual = sha256(path.read_bytes())
    if actual != source["sha256"]:
        raise SystemExit(f"{source['repo']}@{source['revision']}:{source['file']}: sha256 {actual} != locked")
    return path


def build(lock: dict, want: dict[str, str]) -> None:
    import curate_math_dataset
    import make_pooled_manifest

    files = {source["repo"]: download(source) for source in lock["sources"]}
    for source in lock["sources"]:
        if "output" in source:
            rows = contest_rows(files[source["repo"]], source["repo"])
            place(source["output"], (json.dumps(rows, indent=2) + "\n").encode(), want)

    rows = acereason_rows(files[ACEREASON])
    for rel, index in ACEREASON_SUBSETS.items():
        place(rel, acereason_subset(rows, _load(index)), want)
    place(INDOMAIN, indomain_panel(rows, _load(_sibling(INDOMAIN, ".idx.json"))), want)

    with tempfile.TemporaryDirectory() as tmp:
        for rel, policy in CURATED.items():
            out = Path(tmp) / Path(rel).name
            # The shipped manifest stays as it is; the rebuilt one only carries the output.
            curate_math_dataset.curate_dataset(policy, out, Path(tmp) / "manifest.json", check_references=False)
            place(rel, out.read_bytes(), want)
    place(POOLED, make_pooled_manifest.pooled_bytes(), want)


def check(want: dict[str, str], *, verbose: bool = True) -> int:
    bad = 0
    for rel, expected in sorted(want.items()):
        path = SRC / rel
        if not path.is_file():
            status = "MISSING"
        elif sha256(path.read_bytes()) != expected:
            status = "MISMATCH"
        else:
            status = "ok"
        bad += status != "ok"
        if verbose or status != "ok":
            print(f"{status:8} {rel}")
    print(f"{len(want) - bad}/{len(want)} files match their pinned sha256")
    if bad:
        print("run `python data_curation/fetch_data.py` from src/ to rebuild them")
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="verify the files on disk against their pins; no network")
    args = parser.parse_args(argv)
    # Policy source paths are relative to src/.
    os.chdir(SRC)
    lock = _load(LOCK)
    want = expected_hashes(lock)
    if not args.check:
        build(lock, want)
    return check(want, verbose=args.check)


if __name__ == "__main__":
    sys.exit(main())
