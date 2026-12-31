"""Write the provenance manifest for `pooled_aime_hmmt_238`, the panel every headline number uses.

The manifest records the panel's sha256, row count and pooled contests, so a reader can check that
their copy matches ours. It is generated rather than hand-written, and records the script that wrote it,
so it can be regenerated. Paths are repo-relative; the sibling manifests record an older layout
(`staged_training/inference/datasets/...`) that does not exist in this release.

The panel itself is not shipped: `pooled_bytes()` concatenates the two `DERIVED_FROM` panels, and
`data_curation/fetch_data.py` writes it after checking its sha256 against this manifest.

Usage:
    python benchmarks/make_pooled_manifest.py            # writes beside the dataset
    python benchmarks/make_pooled_manifest.py --check     # verify without writing (exit 1 on drift)
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent  # src/
REL = "harness/datasets/curated/pooled_aime_hmmt_238.json"
DERIVED_FROM = ["harness/datasets/curated/aime_validation_v1.json", "harness/datasets/curated/hmmt_validation_v1.json"]


def pooled_bytes() -> bytes:
    """The pooled panel: the AIME rows, then the HMMT rows, as compact JSON."""
    rows = []
    for rel in DERIVED_FROM:
        rows += json.loads(_require(SRC / rel).read_text(encoding="utf-8"))
    return json.dumps(rows).encode()


def _require(path: Path) -> Path:
    if not path.is_file():
        raise SystemExit(f"{path} not found; run `python data_curation/fetch_data.py` from src/")
    return path


def build() -> dict:
    ds = SRC / REL
    raw = _require(ds).read_bytes()
    rows = json.loads(raw)
    by_source = dict(sorted(Counter(r.get("source", "?") for r in rows).items()))
    # Count on the `split` field, not on a substring of `source`: "aime" in source.lower() would also
    # swallow a BeyondAIME row if one were ever pooled in.
    aime = sum(1 for r in rows if str(r.get("split", "")).startswith("aime"))
    return {
        "name": "pooled_aime_hmmt_238",
        "format_version": 1,
        "generated_by": f"python {Path(__file__).relative_to(SRC)}",
        "output": {
            "path": REL,
            "rows": len(rows),
            "sha256": hashlib.sha256(raw).hexdigest(),
        },
        "derived_from": DERIVED_FROM,
        "counts": {
            "by_source": by_source,
            "by_split": dict(sorted(Counter(r.get("split", "?") for r in rows).items())),
            "by_topic": dict(sorted(Counter(r.get("topic", "?") for r in rows).items())),
            "aime": aime,
            "hmmt": len(rows) - aime,
            "answer_verified": sum(1 for r in rows if r.get("answer_verified")),
        },
        "notes": [
            "The pooled panel behind every avg@16 in the paper: 90 AIME + 148 HMMT problems.",
            "Golds and statements carry the per-source corrections recorded in the two parent "
            "manifests; `answer_verified` counts rows whose gold was independently re-derived.",
            "Problem statements originate from the upstream HuggingFace datasets named in `by_source` "
            "and remain under their own licences.",
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="compare against the file on disk, do not write")
    a = ap.parse_args()

    man = build()
    # with_name(stem + ...), not chained with_suffix: on a stem containing a dot ("pooled_x.v2.json")
    # with_suffix("") strips ".v2" and would silently write a manifest under the wrong name.
    ds = SRC / REL
    out = ds.with_name(ds.stem + ".manifest.json")
    payload = json.dumps(man, indent=1, sort_keys=True) + "\n"

    if a.check:
        if not out.is_file():
            print(f"MISSING: {out.name}")
            return 1
        same = out.read_text() == payload
        print(f"{out.name}: {'OK' if same else 'DRIFT -- rerun without --check'}")
        return 0 if same else 1

    out.write_text(payload)
    c = man["counts"]
    print(
        f"wrote {out.name}: rows={man['output']['rows']} "
        f"({c['aime']} AIME + {c['hmmt']} HMMT), sha256={man['output']['sha256'][:16]}…"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
