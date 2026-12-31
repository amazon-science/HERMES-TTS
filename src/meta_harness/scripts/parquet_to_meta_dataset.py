"""Convert a verl-format training parquet into the JSON list generate_meta --dataset_path expects.

The cleaned AceReason-1K release is stored for verl: one row per problem with `prompt` as a chat
message list and the gold under `reward_model.ground_truth`. generate_meta wants a JSON list of
{id, problem, answer, ...}, so the conversion pulls the problem out of the LAST user message and the
gold out of the reward_model struct.

Two things this deliberately does NOT do:
  * invent an `answer_schema`. The golds are mixed shapes (753 plain ints, 96 LaTeX, 151 other), so
    no single strict schema fits; leaving the field absent makes grading fall through to math_verify
    (lenient), which is the honest default. Records graded this way are NOT on the same scale as
    strict-AIME cells and must not be pooled with them without saying so.
  * silently deduplicate. Duplicates are REPORTED and kept unless --drop_duplicates is passed, so a
    changed row count is always a deliberate act.

Carries `mean_reward` through as a difficulty signal (present on every row of the 1k release), plus
the source dataset tag, so downstream analysis can bin by difficulty without rejoining the parquet.

Usage:
  parquet_to_meta_dataset.py --parquet .../reasoning_cache_stage1_train_release_1k.parquet \
      --out ../harness/datasets/curated/acereason_rc1k_clean.json --id_prefix rc1k
"""

import argparse
import collections
import hashlib
import json
import re
from pathlib import Path


def norm_key(s: str) -> str:
    """Normalized problem text, for duplicate + contamination checks only (never emitted)."""
    return re.sub(r"[^a-z0-9]", "", " ".join(str(s).split()).lower())[:200]


def problem_of(prompt) -> str:
    msgs = list(prompt) if not isinstance(prompt, str) else json.loads(prompt)
    for m in reversed(msgs):
        if isinstance(m, dict) and m.get("role") == "user":
            return m.get("content", "") or ""
    return (msgs[0].get("content", "") if msgs and isinstance(msgs[0], dict) else "") or ""


def gold_of(reward_model) -> str:
    if isinstance(reward_model, dict):
        return str(reward_model.get("ground_truth", ""))
    return str(reward_model)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--id_prefix", default="rc1k")
    ap.add_argument(
        "--drop_duplicates",
        action="store_true",
        help="drop rows whose normalized problem text repeats (default: keep + report)",
    )
    ap.add_argument(
        "--contamination_check",
        type=Path,
        action="append",
        default=[],
        help="eval dataset JSON to check against; repeat. Nonzero overlap FAILS.",
    )
    args = ap.parse_args()

    import pandas as pd

    df = pd.read_parquet(args.parquet)
    print(f"read {len(df)} rows from {args.parquet.name}  columns={list(df.columns)}")

    records, seen = [], {}
    dup_rows = []
    for i, row in enumerate(df.itertuples(index=False)):
        d = row._asdict()
        problem = problem_of(d.get("prompt"))
        answer = gold_of(d.get("reward_model"))
        if not problem.strip() or not answer.strip():
            raise SystemExit(f"row {i}: empty problem or gold -- refusing to emit a broken dataset")
        k = norm_key(problem)
        if k in seen:
            dup_rows.append((i, seen[k]))
            if args.drop_duplicates:
                continue
        else:
            seen[k] = i
        rm = d.get("reward_model")
        rec = {
            # id must be stable across regenerations: derive from the problem text, not the row index,
            # so a reordered parquet does not silently renumber every problem.
            "id": f"{args.id_prefix}_{hashlib.sha256(problem.encode()).hexdigest()[:12]}",
            "problem": problem,
            "answer": answer,
            "source": str(d.get("data_source") or args.parquet.stem),
            "source_row": i,
        }
        if isinstance(rm, dict) and rm.get("mean_reward") is not None:
            rec["mean_reward"] = float(rm["mean_reward"])
        records.append(rec)

    print(
        f"emitted {len(records)} records; duplicate normalized problems: {len(dup_rows)}"
        + (" (DROPPED)" if args.drop_duplicates else " (KEPT -- pass --drop_duplicates to remove)")
    )
    for i, j in dup_rows[:5]:
        print(f"    row {i} duplicates row {j}")

    ids = collections.Counter(r["id"] for r in records)
    clash = {k: v for k, v in ids.items() if v > 1}
    if clash and not args.drop_duplicates:
        print(f"  NOTE: {len(clash)} id(s) repeat because the problem text repeats: {list(clash)[:3]}")
    elif clash:
        raise SystemExit(f"id collision after dedup: {list(clash)[:5]}")

    for path in args.contamination_check:
        ev = json.load(open(path))
        pe = {norm_key(r["problem"]) for r in ev}
        inter = {r["id"] for r in records if norm_key(r["problem"]) in pe}
        print(f"  contamination vs {Path(path).name}: n_eval={len(ev)} overlap={len(inter)}")
        if inter:
            raise SystemExit(f"CONTAMINATED: {len(inter)} problems also appear in {path}")

    shapes = collections.Counter()
    for r in records:
        a = r["answer"].strip()
        shapes["int" if a.lstrip("-").isdigit() else ("latex" if "\\" in a or "{" in a else "other")] += 1
    print(f"  gold shapes: {dict(shapes)}  (no answer_schema emitted -> lenient math_verify)")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(records, f, ensure_ascii=False, indent=1)
    tmp.replace(args.out)
    sha = hashlib.sha256(args.out.read_bytes()).hexdigest()

    manifest = {
        "source_parquet": str(args.parquet),
        "source_parquet_sha256": hashlib.sha256(args.parquet.read_bytes()).hexdigest(),
        "records": len(records),
        "duplicates_found": len(dup_rows),
        "duplicates_dropped": bool(args.drop_duplicates),
        "answer_schema": None,
        "grading_note": "no answer_schema -> math_verify (lenient); NOT on the same scale as strict-AIME cells",
        "gold_shapes": dict(shapes),
        "contamination_checked": [str(p) for p in args.contamination_check],
        "dataset_sha256": sha,
    }
    mpath = args.out.with_suffix(".manifest.json")
    with open(mpath, "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    print(f"\nwrote {args.out}  ({len(records)} records, sha256 {sha[:16]}…)")
    print(f"wrote {mpath}")


if __name__ == "__main__":
    main()
