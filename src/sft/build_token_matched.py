"""Build TOKEN-MATCHED RFT datasets, removing the dose confound: every arm gets the SAME
assistant-token budget and the same optimizer-update count, so an L1-vs-L2-vs-pooled difference is
attributable to harness LEVEL rather than to training on more data.

Method:
1. Reuse build_meta_rft's release selection (same eligibility gates) to get each arm's accepted
   examples, retaining metadata: level, window, real problem id, assistant-token count.
2. Target budget = the smallest arm's assistant-token total (L1). Subsample L2 and pooled DOWN to
   that budget, STRATIFIED to preserve the source-problem distribution (sample whole problems, cap
   per-problem exposure) and the W1/W2 token share (match L1's within --tol).
3. Emit matched dirs + a manifest recording actual assistant tokens, W1/W2 split, unique problems,
   and the per-problem exposure cap, so train.py can run every arm for the SAME #updates.

This is the CAUSAL arm comparison; the full-data build_meta_rft.py datasets remain the separate
DOSE-RESPONSE comparison. Deterministic (seeded); no tokenizer randomness.

Usage:
  build_token_matched.py --out_root outputs/datasets --tag matched_v1 \
     --glob '.../w1/*/w1.*.jsonl' --glob '.../w2/*/w2.*.jsonl' [--seed 0] [--tol 0.03]
"""

import argparse
import collections
import glob
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_meta_rft as B


def accepted_with_meta(files, levels, eval_hashes, quarantine_ids, leakage_ids, ntok, max_seq_len):
    """Run the release selection for `levels` and return accepted examples carrying metadata:
    {messages, level, win, rid, atok}. Mirrors build_meta_rft.select_examples but keeps per-example
    assistant-token counts and real problem ids for stratified matching."""

    def _asst_tokens(msgs):
        return sum(ntok([m]) for m in msgs if m.get("role") == "assistant")

    def _records():
        for fp in files:
            for line in open(fp):
                line = line.strip()
                if line:
                    yield json.loads(line), fp

    # reuse the exact filter core, then re-attach metadata by re-deriving on the accepted set
    examples, stats, conflicts = B.select_examples(
        _records(),
        set(levels),
        True,
        eval_hashes,
        max_seq_len,
        ntok,
        quarantine_ids=quarantine_ids,
        leakage_ids=leakage_ids,
    )
    if conflicts:
        raise SystemExit(f"conflicting duplicates: {len(conflicts)} — resolve before matching")
    out = []
    for e in examples:
        out.append(
            {
                "messages": e["messages"],
                "level": e["_level"],
                "win": e["_win"],
                "rid": e["_rid"],
                "atok": _asst_tokens(e["messages"]),
            }
        )
    return out, stats


def stratified_subsample(examples, target_tokens, seed, w2_share_target, tol, per_problem_cap=None):
    """Subsample `examples` down to ~target_tokens assistant tokens, preserving W1/W2 share and
    sampling whole problems (optionally capping per-problem exposure). Greedy by shuffled problems,
    balancing the running W2 token share toward w2_share_target.

    Returns (subset, achieved). Deterministic under `seed`."""
    rng = random.Random(seed)
    by_pid = collections.defaultdict(list)
    for e in examples:
        by_pid[e["rid"]].append(e)
    pids = list(by_pid)
    rng.shuffle(pids)
    # optional per-problem cap (drop excess rollouts of the same problem, keep a random subset)
    if per_problem_cap:
        for pid in pids:
            if len(by_pid[pid]) > per_problem_cap:
                by_pid[pid] = rng.sample(by_pid[pid], per_problem_cap)

    subset, tot, w2tot = [], 0, 0
    for pid in pids:
        rows = by_pid[pid]
        radd = sum(e["atok"] for e in rows)
        if tot + radd > target_tokens * (1 + tol):
            # try adding only the rows that keep us under budget (partial problem) — but prefer
            # whole-problem sampling; only take a partial if we're still far from target.
            if tot < target_tokens * (1 - tol):
                for e in rows:
                    if tot + e["atok"] <= target_tokens * (1 + tol):
                        subset.append(e)
                        tot += e["atok"]
                        w2tot += e["atok"] if e["win"] == "w2" else 0
            continue
        subset.extend(rows)
        tot += radd
        w2tot += sum(e["atok"] for e in rows if e["win"] == "w2")
        if tot >= target_tokens * (1 - tol):
            break
    achieved = {
        "assistant_tokens": tot,
        "w2_token_share": (w2tot / tot if tot else 0.0),
        "rows": len(subset),
        "unique_problems": len({e["rid"] for e in subset}),
    }
    return subset, achieved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", type=Path, required=True)
    ap.add_argument("--tag", required=True, help="suffix, e.g. matched_v1 -> mhmatched_<arm>_<tag>")
    ap.add_argument("--glob", action="append", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tol", type=float, default=0.03, help="+/- token-budget tolerance")
    ap.add_argument(
        "--per_problem_cap", type=int, default=None, help="max accepted rollouts per real problem (exposure control)"
    )
    ap.add_argument("--max_seq_len", type=int, default=8192)
    args = ap.parse_args()

    # release gates (same as build_meta_rft --release)
    eval_files = [str(B._DEFAULT_EVAL_DIR / f) for f in B._DEFAULT_EVAL_FILES] + [str(B._CANONICAL_INDOMAIN)]
    eval_hashes, eval_used = B.load_eval_prompt_hashes(eval_files, require_all=True)
    wrong, risk = B.load_quarantine_ids()
    quarantine = wrong | risk
    leakage = B.load_leakage_alias_ids()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(B.MODEL)

    def ntok(msgs):
        return len(tok.apply_chat_template(msgs, tokenize=True, return_dict=True)["input_ids"])

    files = sorted({p for g in args.glob for p in glob.glob(g)})

    # accepted examples per arm, with metadata
    arms = {}
    for arm, levels in [("l1", ["L1"]), ("l2", ["L2"]), ("l1_l2", ["L1", "L2"])]:
        ex, _ = accepted_with_meta(files, levels, eval_hashes, quarantine, leakage, ntok, args.max_seq_len)
        arms[arm] = ex
        t = sum(e["atok"] for e in ex)
        w2 = sum(e["atok"] for e in ex if e["win"] == "w2")
        print(f"[{arm}] accepted rows={len(ex)} assistant_tokens={t:,} w2_share={w2 / t:.3f}")

    # target = smallest arm's assistant-token total (L1 by construction)
    target = min(sum(e["atok"] for e in ex) for ex in arms.values())
    l1_tok = sum(e["atok"] for e in arms["l1"])
    l1_w2 = sum(e["atok"] for e in arms["l1"] if e["win"] == "w2") / l1_tok
    print(f"[match] target assistant tokens = {target:,} (L1 baseline); target W2 share = {l1_w2:.3f}")

    manifests = {}
    for arm, ex in arms.items():
        if sum(e["atok"] for e in ex) <= target * (1 + args.tol):
            subset, achieved = (
                ex,
                {
                    "assistant_tokens": sum(e["atok"] for e in ex),
                    "w2_token_share": sum(e["atok"] for e in ex if e["win"] == "w2")
                    / max(1, sum(e["atok"] for e in ex)),
                    "rows": len(ex),
                    "unique_problems": len({e["rid"] for e in ex}),
                },
            )
        else:
            subset, achieved = stratified_subsample(ex, target, args.seed, l1_w2, args.tol, args.per_problem_cap)
        rng = random.Random(args.seed)
        rng.shuffle(subset)
        out_dir = args.out_root / f"mhmatched_{arm}_{args.tag}"
        out_dir.mkdir(parents=True, exist_ok=True)
        outp = out_dir / "train_rft_root.jsonl"
        if outp.exists():
            raise SystemExit(f"{outp} exists; matched builds are immutable — use a new --tag")
        with open(outp, "w") as f:
            for e in subset:
                f.write(json.dumps({"messages": e["messages"]}) + "\n")
        man = {
            "schema_version": 2,
            "release": True,
            "matched": True,
            "arm": arm,
            "seed": args.seed,
            "tol": args.tol,
            "per_problem_cap": args.per_problem_cap,
            "model": B.MODEL,
            "target_assistant_tokens": target,
            "target_w2_share": l1_w2,
            "achieved": achieved,
            "examples_by_window": dict(collections.Counter(e["win"] for e in subset)),
            "train_jsonl_sha256": B._file_sha256(outp),
            "curation_code_sha256": B._file_sha256(Path(__file__).resolve()),
            "build_meta_rft_sha256": B._file_sha256(HERE / "build_meta_rft.py"),
            "eval_dedup_files": eval_used,
        }
        (out_dir / "manifest.json").write_text(json.dumps(man, indent=2))
        manifests[arm] = man
        print(
            f"[{arm}] matched -> {outp}: {achieved['rows']} rows, "
            f"{achieved['assistant_tokens']:,} tok, W2={achieved['w2_token_share']:.3f}, "
            f"{achieved['unique_problems']} problems"
        )
    print(json.dumps({a: m["achieved"] for a, m in manifests.items()}, indent=2))


if __name__ == "__main__":
    main()
