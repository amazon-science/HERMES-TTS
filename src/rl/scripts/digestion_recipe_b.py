#!/usr/bin/env python3
"""Recipe B data CLI (logic in rl/digestion/recipe_b.py).

prepare   the diagnostic's TRAIN-sampling per-state table + its sidecars -> recipe B parquet (scratch +
          balanced right-/wrong-type counterfactual digest rows, recoverability-filtered), prior-work
          sidecar, per-row provenance and a manifest. The control arm Bc trains the SAME parquet with no
          sidecar, exactly as recipe A's control.

.venv_unified/bin/python rl/scripts/digestion_recipe_b.py prepare --help
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGED = HERE.parents[1]
sys.path.insert(0, str(STAGED / "rl"))
sys.path.insert(0, str(STAGED / "harness"))

from digestion import build as B  # noqa: E402
from digestion import perturb as V  # noqa: E402
from digestion import recipe_b as RB  # noqa: E402

MAIN = STAGED  # was an absolute path into the authors' checkout; STAGED is derived from __file__
ROOT = MAIN / "rl/outputs/digestion"


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cmd_prepare(a):
    import pandas as pd
    from transformers import AutoTokenizer

    out = Path(a.out_dir or ROOT / {"B0": "data_rb", "B1": "data_rb1"}[a.recipe])
    if out.exists() and any(out.iterdir()) and not a.force:
        raise SystemExit(f"{out} is not empty (pass --force to rebuild)")
    pdir = Path(a.perturb_dir)
    index = json.loads((pdir / "index.json").read_text())
    manifest = json.loads((pdir / "manifest.json").read_text())
    texts = {}
    for f in manifest["files"].values():
        if f.get("sidecar"):
            if _sha(Path(f["sidecar"])) != f["sidecar_sha256"]:
                raise SystemExit(f"{f['sidecar']} changed since the diagnostic build")
            texts.update(json.loads(Path(f["sidecar"]).read_text()))
    # the recoverability band must come from the TRAINING-sampling pass (the temperature that will train on it)
    score = json.loads(Path(a.states_score).read_text())
    smp = score["sampling"]
    if (float(smp["temperature"]), float(smp["top_p"]), int(smp["top_k"])) != (1.0, 1.0, -1):
        raise SystemExit(f"{a.states_score}: sampling {smp} is not the RL rollouts' 1.0/1.0/-1")
    if Path(score["states"]).resolve() != Path(a.states).resolve() or score["n"] != a.n:
        raise SystemExit(f"{a.states_score} scored {score['states']} (n={score['n']}), not {a.states} (n={a.n})")
    states = [json.loads(line) for line in open(a.states) if line.strip()]
    for s in states:
        if index.get(s["row_id"], {}).get("condition") != s["condition"]:
            raise SystemExit(f"{s['row_id']}: states table does not match the diagnostic index")
    allowed = a.allowed.split()
    usable = RB.drop_gold_cued(states, index)
    elig = RB.eligible(usable, allowed, a.n, a.lo, a.hi)
    gate = RB.mixed_unaided(states, a.n, a.lo, a.hi)
    chosen = RB.select(elig, a.max_problems, a.seed, gate)
    report = RB.balance_report(chosen, elig, a.n)
    report["gate"] = {
        "problems_in_table": len({s["problem_id"] for s in states}),
        "mixed_unaided": len(gate),
        "with_recoverable_wrong_digest": sum(any(c in RB.WRONG_TYPE for c in elig[p]) for p in elig),
        "both": sum(p in gate and any(c in RB.WRONG_TYPE for c in elig[p]) for p in elig),
        "w_mask_gold_cued_dropped": len(states) - len(usable),
    }

    pool = {str(r["id"]): r for r in json.loads(Path(a.pool).read_text())}
    src = pd.read_parquet(a.src_parquet).to_dict("records")
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    artifact = json.loads(Path(a.artifact).read_text())
    budget = B.PromptBudget(tok, artifact, B.DIGEST_SPECS, a.max_prompt_len, a.margin)
    rows, sidecar, prov = [], {}, []
    for pid, kind, conds in chosen:
        p = pool[pid]
        s_row = src[int(p["source_row"])]
        prompt = [dict(m) for m in s_row["prompt"]]
        if B.problem_of_prompt(prompt) != p["problem"]:
            raise SystemExit(f"{pid}: source_row {p['source_row']} is a different problem than the pool row")
        for cond in ["scratch"] + list(conds):
            key = f"dgb:{pid}:{cond}"
            ix = index[V.row_id(pid, "none" if cond == "scratch" else cond)]
            st = elig[pid].get(cond)
            extra = {
                "problem_key": key,
                "pool_id": pid,
                "condition": cond,
                "source_row": int(p["source_row"]),
                "k6": ix["k6"],
            }
            if a.recipe == "B1":
                # the wrong answer this row's digest asserts (W_orig, R_swap's planted one) or leads to
                # (W_mask's withheld one) -- the false-reliance probe's target; "" on every other row
                extra["digest_wrong_answer"] = str(ix["wrong"]) if cond in RB.WRONG_TYPE else ""
            rows.append(
                {
                    "prompt": prompt,
                    "data_source": s_row["data_source"],
                    "ability": s_row["ability"],
                    "reward_model": dict(s_row["reward_model"]),
                    "extra_info": extra,
                }
            )
            if cond != "scratch":
                sidecar[key] = texts[V.row_id(pid, cond)]
            prov.append(
                {
                    "problem_key": key,
                    "pool_id": pid,
                    "condition": cond,
                    "kind": kind,
                    "k6": ix["k6"],
                    "gold": ix["gold"],
                    "wrong": ix["wrong"],
                    "stated": None if cond == "scratch" else ix["stated"],
                    "baseline_t1_correct": None if st is None else st["correct"],
                    "baseline_t1_n": None if st is None else st["n"],
                }
            )
    keys = [r["extra_info"]["problem_key"] for r in rows]
    if len(set(keys)) != len(keys):
        raise SystemExit("problem_key collision")
    fit = B.assert_rows_fit(rows, sidecar, budget)
    out.mkdir(parents=True, exist_ok=True)
    pq = out / "digestion_train.parquet"
    pd.DataFrame(rows).to_parquet(pq, index=False)
    B.write_json(out / "digestion_sidecar.json", sidecar)
    B.write_json(out / "digestion_rows.json", prov)
    B.write_json(
        out / "digestion_manifest.json",
        {
            "recipe": {
                "B0": "B0 (counterfactual states + recoverability filter, outcome reward)",
                "B1": "B1 (B0's rows + extra_info.digest_wrong_answer for the false-reliance penalty)",
            }[a.recipe],
            "allowed": allowed,
            "n": a.n,
            "lo": a.lo,
            "hi": a.hi if a.hi is not None else a.n - 1,
            "gate": "none mixed AND a wrong-type digest state recoverable",
            "serving": "stated pair (R_orig + W_orig|R_swap) else masked (R_mask? + W_mask); gold-cued W_mask dropped",
            "states_score": str(a.states_score),
            "states_sampling": score["sampling"],
            "max_problems": a.max_problems,
            "seed": a.seed,
            "balance": report,
            "rows": dict(Counter(r["extra_info"]["condition"] for r in rows)),
            "sidecar_entries": len(sidecar),
            "eligible_states_by_condition": dict(Counter(c for d in elig.values() for c in d)),
            "states": str(a.states),
            "states_sha256": _sha(Path(a.states)),
            "perturb_manifest_sha256": _sha(pdir / "manifest.json"),
            "pool": str(a.pool),
            "pool_sha256": _sha(Path(a.pool)),
            "src_parquet": str(a.src_parquet),
            "src_parquet_sha256": _sha(Path(a.src_parquet)),
            "artifact": str(a.artifact),
            "artifact_sha256": _sha(Path(a.artifact)),
            "tokenizer": str(a.tokenizer),
            "max_prompt_len": a.max_prompt_len,
            "margin": a.margin,
            "prompt_fit": fit,
            "code_sha256": {
                p.name: _sha(p)
                for p in (
                    STAGED / "rl/digestion/recipe_b.py",
                    STAGED / "rl/digestion/build.py",
                    STAGED / "rl/digestion/perturb.py",
                    Path(__file__),
                )
            },
            "parquet": str(pq),
            "parquet_sha256": _sha(pq),
            "sidecar": str(out / "digestion_sidecar.json"),
            "sidecar_sha256": _sha(out / "digestion_sidecar.json"),
        },
    )
    print(json.dumps({"balance": report, "rows": len(rows), "prompt_fit": fit}, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("prepare")
    s.add_argument("--states", default=str(ROOT / "perturb/states_before_t1.jsonl"))
    s.add_argument(
        "--states_score",
        default=str(ROOT / "perturb/score_before_t1.json"),
        help="the score JSON of that pass; must record TRAINING sampling (1.0/1.0/-1)",
    )
    s.add_argument("--perturb_dir", default=str(ROOT / "perturb"))
    s.add_argument(
        "--allowed",
        default=" ".join(RB.RIGHT_TYPE + RB.WRONG_TYPE),
        help="digest states that may be trained (the diagnostic decides whether masks stay)",
    )
    s.add_argument("--n", type=int, default=8)
    s.add_argument("--lo", type=int, default=1)
    s.add_argument("--hi", type=int, default=None, help="default n-1")
    s.add_argument("--max_problems", type=int, default=500)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--pool", default=str(ROOT / "pool/train.json"))
    s.add_argument("--src_parquet", required=True)
    s.add_argument(
        "--artifact",
        default=str(MAIN / "rl/curriculum/artifacts/curriculum_prompts_v4nd.json"),
        help="the artifact training loads (the main checkout's, as recipe A)",
    )
    s.add_argument("--tokenizer", default=str(MAIN / "rl/merged/stage2_s42"))
    s.add_argument("--max_prompt_len", type=int, default=1024, help="e6t's data.max_prompt_length")
    s.add_argument("--margin", type=int, default=16)
    s.add_argument(
        "--recipe",
        choices=("B0", "B1"),
        default="B0",
        help="B1 = B0's rows + extra_info.digest_wrong_answer (the false-reliance probe's target)",
    )
    s.add_argument("--out_dir", default=None, help="default data_rb (B0) / data_rb1 (B1)")
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_prepare)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
