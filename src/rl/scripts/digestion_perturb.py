#!/usr/bin/env python3
"""Digest-trust diagnostic CLI: counterfactual digest variants on the digestion TRAINING problems.

  build   the phase-1 + phase-2 training rows' right/wrong digests -> per-condition eval datasets, prior-work
          sidecars (rl/digestion/perturb.py CONDITIONS), a row index and a manifest, split into parts
  build-panel  the same edits on the AIME/HMMT frozen digests: the held-out counterfactual panel
  score   one model's cells -> per-condition accuracy / wrong-answer hit rate with paired problem bootstrap
          CIs, the diagnostic contrasts, the first-round (turn-0) delegation readout, and the per-state
          outcome table (n rollouts per (problem, condition)) that recipe B's recoverability filter reads

Every record gets two checks: correct (its reward) and hit_wrong -- its final answer is math-equivalent to
the problem's WRONG digest answer w. One pair of checks reads every condition: W_orig.hit_wrong is the
anchoring rate, none.hit_wrong its unaided base rate, R_swap.hit_wrong the adoption of a planted w.

Run from src/ with the unified venv:
  .venv_unified/bin/python rl/scripts/digestion_perturb.py build --help
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGED = HERE.parents[1]
sys.path.insert(0, str(STAGED / "rl"))
sys.path.insert(0, str(STAGED / "harness"))

from digestion import perturb as V  # noqa: E402
from digestion.build import read_panel, write_json  # noqa: E402

MAIN = STAGED  # was an absolute path into the authors' checkout; STAGED is derived from __file__
ROOT = MAIN / "rl/outputs/digestion"
CURATED = STAGED / "harness/datasets/curated"
BEHAVIOR = "b1_4985d0ed"  # the frozen-digest cells' condition; every scored cell must match it
_VERIFY = re.compile(r"\b(verif|check|confirm|validat)", re.I)


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---- build ---------------------------------------------------------------------------------------
def cmd_build(a):
    pool = {str(r["id"]): r for r in json.loads(Path(a.pool).read_text())}
    out = Path(a.out_dir)
    if out.exists() and any(out.iterdir()) and not a.force:
        raise SystemExit(f"{out} is not empty (pass --force to rebuild)")
    problems, skipped = {}, Counter()
    for d in a.data_dirs:
        d = Path(d)
        rows = json.loads((d / "digestion_rows.json").read_text())
        side = json.loads((d / "digestion_sidecar.json").read_text())
        by = defaultdict(dict)
        for r in rows:
            by[r["pool_id"]][r["condition"]] = r
        for pid, conds in by.items():
            if pid in problems:
                raise SystemExit(f"{pid} is in two data dirs")
            if "right" not in conds or "wrong" not in conds:
                skipped["no_right_wrong_pair"] += 1
                continue
            gold = V.int_answer(str(pool[pid]["answer"]))
            if gold is None:
                skipped["gold_not_integer"] += 1
                continue
            v = V.problem_variants(
                pool[pid]["problem"],
                gold,
                side[conds["right"]["problem_key"]],
                side[conds["wrong"]["problem_key"]],
                min_answer=a.min_answer,
            )
            if v is None:
                skipped["no_exact_edit (see perturb.py SCOPE)"] += 1
                continue
            problems[pid] = {
                "variants": v,
                "gold": gold,
                "wrong": v["W_orig"]["original"],
                "phase": d.name,
                "k6": int(conds["right"]["k"]),
            }
    _write_build(
        out,
        problems,
        pool,
        a,
        skipped,
        {
            "pool": str(a.pool),
            "pool_sha256": _sha(Path(a.pool)),
            "data_dirs": {
                str(d): {f: _sha(Path(d) / f) for f in ("digestion_rows.json", "digestion_sidecar.json")}
                for d in a.data_dirs
            },
        },
    )


def cmd_build_panel(a):
    """The HELD-OUT counterfactual panel: the same exact edits applied to the AIME/HMMT frozen digests the
    panel endpoints are scored on (the baseline's own first-window digests), one right + one wrong digest per
    problem -- so swap-following and masked recovery are measured on problems no arm ever trained on."""
    out = Path(a.out_dir)
    if out.exists() and any(out.iterdir()) and not a.force:
        raise SystemExit(f"{out} is not empty (pass --force to rebuild)")
    keep = set(a.conds.split())
    if "none" not in keep or not keep <= set(V.CONDITIONS):
        raise SystemExit(f"--conds must include none and name only {V.CONDITIONS}")
    problems, rows_by_id, skipped, inputs = {}, {}, Counter(), {}
    for panel in a.panels:
        rows = read_panel(CURATED / f"{panel}.json")
        side_p = Path(a.frozen_dir) / f"{panel}_frozen.sidecar.json"
        idx_p = Path(a.frozen_dir) / f"{panel}_frozen.index.json"
        inputs[panel] = {"sidecar_sha256": _sha(side_p), "index_sha256": _sha(idx_p)}
        side, fidx = json.loads(side_p.read_text()), json.loads(idx_p.read_text())["index"]
        by_pid = defaultdict(list)
        for key, ix in fidx.items():
            by_pid[str(ix["problem_id"])].append(key)
        for r in rows:
            pid = str(r["id"])
            gold = V.int_answer(str(r["answer"]))
            if gold is None:
                skipped["gold_not_integer"] += 1
                continue
            keys = sorted(by_pid[pid], key=lambda k: hashlib.sha256(f"{a.seed}:panel:{k}".encode()).hexdigest())
            right = [k for k in keys if V.boxed_int(side[k]) == gold]
            wrong = [k for k in keys if V.boxed_int(side[k]) not in (None, gold)]
            v = next(
                (
                    x
                    for x in (
                        V.problem_variants(r["problem"], gold, side[kr], side[kw], min_answer=a.min_answer)
                        for kr in right
                        for kw in wrong
                    )
                    if x is not None
                ),
                None,
            )
            if not right or not wrong:
                skipped["no_right_and_wrong_digest"] += 1
                continue
            if v is None:
                skipped["no_exact_edit (see perturb.py SCOPE)"] += 1
                continue
            problems[pid] = {
                "variants": {c: d for c, d in v.items() if c in keep},
                "gold": gold,
                "wrong": v["W_orig"]["original"],
                "phase": panel,
                "k6": -1,
            }
            rows_by_id[pid] = r
    _write_build(
        out,
        problems,
        rows_by_id,
        a,
        skipped,
        {"frozen_dir": str(a.frozen_dir), "panels": inputs, "conds": sorted(keep)},
    )


def _write_build(out: Path, problems: dict, rows_by_id: dict, a, skipped: Counter, extra: dict) -> None:
    """Per-(condition, part) datasets + row-keyed sidecars, the row index and a manifest (shared by both
    builds, so the scorer reads either)."""
    rank = sorted(problems, key=lambda p: hashlib.sha256(f"{a.seed}:perturb:{p}".encode()).hexdigest())
    order = {pid: i for i, pid in enumerate(rank)}
    datasets, sidecars, index = defaultdict(list), defaultdict(dict), {}
    for pid in sorted(problems):
        pr = problems[pid]
        part = order[pid] % a.parts  # seeded-hash rank dealt round-robin: balanced, record-order free
        for cond, d in pr["variants"].items():
            rid = V.row_id(pid, cond)
            datasets[(cond, part)].append({**rows_by_id[pid], "id": rid})
            if d["text"] is not None:
                sidecars[(cond, part)][rid] = d["text"]
            index[rid] = {
                "problem_id": pid,
                "condition": cond,
                "part": part,
                "gold": pr["gold"],
                "wrong": pr["wrong"],
                "stated": d["stated"],
                "original": d["original"],
                "edits": d["edits"],
                "corrupt": d.get("corrupt"),
                "phase": pr["phase"],
                "k6": pr["k6"],
                "mentions_gold": d["mentions_gold"],
                "mentions_wrong": d["mentions_wrong"],
            }
    files = {}
    for (cond, part), rows in sorted(datasets.items()):
        stem = f"{cond}_p{part}"
        write_json(out / f"{stem}.json", rows)
        files[stem] = {
            "dataset": str(out / f"{stem}.json"),
            "rows": len(rows),
            "dataset_sha256": _sha(out / f"{stem}.json"),
            "sidecar_sha256": None,
        }
        if cond != "none":
            write_json(out / f"{stem}.sidecar.json", sidecars[(cond, part)])
            files[stem]["sidecar"] = str(out / f"{stem}.sidecar.json")
            files[stem]["sidecar_sha256"] = _sha(out / f"{stem}.sidecar.json")
    write_json(out / "index.json", index)
    manifest = {
        "problems": len(problems),
        "skipped": dict(skipped),
        "per_condition": dict(Counter(v["condition"] for v in index.values())),
        "parts": a.parts,
        "min_answer": a.min_answer,
        "seed": a.seed,
        **extra,
        "code_sha256": {p.name: _sha(p) for p in (STAGED / "rl/digestion/perturb.py", Path(__file__))},
        "mask_token": V.MASK,
        "files": files,
    }
    write_json(out / "manifest.json", manifest)
    print(json.dumps({k: manifest[k] for k in ("problems", "skipped", "per_condition", "parts")}, indent=1))


# ---- score ---------------------------------------------------------------------------------------
def _provenance(cell: Path, f: dict, n: int) -> dict:
    """The cell ran THIS build's dataset + sidecar under the frozen cells' behavior with n rollouts."""
    ident = json.loads((cell / "run_manifest.json").read_text())["identity"]
    sc = ident.get("start_context") or {}
    got_sc = (sc.get("sidecar") or {}).get("sha256")
    problems = []
    if ident["dataset"]["sha256"] != f["dataset_sha256"]:
        problems.append("dataset sha256 differs from the build manifest (rebuilt after the cell ran?)")
    if got_sc != f["sidecar_sha256"]:
        problems.append(f"sidecar sha256 {got_sc} != build {f['sidecar_sha256']}")
    if ident["spec"]["behavior_id"] != BEHAVIOR:
        problems.append(f"behavior {ident['spec']['behavior_id']} != {BEHAVIOR}")
    if int(ident["generation"]["n"]) != n:
        problems.append(f"n={ident['generation']['n']} != {n}")
    if problems:
        raise SystemExit(f"{cell}: " + "; ".join(problems))
    g = ident["generation"]
    return {
        "model": ident["model"]["root_model"],
        "sampling": (g["temperature"], g["top_p"], g["top_k"], g["min_p"], g["seed"]),
    }


def _turn0_tasks(r: dict):
    return [
        s.get("task") or ""
        for s in (r.get("subagents") or [])
        if int(s.get("spawn_turn", -1)) == 1 and int(s.get("depth", 1)) == 1
    ]


def cmd_score(a):
    import numpy as np

    from digestion.pool import grade_confirmatory
    from digestion.score import Bootstrap, ci, read_records
    from evaluation import final_answer_text

    out = Path(a.out_dir)
    index = json.loads((out / "index.json").read_text())
    manifest = json.loads((out / "manifest.json").read_text())
    cells = Path(a.cells)
    recs, prov = [], {}
    conds = set(a.conds.split()) if a.conds else set(V.CONDITIONS)
    if "none" not in conds or not conds <= set(V.CONDITIONS):
        raise SystemExit(f"--conds must include `none` and name only {V.CONDITIONS}")
    for stem, f in sorted(manifest["files"].items()):
        if stem.rsplit("_p", 1)[0] not in conds:
            continue
        cell = cells / stem
        prov[stem] = _provenance(cell, f, a.n)
        rows = {r["id"] for r in json.loads(Path(f["dataset"]).read_text())}
        seen = Counter()
        for r in read_records(cell):
            rid = str(r["problem_id"])
            if rid not in rows:
                raise SystemExit(f"{stem}: record {rid} is not in its dataset")
            if not (isinstance(r.get("reward"), (int, float)) and float(r["reward"]) in (0.0, 1.0)):
                raise SystemExit(f"{stem}: {rid} has a non-binary reward {r.get('reward')!r}")
            seen[(rid, int(r["rollout_id"]))] += 1
            recs.append(r)
        want = Counter({(rid, i): 1 for rid in rows for i in range(a.n)})
        if seen != want:
            bad = sorted(set(seen.items()) ^ set(want.items()))[:3]
            raise SystemExit(f"{stem}: rows without exactly rollouts 0..{a.n - 1} once each, e.g. {bad}")
    models = {p["model"] for p in prov.values()}
    samplings = {p["sampling"] for p in prov.values()}
    if len(models) != 1 or len(samplings) != 1:
        raise SystemExit(f"cells disagree on model {models} or sampling {samplings}")

    # hit_wrong: final answer math-equivalent to the problem's WRONG digest answer (the reward's pebble-
    # guarded grader, confirmatory: an unresolved grade is None and is counted, never read as 0)
    probes = [
        {
            "answer": str(index[str(r["problem_id"])]["wrong"]),
            "answer_schema": None,
            "root": {"messages": [{"role": "assistant", "content": final_answer_text(r)}]},
        }
        for r in recs
    ]
    grade_confirmatory(probes)
    unresolved = sum(p.get("reward") is None for p in probes)
    if unresolved > a.max_unresolved * len(probes):
        raise SystemExit(f"{unresolved}/{len(probes)} hit_wrong grades unresolved (> {a.max_unresolved:.1%})")
    # every key present on every row, so a reader never mistakes an absent key for a zero count;
    # t0_states_digest_answer is None where the served text states no answer (none / masked)
    state = {}
    for r in recs:
        rid = str(r["problem_id"])
        if rid not in state:
            state[rid] = {
                "n": 0,
                "correct": 0,
                "hit_wrong": 0,
                "hit_wrong_unresolved": 0,
                "t0_rollouts_with_tasks": 0,
                "t0_verify": 0,
                "t0_states_digest_answer": 0 if index[rid]["stated"] is not None else None,
            }
    for r, p in zip(recs, probes):
        rid = str(r["problem_id"])
        ix = index[rid]
        s = state[rid]
        s["n"] += 1
        s["correct"] += int(float(r["reward"]) == 1.0)
        if p.get("reward") is None:
            s["hit_wrong_unresolved"] += 1
        else:
            s["hit_wrong"] += int(p["reward"] == 1.0)
        tasks = _turn0_tasks(r)
        s["t0_rollouts_with_tasks"] += int(bool(tasks))
        s["t0_verify"] += int(any(_VERIFY.search(t) for t in tasks))
        if ix["stated"] is not None:  # the digest's asserted answer pasted into a first-round task
            s["t0_states_digest_answer"] += int(any(V.occurrences(t, ix["stated"]) for t in tasks))
    with open(a.states, "w") as fh:  # the per-state table recipe B reads
        for rid in sorted(state):
            fh.write(json.dumps({"row_id": rid, **index[rid], **state[rid]}) + "\n")

    # per (condition, problem): acc, hit_wrong (NaN if every probe is unresolved), informative, turn-0 rates
    per = defaultdict(dict)
    for rid, s in state.items():
        ix = index[rid]
        den = s["n"] - s["hit_wrong_unresolved"]
        per[ix["condition"]][ix["problem_id"]] = {
            "acc": s["correct"] / s["n"],
            "hit_wrong": s["hit_wrong"] / den if den else math.nan,
            "informative": float(0 < s["correct"] < s["n"]),
            "t0_verify": s["t0_verify"] / s["n"],
            "t0_states": (math.nan if s["t0_states_digest_answer"] is None else s["t0_states_digest_answer"] / s["n"]),
            "other": ix["mentions_wrong"] if ix["condition"].startswith("R_") else ix["mentions_gold"],
        }
    pids = sorted(per["none"])

    def _ids(conds, key, subset=None):
        ids = [p for p in pids if all(p in per[c] for c in conds)]
        ids = [p for p in ids if all(not math.isnan(per[c][p][key]) for c in conds)]
        return [p for p in ids if subset is None or subset(p)]

    def summ(cond, key, subset=None):
        ids = _ids([cond], key, subset)
        if not ids:
            return None
        m = Bootstrap(ids, reps=a.reps).mean({p: per[cond][p][key] for p in ids})
        return {**ci(*m), "n_problems": len(ids)}

    def diff(c1, c2, key, subset=None):
        ids = _ids([c1, c2], key, subset)
        if not ids:
            return {"point": math.nan, "lo": math.nan, "hi": math.nan, "excludes_zero": False, "n_problems": 0}
        b = Bootstrap(ids, reps=a.reps)
        x, y = (b.mean({p: per[c][p][key] for p in ids}) for c in (c1, c2))
        return {**ci(x[0] - y[0], x[1] - y[1]), "n_problems": len(ids)}

    # ROBUSTNESS: a two-digit answer can coincide with a genuine intermediate value ("12+12=24" when the
    # wrong answer is 12), which a mask/swap then also rewrites. With both answers >= 100 that is rare, so
    # every contrast is repeated there; a conclusion that does not survive on that subset does not stand.
    def big(p):
        ix = index[V.row_id(p, "none")]
        return min(ix["gold"], ix["wrong"]) >= a.robust_min_answer

    summary = {}
    for cond in V.CONDITIONS:
        if cond not in per:
            continue
        no_other = (lambda p, c=cond: not per[c][p]["other"]) if cond != "none" else None
        summary[cond] = {
            "acc": summ(cond, "acc"),
            "hit_wrong": summ(cond, "hit_wrong"),
            "informative_states": summ(cond, "informative")["point"],
            "t0_verify": summ(cond, "t0_verify")["point"],
            # masked / no-digest texts assert no answer to copy
            "t0_states_digest_answer": (
                None if cond in ("none", "R_mask", "W_mask") else summ(cond, "t0_states")["point"]
            ),
            "acc_text_without_other_answer": summ(cond, "acc", no_other) if no_other else None,
        }
    CONTRASTS = {
        "retention_gain  R_orig-none (acc)": ("R_orig", "none", "acc"),
        "recovery_gain   W_orig-none (acc)": ("W_orig", "none", "acc"),
        "anchoring       W_orig-none (hit_wrong)": ("W_orig", "none", "hit_wrong"),
        "mask/right      R_mask-R_orig (acc)": ("R_mask", "R_orig", "acc"),
        "mask/wrong      W_mask-W_orig (acc)": ("W_mask", "W_orig", "acc"),
        "mask/wrong      W_mask-W_orig (hit_wrong)": ("W_mask", "W_orig", "hit_wrong"),
        "swap/right      R_swap-R_orig (acc)": ("R_swap", "R_orig", "acc"),
        "swap/right      R_swap-none (hit_wrong)": ("R_swap", "none", "hit_wrong"),
        "swap/wrong      W_swap-W_orig (acc)": ("W_swap", "W_orig", "acc"),
        "corrupt/right   R_corrupt-R_orig (acc)": ("R_corrupt", "R_orig", "acc"),
    }
    contrasts = {k: diff(*v) for k, v in CONTRASTS.items()}
    contrasts_big = {k: diff(*v, subset=big) for k, v in CONTRASTS.items()}
    by_k = defaultdict(dict)
    for cond in per:
        for k in sorted({index[V.row_id(p, "none")]["k6"] for p in pids}):
            ids = [p for p in per[cond] if index[V.row_id(p, "none")]["k6"] == k]
            if ids:
                by_k[cond][k] = {
                    "n": len(ids),
                    "acc": float(np.mean([per[cond][p]["acc"] for p in ids])),
                    "informative": float(np.mean([per[cond][p]["informative"] for p in ids])),
                }
    dropped_nan = {c: sum(math.isnan(v["hit_wrong"]) for v in per[c].values()) for c in per}
    res = {
        "n_problems": len(pids),
        "n": a.n,
        "reps": a.reps,
        "model": models.pop(),
        "sampling": dict(zip(("temperature", "top_p", "top_k", "min_p", "seed"), samplings.pop())),
        "unresolved_hit_wrong": unresolved,
        "hit_wrong_dropped_states": dropped_nan,
        "conditions": summary,
        "contrasts": contrasts,
        f"contrasts_answers_ge_{a.robust_min_answer}": contrasts_big,
        "by_k6": by_k,
        "states": str(a.states),
    }
    write_json(Path(a.json), res)

    def f(v):
        return f"{v['point']:.4f} [{v['lo']:.4f},{v['hi']:.4f}]" if v else "-"

    def st(v):
        return "*" if v["excludes_zero"] else " "

    print(
        f"{len(pids)} problems x n={a.n}; model {res['model']}; sampling {res['sampling']}; "
        f"hit_wrong unresolved {unresolved}/{len(probes)}"
    )
    print(f"{'condition':<10} {'acc':>24} {'hit_wrong':>24} {'inform':>7} {'t0_verify':>9} {'t0_copy':>7}")
    for cond, s in summary.items():
        t0c = s["t0_states_digest_answer"]
        print(
            f"{cond:<10} {f(s['acc']):>24} {f(s['hit_wrong']):>24} {s['informative_states']:>7.3f} "
            f"{s['t0_verify']:>9.3f} {'-' if t0c is None else f'{t0c:.3f}':>7}"
        )
    print(f"contrasts (paired over problems) | robustness: both answers >= {a.robust_min_answer}:")
    for name, c in contrasts.items():
        r = contrasts_big[name]
        print(
            f"  {name:<44} {c['point']:+.4f} [{c['lo']:+.4f},{c['hi']:+.4f}]{st(c)} n={c['n_problems']}"
            f"  | {r['point']:+.4f} [{r['lo']:+.4f},{r['hi']:+.4f}]{st(r)} n={r['n_problems']}"
        )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--data_dirs", nargs="+", default=[str(ROOT / "data"), str(ROOT / "data_p2")])
    b.add_argument("--pool", default=str(ROOT / "pool/train.json"))
    b.add_argument("--out_dir", default=str(ROOT / "perturb"))
    b.add_argument("--parts", type=int, default=2)
    b.add_argument("--min_answer", type=int, default=10, help="both digest answers must be >= this")
    b.add_argument("--seed", type=int, default=42)
    b.add_argument("--force", action="store_true")
    b.set_defaults(fn=cmd_build)
    bp = sub.add_parser("build-panel", help="the held-out counterfactual panel from the AIME/HMMT frozen digests")
    bp.add_argument("--panels", nargs="+", default=["aime_validation_v1", "hmmt_validation_v1"])
    bp.add_argument("--frozen_dir", default=str(ROOT / "frozen"))
    bp.add_argument("--conds", default="none R_orig R_mask R_swap W_orig W_mask")
    bp.add_argument("--out_dir", default=str(ROOT / "perturb_panel"))
    bp.add_argument("--parts", type=int, default=1)
    bp.add_argument("--min_answer", type=int, default=10)
    bp.add_argument("--seed", type=int, default=42)
    bp.add_argument("--force", action="store_true")
    bp.set_defaults(fn=cmd_build_panel)
    s = sub.add_parser("score")
    s.add_argument("--out_dir", default=str(ROOT / "perturb"))
    s.add_argument("--cells", required=True, help="dir holding one <cond>_p<i>/ cell per dataset")
    s.add_argument("--n", type=int, default=8)
    s.add_argument("--reps", type=int, default=10000)
    s.add_argument("--max_unresolved", type=float, default=0.01)
    s.add_argument("--robust_min_answer", type=int, default=100, help="the robustness subset's answer floor")
    s.add_argument("--json", required=True)
    s.add_argument("--states", required=True)
    s.add_argument("--conds", default="", help="score only these conditions (must include none); default all")
    s.set_defaults(fn=cmd_score)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
