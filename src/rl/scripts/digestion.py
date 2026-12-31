#!/usr/bin/env python3
"""Digestion-training pipeline CLI (logic lives in rl/digestion/).

  pool-dataset  training parquet -> generate_meta JSON (+ K strided parts for the 12-cell pool eval)
  prepare       3 seeds' pool cells -> pooled avg@6 table, rule comparison, <=500 selection,
                digestion training parquet + prior-work sidecar + provenance
  frozen        the baseline's own W=3 chain -> frozen-digest eval datasets + sidecars
  score         eval plan (before / digest / control cells) -> endpoints with paired bootstrap CIs
  check-resolved  a run's resolved config -> identical to the Stage II baseline's (e6t s42) except allowlisted keys

Run with the unified venv from src/, e.g.
  .venv_unified/bin/python rl/scripts/digestion.py prepare --help
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGED = HERE.parents[1]
sys.path.insert(0, str(STAGED / "rl"))
sys.path.insert(0, str(STAGED / "harness"))

from digestion import build as B  # noqa: E402
from digestion import pool as P  # noqa: E402

MAIN = STAGED  # was an absolute path into the authors' checkout; STAGED is derived from __file__
CURATED = STAGED / "harness/datasets/curated"
DEFAULT_PANELS = (CURATED / "aime_validation_v1.json", CURATED / "hmmt_validation_v1.json")


def _load_by_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---- pool-dataset --------------------------------------------------------------------------------
def cmd_pool_dataset(a):
    import pandas as pd

    conv = _load_by_path("_p2m", STAGED / "meta_harness/scripts/parquet_to_meta_dataset.py")
    df = pd.read_parquet(a.parquet)
    rows = []
    for i, r in enumerate(df.itertuples(index=False)):
        d = r._asdict()
        problem, answer = conv.problem_of(d["prompt"]), conv.gold_of(d["reward_model"])
        if not problem.strip() or not answer.strip():
            raise SystemExit(f"row {i}: empty problem or gold")
        # same id scheme as parquet_to_meta_dataset.py: stable under row reordering
        rows.append(
            {
                "id": f"{a.id_prefix}_{hashlib.sha256(problem.encode()).hexdigest()[:12]}",
                "problem": problem,
                "answer": answer,
                "source": str(d.get("data_source")),
                "source_row": i,
            }
        )
    ids = Counter(r["id"] for r in rows)
    if max(ids.values()) > 1:
        raise SystemExit(f"duplicate problem texts in {a.parquet}: {[k for k, v in ids.items() if v > 1][:3]}")
    out = Path(a.out_dir)
    B.write_json(out / f"{a.stem}.json", rows)
    for k in range(a.parts):  # strided, so the 500 composites (rows 5239+) spread over every part
        B.write_json(out / f"{a.stem}_p{k}.json", rows[k :: a.parts])
    panels = [t["problem"] for p in a.panel for t in B.read_panel(Path(p))]
    hits = P.near_duplicates({r["id"]: r for r in rows}, panels, a.contam_threshold)
    B.write_json(
        out / f"{a.stem}.contamination.json", {pid: {"jaccard": j, "panel_index": i} for pid, (j, i) in hits.items()}
    )
    print(
        f"wrote {len(rows)} rows + {a.parts} parts to {out}; near-duplicates of the eval panels "
        f"(Jaccard >= {a.contam_threshold}): {len(hits)} {sorted(hits.items())[:5]}"
    )


# ---- prepare -------------------------------------------------------------------------------------
def _cells(specs):
    cells = {}
    for s in specs:
        tag, pat = s.split("=", 1)
        paths = sorted(Path(p) for p in glob.glob(pat))
        if not paths:
            raise SystemExit(f"--cells {s}: no files match")
        cells[tag] = paths
    return cells


def _transition_lookup(a):
    if not a.transition_cell:
        return None, None
    from digestion import score as S

    recs, correct = [], {}
    for spec in a.transition_cell:
        panel, path = spec.split("=", 1)
        rr = S.read_records(Path(path))
        S.regrade(rr, S.panel_schemas(panel))
        answers = {str(r["id"]): r["answer"] for r in B.read_panel(CURATED / f"{panel}.json")}
        sidecar = {
            f"{r['problem_id']}#c{r['rollout_id']}": (r.get("digest") or {}).get("text") or ""
            for r in rr
            if (r.get("chain") or {}).get("link_index") == 0
        }
        index = {k: {"problem_id": k.rsplit("#c", 1)[0]} for k in sidecar}
        c, _ = S.grade_frozen_digests({k: v for k, v in sidecar.items() if v}, index, S.panel_schemas(panel), answers)
        correct.update({(k.rsplit("#c", 1)[0], int(k.rsplit("#c", 1)[1])): v for k, v in c.items()})
        recs.extend(rr)
    return S.transition_table(recs, correct)


def cmd_prepare(a):
    import pandas as pd
    from transformers import AutoTokenizer

    out = Path(a.out_dir)
    dataset = P.load_pool_dataset(a.pool_dataset)
    probs = P.load_outcomes(dataset, _cells(a.cells), a.n)
    P.grade_digests(probs, max_workers=a.grade_workers)
    n_out = a.n * len(a.cells)

    # the per-problem outcome table is the deliverable the selection is argued from: keep it all
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "pool_outcomes.jsonl", "w") as f:
        for pid, p in probs.items():
            k = P.k_of(p)
            f.write(
                json.dumps(
                    {
                        "id": pid,
                        "source_row": p["source_row"],
                        "synthetic": int(p["source_row"]) >= a.synthetic_from_row,
                        "k": k,
                        "n": n_out,
                        "avg": k / n_out,
                        "category": P.category(k, n_out),
                        "per_seed": {
                            t: [
                                e["reward"]
                                for e in sorted(p["episodes"], key=lambda e: e["rollout_id"])
                                if e["seed"] == t
                            ]
                            for t in sorted({e["seed"] for e in p["episodes"]})
                        },
                        "episodes": [
                            {
                                kk: e.get(kk)
                                for kk in (
                                    "seed",
                                    "rollout_id",
                                    "reward",
                                    "digest_answer",
                                    "digest_correct",
                                    "digest_gen_tokens",
                                )
                            }
                            for e in p["episodes"]
                        ],
                    }
                )
                + "\n"
            )
    cats = Counter(P.category(P.k_of(p), n_out) for p in probs.values())
    khist = Counter(P.k_of(p) for p in probs.values())
    print(f"pool: {len(probs)} problems x {n_out} outcomes  categories={dict(cats)}")
    print(f"  k histogram: {dict(sorted(khist.items()))}")

    panels = [t["problem"] for p in a.panel for t in B.read_panel(Path(p))]
    contam = P.near_duplicates(probs, panels, a.contam_threshold)
    print(
        f"  excluded as eval-panel near-duplicates (Jaccard >= {a.contam_threshold}): "
        f"{sorted((pid, round(j, 3)) for pid, (j, _) in contam.items())}"
    )
    # a later phase must train on NEW problems: drop every pool id an earlier phase's rows already used
    used = {r["pool_id"] for f in a.exclude_rows for r in json.loads(Path(f).read_text())}
    if used:
        print(f"  excluded as used by an earlier phase ({len(a.exclude_rows)} file(s)): {len(used)} problems")
    exclude = set(contam) | used

    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    artifact = json.loads(Path(a.artifact).read_text())
    budget = B.PromptBudget(tok, artifact, B.DIGEST_SPECS, a.max_prompt_len, a.margin)
    select_kw = {"band": tuple(a.band), "hard_frac": a.hard_frac}

    table, lookup = _transition_lookup(a)
    report = P.rule_report(
        probs,
        budget.fits,
        seed=a.seed,
        max_n=a.max_n,
        n_outcomes=n_out,
        synthetic_from_row=a.synthetic_from_row,
        transition=lookup,
        exclude=exclude,
        **select_kw,
    )
    print("\nselection rules on THIS pool (pred_informative = P(a group of 8 is not all-equal)):")
    for rule, r in report.items():
        dig = r["pred_informative_digest"]
        print(
            f"  {rule:12s} n={r['n']:4d} mean_avg6={r['mean_avg6']:.3f} synthetic={r['synthetic']:3d} "
            f"paired={r['paired_right_wrong']:4d} scratch={r['pred_informative_scratch']:.3f} "
            f"digest={'n/a' if dig is None else f'{dig:.3f}'} k={r['k_hist']}"
        )

    selected = P.select(probs, a.rule, a.max_n, budget.fits, seed=a.seed, exclude=exclude, **select_kw)
    src = pd.read_parquet(a.src_parquet).to_dict("records")

    def choose(p):
        return P.choose_priors(p, budget.fits, seed=a.seed, prefer_seed=a.prefer_seed)

    rows, sidecar, prov = B.build_training_rows(probs, selected, choose, src, n_outcomes=n_out)
    fit = B.assert_rows_fit(rows, sidecar, budget)
    conds = Counter(r["extra_info"]["condition"] for r in rows)
    print(
        f"\nselected {len(selected)} problems by `{a.rule}` -> {len(rows)} rows {dict(conds)}; "
        f"prompt tokens p50 {fit['p50']} max {fit['max']} (limit {fit['limit']})"
    )

    pq = out / "digestion_train.parquet"
    pd.DataFrame(rows).to_parquet(pq, index=False)
    B.write_json(out / "digestion_sidecar.json", sidecar)
    B.write_json(out / "digestion_rows.json", prov)
    B.write_json(
        out / "digestion_manifest.json",
        {
            "rule": a.rule,
            "max_n": a.max_n,
            "seed": a.seed,
            "band": a.band,
            "hard_frac": a.hard_frac,
            "prefer_seed": a.prefer_seed,
            "n_outcomes": n_out,
            "cells": {t: [str(p) for p in ps] for t, ps in _cells(a.cells).items()},
            "pool_dataset": str(a.pool_dataset),
            "pool_dataset_sha256": _sha(a.pool_dataset),
            "src_parquet": str(a.src_parquet),
            "src_parquet_sha256": _sha(a.src_parquet),
            "artifact": str(a.artifact),
            "artifact_sha256": _sha(a.artifact),
            "tokenizer": str(a.tokenizer),
            "max_prompt_len": a.max_prompt_len,
            "margin": a.margin,
            "prompt_fit": fit,
            "excluded_near_duplicates": {pid: j for pid, (j, _) in contam.items()},
            "excluded_earlier_phases": {"rows_files": [str(f) for f in a.exclude_rows], "n_problems": len(used)},
            "pool_categories": dict(cats),
            "pool_k_hist": {str(k): v for k, v in sorted(khist.items())},
            "rule_report": report,
            "transition_table": table,
            "selected_k_hist": {str(k): v for k, v in sorted(Counter(P.k_of(probs[x]) for x in selected).items())},
            "rows": dict(conds),
            "sidecar_entries": len(sidecar),
            "parquet": str(pq),
            "parquet_sha256": _sha(pq),
            "reward_conditioned_selection": True,
            "selection_note": (
                "reward only stratifies WHICH digest a row serves (right vs wrong prior); it never "
                "edits a digest and never enters the prompt"
            ),
        },
    )
    print(f"wrote {pq} + digestion_sidecar.json ({len(sidecar)} entries) + provenance to {out}")


# ---- frozen --------------------------------------------------------------------------------------
def cmd_frozen(a):
    from digestion import score as S

    out = Path(a.out_dir)
    for spec in a.chain_cell:
        panel, path = spec.split("=", 1)
        recs = S.read_records(Path(path))
        eval_rows = B.read_panel(CURATED / f"{panel}.json")
        rows, sidecar, index = B.build_frozen_eval(recs, eval_rows, a.n)
        B.write_json(out / f"{panel}_frozen.json", rows)
        B.write_json(out / f"{panel}_frozen.sidecar.json", sidecar)
        B.write_json(out / f"{panel}_frozen.index.json", {"source_cell": str(path), "index": index})
        print(f"{panel}: {len(rows)} frozen rows ({len(eval_rows)} problems x {a.n} chains) -> {out}")


# ---- score ---------------------------------------------------------------------------------------
def cmd_score(a):
    from digestion import score as S

    plan = json.loads(Path(a.plan).read_text())
    n, n_links, fdir = plan["n"], plan["n_links"], Path(plan["frozen_dir"])
    parity_model = plan.get("parity_model", "before")
    per_model = {m: {"self": {}, "filler": {}, "frozen": {}} for m in plan["models"]}
    parity = {}
    for panel in S.PANELS:
        idx = json.loads((fdir / f"{panel}_frozen.index.json").read_text())["index"]
        sidecar_path = fdir / f"{panel}_frozen.sidecar.json"
        sidecar = json.loads(sidecar_path.read_text())
        schemas = S.panel_schemas(panel, {k: v["problem_id"] for k, v in idx.items()})
        answers = {str(r["id"]): r["answer"] for r in B.read_panel(CURATED / f"{panel}.json")}
        dcorrect, danswer = S.grade_frozen_digests(sidecar, idx, schemas, answers)
        for m, kinds in plan["models"].items():
            recs = {}
            for kind in ("self", "filler", "frozen"):
                if kind not in kinds:
                    continue
                path = Path(kinds[kind][panel])
                recs[kind] = S.regrade(S.read_records(path), schemas)
                tag = S.check_cell(recs[kind], kind, f"{m}:{kind}:{panel}")
                want_tag = (plan["models"][m].get("tags") or {}).get(kind)
                if want_tag and tag != want_tag:  # ONE model is not enough: it must be THE model
                    raise SystemExit(f"{m}:{kind}:{panel}: records are from {tag!r}, the plan expects {want_tag!r}")
                # the eval CONDITION must equal the baseline cell of the same kind (seed, sampling, chunk
                # size -- which sets the filler control's seed ranks -- budgets, harness, digest template)
                man = json.loads((path.parent / "run_manifest.json").read_text())
                want_model = plan["models"][m].get("root_model")  # a tag is a label; this is the weights
                got_model = (man["identity"].get("model") or {}).get("root_model")
                if want_model and got_model != want_model:
                    raise SystemExit(f"{m}:{kind}:{panel}: cell ran {got_model!r}, the plan expects {want_model!r}")
                ident = S.identity_view(man)
                ref_ident = S.identity_view(
                    json.loads(
                        (Path(plan["models"][parity_model][kind][panel]).parent / "run_manifest.json").read_text()
                    )
                )
                if ident != ref_ident:
                    diff = {
                        k: (ident.get(k), ref_ident.get(k))
                        for k in set(ident) | set(ref_ident)
                        if ident.get(k) != ref_ident.get(k)
                    }
                    raise SystemExit(f"{m}:{kind}:{panel}: eval condition differs from {parity_model}'s: {diff}")
                if kind == "frozen":  # the cell must have been served THIS plan's frozen digests
                    man = json.loads((path.parent / "run_manifest.json").read_text())
                    got = ((man["identity"].get("start_context") or {}).get("sidecar") or {}).get("sha256")
                    if got != _sha(sidecar_path):
                        raise SystemExit(f"{m}:frozen:{panel}: served sidecar sha {got} != {sidecar_path}")
                    per_model[m]["frozen"].update(S.frozen_quantities(recs[kind], idx, dcorrect, danswer))
                    continue
                for li, d in S.chain_link_means(recs[kind], n, n_links).items():
                    per_model[m][kind].setdefault(li, {})
                    clash = set(per_model[m][kind][li]) & set(d)
                    if clash:
                        raise SystemExit(f"problem id collision across panels: {sorted(clash)[:3]}")
                    per_model[m][kind][li].update(d)
            if m == parity_model and "frozen" in recs and "self" in recs:
                parity[panel] = S.path_parity(recs["frozen"], recs["self"], idx)
                if parity[panel]["opening_identical"] != 1.0:
                    raise SystemExit(
                        f"PATH PARITY FAIL ({panel}): only {parity[panel]['opening_identical']:.4f} "
                        "of frozen openings equal the chain's link-1 openings"
                    )
    pid_sets = [set(v["frozen"]) for v in per_model.values() if v["frozen"]]
    pid_sets += [set(v["self"][0]) for v in per_model.values() if v["self"]]
    pids = sorted(set.intersection(*pid_sets))
    if any(s != set(pids) for s in pid_sets):
        raise SystemExit("models do not cover the same problems; refusing an unpaired contrast")
    # difficulty bands are the BASELINE's, fixed for every model, so R_b<i> compares like with like
    bands = S.difficulty_bands(per_model[parity_model]["self"][0]) if per_model[parity_model]["self"] else None
    bs = S.Bootstrap(pids, reps=a.reps, seed=a.seed)
    stats = {
        m: S.model_stats(bs, v["self"] or None, v["filler"] or None, v["frozen"] or None, bands)
        for m, v in per_model.items()
    }
    pm = stats[parity_model]
    if "F" in pm and "S1" in pm:
        gap = pm["F"][0] - pm["S1"][0]
        parity["F_minus_link1"] = gap
        if abs(gap) > a.parity_tol:
            raise SystemExit(
                f"PATH PARITY FAIL: {parity_model} frozen F {pm['F'][0]:.4f} vs its own link-1 "
                f"{pm['S1'][0]:.4f} (|gap| {abs(gap):.4f} > {a.parity_tol})"
            )
    role = plan.get("role", "unspecified")
    result = {
        "phase": plan.get("phase", ""),
        "step": plan.get("step"),
        "role": role,
        "confirmatory": role == "primary",
        "n_problems": len(pids),
        "reps": a.reps,
        "path_parity": parity,
        "models": {m: {k: S.ci(*v) for k, v in st.items()} for m, st in stats.items()},
        "contrasts": {f"{x}-{y}": S.contrast(stats[x], stats[y]) for x, y in plan["contrasts"]},
    }
    print(f"path parity ({parity_model}): {json.dumps(parity)}")
    order = ("F", "W1", "R", "K", "Aw") + tuple(f"R_b{b}" for b in range(5)) + ("U", "DiD1", "DiD2")
    print(
        f"step {plan.get('step')} [{role}]: pooled over {len(pids)} problems, {a.reps} paired resamples"
        + ("" if role == "primary" else " -- NOT confirmatory: intervals shown without significance marks")
    )
    for m, st in result["models"].items():
        print(f"  {m:10s} " + "  ".join(f"{k}={st[k]['point']:.4f}" for k in order if k in st))
    for name, c in result["contrasts"].items():
        print(f"  {name}:")
        for k in order:
            if k in c:
                v = c[k]
                star = "  *" if v["excludes_zero"] and role == "primary" else ""
                print(f"    {k:5s} {v['point']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}]{star}")
    if a.json:
        B.write_json(Path(a.json), result)


# ---- check-resolved ------------------------------------------------------------------------------
DIGEST_WEIGHTS = {"rl_l1_3step_sv_digest": 0.75, "rl_l2_3step_sv_digest": 0.125, "rl_l2_3step_ss_digest": 0.125}
# The ONLY keys allowed to differ from e6t s42's resolved config -- each then asserted to its exact value.
INIT_KEYS = (
    "actor_rollout_ref.model.path",
    "actor_rollout_ref.ref.model.path",
    "actor_rollout_ref.rollout.prometheus.served_model_name",
    "critic.model.tokenizer_path",
    "reward_model.model.input_tokenizer",
)
RUN_KEYS = (
    "data.train_files",
    "data.seed",
    "harness.curriculum.stages",
    "harness.curriculum_start_context_path",
    "harness.meta_harness_dir",
    "trainer.default_local_dir",
    "trainer.experiment_name",
    "trainer.save_freq",
    "trainer.total_epochs",
    "trainer.total_training_steps",
    "trainer.rollout_data_dir",
    # recipe B1: the false-reliance penalty and the unshaped-binary DAPO filter a shaped arm needs
    "harness.digest_false_reliance_beta",
    "algorithm.filter_groups.metric",
    # the agent-loop registry of the checkout the job RUNS (its _target_ resolves through sys.path)
    "actor_rollout_ref.rollout.agent.agent_loop_config_path",
)


def _load_resolved(path: Path) -> dict:
    import yaml

    lines = Path(path).read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("actor_rollout_ref:"))
    return yaml.safe_load("\n".join(lines[start:]))


def _flat(d: dict, pre: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict) and v:
            out.update(_flat(v, f"{pre}{k}."))
        else:
            out[f"{pre}{k}"] = v
    return out


def cmd_check_resolved(a):
    """The launcher's resolved config (--yaml) must be e6t s42's, key for key, except the allowlisted
    treatment keys -- and those must hold exactly the values this run means. The env we PASSED is not proof."""
    new, ref = _flat(_load_resolved(a.yaml)), _flat(_load_resolved(a.e6t))
    absent = object()
    diff = {k for k in set(new) | set(ref) if new.get(k, absent) != ref.get(k, absent)}
    # a continuation (fork of an earlier phase's checkpoint: weights + optimizer + dataloader) may, and must,
    # differ in exactly the two resume keys
    resume_keys = ("trainer.resume_mode", "trainer.resume_from_path") if a.resume_from else ()
    unexpected = sorted(diff - set(INIT_KEYS) - set(RUN_KEYS) - set(resume_keys))
    want = {k: a.init for k in INIT_KEYS}
    want.update(
        {
            "data.train_files": a.data,
            "data.seed": a.seed,
            "harness.curriculum.stages": [{"until_step": a.steps, "weights": DIGEST_WEIGHTS}],
            "harness.curriculum_start_context_path": a.sidecar or None,
            "harness.meta_harness_dir": None,  # null: the meta_harness of this checkout
            "trainer.default_local_dir": f"checkpoints/staged-rl-grpo/{a.exp}",
            "trainer.experiment_name": a.exp,
            "trainer.save_freq": a.save_freq,
            "trainer.total_training_steps": a.steps,
            # an auxiliary output (recipe B's rollout dumps), else absent exactly as in e6t
            "trainer.rollout_data_dir": a.rollout_dir or None,
            # recipe B1 shapes the reward, so DAPO must filter on the UNSHAPED binary column; every unshaped
            # recipe keeps e6t's seq_reward and has no penalty key at all
            "harness.digest_false_reliance_beta": a.fr_beta if a.fr_beta else None,
            "algorithm.filter_groups.metric": "reward_binary" if a.fr_beta else "seq_reward",
            # every recipe runs this checkout's registry
            "actor_rollout_ref.rollout.agent.agent_loop_config_path": f"{STAGED}/rl/curriculum/registry.yaml",
        }
    )
    if a.epochs is not None:
        want["trainer.total_epochs"] = a.epochs
    if a.resume_from:
        want.update({"trainer.resume_mode": "resume_path", "trainer.resume_from_path": a.resume_from})
    wrong = {k: (new.get(k), v) for k, v in want.items() if new.get(k) != v}
    if not a.resume_from and new.get("trainer.resume_from_path") is not None:
        wrong["trainer.resume_from_path"] = (new.get("trainer.resume_from_path"), None)
    if unexpected or wrong:
        raise SystemExit(
            f"FAIL: {a.yaml}\n  keys differing from e6t outside the allowlist: {unexpected}\n"
            f"  allowlisted keys with the wrong value (got, want): {wrong}"
        )
    print(f"    resolved config OK: identical to e6t s42 except {len(diff)} allowlisted keys, all as intended")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("pool-dataset")
    s.add_argument("--parquet", type=Path, required=True)
    s.add_argument("--out_dir", type=Path, default=MAIN / "rl/outputs/digestion/pool")
    s.add_argument("--stem", default="train")
    s.add_argument("--id_prefix", default="sst")
    s.add_argument("--parts", type=int, default=4)
    s.add_argument("--panel", type=Path, action="append", default=list(DEFAULT_PANELS))
    s.add_argument("--contam_threshold", type=float, default=0.6)
    s.set_defaults(fn=cmd_pool_dataset)

    s = sub.add_parser("prepare")
    s.add_argument("--pool_dataset", type=Path, default=MAIN / "rl/outputs/digestion/pool/train.json")
    s.add_argument(
        "--cells",
        action="append",
        required=True,
        help="SEED_TAG=GLOB of that seed's merged pool-cell JSONLs; repeat once per seed",
    )
    s.add_argument("--n", type=int, default=2, help="samples per problem per seed")
    s.add_argument("--src_parquet", type=Path, required=True)
    s.add_argument("--artifact", type=Path, default=MAIN / "rl/curriculum/artifacts/curriculum_prompts_v4nd.json")
    s.add_argument("--tokenizer", type=Path, default=MAIN / "rl/merged/stage2_s42")
    s.add_argument("--max_prompt_len", type=int, default=1024, help="e6t's data.max_prompt_length")
    s.add_argument("--margin", type=int, default=16)
    s.add_argument("--rule", choices=P.RULES, default="intermediate")
    s.add_argument("--max_n", type=int, default=500)
    s.add_argument("--band", type=int, nargs=2, default=[1, 5])
    s.add_argument("--hard_frac", type=float, default=0.3)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--prefer_seed", default="s42", help="seed tag whose digests are served first")
    s.add_argument("--synthetic_from_row", type=int, default=5239)
    s.add_argument("--panel", type=Path, action="append", default=list(DEFAULT_PANELS))
    s.add_argument("--contam_threshold", type=float, default=0.6)
    s.add_argument(
        "--transition_cell",
        action="append",
        default=[],
        help="PANEL=PATH of the UNTRAINED model's W=3 treatment chain (predicts digest-row signal)",
    )
    s.add_argument(
        "--exclude_rows",
        type=Path,
        action="append",
        default=[],
        help="an earlier phase's digestion_rows.json; its pool ids are never selected again",
    )
    s.add_argument("--grade_workers", type=int, default=16)
    s.add_argument("--out_dir", type=Path, default=MAIN / "rl/outputs/digestion/data")
    s.set_defaults(fn=cmd_prepare)

    s = sub.add_parser("frozen")
    s.add_argument("--chain_cell", action="append", required=True, help="PANEL=PATH (baseline W>=2 chain)")
    s.add_argument("--n", type=int, default=16)
    s.add_argument("--out_dir", type=Path, default=MAIN / "rl/outputs/digestion/frozen")
    s.set_defaults(fn=cmd_frozen)

    s = sub.add_parser("score")
    s.add_argument("--plan", type=Path, required=True)
    s.add_argument(
        "--parity_tol",
        type=float,
        default=0.015,
        help="max |F - link1| for the model whose chain wrote the frozen digests",
    )
    s.add_argument("--reps", type=int, default=10000)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--json", type=Path, default=None)
    s.set_defaults(fn=cmd_score)

    s = sub.add_parser("check-resolved")
    s.add_argument("--yaml", type=Path, required=True)
    s.add_argument("--init", required=True)
    s.add_argument("--data", required=True)
    s.add_argument("--sidecar", default="")
    s.add_argument("--steps", type=int, required=True)
    s.add_argument("--save_freq", type=int, required=True)
    s.add_argument("--seed", type=int, required=True)
    s.add_argument("--exp", required=True)
    s.add_argument("--e6t", type=Path, required=True, help="the Stage II run's resolved config")
    s.add_argument("--resume_from", default="", help="the forked global_step_N dir of a continuation phase")
    s.add_argument("--epochs", type=int, default=None, help="the trainer.total_epochs the launcher computed")
    s.add_argument("--rollout_dir", default="", help="trainer.rollout_data_dir (recipe B's dumps); '' = absent")
    s.add_argument(
        "--fr_beta", type=float, default=0.0, help="harness.digest_false_reliance_beta (recipe B1); 0 = absent"
    )
    s.set_defaults(fn=cmd_check_resolved)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
