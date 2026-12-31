#!/usr/bin/env python3
"""Digest-variant experiments on the frozen-digest panel (inference only; rl/digestion/redigest.py).

inputs       per frozen row: the digest writer input (--template v2|v3|v3s) built from the baseline's
             first-window record of that chain
gen-local    write the digests with a local model (vLLM, one GPU)
gen-teacher  write the digests with a Bedrock model (Sonnet 5) on the identical input (resumable)
assemble     a variant frozen dir: the SAME rows and index as rl/outputs/digestion/frozen, a new sidecar,
             and stats.json (length, format, answer preserved vs v1)
compare      within each model, variant minus v1 on the frozen panel (paired over problems): F, U = F - W1
             (W1 = the model's own no-digest accuracy, so delta U == delta F), R, K, Aw; asserts every
             variant cell's provenance (served sidecar, weights, condition == the v1 frozen cell's)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict

HERE = Path(__file__).resolve().parent
STAGED = HERE.parents[1]
sys.path.insert(0, str(STAGED / "rl"))
sys.path.insert(0, str(STAGED / "harness"))
sys.path.insert(0, str(STAGED / "meta_harness"))

from digestion import redigest as RD  # noqa: E402
from digestion.build import read_panel  # noqa: E402

MAIN = STAGED  # was an absolute path into the authors' checkout; STAGED is derived from __file__
ROOT = MAIN / "rl/outputs/digestion"
FROZEN_V1 = ROOT / "frozen"
PANELS = ("aime_validation_v1", "hmmt_validation_v1")
INIT = MAIN / "rl/merged/stage2_s42"  # the Stage II export (README step 4)
INPUT_BUDGET = 5120  # == the chain eval's --digest_input_budget (the v1 digests' input budget)


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _jsonl(path: Path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def _v1(panel: str):
    idx = json.loads((FROZEN_V1 / f"{panel}_frozen.index.json").read_text())
    side = json.loads((FROZEN_V1 / f"{panel}_frozen.sidecar.json").read_text())
    return idx, side


def _template_of(manifest: Path) -> str:
    """The digest template an inputs/texts manifest records; those written before v3 carry no id (or no texts
    manifest at all) and are v2."""
    return json.loads(manifest.read_text()).get("template_id", "v2") if manifest.exists() else "v2"


def _bind_texts_to_inputs(inputs: Path, out: Path) -> None:
    """Record in OUT which inputs (hence which writer template) its texts are generated from; a resume must match."""
    man = {
        "inputs": str(inputs.resolve()),
        "inputs_manifest_sha": _sha(inputs / "inputs_manifest.json"),
        "template_id": _template_of(inputs / "inputs_manifest.json"),
    }
    path = out / "texts_manifest.json"
    if path.exists() and json.loads(path.read_text()) != man:
        raise SystemExit(f"{path} records other inputs: {path.read_text()}; use a new --out")
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(man, indent=1))


# ---- inputs ----------------------------------------------------------------------------------------
def cmd_inputs(a):
    from transformers import AutoTokenizer

    from chain import pack_transcript
    from digestion import score as S

    if any((a.out / f).exists() for f in ("inputs_manifest.json", *(f"inputs_{p}.jsonl" for p in PANELS))):
        raise SystemExit(f"{a.out} already holds inputs (variants may have been written from them); use a new --out")
    tok = AutoTokenizer.from_pretrained(str(a.tokenizer))
    for panel in PANELS:
        idx, side = _v1(panel)
        recs = S.read_records(Path(idx["source_cell"]))
        link0 = {
            (str(r["problem_id"]), int(r["rollout_id"])): r
            for r in recs
            if (r.get("chain") or {}).get("link_index") == 0
        }
        rows = []
        for key, ent in idx["index"].items():
            rec = link0[(ent["problem_id"], int(ent["rollout_id"]))]
            if (rec.get("digest") or {}).get("text") != side[key]:
                raise SystemExit(f"{key}: the link-0 record's digest is not the served v1 digest")
            inp = RD.build_input(rec, tok, pack_transcript, INPUT_BUDGET, template=a.template)
            rows.append({"key": key, **ent, "seed": RD.request_seed(key), **inp})
        _write_jsonl(a.out / f"inputs_{panel}.jsonl", rows)
        trunc = sum(r["truncated_input"] for r in rows)
        print(
            f"{panel}: {len(rows)} inputs, prompt tokens max {max(r['prompt_tokens'] for r in rows)}, truncated {trunc}"
        )
    (a.out / "inputs_manifest.json").write_text(
        json.dumps(
            {
                "template_id": a.template,
                "template": RD.TEMPLATES[a.template],
                "word_cap": RD.WORD_CAP,
                "gen_cap": RD.GEN_CAP,
                "input_budget": INPUT_BUDGET,
                "tokenizer": str(a.tokenizer),
                "redigest_sha": _sha(STAGED / "rl/digestion/redigest.py"),
                "v1_index_sha": {p: _sha(FROZEN_V1 / f"{p}_frozen.index.json") for p in PANELS},
                "v1_sidecar_sha": {p: _sha(FROZEN_V1 / f"{p}_frozen.sidecar.json") for p in PANELS},
            },
            indent=1,
        )
    )


# ---- gen-local -------------------------------------------------------------------------------------
def cmd_gen_local(a):
    from vllm import LLM, SamplingParams

    if any((a.out / f"texts_{p}.jsonl").exists() for p in PANELS):  # gen-local is not resumable: never overwrite
        raise SystemExit(f"{a.out} already holds texts; use a new --out")
    _bind_texts_to_inputs(a.inputs, a.out)
    llm = LLM(
        model=str(a.model),
        tensor_parallel_size=1,
        gpu_memory_utilization=a.gpu_mem,
        max_model_len=8192,
        seed=42,
        enable_prefix_caching=False,
    )
    for panel in PANELS:
        rows = _jsonl(a.inputs / f"inputs_{panel}.jsonl")
        # the chain eval's sampling (identity.generation of the v1 cells), per-row seeds
        params = [
            SamplingParams(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, max_tokens=RD.GEN_CAP, seed=r["seed"])
            for r in rows
        ]
        outs = llm.generate([r["prompt"] for r in rows], params)
        _write_jsonl(
            a.out / f"texts_{panel}.jsonl",
            [
                {
                    "key": r["key"],
                    "text": o.outputs[0].text.strip(),
                    "gen_tokens": len(o.outputs[0].token_ids),
                    "finish_reason": o.outputs[0].finish_reason,
                }
                for r, o in zip(rows, outs)
            ],
        )
        print(f"{panel}: {len(rows)} digests written")


# ---- gen-teacher -----------------------------------------------------------------------------------
def cmd_gen_teacher(a):
    import os

    import boto3
    from botocore.config import Config

    from generate_bedrock import _classify_retryable_error

    # botocore switches to bearer auth whenever AWS_BEARER_TOKEN_BEDROCK is set, and a short-term bearer
    # token outlives neither the run nor its region pinning. Drop it so the default credential chain
    # (AWS_PROFILE, then the instance role) is used instead.
    if os.environ.pop("AWS_BEARER_TOKEN_BEDROCK", None):
        print("note: ignoring AWS_BEARER_TOKEN_BEDROCK; using the default credential chain", flush=True)
    _bind_texts_to_inputs(a.inputs, a.out)
    client = boto3.client(
        "bedrock-runtime",
        region_name=a.region,
        config=Config(
            retries={"max_attempts": 4, "mode": "adaptive"}, read_timeout=300, max_pool_connections=a.concurrency
        ),
    )

    def call(row):
        """Never raises: returns a record whose text is '' on failure, so a resume retries it."""
        sys_msg, user = row["messages"][0]["content"], row["messages"][1]["content"]
        for attempt in range(6):
            try:
                # Sonnet 5 thinks ADAPTIVELY by default; the hidden thinking would eat maxTokens and is exactly
                # the re-solving the prompt forbids (harness/generate_bedrock.py)
                r = client.converse(
                    modelId=a.model_id,
                    system=[{"text": sys_msg}],
                    messages=[{"role": "user", "content": [{"text": user}]}],
                    inferenceConfig={"maxTokens": RD.GEN_CAP},
                    additionalModelRequestFields={"thinking": {"type": "disabled"}},
                )
                text = "".join(c.get("text", "") for c in r["output"]["message"]["content"]).strip()
                stop = r.get("stopReason")
                return {
                    "key": row["key"],
                    "text": text if stop == "end_turn" else "",
                    "raw_text": text,
                    "stop_reason": stop,
                    "usage": r.get("usage"),
                }
            except Exception as e:  # noqa: BLE001 -- classified below
                retryable, _ = _classify_retryable_error(e)
                if not retryable or attempt == 5:
                    return {"key": row["key"], "text": "", "error": f"{type(e).__name__}: {e}"[:500]}
                time.sleep(min(60, 2**attempt + random.random()))

    for panel in PANELS:
        rows = _jsonl(a.inputs / f"inputs_{panel}.jsonl")
        out = a.out / f"texts_{panel}.jsonl"
        done = {r["key"]: r for r in _jsonl(out)} if out.exists() else {}
        todo = [r for r in rows if r["key"] not in done or not done[r["key"]]["text"]]
        print(f"{panel}: {len(done)} done, {len(todo)} to write", flush=True)
        ex = ThreadPoolExecutor(a.concurrency)
        try:
            futs = [ex.submit(call, r) for r in todo]
            for i, f in enumerate(as_completed(futs), 1):
                res = f.result()
                done[res["key"]] = res
                if i % 200 == 0:
                    _write_jsonl(out, [done[k] for k in sorted(done)])
                    print(f"  {i}/{len(todo)}", flush=True)
        finally:
            ex.shutdown(wait=True, cancel_futures=True)
            _write_jsonl(out, [done[r["key"]] for r in rows if r["key"] in done])
        bad = [r for r in rows if not done.get(r["key"], {}).get("text")]
        print(f"{panel}: {len(rows) - len(bad)} digests, {len(bad)} failed/truncated (re-run to retry)", flush=True)


# ---- assemble --------------------------------------------------------------------------------------
def cmd_assemble(a):
    from transformers import AutoTokenizer

    from evaluation import extract_boxed

    # the gate checks the labels of the template the WRITER was prompted with, as recorded by gen-local/gen-teacher,
    # and a variant is gated under one template only (otherwise a failed v3 could be re-gated as v2)
    tid = _template_of(a.texts / "texts_manifest.json")
    if tid != a.template:
        raise SystemExit(f"{a.texts} was written from {tid} inputs, not --template {a.template}")
    prev = a.variant_dir / "stats.json"
    if prev.exists() and json.loads(prev.read_text()).get("template", "v2") != a.template:
        raise SystemExit(f"{prev} was gated under another template; use a new variant name")
    tok = AutoTokenizer.from_pretrained(str(INIT))
    # validate BOTH panels before writing anything
    loaded = {}
    for panel in PANELS:
        idx, side = _v1(panel)
        recs = {r["key"]: r for r in _jsonl(a.texts / f"texts_{panel}.jsonl")}
        texts = {k: r["text"] for k, r in recs.items()}
        if set(texts) != set(idx["index"]):
            raise SystemExit(f"{panel}: variant covers {len(texts)} keys, the frozen index has {len(idx['index'])}")
        empty = [k for k, t in texts.items() if not t.strip()]
        if empty:  # an empty digest would silently turn a frozen row into a scratch row
            raise SystemExit(f"{panel}: {len(empty)} empty digests, e.g. {empty[:3]}")
        new_side = json.dumps({k: texts[k] for k in idx["index"]}, indent=1, ensure_ascii=False)
        dst = a.variant_dir / f"{panel}_frozen.sidecar.json"
        if dst.exists() and dst.read_text() != new_side:  # cells may already have been served the old one
            raise SystemExit(f"{dst} exists with different digests; use a new variant name")
        loaded[panel] = (idx, side, recs, texts, new_side)
    a.variant_dir.mkdir(parents=True, exist_ok=True)

    def atomic(path: Path, text: str) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(text)
        tmp.replace(path)

    stats = {}
    for panel, (idx, side, recs, texts, new_side) in loaded.items():
        # rows are copied byte-for-byte so the eval dataset (and its sha in every manifest) is identical to v1's
        shutil.copyfile(FROZEN_V1 / f"{panel}_frozen.json", a.variant_dir / f"{panel}_frozen.json")
        atomic(
            a.variant_dir / f"{panel}_frozen.index.json",
            json.dumps(
                {**idx, "variant": a.name, "v1_sidecar_sha": _sha(FROZEN_V1 / f"{panel}_frozen.sidecar.json")}, indent=1
            ),
        )
        atomic(a.variant_dir / f"{panel}_frozen.sidecar.json", new_side)
        stats[panel] = RD.variant_stats(texts, side, extract_boxed, tok, template=a.template)
        stats[panel]["truncated_gen"] = sum(
            (r.get("finish_reason") == "length") or (r.get("stop_reason") == "max_tokens") for r in recs.values()
        ) / len(recs)
        stats[panel]["gate"] = RD.gate(stats[panel])
        stats[panel]["v1"] = RD.variant_stats(
            {k: side[k] for k in texts}, side, extract_boxed, tok, template=a.template
        )
    gate_pass = all(s["gate"]["pass"] for s in stats.values())
    atomic(
        a.variant_dir / "stats.json",
        json.dumps(
            {"variant": a.name, "gate_pass": gate_pass, "writer": a.writer, "template": a.template, "panels": stats},
            indent=1,
        ),
    )
    print(json.dumps(stats, indent=1))
    print(f"manipulation-check gate: {'PASS' if gate_pass else 'FAIL -- do not launch reader cells'}")


# ---- compare ---------------------------------------------------------------------------------------
# Each model's v1 cells come from its digestion.py score plan (self chain -> W1; frozen -> v1 F/R/K/Aw).
PLANS = {
    "before": ROOT / "score_plan_d42_s100.json",
    "d42": ROOT / "score_plan_d42_rb1b050_ext_s200.json",
    "d43": ROOT / "score_plan_d43_rb1b050_ext_s200.json",
    "d44": ROOT / "score_plan_d44_rb1b050_s200.json",
}


def _v1_cells(m: str) -> dict:
    p = json.loads(PLANS[m].read_text())
    arm = "before" if m == "before" else next(k for k in p["models"] if k != "before")
    return p["models"][arm]


def _labels(fdir: Path, panel: str):
    """(index, sidecar, sidecar path, schemas, digest_correct, digest_answer) for one panel of a digest dir."""
    from digestion import score as S

    idx = json.loads((fdir / f"{panel}_frozen.index.json").read_text())["index"]
    side_path = fdir / f"{panel}_frozen.sidecar.json"
    side = json.loads(side_path.read_text())
    schemas = S.panel_schemas(panel, {k: v["problem_id"] for k, v in idx.items()})
    answers = {str(r["id"]): r["answer"] for r in read_panel(STAGED / "harness/datasets/curated" / f"{panel}.json")}
    dc, da = S.grade_frozen_digests(side, idx, schemas, answers)
    return idx, side, side_path, schemas, dc, da


def _preserved(idx, da_v1, da_var) -> Dict[str, bool]:
    """{key: the variant digest's answer is MATH-EQUIVALENT to the v1 digest's} (same grader as rewards). A key
    where either side has no boxed answer is not preserved."""
    from digestion.pool import grade_confirmatory

    keys = [k for k in idx if da_v1.get(k) is not None and da_var.get(k) is not None]
    probe = [
        {
            "answer": str(da_v1[k]),
            "answer_schema": None,
            "root": {"messages": [{"role": "assistant", "content": f"\\boxed{{{da_var[k]}}}"}]},
        }
        for k in keys
    ]
    if probe:
        grade_confirmatory(probe)
    out = {k: False for k in idx}
    out.update({k: r.get("reward") == 1.0 for k, r in zip(keys, probe)})
    return out


def _check_provenance(cell: Path, v1_cell: Path, side_path: Path, root_model: str) -> None:
    """The variant cell was SERVED side_path, ran root_model, and its condition equals the model's v1 frozen
    cell except for the start-context sidecar (path, sha)."""
    from digestion import score as S

    man = json.loads((cell.parent / "run_manifest.json").read_text())
    ref = json.loads((v1_cell.parent / "run_manifest.json").read_text())
    served = ((man["identity"].get("start_context") or {}).get("sidecar") or {}).get("sha256")
    if served != _sha(side_path):
        raise SystemExit(f"{cell}: served sidecar {served} != {side_path}")
    got_model = (man["identity"].get("model") or {}).get("root_model")
    if got_model != root_model:
        raise SystemExit(f"{cell}: ran {got_model}, expected {root_model}")
    iv, ir = S.identity_view(man), S.identity_view(ref)
    for d in (iv, ir):
        d["start_context"] = {k: v for k, v in (d.get("start_context") or {}).items() if k != "sidecar"}
    if iv != ir:
        diff = {k: (iv.get(k), ir.get(k)) for k in set(iv) | set(ir) if iv.get(k) != ir.get(k)}
        raise SystemExit(f"{cell}: eval condition differs from the v1 frozen cell: {diff}")


def _w1(self_cells: dict, n: int, n_links: int) -> dict:
    """{pid: the model's own no-digest (first-window) accuracy}."""
    from digestion import score as S

    out = {}
    for panel in PANELS:
        recs = S.regrade(S.read_records(Path(self_cells[panel])), S.panel_schemas(panel))
        out.update(S.chain_link_means(recs, n, n_links)[0])
    return out


def cmd_compare(a):
    """Within each model: variant minus v1 on the frozen panel, paired over problems with ONE set of bootstrap
    draws shared by every model (so trained-minus-before interactions are paired too).

    total effect   F and U = F - W1 over ALL rows (the digest text is the only thing that differs);
    content effect F, R, K, Aw over rows whose variant answer is math-equivalent to v1's, with R/K/Aw labelled
                   by the v1 digest's right/wrong grade on both sides (the same rows on both sides)."""
    from digestion import score as S

    override_path = a.variant_dir / "user_override.json"
    override = json.loads(override_path.read_text()) if override_path.exists() else None
    vstats = json.loads((a.variant_dir / "stats.json").read_text())
    if not vstats.get("gate_pass"):
        if not (
            override and override.get("approved_by") == "user" and override.get("variant") == vstats.get("variant")
        ):
            raise SystemExit(f"{a.variant_dir}: the manipulation-check gate FAILED; this variant is not evaluated")
        print(f"NOTE: gate FAILED, evaluated under a USER OVERRIDE: {override.get('reason')}")
    lab_v1 = {p: _labels(FROZEN_V1, p) for p in PANELS}
    lab_var = {p: _labels(a.variant_dir, p) for p in PANELS}
    keep, transitions = {}, {}
    for p in PANELS:
        idx, _, _, _, dc1, da1 = lab_v1[p]
        _, _, _, _, dcv, dav = lab_var[p]
        keep[p] = _preserved(idx, da1, dav)
        t = {}
        for k in idx:
            pair = (
                ("right" if dc1.get(k) else "wrong") if k in dc1 else "unlabeled",
                ("right" if dcv.get(k) else "wrong") if k in dcv else "unlabeled",
            )
            t[f"{pair[0]}->{pair[1]}"] = t.get(f"{pair[0]}->{pair[1]}", 0) + 1
        transitions[p] = {"v1->variant": t, "answer_preserved": sum(keep[p].values()) / len(idx)}

    def quantities(cells: dict, side_src: dict, subset: bool):
        per = {}
        for p in PANELS:
            idx, _, _, schemas, dc1, da1 = lab_v1[p]
            recs = S.regrade(S.read_records(Path(cells[p])), schemas)
            if subset:
                idx = {k: v for k, v in idx.items() if keep[p][k]}
                recs = [r for r in recs if str(r["problem_id"]) in idx]
            dc, da = (dc1, da1) if side_src[p] == "v1" else lab_var[p][4:6]
            per.update(S.frozen_quantities(recs, idx, dc, da))
        return per

    models = {}
    for m in PLANS:
        v1 = _v1_cells(m)
        plan = json.loads(PLANS[m].read_text())
        root_model = str(INIT) if m == "before" else v1["root_model"]
        vcells = {p: a.cells / a.name / m / f"{p}_frozen" / f"{p}_frozen.l1_3step.jsonl" for p in PANELS}
        for p in PANELS:
            _check_provenance(vcells[p], Path(v1["frozen"][p]), lab_var[p][2], root_model)
        v1src = {p: "v1" for p in PANELS}
        models[m] = {
            "A": quantities(v1["frozen"], v1src, False),
            "B": quantities(vcells, v1src, False),
            "As": quantities(v1["frozen"], v1src, True),
            "Bs": quantities(vcells, v1src, True),
            "W": _w1(v1["self"], plan["n"], plan["n_links"]),
        }
    pids = sorted(set.intersection(*[set(q[k]) for q in models.values() for k in ("A", "B", "W")]))
    if any(len(q[k]) != len(pids) for q in models.values() for k in ("A", "B", "W")):
        raise SystemExit("models/variants do not cover the same problems")
    rng = random.Random(a.seed)
    draws = [[rng.choice(pids) for _ in pids] for _ in range(a.reps)]

    def stat(P, W, k, ps):
        ps = [p for p in ps if p in P]
        if k == "F":
            return sum(P[p]["sum"] / P[p]["n"] for p in ps) / len(ps) if ps else float("nan")
        if k == "U":
            return stat(P, W, "F", ps) - sum(W[p] for p in ps) / len(ps)
        num, den = {"R": ("Rn", "Rd"), "K": ("Kn", "Kd"), "Aw": ("An", "Ad")}[k]
        d = sum(P[p][den] for p in ps)
        return sum(P[p][num] for p in ps) / d if d else float("nan")

    def ci(fn):
        vals = sorted(x for x in (fn(ps) for ps in draws) if x == x)
        point = fn(pids)
        lo, hi = vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals))]
        return {"delta": point, "lo": lo, "hi": hi, "excludes_zero": lo > 0 or hi < 0}

    out = {}
    for m, q in models.items():
        res = {}
        for k in ("F", "U"):
            res[f"total_{k}"] = {
                "v1": stat(q["A"], q["W"], k, pids),
                "variant": stat(q["B"], q["W"], k, pids),
                **ci(lambda ps, k=k, q=q: stat(q["B"], q["W"], k, ps) - stat(q["A"], q["W"], k, ps)),
            }
        for k in ("F", "R", "K", "Aw"):
            res[f"content_{k}"] = {
                "v1": stat(q["As"], q["W"], k, pids),
                "variant": stat(q["Bs"], q["W"], k, pids),
                **ci(lambda ps, k=k, q=q: stat(q["Bs"], q["W"], k, ps) - stat(q["As"], q["W"], k, ps)),
            }
        res["counts"] = {"Rd": sum(q["As"][p]["Rd"] for p in q["As"]), "Kd": sum(q["As"][p]["Kd"] for p in q["As"])}
        if m != "before":  # does the TRAINED model gain more from the variant than the untrained one?
            b = models["before"]
            res["interaction_total_U"] = ci(
                lambda ps, q=q, b=b: (
                    (stat(q["B"], q["W"], "U", ps) - stat(q["A"], q["W"], "U", ps))
                    - (stat(b["B"], b["W"], "U", ps) - stat(b["A"], b["W"], "U", ps))
                )
            )
        out[m] = res
        print(
            f"{m:7s} "
            + "  ".join(
                f"{k} {r['delta']:+.4f} [{r['lo']:+.4f},{r['hi']:+.4f}]{'*' if r['excludes_zero'] else ''}"
                for k, r in res.items()
                if isinstance(r, dict) and "delta" in r
            )
        )
    print("transitions:", json.dumps(transitions))
    if override:
        print(
            f"NOTE: these results are for a variant that FAILED its gate, evaluated under a USER OVERRIDE "
            f"({override.get('reason')})"
        )
    if a.json:
        a.json.write_text(
            json.dumps(
                {
                    "variant": a.name,
                    "reps": a.reps,
                    "n_problems": len(pids),
                    "user_override": override,
                    "transitions": transitions,
                    "stats": json.loads((a.variant_dir / "stats.json").read_text()),
                    "models": out,
                },
                indent=1,
            )
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    s = sub.add_parser("inputs")
    s.set_defaults(fn=cmd_inputs)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--tokenizer", type=Path, default=INIT)
    s.add_argument("--template", choices=sorted(RD.TEMPLATES), default="v2")
    s = sub.add_parser("gen-local")
    s.set_defaults(fn=cmd_gen_local)
    s.add_argument("--inputs", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--model", type=Path, default=INIT)
    s.add_argument("--gpu_mem", type=float, default=0.85)
    s = sub.add_parser("gen-teacher")
    s.set_defaults(fn=cmd_gen_teacher)
    s.add_argument("--inputs", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--model_id", default="us.anthropic.claude-sonnet-5")
    s.add_argument("--region", default="us-east-2")
    s.add_argument("--concurrency", type=int, default=16)
    s = sub.add_parser("assemble")
    s.set_defaults(fn=cmd_assemble)
    s.add_argument("--name", required=True)
    s.add_argument("--texts", type=Path, required=True)
    s.add_argument("--variant_dir", type=Path, required=True)
    s.add_argument(
        "--template",
        choices=sorted(RD.TEMPLATES),
        default="v2",
        help="must equal the template recorded in TEXTS/texts_manifest.json (none recorded: v2)",
    )
    s.add_argument(
        "--writer",
        required=True,
        help="provenance, e.g. 'e6t s42 s492, vLLM T=0.7 top_p=0.8 top_k=20' or "
        "'us.anthropic.claude-sonnet-5, Bedrock default sampling (temperature not settable), "
        "thinking disabled'",
    )
    s = sub.add_parser("compare")
    s.set_defaults(fn=cmd_compare)
    s.add_argument("--name", required=True)
    s.add_argument("--variant_dir", type=Path, required=True)
    s.add_argument("--cells", type=Path, default=MAIN / "meta_harness/outputs/mh_digestion/digest_variants")
    s.add_argument("--reps", type=int, default=2000)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
