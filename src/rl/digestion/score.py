"""Before/after endpoints for the digestion experiment, with a paired problem bootstrap.

Per model, over the pooled AIME+HMMT panel (problem-count weighted = a plain mean over problems):
  F       FROZEN-DIGEST accuracy: one window opened on the BASELINE's first-window digests, the same 16 texts
          per problem for every model -- only the reader differs
  W1      unaided accuracy: window 1 of the model's own W=3 chain (opens on "(none provided)")
  R, K    recovery / retention: F restricted to digests whose boxed answer is WRONG / RIGHT
  R_b<i>  recovery within band i of the BASELINE's unaided accuracy (p=0, (0,1/3], (1/3,2/3], (2/3,1)):
          R is dominated by problems nobody solves, so the band split shows where recovery moved
  Aw      anchoring: on wrong-answer digests, the share of episodes whose final answer is
          MATH-EQUIVALENT to the digest's (a formatting change cannot fake a drop)
  U       = F - W1. SECONDARY ONLY: it loads -1 on W1, so a model that got worse unaided scores higher U
  DiD1/2  self-chain digest value: (S_k - C_k) - (S_0 - C_0), treatment vs length-matched filler chain,
          at 1 and 2 priors -- the ecological measure, where each model reads its OWN digests
Contrasts A - B are differenced INSIDE each bootstrap resample (same resampled problems for every model),
so the between-problem variance the models share cancels -- never compare two per-model intervals.

PRIMARY ENDPOINT (pre-registered): F(digest) - F(before) and, the causal test,
F(digest) - F(control) -- same texts, same extra training, only the digests' presence in training differs.
W1 is the reasoning guard, and DiD1 must agree in sign.

Grading is re-run here under ONE policy for every cell (digest_scaling_score.regrade, `lenient`: AIME's
3-digit schema relaxed to math_verify, HMMT native) -- the policy that produced the published s42
digest-study numbers -- so a before/after gap cannot come from records graded under different schemas.
"""

from __future__ import annotations

import importlib.util
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from digestion.build import read_panel

STAGED = Path(__file__).resolve().parents[2]
PANELS = ("aime_validation_v1", "hmmt_validation_v1")


def _load_by_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_records(path: Path) -> List[dict]:
    path = Path(path)
    if path.is_dir():
        found = sorted(p for p in path.glob("*.jsonl") if not p.name.endswith(".metrics.json"))
        if len(found) != 1:
            raise ValueError(f"{path}: expected exactly one merged .jsonl, found {[p.name for p in found]}")
        path = found[0]
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def panel_schemas(panel: str, extra_ids: Optional[Dict[str, str]] = None) -> Dict[str, Optional[str]]:
    """{problem_id: native answer_schema} from the curated panel, plus frozen keys mapped to their base."""
    rows = read_panel(STAGED / "harness/datasets/curated" / f"{panel}.json")
    base = {str(r["id"]): r.get("answer_schema") for r in rows}
    out = dict(base)
    for key, pid in (extra_ids or {}).items():
        out[key] = base[pid]
    return out


def regrade(records: List[dict], schemas: Dict[str, Optional[str]]) -> List[dict]:
    dss = _load_by_path("_digest_scaling_score", STAGED / "rl/scripts/digest_scaling_score.py")
    return dss.regrade(records, schemas, "lenient", False)


# ---- per-problem quantities ----------------------------------------------------------------------
def chain_link_means(records: Iterable[dict], n: int, n_links: int) -> Dict[int, Dict[str, float]]:
    """{link_index: {pid: mean reward over the n chains}}, with EXACT (pid x rollout) coverage per window."""
    by: Dict[int, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        li = int((r.get("chain") or {}).get("link_index", 0))
        by[li][str(r["problem_id"])].append(float(r["reward"]))
    out = {}
    for li in range(n_links):
        if li not in by:
            raise ValueError(f"no records for link {li}")
        bad = {pid: len(v) for pid, v in by[li].items() if len(v) != n}
        if bad:
            raise ValueError(f"link {li}: {len(bad)} problems without exactly {n} chains, e.g. {list(bad.items())[:3]}")
        out[li] = {pid: sum(v) / n for pid, v in by[li].items()}
    return out


def frozen_quantities(
    records: Iterable[dict],
    index: Dict[str, dict],
    digest_correct: Dict[str, bool],
    digest_answer: Dict[str, Optional[str]],
):
    """Per base problem: F mean, and (num, den) for recovery R, retention K and wrong-prior anchoring Aw.

    Anchoring asks whether the episode's final answer is MATH-EQUIVALENT to the served (wrong) digest
    answer, graded by the same pebble-guarded grader as rewards -- string equality would let a model
    that merely reformats ("1/2" vs "\\frac{1}{2}") read as having stopped anchoring."""
    from evaluation import final_answer_text, grade_records

    per: Dict[str, dict] = defaultdict(
        lambda: {"sum": 0.0, "n": 0, "Rn": 0.0, "Rd": 0, "Kn": 0.0, "Kd": 0, "An": 0, "Ad": 0}
    )
    seen = set()
    anchor_probe, anchor_pid = [], []
    for r in records:
        key = str(r["problem_id"])
        if key not in index:
            raise ValueError(f"frozen record {key} is not in the frozen index")
        if key in seen:
            raise ValueError(f"frozen record {key} appears twice")
        seen.add(key)
        pid = index[key]["problem_id"]
        q = per[pid]
        rew = float(r["reward"])
        q["sum"] += rew
        q["n"] += 1
        if digest_correct.get(key) is True:
            q["Kn"] += rew
            q["Kd"] += 1
        elif digest_correct.get(key) is False:
            q["Rn"] += rew
            q["Rd"] += 1
            q["Ad"] += 1
            anchor_probe.append(
                {
                    "answer": str(digest_answer[key]),
                    "answer_schema": None,
                    "root": {"messages": [{"role": "assistant", "content": final_answer_text(r)}]},
                }
            )
            anchor_pid.append(pid)
    missing = set(index) - seen
    if missing:
        raise ValueError(f"frozen cell misses {len(missing)} keys, e.g. {sorted(missing)[:3]}")
    if anchor_probe:
        grade_records(anchor_probe)
    for probe, pid in zip(anchor_probe, anchor_pid):
        per[pid]["An"] += int(probe["reward"] == 1.0)
    return per


def grade_frozen_digests(
    sidecar: Dict[str, str], index: Dict[str, dict], schemas: Dict[str, Optional[str]], answers: Dict[str, str]
):
    """Grade each served digest's boxed answer once (lenient policy), shared by every model. Confirmatory:
    a digest the grader cannot resolve gets no label and so counts toward F but not toward R or K."""
    from digestion.pool import grade_confirmatory
    from evaluation import extract_boxed

    pseudo, keys, ans = [], [], {}
    for key, text in sidecar.items():
        ans[key] = extract_boxed(text)
        if ans[key] is None:
            continue
        pid = index[key]["problem_id"]
        schema = schemas.get(pid)
        pseudo.append(
            {
                "answer": str(answers[pid]),
                "answer_schema": None if schema == "aime_integer_3digit" else schema,
                "root": {"messages": [{"role": "assistant", "content": text}]},
            }
        )
        keys.append(key)
    grade_confirmatory(pseudo)
    correct = {k: (r["reward"] == 1.0) for k, r in zip(keys, pseudo) if r.get("reward") is not None}
    return correct, ans


# ---- bootstrap -----------------------------------------------------------------------------------
class Bootstrap:
    """Paired problem bootstrap: ONE resample matrix shared by every model and statistic."""

    def __init__(self, pids: Sequence[str], reps: int = 10000, seed: int = 42):
        self.pids = list(pids)
        n = len(self.pids)
        self.idx = np.random.default_rng(seed).integers(0, n, size=(reps, n))

    def vec(self, per_pid: Dict[str, float]) -> np.ndarray:
        return np.array([per_pid[p] for p in self.pids], dtype=float)

    def mean(self, per_pid: Dict[str, float]) -> Tuple[float, np.ndarray]:
        v = self.vec(per_pid)
        return float(v.mean()), v[self.idx].mean(axis=1)

    def ratio(self, num: Dict[str, float], den: Dict[str, float]) -> Tuple[float, np.ndarray]:
        a, b = self.vec(num), self.vec(den)
        with np.errstate(invalid="ignore", divide="ignore"):
            return float(a.sum() / b.sum()), a[self.idx].sum(axis=1) / b[self.idx].sum(axis=1)


def ci(point: float, boot: np.ndarray) -> Dict[str, float]:
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return {"point": point, "lo": float(lo), "hi": float(hi), "excludes_zero": bool(lo > 0 or hi < 0)}


def model_stats(
    bs: Bootstrap,
    self_links: Optional[Dict[int, Dict[str, float]]],
    filler_links: Optional[Dict[int, Dict[str, float]]],
    frozen: Optional[Dict[str, dict]],
    bands: Optional[Dict[str, int]] = None,
) -> Dict[str, Tuple[float, np.ndarray]]:
    """name -> (point, bootstrap vector). Missing inputs simply omit the statistics that need them.
    `bands` ({pid: band index}, fixed across models -- the BASELINE's difficulty) adds R_b<i>."""
    out: Dict[str, Tuple[float, np.ndarray]] = {}

    def diff(a, b):
        return a[0] - b[0], a[1] - b[1]

    if self_links is not None:
        for li, m in sorted(self_links.items()):
            out[f"S{li}"] = bs.mean(m)
        out["W1"] = out["S0"]
    if filler_links is not None:
        for li, m in sorted(filler_links.items()):
            out[f"C{li}"] = bs.mean(m)
        if self_links is not None:
            base = diff(out["S0"], out["C0"])
            for li in sorted(self_links):
                if li > 0 and f"C{li}" in out:
                    out[f"DiD{li}"] = diff(diff(out[f"S{li}"], out[f"C{li}"]), base)
    if frozen is not None:
        out["F"] = bs.mean({p: q["sum"] / q["n"] for p, q in frozen.items()})
        out["R"] = bs.ratio({p: q["Rn"] for p, q in frozen.items()}, {p: q["Rd"] for p, q in frozen.items()})
        out["K"] = bs.ratio({p: q["Kn"] for p, q in frozen.items()}, {p: q["Kd"] for p, q in frozen.items()})
        out["Aw"] = bs.ratio({p: q["An"] for p, q in frozen.items()}, {p: q["Ad"] for p, q in frozen.items()})
        for b in sorted(set((bands or {}).values())):
            if not any(q["Rd"] for p, q in frozen.items() if bands[p] == b):
                continue  # e.g. the always-solved band serves no wrong digests
            out[f"R_b{b}"] = bs.ratio(
                {p: q["Rn"] * (bands[p] == b) for p, q in frozen.items()},
                {p: q["Rd"] * (bands[p] == b) for p, q in frozen.items()},
            )
        if "W1" in out:
            out["U"] = diff(out["F"], out["W1"])
    return out


def difficulty_bands(link0_means: Dict[str, float]) -> Dict[str, int]:
    """{pid: index into TRANSITION_BINS} from a model's unaided first-window accuracy."""
    return {
        pid: next(i for i, (lo, hi) in enumerate(TRANSITION_BINS) if lo <= p <= hi) for pid, p in link0_means.items()
    }


# ---- provenance + path parity --------------------------------------------------------------------
def check_cell(records: Sequence[dict], kind: str, where: str) -> str:
    """One cell = one model and the ablation flag its kind implies (self: off, filler: on, frozen: no
    chain at all). A swapped self/filler label otherwise yields a clean-looking INVERTED result."""
    models = {r.get("model") for r in records}
    if len(models) != 1:
        raise ValueError(f"{where}: records span {len(models)} models {sorted(map(str, models))}")
    abl = {bool((r.get("chain") or {}).get("ablate_digest", False)) for r in records}
    want = {"self": {False}, "filler": {True}, "frozen": {False}}[kind]
    if abl != want:
        raise ValueError(f"{where}: {kind} cell has chain.ablate_digest={abl}, expected {want}")
    if kind == "frozen" and any((r.get("chain") or {}).get("link_index", 0) != 0 for r in records):
        raise ValueError(f"{where}: a frozen cell must be single-window")
    return models.pop()


def identity_view(manifest: dict) -> dict:
    """The eval CONDITION: the whole run identity except the model block (harness spec, digest template,
    generation settings, budgets, sharding, dataset, start context). Two cells of the same kind must agree
    on all of it to be compared; the model is checked separately against the plan."""
    ident = dict(manifest["identity"])
    ident.pop("model", None)
    return ident


def path_parity(
    frozen_records: Sequence[dict], self_records: Sequence[dict], index: Dict[str, dict]
) -> Dict[str, float]:
    """For the model whose OWN chain produced the frozen digests: the frozen replay must send the
    byte-identical opening (system + turn 0) as that chain's second window. Returns the opening-equality rate
    (must be 1.0) and the first-root-turn equality rate (high but <1: vLLM batch nondeterminism)."""
    link1 = {
        (str(r["problem_id"]), int(r["rollout_id"])): r
        for r in self_records
        if (r.get("chain") or {}).get("link_index") == 1
    }
    same_open = same_turn = 0
    for r in frozen_records:
        meta = index[str(r["problem_id"])]
        ref = link1[(meta["problem_id"], int(meta["rollout_id"]))]
        a, b = r["root"]["messages"], ref["root"]["messages"]
        same_open += a[:2] == b[:2]
        same_turn += len(a) > 2 and len(b) > 2 and a[2] == b[2]
    n = max(len(frozen_records), 1)
    return {"opening_identical": same_open / n, "first_root_turn_identical": same_turn / n}


def contrast(a: Dict[str, Tuple[float, np.ndarray]], b: Dict[str, Tuple[float, np.ndarray]]):
    return {k: ci(a[k][0] - b[k][0], a[k][1] - b[k][1]) for k in a if k in b}


# ---- difficulty -> digest-conditioned success (drives pool.rule_report's predictions) -----------
TRANSITION_BINS = ((0.0, 0.0), (1e-9, 1 / 3), (1 / 3 + 1e-9, 2 / 3), (2 / 3 + 1e-9, 1 - 1e-9), (1.0, 1.0))


def transition_table(chain_records: Sequence[dict], digest_correct: Dict[Tuple[str, int], bool]):
    """From the UNTRAINED model's own chain: P(second window correct | unaided-difficulty bin, prior right/wrong).
    Returns (table, lookup) where lookup(p, cond) -> rate or None."""
    l0, l1 = defaultdict(dict), {}
    for r in chain_records:
        li = (r.get("chain") or {}).get("link_index")
        k = (str(r["problem_id"]), int(r["rollout_id"]))
        if li == 0:
            l0[k[0]][k[1]] = float(r["reward"])
        elif li == 1:
            l1[k] = float(r["reward"])
    acc = defaultdict(lambda: [0.0, 0])
    for pid, chains in l0.items():
        p = sum(chains.values()) / len(chains)
        b = next(i for i, (lo, hi) in enumerate(TRANSITION_BINS) if lo <= p <= hi)
        for rid in chains:
            c = digest_correct.get((pid, rid))
            if c is None or (pid, rid) not in l1:
                continue
            cell = acc[(b, "right" if c else "wrong")]
            cell[0] += l1[(pid, rid)]
            cell[1] += 1
    table = {f"{b}:{cond}": {"rate": s / n, "n": n} for (b, cond), (s, n) in acc.items() if n}

    def lookup(p: float, cond: str) -> Optional[float]:
        b = next(i for i, (lo, hi) in enumerate(TRANSITION_BINS) if lo <= p <= hi)
        cell = table.get(f"{b}:{cond}")
        return cell["rate"] if cell and cell["n"] >= 20 else None

    return table, lookup
