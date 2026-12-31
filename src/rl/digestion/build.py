"""Build the digestion training set and the frozen-digest eval set.

TRAINING ROWS. Each selected problem becomes THREE rows, all drawn from the `*_digest` specs:
  scratch  no sidecar entry -> turn 0 renders "(none provided)"  (the from-scratch share, Reasoning Cache's ~1/3)
  right    the served prior is a digest whose boxed answer is CORRECT
  wrong    the served prior is a digest whose boxed answer is WRONG
Every row carries `extra_info.problem_key` (resolve_problem_key's precedence-1 branch), so the sidecar
addresses exactly one row -- the source parquet has no extra_info at all, and without the key verl's
index defaults to 0 and every row collapses onto one sidecar key.

The CONTROL arm trains on the SAME parquet with NO sidecar: all three rows render "(none provided)", so
treatment - control isolates the digest's content with problems, rows, specs, mixture and steps fixed.

PROMPT BUDGET. The agent loop keeps the TAIL of an over-long prompt (delegation_agent_loop.py), which
would delete the system prompt while the digest survives -- and only in the treatment arm. So every
row must fit `max_prompt_length` under EVERY spec it can draw (the spec is sampled per (problem, step)),
measured on the exact [system, turn-0] text the loop renders. Rows are asserted, never trusted.

FROZEN-DIGEST EVAL. The baseline's own W=3 chain already produced, per (problem, chain), a first-window
digest and a second-window episode conditioned on it. Re-serving those digests as a single-window start
context lets ANY checkpoint be scored on the byte-identical second-window prompts (and, via generate_meta's
prompt-keyed request seeds, the same sampling seeds), so the before/after contrast varies only the reader.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

NO_PRIOR_WORK = "(none provided)"  # == runner.NO_PRIOR_WORK == meta_curriculum.NO_PRIOR_WORK (tested)
DIGEST_SPECS = ("rl_l1_3step_sv_digest", "rl_l2_3step_sv_digest", "rl_l2_3step_ss_digest")


def fill(template: str, **kwargs: str) -> str:
    """Literal placeholder substitution, identical to meta_curriculum.fill (tested)."""
    out = template
    for k, v in kwargs.items():
        out = out.replace("{" + k + "}", v)
    return out


def turn0_template(artifact: dict, spec: str) -> str:
    t = artifact["specs"][spec]["turns"][0]
    return t["template"] if isinstance(t, dict) else t


class PromptBudget:
    """Token length of the rendered [system, turn-0] prompt, max over the digest specs a row can draw."""

    def __init__(
        self,
        tokenizer,
        artifact: dict,
        specs: Sequence[str] = DIGEST_SPECS,
        max_prompt_len: int = 1024,
        margin: int = 16,
    ):
        self.tok = tokenizer
        self.system = artifact["system_prompt"]
        self.templates = {s: turn0_template(artifact, s) for s in specs}
        for s, t in self.templates.items():
            if "{previous_attempts}" not in t or "{problem}" not in t:
                raise ValueError(f"{s}: turn-0 template lacks the {{problem}}/{{previous_attempts}} slots")
        self.limit = max_prompt_len - margin
        self._memo: Dict[Tuple[str, str], int] = {}

    def render(self, spec: str, problem: str, prior: Optional[str]) -> str:
        user = fill(self.templates[spec], problem=problem, previous_attempts=prior or NO_PRIOR_WORK)
        return self.tok.apply_chat_template(
            [{"role": "system", "content": self.system}, {"role": "user", "content": user}],
            add_generation_prompt=True,
            tokenize=False,
        )

    def tokens(self, problem: str, prior: Optional[str]) -> int:
        key = (problem, prior or NO_PRIOR_WORK)
        if key not in self._memo:
            self._memo[key] = max(
                len(self.tok(self.render(s, problem, prior), add_special_tokens=False)["input_ids"])
                for s in self.templates
            )
        return self._memo[key]

    def fits(self, p: dict, prior: Optional[str]) -> bool:
        return self.tokens(p["problem"], prior) <= self.limit


def problem_of_prompt(prompt) -> str:
    """The problem text the agent loop extracts: the LAST user message of the verl `prompt` column."""
    msgs = list(prompt)
    for m in reversed(msgs):
        if m.get("role") == "user":
            return m.get("content", "") or ""
    return msgs[-1].get("content", "") or ""


def build_training_rows(
    probs: Dict[str, dict],
    selected: Sequence[str],
    choose: Callable[[dict], List[Tuple[str, dict]]],
    source_rows: Sequence[dict],
    *,
    key_prefix: str = "dgt",
    n_outcomes: int = 6,
) -> Tuple[List[dict], Dict[str, str], List[dict]]:
    """-> (parquet rows, sidecar {problem_key: digest text}, per-row provenance table).

    `source_rows[i]` is row i of the ORIGINAL verl parquet; each selected problem's prompt, data_source,
    ability and reward_model are copied verbatim from it, so the only thing that changes about a
    problem is the served prior."""
    rows, sidecar, table = [], {}, []
    for pid in selected:
        p = probs[pid]
        src = source_rows[int(p["source_row"])]
        prompt = [dict(m) for m in src["prompt"]]
        if problem_of_prompt(prompt) != p["problem"]:
            raise ValueError(f"{pid}: source_row {p['source_row']} is a different problem than the pool row")
        k = int(sum(e["reward"] for e in p["episodes"]))
        served: List[Tuple[str, Optional[dict]]] = [("scratch", None)] + list(choose(p))
        for cond, ep in served:
            key = f"{key_prefix}:{pid}:{cond}"
            rows.append(
                {
                    "prompt": prompt,
                    "data_source": src["data_source"],
                    "ability": src["ability"],
                    "reward_model": dict(src["reward_model"]),
                    "extra_info": {
                        "problem_key": key,
                        "pool_id": pid,
                        "condition": cond,
                        "source_row": int(p["source_row"]),
                        "k6": k,
                    },
                }
            )
            if ep is not None:
                sidecar[key] = ep["digest"]
            table.append(
                {
                    "problem_key": key,
                    "pool_id": pid,
                    "condition": cond,
                    "k": k,
                    "avg": k / n_outcomes,
                    "source_row": int(p["source_row"]),
                    "prior_seed": ep["seed"] if ep else None,
                    "prior_rollout": ep["rollout_id"] if ep else None,
                    "prior_answer": ep.get("digest_answer") if ep else None,
                    "prior_correct": ep.get("digest_correct") if ep else None,
                    "prior_episode_reward": ep["reward"] if ep else None,
                }
            )
    keys = [r["extra_info"]["problem_key"] for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("problem_key collision in the training rows")
    return rows, sidecar, table


def assert_rows_fit(rows: Sequence[dict], sidecar: Dict[str, str], budget: PromptBudget) -> Dict[str, int]:
    """Every row, rendered exactly as the agent loop will render it, fits the prompt budget under every
    spec. Returns the token stats; raises on the first violator."""
    lens = []
    for r in rows:
        key = r["extra_info"]["problem_key"]
        n = budget.tokens(problem_of_prompt(r["prompt"]), sidecar.get(key))
        if n > budget.limit:
            raise ValueError(f"{key}: rendered prompt is {n} tokens > budget {budget.limit}")
        lens.append(n)
    lens.sort()
    return {"rows": len(lens), "max": lens[-1], "p50": lens[len(lens) // 2], "limit": budget.limit}


# ---- frozen-digest eval --------------------------------------------------------------------------
def frozen_key(pid: str, rollout_id: int) -> str:
    """Same key chain.run_chain gives an episode after the first window, so the rendered prompt is the chain's own."""
    return f"{pid}#c{rollout_id}"


def build_frozen_eval(
    chain_records: Iterable[dict], eval_rows: Sequence[dict], n: int
) -> Tuple[List[dict], Dict[str, str], Dict[str, dict]]:
    """From a baseline W>=2 chain cell -> (expanded eval dataset, sidecar, index).

    One dataset row per (problem, chain) whose start context is that chain's first-window digest -- exactly
    the text its second-window episode opened on. Coverage is exact: every eval problem x every chain 0..n-1."""
    by_id = {str(r["id"]): r for r in eval_rows}
    link0, link1 = {}, {}
    for rec in chain_records:
        ch = rec.get("chain") or {}
        k = (str(rec["problem_id"]), int(rec["rollout_id"]))
        if ch.get("ablate_digest"):
            raise ValueError("frozen digests must come from a TREATMENT chain, not an ablated control")
        if ch.get("link_index") == 0:
            link0[k] = rec
        elif ch.get("link_index") == 1:
            link1[k] = rec
    expected = {(pid, r) for pid in by_id for r in range(n)}
    if set(link0) != expected or set(link1) != expected:
        raise ValueError(f"chain coverage not exact: link0 {len(link0)} link1 {len(link1)} expected {len(expected)}")
    rows, sidecar, index = [], {}, {}
    for pid, rid in sorted(expected):
        d0 = ((link0[(pid, rid)].get("digest") or {}).get("text")) or ""
        incoming = (link1[(pid, rid)].get("chain") or {}).get("incoming_digest") or ""
        if not d0.strip() or d0 != incoming:
            raise ValueError(f"{pid}#{rid}: link-1 did not open on its chain's link-0 digest")
        key = frozen_key(pid, rid)
        rows.append({**by_id[pid], "id": key})
        sidecar[key] = d0
        index[key] = {"problem_id": pid, "rollout_id": rid}
    return rows, sidecar, index


def read_panel(path: Path) -> list:
    """Rows of an eval panel; data_curation/fetch_data.py builds the curated ones."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run `python data_curation/fetch_data.py` from src/")
    return json.loads(path.read_text())


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False))
    tmp.replace(path)
