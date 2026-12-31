"""Trajectory-level executed-strategy judge: ONE Bedrock call per rollout, per-turn MULTILABEL output.

Answers whether the pooled AIME+HMMT eval problems, run through the L1/L2 3-step harnesses, elicit any
variety in executed solve strategy.

Label space: rl/judge/TRAJECTORY_RUBRIC.md (the validated 5-class space, plus descriptive verify
sub-tags). Categories are reported per turn, and a turn may carry several.

Why one call per rollout rather than per turn: the turns are causally linked -- turn 2 verifies what
turn 1 produced -- and turn-2 shares are uninterpretable without knowing whether turn 1's subagents
actually disagreed. Showing the judge the whole trajectory gives it that context directly.

Mechanics: forced tool call, temperature 0, a resume cache bound to the rubric hash, atomic flush.

Blinding rules, each from a MEASURED failure -- do not relax them:
  * Task texts are sorted. Unsorted views produced 14/42 strategy flips under order swap.
  * Turn-1 views carry NO prior results. Passing the root's second user message on a first turn leaks
    the '### SUBAGENT RESULTS' block: non-empty 100% of the time, containing a >=120-char prefix of a
    judged instruction 99.4%, and the gold answer 37.2%.
  * The serialized view is asserted free of canonical strategy ids and 'STRATEGY:' before any call.

Usage (AWS_REGION must match the region your Bedrock key was issued for):
  trajectory_judge.py --shards '<runs>/<teacher>/<harness>/<dataset>/shards/*.jsonl' --out judged.jsonl
  trajectory_judge.py --sample blinded.jsonl --out judged_A.jsonl     # validation sample
"""

from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# Bumped when the record shape or the identity/binding scheme changes, so a cache written under an
# older scheme is never silently reused on resume.
JUDGE_SCHEMA_VERSION = 1

SEARCH_LABELS = ["split_subproblems", "same_solve", "different_methods", "one_fresh_attempt"]
LABELS = SEARCH_LABELS + ["verify"]
MULTI_ONLY = {"split_subproblems", "same_solve", "different_methods"}  # require >=2 instructions
SUBTAGS = ["answer", "steps", "disagree", "counter"]

HERE = Path(__file__).resolve().parent
RUBRIC_PATH = HERE / "TRAJECTORY_RUBRIC.md"

# Blindness gate: any canonical strategy id, or a declaration line, must never reach the judge.
CANON = re.compile(r"\b(?:search|verify)_[a-z]+(?:_[a-z]+)*\b|\bdecompose_[a-z_]+\b")
STRAT_LINE = re.compile(r"^\s*STRATEGY:", re.M)

TOOL_SPEC = {
    "toolSpec": {
        "name": "label_trajectory",
        "description": "Record the executed-strategy labels for every step of this trajectory.",
        "inputSchema": {
            "json": {
                "type": "object",
                "required": ["turns"],
                "properties": {
                    "turns": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["turn", "labels", "confidence"],
                            "properties": {
                                "turn": {"type": "integer"},
                                "labels": {
                                    "type": "array",
                                    "minItems": 1,
                                    "items": {"type": "string", "enum": LABELS},
                                },
                                "verify_subtags": {
                                    "type": "array",
                                    "items": {"type": "string", "enum": SUBTAGS},
                                },
                                "confidence": {"type": "string", "enum": ["HIGH", "LOW"]},
                            },
                        },
                    },
                },
            }
        },
    }
}


def system_prompt() -> str:
    """The rubric file IS the prompt -- one definition of the labels, not a drifting paraphrase."""
    return RUBRIC_PATH.read_text() + (
        "\n\nCall label_trajectory exactly once, with one entry per STEP shown, in order.\n"
    )


def _rubric_hash(system: str) -> str:
    payload = json.dumps({"system": system, "tool": TOOL_SPEC, "labels": LABELS, "subtags": SUBTAGS}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def binding_of(model_id: str, temperature: float, system: str) -> dict:
    return {
        "judge_model": model_id,
        "temperature": float(temperature),
        "rubric_hash": _rubric_hash(system),
        "schema_version": JUDGE_SCHEMA_VERSION,
    }


# ----------------------------------------------------------------- boxed answers (brace-balanced)
_BOX_START = re.compile(r"\\boxed\{")


def last_boxed(text: str) -> str | None:
    """Content of the last \\boxed{...} with BALANCED braces.

    A naive regex cannot match a nested brace, so it misses every \\boxed{\\frac{1}{2}} and
    \\boxed{2\\sqrt{13}} -- costing ~10 points on HMMT (LaTeX golds) vs ~0 on AIME (bare integers)
    and making any cross-benchmark metric incomparable.
    """
    out = None
    for m in _BOX_START.finditer(text or ""):
        i, depth = m.end(), 1
        while i < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        if not depth:
            out = text[m.end() : i - 1].strip()
    return out


# ----------------------------------------------------------------------------------- view building
def report_of(sub: dict) -> str:
    """The text a subagent actually returned to the root.

    NOT `sub['returned']` -- that field is a BOOL in these records (measured: it is a bool in
    1108/1108 sampled subagents, so `(sub.get('returned') or '')` silently yields ''). The report is
    the last assistant message of the subagent's own conversation, which is non-empty in 1108/1108.
    Reading the wrong field blinds the judge to whether a later step had anything to verify -- the
    single most load-bearing distinction in the rubric.
    """
    msgs = sub.get("messages") or []
    for m in reversed(msgs):
        if isinstance(m, dict) and m.get("role") == "assistant":
            return m.get("content") or ""
    return ""


def turns_of(rec: dict) -> list[dict]:
    """-> [{turn, tasks (sorted), reports, order}] for each delegating turn, ascending.

    Tasks live in `subagents[]` grouped by `spawn_turn` -- NOT under any `turns[]` key. Reading a
    `turns[]` field yields nothing and silently reports 0% duplication.
    """
    by_turn: dict[int, list[dict]] = collections.defaultdict(list)
    for s in rec.get("subagents") or []:
        t = s.get("spawn_turn")
        if isinstance(t, int) and t >= 1:
            by_turn[t].append(s)
    out = []
    for t in sorted(by_turn):
        subs = by_turn[t]
        order = sorted(range(len(subs)), key=lambda i: subs[i].get("task", ""))
        out.append(
            {
                "turn": t,
                "tasks": [subs[i].get("task", "") for i in order],
                "reports": [report_of(subs[i]) for i in order],
                "order": order,
            }
        )
    return out


def build_view(rec: dict, turns: list[dict], max_problem=1500, max_task=900, max_report=700) -> str:
    """Blind trajectory view. Prior results appear only for turns AFTER the first."""
    lines = [f"PROBLEM:\n{(rec.get('problem') or '')[:max_problem]}"]
    for k, tinfo in enumerate(turns):
        lines.append(f"\n{'=' * 60}\nSTEP {tinfo['turn']}")
        if k > 0:
            prev = turns[k - 1]
            lines.append("\nPRIOR RESULTS (what came back from the previous step):")
            for i, rep in enumerate(prev["reports"], start=1):
                box = last_boxed(rep)
                shown = (rep or "")[:max_report].replace("\n", " ")
                lines.append(f"  RESULT {i}: answer={box if box else 'none'} | {shown}")
        else:
            # By construction a first delegating turn has no prior results. Emitting anything here
            # leaks the outcome of the very instructions being classified.
            lines.append("\nPRIOR RESULTS: none (this is the first step)")
        lines.append(
            "\nINSTRUCTIONS SENT (simultaneously; listed in arbitrary order; each assistant sees only its own):"
        )
        for i, task in enumerate(tinfo["tasks"], start=1):
            lines.append(f"  INSTRUCTION {i}: {(task or '')[:max_task]}")
    return "\n".join(lines)


def assert_blind(view: str, where: str) -> None:
    hit = CANON.search(view)
    if hit:
        raise SystemExit(f"BLINDNESS FAILURE ({where}): canonical id {hit.group(0)!r} in judge view")
    if STRAT_LINE.search(view):
        raise SystemExit(f"BLINDNESS FAILURE ({where}): 'STRATEGY:' line in judge view")


# ------------------------------------------------------------------------- structural normalization
def normalize(labels_by_turn: list[dict], turns: list[dict]) -> tuple[list[dict], collections.Counter]:
    """Enforce the rubric's arity rules IN CODE, not by arguing with the model.

    In an earlier per-turn validation both judge models violated the >=2-task rule in ~5-8% of turns
    and human raters never did, so the rule is enforced here rather than prompted for.
    """
    fixes = collections.Counter()
    n_by_turn = {t["turn"]: len(t["tasks"]) for t in turns}
    out = []
    for entry in labels_by_turn:
        turn = entry.get("turn")
        n = n_by_turn.get(turn)
        labels = [l for l in dict.fromkeys(entry.get("labels") or []) if l in LABELS]
        if n == 1:
            keep = [l for l in labels if l in ("one_fresh_attempt", "verify")]
            if keep != labels:
                fixes["single_task_demoted"] += 1
                # A lone instruction that is not a check is one fresh attempt, by definition.
                keep = keep or ["one_fresh_attempt"]
            labels = keep
        elif n and n >= 2:
            keep = [l for l in labels if l != "one_fresh_attempt"]
            if keep != labels:
                fixes["multi_task_dropped_one_fresh"] += 1
            labels = keep or ["same_solve"]
        # `same_solve` + `different_methods` together is legal and kept, per the rubric's mixed-turn
        # rule: a turn where some instructions name a technique and some don't executes both. Forcing
        # a pick is a coin flip: judge and human prevalences matched (0.36/0.36, 0.19/0.19) but
        # per-label kappa was 0.157/0.291, i.e. the raters agreed on how often methods differed, not
        # on which turns.
        if not labels:
            labels = ["one_fresh_attempt"] if n == 1 else ["same_solve"]
            fixes["empty_backfilled"] += 1
        subtags = [s for s in dict.fromkeys(entry.get("verify_subtags") or []) if s in SUBTAGS]
        if "verify" not in labels and subtags:
            subtags = []
            fixes["subtags_without_verify"] += 1
        out.append(
            {
                "turn": turn,
                "labels": sorted(labels),
                "verify_subtags": sorted(subtags),
                "confidence": entry.get("confidence", "LOW"),
                "n_instructions": n,
            }
        )
    return out, fixes


# ------------------------------------------------------------------------------------------- caller
def make_call(client, model_id, max_tokens, temperature, system):
    # Sonnet 5 rejects the temperature parameter (deprecated); omit it there.
    cfg = {"maxTokens": max_tokens}
    if "sonnet-5" not in model_id:
        cfg["temperature"] = temperature

    def call(view, n_turns):
        resp = client.converse(
            modelId=model_id,
            system=[{"text": system}],
            messages=[{"role": "user", "content": [{"text": view}]}],
            inferenceConfig=cfg,
            toolConfig={"tools": [TOOL_SPEC], "toolChoice": {"tool": {"name": "label_trajectory"}}},
        )
        for part in resp["output"]["message"]["content"]:
            if "toolUse" in part:
                j = part["toolUse"]["input"]
                if len(j.get("turns", [])) != n_turns:
                    return None  # caller retries once on turn-count mismatch
                return j
        return None

    return call


def load_items(args):
    """-> [{key fields..., view, n_turns, turns}] ; from raw shards or a pre-built blinded sample."""
    items = []
    if args.sample:
        for line in open(args.sample):
            if not line.strip():
                continue
            it = json.loads(line)
            items.append(
                {
                    "teacher": it.get("teacher", ""),
                    "harness": it.get("harness", ""),
                    "dataset": it.get("dataset", ""),
                    "problem_id": str(it.get("problem_id")),
                    "rollout_id": it.get("rollout_id"),
                    "view": it["view"],
                    "n_turns": it["n_turns"],
                    "turns": it["turns"],
                    "reward": it.get("reward"),
                }
            )
        return items

    for path in sorted(glob.glob(args.shards, recursive=True)):
        p = path.split("/")
        teacher, harness, dataset = p[-5], p[-4], p[-3]
        for line in open(path):
            if not line.strip():
                continue
            rec = json.loads(line)
            turns = turns_of(rec)
            if not turns:
                continue
            view = build_view(rec, turns)
            items.append(
                {
                    "teacher": teacher,
                    "harness": harness,
                    "dataset": dataset,
                    "problem_id": str(rec.get("problem_id")),
                    "rollout_id": rec.get("rollout_id"),
                    "reward": rec.get("reward"),
                    "view": view,
                    "n_turns": len(turns),
                    "turns": [{"turn": t["turn"], "tasks": t["tasks"], "order": t["order"]} for t in turns],
                }
            )
    return items


def main():
    ap = argparse.ArgumentParser()
    # Exactly one of the two, since `load_items` reads either shards or a pre-built sample, never both.
    # The glob must end in FIVE components -- `<teacher>/<harness>/<dataset>/shards/<file>.jsonl` -- because
    # load_items reads those three names off the path (`p[-5]`, `p[-4]`, `p[-3]`). A shallower glob either
    # raises IndexError or, worse, silently labels the run with whatever three directories happen to sit there.
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--shards", help="glob ending '<teacher>/<harness>/<dataset>/shards/*.jsonl'")
    src.add_argument("--sample", type=Path, help="pre-built blinded sample (validation runs)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model_id", default="us.anthropic.claude-sonnet-5")
    ap.add_argument("--max_tokens", type=int, default=1500)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--checkpoint_every", type=int, default=50)
    ap.add_argument("--region", default=os.environ.get("AWS_REGION", "us-east-2"))
    ap.add_argument("--dry_run", action="store_true", help="build and blindness-check views, make no calls")
    args = ap.parse_args()

    system = system_prompt()
    items = load_items(args)
    if args.limit:
        items = items[: args.limit]
    if not items:
        raise SystemExit("no items")

    for it in items:
        assert_blind(it["view"], f"{it['teacher']}/{it['harness']}/{it['problem_id']}")
    print(f"{len(items)} rollouts, views blindness-checked (0 canonical ids, 0 STRATEGY: lines)")
    print(f"turn counts: {dict(collections.Counter(it['n_turns'] for it in items))}")

    # Guard against the report-field bug class: `returned` is a BOOL in these records, so a view built
    # from it shows blank prior results everywhere and the judge cannot tell verify from search on any
    # step after the first. Fail loudly instead of quietly labeling a degraded view.
    multi = [it for it in items if it["n_turns"] > 1]
    if multi:
        blank = sum(
            1 for it in multi if "PRIOR RESULTS (what came back" not in it["view"] or "answer=none |  " in it["view"]
        )
        with_prior = sum(1 for it in multi if "PRIOR RESULTS (what came back" in it["view"])
        print(
            f"prior-results channel: {with_prior}/{len(multi)} multi-step views carry prior results; {blank} look empty"
        )
        if with_prior == 0:
            raise SystemExit(
                "PRIOR RESULTS MISSING from every multi-step view -- the judge would be blind to "
                "whether a later step had anything to verify. Check report_of()."
            )

    if args.dry_run:
        print("\n--- example view ---")
        print(items[0]["view"][:2600])
        return

    import boto3
    from botocore.config import Config

    if not os.environ.get("AWS_BEARER_TOKEN_BEDROCK"):
        raise SystemExit("AWS_BEARER_TOKEN_BEDROCK not set")

    binding = binding_of(args.model_id, args.temperature, system)

    def key(it):
        return (it["teacher"], it["harness"], it["dataset"], it["problem_id"], it["rollout_id"])

    def view_hash(it):
        return hashlib.sha256(it["view"].encode()).hexdigest()[:16]

    done = {}
    if args.out.exists():
        by_id = {key(it): it for it in items}
        for line in open(args.out):
            r = json.loads(line)
            if not r.get("judge"):
                continue
            k = (r["teacher"], r["harness"], r["dataset"], r["problem_id"], r["rollout_id"])
            it = by_id.get(k)
            if it is None:
                continue
            if all(r.get(f) == v for f, v in binding.items()) and r.get("source_view_hash") == view_hash(it):
                done[k] = r["judge"]
    print(f"{len(done)} reusable verdicts (binding + view match) -> {args.out}")

    cfg = Config(
        region_name=args.region, retries={"max_attempts": 10, "mode": "adaptive"}, read_timeout=300, connect_timeout=30
    )
    client = boto3.client("bedrock-runtime", config=cfg)
    call = make_call(client, args.model_id, args.max_tokens, args.temperature, system)

    lock = threading.Lock()
    n_done = 0
    all_fixes = collections.Counter()

    def judge_one(it):
        k = key(it)
        if k in done:
            it["judge"] = done[k]
        else:
            try:
                j = call(it["view"], it["n_turns"]) or call(it["view"], it["n_turns"])
                it["judge"] = j
            except Exception as e:  # noqa: BLE001
                print(f"judge error {k}: {type(e).__name__} {str(e)[:120]}")
                it["judge"] = None
        if it["judge"]:
            norm, fixes = normalize(it["judge"].get("turns", []), it["turns"])
            it["labels_by_turn"] = norm
            with lock:
                all_fixes.update(fixes)
            it.update(binding)
            it["source_view_hash"] = view_hash(it)
        return it

    def flush(rs):
        tmp = args.out.with_suffix(".tmp")
        with open(tmp, "w") as f:
            for r in rs:
                if r is None:
                    continue
                row = {k: v for k, v in r.items() if k != "view"}  # views are large; hash is kept
                f.write(json.dumps(row) + "\n")
        os.replace(tmp, args.out)

    results = [None] * len(items)
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs = {pool.submit(judge_one, it): i for i, it in enumerate(items)}
        for fut in as_completed(futs):
            results[futs[fut]] = fut.result()
            with lock:
                n_done += 1
                if n_done % args.checkpoint_every == 0:
                    flush(results)
                    print(f"  {n_done}/{len(items)} judged")
    flush(results)
    ok = sum(1 for r in results if r and r.get("judge"))
    print(f"done: {ok}/{len(items)} judged -> {args.out}")
    if all_fixes:
        print(f"structural normalizations applied: {dict(all_fixes)}")


if __name__ == "__main__":
    main()
