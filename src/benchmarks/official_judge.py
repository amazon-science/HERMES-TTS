"""The two published LLM-judge protocols for IMO-AnswerBench and FrontierScience-Olympiad.

Both benchmarks ship a grading protocol in their own paper, so the grader is theirs rather than
math-verify, which is not authoritative on their free-form golds. Two deliberate substitutions,
recorded on every output file: the judge model is Claude Sonnet 5 on Bedrock (the papers used
Gemini 2.5 Pro and GPT-5), and k=16 samples per problem everywhere so the whole table shares one
estimator. Verdict decoding is kept as published -- free-form reasoning then a parsed verdict
token, NOT a forced tool call.

An unreadable judge reply is a measurement failure, not a wrong answer: it is retried, then
recorded as ``unresolved``, excluded from the metrics, and counted in the report.

Auth: ``AWS_BEARER_TOKEN_BEDROCK`` + ``AWS_REGION`` (short-term Bedrock keys are presigned for
us-east-2 only).

Usage:
    python official_judge.py --protocol imo_answerbench --input <cell>.jsonl --metrics_output <m>.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

INFER = os.environ.get(
    "INFER_DIR",
    str(Path(__file__).resolve().parents[1] / "harness"),
)
sys.path.insert(0, INFER)
from evaluation import answering_turn_texts, compute_metrics, extract_boxed  # noqa: E402

# Protocol 1: IMO-AnswerBench "AnswerAutoGrader", reproduced from arXiv 2511.01846 App. A.5 as
# printed -- including its missing section 2 and its "exmaple" typo. Do not edit.
IMO_ANSWERBENCH_PROMPT = """# System Role: Deterministic Mathematical Autograder
You are a precise, automated grading system. Your sole function is to determine if the final answer provided in the Model Solution is mathematically equivalent to the Golden Answer. You must NOT grade the reasoning or steps, only the final result.
# 1. Grading Guidelines (Equivalence Rules)
Equivalence is mandatory for a correct grade. You must rigorously verify if the answers represent the exact same mathematical value or expression, even if the format differs.
* **Algebraic Equivalence:** e.g., `n(n+1)/2` is equivalent to `n^2/2 + n/2`. You must verify the algebra.
* **Numerical Equivalence:** e.g., `1/2` is equivalent to `0.5`; `sqrt(2)/2` is equivalent to `1/sqrt(2)`.
* **Set/List Equivalence:** Unless specified as an ordered tuple/vector, the order of elements does not matter (e.g., {1, 2} is equivalent to {2, 1}).
* **Partial Credit:** No partial credit is allowed. If the answer is incomplete or partially incorrect, it is incorrect.
* **No Answers:** If no clear, unambiguous final answer can be extracted, the solution must be graded as incorrect.
# 3. Output Protocol (Strict Compliance Required)
You must execute the task using a two-part structure. Failure to follow this structure will result in task failure.
**Part 1: Analysis (Chain-of-Thought)**
You MUST perform your analysis within <thinking></thinking> tags. Make your thinking concise. This section details your reasoning process and must follow these steps sequentially:
1. **Golden Answer:** State the Golden Answer.
2. **Extracted Model Answer:** State the extracted answer based on the Extraction Protocol. If none found, state "No clear final answer found."
3. **Equivalence Analysis:** Compare the two answers using the Grading Guidelines. Detail the steps taken to verify mathematical equivalence (e.g., simplification, algebraic manipulation). You must actively try to prove they are the same before concluding they are different.
4. **Conclusion:** State the final determination ("Correct" or "Incorrect").
**Part 2: Final Grade**
Immediately following the closing </thinking> tag, output **ONLY** the final grade.
* If Correct: \\boxed{Correct}
* If Incorrect: \\boxed{Incorrect}
**CRITICAL CONSTRAINT: Do not add any text, explanations, or formatting outside the <thinking> tags or the final \\boxed{} output.**
Output exmaple:
<thinking>
1. **Golden Answer:** (-inf,-4) U (-4,inf)
2. **Extracted Model Answer:** the empty set
3. **Equivalence Analysis:** The Golden Answer is a non-empty set of real numbers. The Model Answer is the empty set. These two sets are not equivalent. The empty set contains no elements, while the Golden Answer contains an infinite number of elements.
4. **Conclusion:** Incorrect
</thinking>
\\boxed{Incorrect}
# 4. Input Data
Here is the problem, model solution, and golden answer to grade:
Problem: {Problem_Statement}
Model Solution: {Model_Solution}
Golden Answer: {Golden_Answer}"""

# Protocol 2: FrontierScience-Olympiad judge prompt, arXiv 2601.21165 App. B; two PDF/MathML
# artifacts corrected. Do not edit.
FRONTIERSCIENCE_PROMPT = """You are grading an attempted answer to a science olympiad problem. You will be given the problem, attempted answer, and reference answer. Evaluate the solution against the provided reference solution, ensuring it is complete and matches the reference solution. Pay close attention to detail and grade it strictly, but fairly.
The reference answer is either a single number or expression in latex formatting, a chemical formula, a compound name, or a phrase referring to a specific name, entity, or method.
Mark the attempted answer as correct if it fully matches the reference answer or is otherwise equivalent (e.g., an equivalent algebraic expression, a numerical number within 1 decimal place rounding of the reference answer (e.g., 6.69 ~= 6.7), an equivalent name for a compound/formula, equivalent when accounting for units, etc.).
Mark it as incorrect if it is not equivalent to the reference answer.
***
The problem:
{problem}
***
The reference answer:
{reference_answer}
***
The attempted answer:
{answer}
***
First, think step-by-step about whether the attempted answer matches the reference answer.
If the attempted answer is correct, write "VERDICT: CORRECT" in the last line of your response, with no other text or formatting. If it is incorrect, write "VERDICT: INCORRECT"."""

PROTOCOLS = {
    "imo_answerbench": {
        "citation": "arXiv 2511.01846 App. A.5 (AnswerAutoGrader)",
        "official_judge": "Gemini 2.5 Pro",
        "official_metric": "accuracy averaged over 8 runs",
    },
    "frontierscience": {
        "citation": "arXiv 2601.21165 App. B (FrontierScience-Olympiad Judge Model Prompt)",
        "official_judge": "GPT-5 at high reasoning effort",
        "official_metric": "accuracy averaged over 20 independent trials",
    },
}

# \boxed{Correct} is the published form, but Claude routinely wraps the content in \text{},
# \mathrm{} or $...$, and drops a trailing period. Refusing those spellings would throw away real
# verdicts as "unresolved", which is just as wrong as scoring them INCORRECT.
_BOXED_VERDICT_RE = re.compile(
    r"\\boxed\s*\{\s*(?:\$)?\s*(?:\\(?:text|mathrm|textbf|mathbf)\s*\{\s*)?"
    r"(correct|incorrect)"
    r"\s*\}?\s*(?:\$)?\s*\.?\s*\}",
    re.IGNORECASE,
)
# A grade stated after </thinking> without the box, e.g. a bare "Correct" line or "**Incorrect**".
_BARE_VERDICT_RE = re.compile(r"^\s*\**\s*(correct|incorrect)\s*\**\s*\.?\s*$", re.IGNORECASE | re.MULTILINE)
_LINE_VERDICT_RE = re.compile(r"^\s*\**\s*VERDICT\s*:\s*\**\s*(CORRECT|INCORRECT)\b", re.IGNORECASE)
# Step 4 of the published Part-1 structure. Only trusted when </thinking> proves the reply is whole.
_CONCLUSION_RE = re.compile(r"Conclusion:\**\s*\**\s*(Correct|Incorrect)", re.IGNORECASE)
# Protocol drift worth counting separately from placement: the published strings are upper-case.
_STRICT_CASE_RE = re.compile(r"VERDICT: (CORRECT|INCORRECT)")


def render_prompt(protocol: str, problem: str, gold: str, candidate: str) -> str:
    """Fill the published template. Placeholders are substituted, never reformatted."""
    if protocol == "imo_answerbench":
        # str.replace, not str.format: the template contains literal braces (\boxed{Correct},
        # {1, 2}) that format() would try to interpret.
        return (
            IMO_ANSWERBENCH_PROMPT.replace("{Problem_Statement}", problem or "")
            .replace("{Model_Solution}", (candidate or "").strip())
            .replace("{Golden_Answer}", str(gold))
        )
    return (
        FRONTIERSCIENCE_PROMPT.replace("{problem}", problem or "")
        .replace("{reference_answer}", str(gold))
        .replace("{answer}", (candidate or "").strip())
    )


def parse_verdict(protocol: str, text: str) -> dict:
    """Decode the judge's reply exactly as its protocol specifies.

    Returns ``{"verdict": "CORRECT"|"INCORRECT"|None, "strict": bool, "raw_tail": str}``.
    ``verdict=None`` means the reply was unreadable -- the caller must NOT treat that as
    INCORRECT. ``strict`` records whether the verdict sat where the protocol says it should
    (after </thinking> for IMO-AnswerBench, the last line for FrontierScience); a non-strict hit
    still counts, but the rate is reported so protocol drift stays visible.
    """
    body = text or ""
    lines = [ln for ln in body.splitlines() if ln.strip()]
    tail = "\n".join(lines[-3:])[-400:]

    if protocol == "imo_answerbench":
        # Parse ONLY the segment the protocol designates for the grade. The prompt itself contains
        # a worked example ending in \boxed{Incorrect}, and judges sometimes add an aside after the
        # grade, so scanning the whole body and taking the last match can read either of those as
        # the verdict. Once </thinking> is present, the grade is the FIRST verdict after it.
        if "</thinking>" in body:
            before_close, after = body.rsplit("</thinking>", 1)
            hit = _BOXED_VERDICT_RE.search(after)
            if hit:
                return {"verdict": hit.group(1).upper(), "strict": True, "raw_tail": tail}
            bare = _BARE_VERDICT_RE.search(after)
            if bare:
                # A grade stated after </thinking> without the box: right place, wrong format.
                return {"verdict": bare.group(1).upper(), "strict": False, "raw_tail": tail}
            # No grade after the tag. </thinking> shows the reply was not cut short, so the protocol's
            # step 4 ("Conclusion: Correct/Incorrect") is a safe fallback. A \boxed{} inside the
            # reasoning is not: the prompt's worked example ends in \boxed{Incorrect}, and judges also
            # hypothesise ("the grade would be \boxed{Correct}").
            conclusion = _CONCLUSION_RE.findall(before_close)
            if conclusion:
                return {"verdict": conclusion[-1].upper(), "strict": False, "raw_tail": tail}
            return {"verdict": None, "strict": False, "raw_tail": tail}

        # No </thinking>: either the judge skipped the structure or the reply was cut short. A
        # boxed grade still counts (wrong place), but a mid-reasoning "Conclusion:" line is never
        # promoted to a verdict, so a truncated reply cannot become a grade. The caller already
        # drops truncated replies via stop_reason; the parser refuses independently.
        matches = _BOXED_VERDICT_RE.findall(body)
        if matches:
            return {"verdict": matches[-1].upper(), "strict": False, "raw_tail": tail}
        return {"verdict": None, "strict": False, "raw_tail": tail}

    # FrontierScience: the verdict must be the last line.
    if lines:
        last = _LINE_VERDICT_RE.match(lines[-1])
        if last:
            return {"verdict": last.group(1).upper(), "strict": True, "raw_tail": tail}
    for line in reversed(lines):
        hit = _LINE_VERDICT_RE.match(line)
        if hit:
            return {"verdict": hit.group(1).upper(), "strict": False, "raw_tail": tail}
    loose = re.findall(r"VERDICT\s*:\s*\**\s*(CORRECT|INCORRECT)", body, re.IGNORECASE)
    if loose:
        return {"verdict": loose[-1].upper(), "strict": False, "raw_tail": tail}
    return {"verdict": None, "strict": False, "raw_tail": tail}


def make_call(model_id: str, max_tokens: int, cfg: dict, region: str):
    import boto3
    from botocore.config import Config

    # region_name is passed explicitly rather than left to botocore's environment resolution, so the
    # region is the printed --region value. Short-term Bedrock keys are presigned for us-east-2 only, and
    # a wrong region otherwise shows up as a confusing auth failure.
    client = boto3.client("bedrock-runtime", region_name=region, config=Config(**cfg))

    def call(prompt_text: str, max_tokens_override: int | None = None) -> tuple[str, str]:
        """Return ``(text, stop_reason)``.

        ``stop_reason`` is load-bearing, not telemetry. Both protocols ask the judge to reason
        first and state the grade last, so a ``max_tokens`` cut removes exactly the grade and
        leaves plausible-looking reasoning behind. Without this the caller would parse a truncated
        reply and could promote a mid-reasoning conclusion into a real verdict.

        No temperature: Sonnet 5 removed the sampling parameters and rejects them. Extended
        thinking is disabled because both prompts ask for the reasoning IN the response text
        (inside <thinking> tags, or "think step-by-step" before the verdict line); leaving it on
        would move the reasoning into a block the protocols never described.
        """
        resp = client.converse(
            modelId=model_id,
            messages=[{"role": "user", "content": [{"text": prompt_text}]}],
            inferenceConfig={"maxTokens": max_tokens_override or max_tokens},
            additionalModelRequestFields={"thinking": {"type": "disabled"}},
        )
        parts = [b.get("text", "") for b in resp.get("output", {}).get("message", {}).get("content", []) if "text" in b]
        return "\n".join(parts), str(resp.get("stopReason") or "")

    return call


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl_atomic(path: Path, records: list[dict]) -> None:
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec) + "\n")
    os.replace(tmp, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Official-protocol LLM judge (Bedrock).")
    parser.add_argument("--protocol", choices=sorted(PROTOCOLS), required=True)
    parser.add_argument("--input", type=Path, required=True, help="finalized unified JSONL")
    parser.add_argument("--output", type=Path, default=None, help="default: grade IN PLACE")
    parser.add_argument("--metrics_output", type=Path, default=None)
    parser.add_argument("--model_id", type=str, default="us.anthropic.claude-sonnet-5")
    parser.add_argument(
        "--region",
        type=str,
        default=os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "us-east-2",
        help="Bedrock region. Defaults to us-east-2 because the short-term bedrock keys are presigned for it only.",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=3072,
        help="both protocols ask for reasoning before the verdict, so this must be "
        "generous enough that the verdict is not cut off",
    )
    parser.add_argument(
        "--turns",
        choices=["final", "all"],
        default="final",
        help="'final' grades only the last answering turn, which is what avg@k and "
        "pass@k are defined on; 'all' also grades the harness's mid-trajectory "
        "answer for diagnostics, at roughly double the cost",
    )
    parser.add_argument("--concurrency", type=int, default=24)
    parser.add_argument("--max_retries", type=int, default=8)
    parser.add_argument(
        "--parse_retries", type=int, default=2, help="re-asks when the judge's reply has no readable verdict"
    )
    parser.add_argument("--checkpoint_every", type=int, default=200)
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = read_jsonl(args.input)
    out_path = args.output or args.input
    field = f"judge_official_{args.protocol}"

    def targets(rec: dict) -> list[str]:
        texts = answering_turn_texts(rec)
        if not texts:
            return []
        return texts[-1:] if args.turns == "final" else list(texts)

    if args.dry_run:
        rec = records[0]
        texts = targets(rec)
        print(render_prompt(args.protocol, rec.get("problem", ""), rec.get("answer"), texts[0] if texts else ""))
        print("=" * 80)
        print(f"protocol={args.protocol} ({PROTOCOLS[args.protocol]['citation']})")
        print(f"judge={args.model_id}  official judge was {PROTOCOLS[args.protocol]['official_judge']}")
        print(f"records={len(records)} graded_turns_per_record={len(texts)} turns_mode={args.turns}")
        return

    # Accept either auth path -- the bearer token, or boto3's default credential chain, which
    # make_call() builds its client through anyway. Fail only when NEITHER resolves, and say which
    # was tried, so an expired token is never mistaken for a broken judge.
    if os.environ.get("AWS_BEARER_TOKEN_BEDROCK"):
        auth = "bearer token"
    else:
        import boto3

        creds = boto3.Session().get_credentials()
        if creds is None:
            sys.exit(
                "no Bedrock auth: AWS_BEARER_TOKEN_BEDROCK is unset and no IAM credentials "
                "resolved. Either export a fresh AWS_BEARER_TOKEN_BEDROCK, or "
                "set AWS_PROFILE to a profile that can assume the role from instance metadata."
            )
        auth = "IAM role via default credential chain"
    print(f"bedrock region: {args.region}  judge: {args.model_id}  auth: {auth}", flush=True)

    # Resume retries the holes, not only fresh records: an unreadable verdict also sets `field`, and
    # holes correlate with long, hard candidates, so skipping them would turn avg@16 into avg@k<16 for
    # those problems and bias pass@16 down.
    todo = [i for i, r in enumerate(records) if r.get(field) is None or r[field].get("unresolved")]
    fresh = sum(1 for r in records if r.get(field) is None)
    print(
        f"{len(records)} records; {len(records) - len(todo)} already resolved; {len(todo)} to judge "
        f"({fresh} never attempted, {len(todo) - fresh} retrying earlier holes); turns={args.turns}",
        flush=True,
    )

    call = make_call(
        args.model_id, args.max_tokens, {"retries": {"mode": "adaptive", "max_attempts": args.max_retries}}, args.region
    )
    lock = threading.Lock()
    state = {"done": 0, "api_err": 0, "unresolved": 0, "nonstrict": 0, "truncated": 0, "no_answer_rule": 0}

    def judge_one(index: int) -> None:
        rec = records[index]
        gold = str(rec["answer"])
        problem = rec.get("problem", "")
        verdicts = []
        try:
            for text in targets(rec):
                prompt = render_prompt(args.protocol, problem, gold, text)
                parsed = {"verdict": None, "strict": False, "raw_tail": "", "truncated": False}
                cap = args.max_tokens
                for attempt in range(args.parse_retries + 1):
                    reply, stop_reason = call(prompt, cap)
                    truncated = stop_reason == "max_tokens"
                    if truncated:
                        # The grade is the LAST thing both protocols ask for, so a cut reply is
                        # missing exactly the verdict. Never parse it; retry with more room.
                        parsed = {"verdict": None, "strict": False, "raw_tail": (reply or "")[-400:], "truncated": True}
                        cap = min(cap * 2, 8192)
                        continue
                    parsed = parse_verdict(args.protocol, reply)
                    parsed["truncated"] = False
                    if parsed["verdict"] is not None:
                        break
                verdicts.append(parsed)
        except Exception as exc:  # noqa: BLE001 - an API failure must not be scored as wrong
            with lock:
                state["api_err"] += 1
            print(
                f"  [api error] problem {rec.get('problem_id')} rollout {rec.get('rollout_id')}: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )
            return

        # Only the FINAL turn decides whether this record is usable: avg@k and pass@k are defined on
        # it alone. Discarding a record because an earlier diagnostic turn was unreadable would
        # throw away a perfectly good final answer.
        final_unresolved = bool(verdicts) and verdicts[-1]["verdict"] is None

        # THE PROTOCOL'S OWN NO-ANSWER RULE: both published protocols grade an attempt with no
        # extractable final answer as incorrect. Fires only when the judge could not reply AND the
        # attempt has no extractable answer; recorded on the record and counted separately in metrics.
        applied_no_answer_rule = False
        if final_unresolved:
            final_text = (targets(rec) or [""])[-1]
            if extract_boxed(final_text) is None:
                verdicts[-1] = dict(verdicts[-1], verdict="INCORRECT", strict=False, protocol_no_answer_rule=True)
                final_unresolved = False
                applied_no_answer_rule = True
                with lock:
                    state["no_answer_rule"] += 1
        nonstrict = [v for v in verdicts if v["verdict"] is not None and not v["strict"]]
        truncs = [v for v in verdicts if v.get("truncated")]
        with lock:
            state["unresolved"] += int(final_unresolved)
            state["nonstrict"] += len(nonstrict)
            state["truncated"] += len(truncs)

        rec[field] = {
            "protocol": args.protocol,
            "judge_model": args.model_id,
            "turns_mode": args.turns,
            "turns": verdicts,
            "unresolved": final_unresolved,
            "protocol_no_answer_rule": applied_no_answer_rule,
        }
        if not final_unresolved:
            # Overwrite the reward fields so the repo's own compute_metrics gives avg@k / pass@k on
            # the official verdicts. reward is the LAST graded turn, matching evaluation.py.
            # An unreadable EARLIER turn scores 0.0 in reward_list (diagnostic only, never the metric).
            reward_list = [1.0 if v["verdict"] == "CORRECT" else 0.0 for v in verdicts]
            has_box_list = [extract_boxed(t) is not None for t in targets(rec)]
            rec["reward_list"] = reward_list
            rec["has_box_list"] = has_box_list
            rec["reward"] = reward_list[-1]
            rec["has_box"] = has_box_list[-1] if has_box_list else False

        with lock:
            state["done"] += 1
            if state["done"] % args.checkpoint_every == 0:
                write_jsonl_atomic(out_path, records)
                print(
                    f"  judged {state['done']}/{len(todo)} "
                    f"(unresolved {state['unresolved']}, api errors {state['api_err']})",
                    flush=True,
                )

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        list(pool.map(judge_one, todo))
    write_jsonl_atomic(out_path, records)

    # Metrics count only records with a resolved final verdict; an unresolved record is a hole, not a
    # zero. compute_metrics divides each problem by its own surviving rollout count, so a hole turns
    # avg@16 into avg@k<16 for that problem; coverage is therefore a gate (below), not a note.
    scored = [r for r in records if r.get(field) is not None and not r[field].get("unresolved")]
    dropped = len(records) - len(scored)

    # Recount the file-global holes rather than trusting this run's counters: on a resumed run the
    # in-memory counters only describe the records this invocation touched.
    judged = [r for r in records if r.get(field) is not None]
    file_unresolved = sum(1 for r in judged if r[field].get("unresolved"))
    file_nonstrict = sum(
        1 for r in judged for t in r[field].get("turns", []) if t.get("verdict") is not None and not t.get("strict")
    )
    file_truncated = sum(1 for r in judged for t in r[field].get("turns", []) if t.get("truncated"))
    file_no_answer = sum(1 for r in judged if r[field].get("protocol_no_answer_rule"))

    per_problem_k = Counter(str(r.get("problem_id")) for r in scored)
    k_values = sorted(set(per_problem_k.values()))
    k_used = k_values[-1] if k_values else 0
    ragged = {pid: n for pid, n in per_problem_k.items() if n != k_used}

    overall, per_problem = compute_metrics(scored)
    meta = dict(PROTOCOLS[args.protocol])
    meta.update(
        {
            "protocol": args.protocol,
            "judge_model": args.model_id,
            "judge_substituted_for": meta["official_judge"],
            "turns_mode": args.turns,
            "records_total": len(records),
            "records_scored": len(scored),
            "records_dropped_unresolved_or_error": dropped,
            "unresolved_final_verdicts": file_unresolved,
            "nonstrict_verdict_placements": file_nonstrict,
            "truncated_judge_replies": file_truncated,
            # Records the judge could not read AND which contained no extractable answer, so the
            # protocol's own no-answer rule fixed the verdict to INCORRECT. Auditable, not silent.
            "protocol_no_answer_rule_applied": file_no_answer,
            "api_errors": state["api_err"],
            # Derived from the cell, never assumed to be 16.
            "k_used_here": k_used,
            "problems_with_ragged_k": len(ragged),
            "deviation_note": (
                "Judge model substituted (see judge_substituted_for) and k derived from this cell "
                "rather than the benchmark's own run count; every other setting follows the "
                "published protocol."
            ),
        }
    )

    if dropped or ragged:
        # Fail closed, as finalize_meta.py does for the harness path: a ragged cell is never published.
        print(f"REFUSING TO PUBLISH {args.protocol} metrics for {out_path.name}:", flush=True)
        print(
            f"  records scored {len(scored)}/{len(records)} (dropped {dropped}: "
            f"{file_unresolved} unresolved final verdicts, {state['api_err']} api errors)"
        )
        print(f"  problems whose rollout count != {k_used}: {len(ragged)} {list(ragged.items())[:5]}")
        print("  The graded JSONL is saved, so re-running this command resumes and retries only the")
        print("  holes. Metrics are withheld until coverage is exact.")
        raise SystemExit(3)

    mpath = args.metrics_output or out_path.with_suffix(f".official_{args.protocol}.metrics.json")
    Path(mpath).write_text(
        json.dumps({"overall": overall, "per_problem": per_problem, "judge": meta}, indent=2), encoding="utf-8"
    )

    print(f"=== {args.protocol} official-protocol metrics ({args.model_id}) ===")
    for key, value in overall.items():
        if key == "slices":
            continue
        print(f"  {key}: {value:.4f}" if isinstance(value, float) else f"  {key}: {value}")
    print(
        f"  records scored {len(scored)}/{len(records)}; k={k_used}; "
        f"unresolved final verdicts {file_unresolved}; truncated replies {file_truncated}; "
        f"non-strict placements {file_nonstrict}; api errors {state['api_err']}; "
        f"protocol no-answer rule applied {file_no_answer}"
    )
    if dropped:
        print(
            "  WARNING: dropped records are holes in the measurement, not zeros. If this is not "
            "~0, do not report this cell."
        )
    print(f"Saved graded -> {out_path}\nSaved metrics -> {mpath}")


if __name__ == "__main__":
    main()
