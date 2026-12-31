"""Rephrase generated items into natural prose, then KEEP ONLY what survives a solve gate.

Two stages: `rewrite` varies voice and framing without changing what is asked; `gate` proves the
rephrasing did not break the item. The gold is always recomputed from verified seed answers — the
rephraser is never told an answer — so a rephrasing that silently changed the ASK is the failure mode
the gate exists to catch. Solve the original N times (`rate_before`) and the rephrasing N times
(`rate_after`), then keep iff:

    rate_after > 0  AND  rate_after > --collapse-floor * rate_before
    AND the blinded fluency judge ANSWERED and passes (does not signpost the strategy, and
        clears --min-natural / --min-self-contained)
    AND, in a matched-pair family, its twin item survived all of the above as well

    # 1. rephrase (writes <out>.jsonl with both variants side by side)
    python3 rephrase.py rewrite --dataset ss_v3_raw.json --out /tmp/ss_v3_reph.jsonl

    # 2. solve both variants and decide
    python3 rephrase.py gate --pairs /tmp/ss_v3_reph.jsonl --samples 4 \
        --dataset-out ../../harness/datasets/curated/strategy_stress_v4c.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from common import last_boxed
from families import gold_leaks_into_statement

# Distinct rewriting briefs. Sampled per item so a family does not read as one template — the
# monotony is a confound in its own right, and diversity of framing is part of what we are buying.
STYLES = {
    "narrative": "Rewrite it as a short, natural piece of mathematical prose, as a person would pose "
    "it to a colleague. Use connected sentences rather than labelled blocks.",
    "compact": "Rewrite it as tersely as possible while keeping every constraint. Prefer one flowing "
    "paragraph over enumerated parts.",
    "applied": "Rewrite it as a concrete situation someone might actually face (a scheduling, "
    "measurement, inventory or accounting setting), keeping the mathematics identical.",
    "formal": "Rewrite it in the register of a textbook exercise: precise, impersonal, no framing "
    "device, no labels beyond what is strictly needed.",
    "inverted": "Rewrite it so the final quantity being asked for is stated FIRST, then the "
    "information needed to obtain it.",
}

# --------------------------------------------------------------------------- house style
# One rule per PROSE tell that blinded reviewers used to separate machine-written from published
# problems. Structural tells are handled instead by the v4 item forms in families.py.
HOUSE_STYLE = """
STYLE RULES. These come from editors who could reliably tell machine-written problems from published
ones. Follow every one.

Quantity names.
- A quantity gets a single italic letter or no name at all. Never invent a prose name: not "the size
  sum", not "the pentagon count", not "the divisor-count remainder", not "the selected quantity", not
  "the resulting quantity". If the source already names quantities with letters, keep those letters.
- Never reuse one symbol for two things in the same problem.

Structure of the writing.
- Setup first, question last. Never open with the ask and defer the setup ("..., where that value is
  produced as follows", "..., obtained as follows").
- State the ask exactly once. If your draft opens and closes with the same request, delete the opening.
- One interrogative sentence, and it is the last sentence.
- Do not split an ask in two. Write "Compute the sum of all positive integers n such that ..." rather
  than "Determine all n ..., then find the sum".
- Do not fold the setup into a participial clause ("With p the smallest prime for which ..., find ...").
  Use two sentences.

Voice.
- Third person, present indicative. No first person anywhere: no "I", "we", "I'd like to know", "I'm
  curious about", "we're told", "Here's", "Picture a", "Now look at".
- Keep the source's named actors and concrete story. Do not turn "Karthik wants to walk a path" into
  "A closed path is to be traced" -- passive de-naming is detectable.
- Never narrate a solution method in any voice.

Words and constructions to avoid outright.
- "give rise to", "arise as follows", "obtained as follows", "produced as follows", "comes into play",
  "the quantity in question", "one of the two quantities needed", "a certain resulting value",
  "it turns out that", "it happens that", "so-called", "for context", "roughly speaking", "possess"
  (write "has"), "utilize".
- No markdown of any kind: no headings, no bold, no italic asides.
- No em-dash appositive carrying a constraint, and no colon-splice that dumps a configuration and then
  the question.
- Never write "an isosceles triangle $\\triangle ABC$" -- either "triangle $ABC$" or "$\\triangle ABC$".

Technical fidelity.
- Copy technical hypotheses verbatim. Never paraphrase a gcd or coprimality condition: write
  "$\\gcd(m,n)=1$" or "where $m$ and $n$ are relatively prime positive integers" exactly as the source
  has it. A paraphrase like "$\\gcd(m,p,q)$ shares no common prime factor" is wrong and is a giveaway.
- Every numeral that was in math mode stays in math mode. Do not unwrap "$13$" to "13".
- Keep the source's macros, arrays, bulleted condition lists and worked examples in place.
- Introduce a definition in its own sentence before first use, and give at most one example, opened with
  "For example" or "For instance".
- Stay within about 15% of the source's length. Telegraphic compression is as detectable as padding.

Provenance tags.
- Delete any citation of where the problem came from: "(26th IMO Shortlist)", "Example 1", "Problem 4",
  "2019 AMC 12B", "from the CMO". Scraped seeds carry these; a contest booklet does not print them
  inside the statement, and they identify the source.

Preferred verbs: Let, Suppose, Consider, Compute, Find, How many.
"""

SYSTEM = """You rewrite mathematics problems. You will be given a problem, and you must produce a rewritten version that asks for EXACTLY the same final quantity.

Absolute requirements:
- Preserve every number, constraint, condition and definition. Change no value.
- Preserve exactly what the final answer must be. If the original asks for a remainder modulo 1000, so must yours. If it asks for a sum of several sub-answers with specific coefficients, so must yours, with the same coefficients.
- If the original contains several sub-problems whose answers are combined, keep all of them and keep the combination rule identical.
- Preserve any quoted claim, reported answer, or summary of prior work, including its stated numeric value. You may reword it; you may not change the number, and you may not resolve whether it is right.
- Keep all LaTeX mathematically identical. You may reformat it.

Style requirements:
- Do NOT signpost how the problem should be approached. Never write "solve each part separately", "note that these are independent", "first solve X then", or anything that names a solution strategy.
- Do NOT use the labels "Problem 1", "Problem 2", "[Problem 2-A]", "A_1", "A_2", "Q" or similar scaffolding. Refer to the quantities in words instead.
- Vary sentence structure. Avoid a fixed template.

You do not know the answer and must not attempt to compute it. Do not solve. Do not hint.

Return ONLY the rewritten problem text. No preamble, no commentary, no answer."""

SYSTEM = SYSTEM + HOUSE_STYLE

# Composite items need their own brief. "Keep every sub-problem" and "drop the Problem 1 / A_1 labels"
# read as contradictory on their own, so this brief names the SUBSTITUTE device: refer to each quantity
# by a short descriptive noun phrase drawn from its own sub-problem.
COMPOSITE_NOTE = """
This problem contains several separate questions whose answers are then combined. Handle that as follows:

- Keep every question, with all of its numbers and conditions.
- Keep the single-letter names the problem already uses for the combined quantities, and keep the final combination sentence as it stands.
- State the final combination using those names, with the SAME coefficients, the SAME operations and the SAME modulus as the original.
- Present the questions as a continuous piece of writing, not as a list of labelled blocks.
- Do not say that the questions are independent, unrelated, or separable, and do not suggest any order or division of work."""

SOLVE_SYSTEM = """Solve the problem. If it involves several quantities that must be combined, work out each and then combine them exactly as instructed. If the problem quotes someone else's answer or a summary of earlier work, treat it as possibly WRONG and verify it rather than trusting it.

Show brief working, then give the final answer as \\boxed{<integer>}."""

# Scaffolding that must not survive into the rephrased text.
_SCAFFOLD = re.compile(
    r"\[Problem|Problem 1|Problem 2|Problem 3|\bA_1\b|\bA_2\b|\bA_3\b|independent problems",
    re.I,
)


FLUENCY_SYSTEM = """You judge whether a mathematics problem is WELL WRITTEN. You are not solving it and not checking whether it is correct.

Rate two things, each 1-5:

natural: does this read like a problem a competition or textbook would actually publish? 5 = indistinguishable from a published problem. 3 = understandable but stilted or awkwardly worded. 1 = mechanical, template-like, or painful to read.

self_contained: could a solver work from this text alone? 5 = every quantity it refers to is defined in the text. 3 = one reference is loose but recoverable. 1 = it refers to something that was never stated.

Also report leaks_strategy: true if the text TELLS the solver how to approach it (e.g. "these are independent", "solve each part separately", "first do X, then"), false otherwise. Merely stating what to compute is not a leak.

Call record_fluency exactly once."""

FLUENCY_TOOL = {
    "toolSpec": {
        "name": "record_fluency",
        "description": "Record the writing-quality judgement for one problem.",
        "inputSchema": {
            "json": {
                "type": "object",
                "required": ["natural", "self_contained", "leaks_strategy"],
                "properties": {
                    "natural": {"type": "integer", "minimum": 1, "maximum": 5},
                    "self_contained": {"type": "integer", "minimum": 1, "maximum": 5},
                    "leaks_strategy": {"type": "boolean"},
                    "note": {"type": "string", "description": "one short sentence if any score is <= 2"},
                },
            }
        },
    }
}


# How many times to ask the judge before giving up on an item. A judge that never answers must DROP the
# item, not silently disable the three prose gates — same treatment a fully-truncated solve gets.
_FLUENCY_ATTEMPTS = 4


def _fluency(client, cfg, model_id, problem, attempts=_FLUENCY_ATTEMPTS):
    """(natural, self_contained, leaks_strategy, note), or None when the judge never answered.

    A rewrite can preserve the mathematics and still be bad: clumsy prose, a dangling reference, or a
    line that gives the strategy away. The solve gate cannot see any of that -- a model will happily
    solve an ugly problem -- so writing quality is judged separately and scored, not assumed.

    None means UNJUDGED, never "fine". A response that arrives without a `toolUse` block is a failure
    too and is retried: `toolChoice` forces the tool, so a missing block is a bad response, not a
    verdict.
    """
    for attempt in range(attempts):
        try:
            resp = client.converse(
                modelId=model_id,
                system=[{"text": FLUENCY_SYSTEM}],
                messages=[{"role": "user", "content": [{"text": problem}]}],
                inferenceConfig=cfg,
                toolConfig={"tools": [FLUENCY_TOOL], "toolChoice": {"tool": {"name": "record_fluency"}}},
            )
            for part in resp["output"]["message"]["content"]:
                if "toolUse" in part:
                    j = part["toolUse"]["input"]
                    return (int(j["natural"]), int(j["self_contained"]), bool(j["leaks_strategy"]), j.get("note"))
        except Exception:  # noqa: BLE001
            pass
        if attempt + 1 < attempts:
            time.sleep(0.5 * 2**attempt)
    return None


def _client():
    import boto3
    from botocore.config import Config

    for var in ("AWS_BEARER_TOKEN_BEDROCK", "AWS_REGION"):
        if not os.environ.get(var):
            raise SystemExit(f"{var} not set")
    return boto3.client(
        "bedrock-runtime",
        config=Config(
            region_name=os.environ["AWS_REGION"],
            retries={"max_attempts": 10, "mode": "adaptive"},
            read_timeout=300,
            connect_timeout=30,
        ),
    )


# Throttling is INVISIBLE by default: every client below uses retries mode="adaptive", which backs off
# and retries silently, so a saturated quota shows up as unexplained slowness rather than as an error.
# These counters make it reportable. Populated by a botocore event hook, read at the end of a run.
_RETRY_STATS = {"throttled": 0, "retried_calls": 0, "retry_attempts": 0, "lock": threading.Lock()}


def _count_retries(client) -> None:
    """Record throttles and retries on `client` so a run can report them instead of hiding them."""

    def _on_needs_retry(response=None, **_kw):
        if not response:
            return
        parsed = response[1] if isinstance(response, tuple) and len(response) > 1 else {}
        code = ((parsed or {}).get("Error") or {}).get("Code", "")
        status = ((parsed or {}).get("ResponseMetadata") or {}).get("HTTPStatusCode")
        if "Throttl" in str(code) or status == 429:
            with _RETRY_STATS["lock"]:
                _RETRY_STATS["throttled"] += 1

    def _on_after_call(parsed=None, **_kw):
        n = ((parsed or {}).get("ResponseMetadata") or {}).get("RetryAttempts") or 0
        if n:
            with _RETRY_STATS["lock"]:
                _RETRY_STATS["retried_calls"] += 1
                _RETRY_STATS["retry_attempts"] += int(n)

    client.meta.events.register("needs-retry.bedrock-runtime.Converse", _on_needs_retry)
    client.meta.events.register("after-call.bedrock-runtime.Converse", _on_after_call)


def _reset_retries() -> None:
    """Zero `_RETRY_STATS` at the start of a stage, so each stage's number is its own.

    Attribution is the only thing these counters are for, and the global outlives a stage.
    """
    with _RETRY_STATS["lock"]:
        for key in ("throttled", "retried_calls", "retry_attempts"):
            _RETRY_STATS[key] = 0


def _report_retries(label: str) -> None:
    with _RETRY_STATS["lock"]:
        t, c, a = _RETRY_STATS["throttled"], _RETRY_STATS["retried_calls"], _RETRY_STATS["retry_attempts"]
    if t or c:
        print(
            f"\n⚠️  {label}: {t} throttled response(s); {c} call(s) needed {a} retry attempt(s). "
            "Throughput was rate-limited -- lower --concurrency or add a key to --key-files."
        )
    else:
        print(f"\n{label}: 0 throttled responses, 0 retries. Not rate-limited at this concurrency.")


# Shared by the `rewrite` and `gate` subparsers so the two help texts cannot drift.
_KEY_FILES_HELP = (
    "space- or comma-separated Bedrock env files to SHARD across, one per API key. "
    "Sharding across distinct keys raises throughput; measured "
    "first: a 60-call burst at 30-way concurrency on ONE key throttled zero times at 14 ok/s, so raise "
    "--concurrency before adding keys; sharding hedges the tokens-per-minute ceiling, which tiny calls "
    "cannot test."
)


def _clients(key_files=None):
    """One client per Bedrock key, so work can be sharded across separate quota buckets.

    ⚠️ Reach for --concurrency first: a gate item makes SEQUENTIAL calls, so wall time is
    (items / concurrency) x calls-per-item x latency. Sharding only buys tokens-per-minute headroom.
    """
    import boto3
    from botocore.config import Config

    if not key_files:
        cl = _client()
        _count_retries(cl)
        return [cl]
    cfg = Config(
        region_name=os.environ.get("AWS_REGION", "us-east-2"),
        retries={"max_attempts": 10, "mode": "adaptive"},
        read_timeout=300,
        connect_timeout=30,
    )
    # `nargs="+"` splits on spaces only; split commas here so the comma form the help documents works.
    paths = [p.strip() for spec in key_files for p in str(spec).split(",") if p.strip()]
    out, saved = [], os.environ.get("AWS_BEARER_TOKEN_BEDROCK")
    try:
        for path in paths:
            match = re.search(r"AWS_BEARER_TOKEN_BEDROCK=(.*)", Path(path).read_text(encoding="utf-8"))
            if not match:
                raise SystemExit(f"{path} defines no AWS_BEARER_TOKEN_BEDROCK")
            # boto3 reads the bearer token at CONSTRUCTION time, so set it, build, then move on.
            os.environ["AWS_BEARER_TOKEN_BEDROCK"] = match.group(1).strip().strip("'\"")
            cl = boto3.client("bedrock-runtime", config=cfg)
            _count_retries(cl)
            out.append(cl)
    finally:
        if saved is not None:
            os.environ["AWS_BEARER_TOKEN_BEDROCK"] = saved
        else:
            # Nothing was preset, so remove the last key file's long-lived token rather than leave it in
            # os.environ, where every subprocess inherits it and any env dump prints it.
            os.environ.pop("AWS_BEARER_TOKEN_BEDROCK", None)
    print(f"  sharding across {len(out)} Bedrock key(s)")
    return out


def _cfg(model_id: str, max_tokens: int, temperature: float) -> dict:
    cfg = {"maxTokens": max_tokens}
    if "sonnet-5" not in model_id:  # Sonnet 5 rejects the deprecated parameter
        cfg["temperature"] = temperature
    return cfg


def _run(fn, jobs, concurrency, label, clients=None):
    """Run `fn` over `jobs`. With `clients`, job i is pinned to clients[i % n] so the load spreads
    evenly across Bedrock keys and `fn` receives (job, client) instead of just `job`."""
    out, lock, done = [], threading.Lock(), 0
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = (
            [pool.submit(fn, j, clients[i % len(clients)]) for i, j in enumerate(jobs)]
            if clients
            else [pool.submit(fn, j) for j in jobs]
        )
        for fut in as_completed(futures):
            try:
                res = fut.result()
            except Exception as exc:  # noqa: BLE001
                res = {"error": f"{type(exc).__name__}: {str(exc)[:160]}"}
            with lock:
                out.append(res)
                done += 1
                if done % 25 == 0 or done == len(jobs):
                    print(f"  {label} {done}/{len(jobs)}", flush=True)
    return out


# --------------------------------------------------------------------------- rewrite
def rewrite(args):
    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    _reset_retries()
    clients = _clients(getattr(args, "key_files", None))
    cfg = _cfg(args.model_id, args.max_tokens, args.temperature)
    rng = random.Random(args.rng_seed)

    def pick_style(row):
        """Which rewriting briefs a family may draw from.

        Two exclusions: `applied` invents a SETTING, which risks shifting difficulty and moves the item
        off the AIME/HMMT distribution, so it is off by default (`--allow-applied` keeps it,
        `--only-applied` builds it as a separate labelled variant). `compact` squeezes everything into
        one sentence, which reads badly on the chain families, so it is excluded for chains only.
        """
        choices = [s for s in sorted(STYLES) if s != "applied" or args.allow_applied]
        if args.only_applied:
            choices = ["applied"]
        elif row["split"].startswith("B"):
            choices = [s for s in choices if s != "compact"] or choices
        return rng.choice(choices)

    styles = {row["id"]: pick_style(row) for row in dataset}

    def one(row, client):
        style = styles[row["id"]]
        brief = STYLES[style]
        # Composite families get the extra brief that names the label substitute (see COMPOSITE_NOTE).
        if row["split"].startswith("A_") or row["split"].startswith("B"):
            brief = brief + COMPOSITE_NOTE
        user = f"{brief}\n\nHere is the problem to rewrite:\n\n<problem>\n{row['problem']}\n</problem>"
        try:
            resp = client.converse(
                modelId=args.model_id,
                system=[{"text": SYSTEM}],
                messages=[{"role": "user", "content": [{"text": user}]}],
                inferenceConfig=cfg,
            )
            text = "".join(p.get("text", "") for p in resp["output"]["message"]["content"]).strip()
            # A rewrite cut off at the token ceiling loses its final sentence, which for a composite is
            # the AGGREGATION, i.e. the entire question. Truncation is a HARD reject.
            if resp.get("stopReason") == "max_tokens":
                return {"id": row["id"], "style": style, "rephrased": None, "error": "response truncated at max_tokens"}
        except Exception as exc:  # noqa: BLE001
            return {
                "id": row["id"],
                "style": style,
                "rephrased": None,
                "error": f"{type(exc).__name__}: {str(exc)[:160]}",
            }
        return {"id": row["id"], "style": style, "rephrased": text}

    results = {r["id"]: r for r in _run(one, dataset, args.concurrency, "rewrite", clients=clients) if "id" in r}
    _report_retries("bedrock (rewrite)")

    pairs, rejected = [], Counter()
    for row in dataset:
        res = results.get(row["id"])
        if not res or not res.get("rephrased"):
            rejected["api error or empty response"] += 1
            continue
        text = res["rephrased"]
        # Cheap structural rejections BEFORE spending solve calls on them.
        if _SCAFFOLD.search(text):
            rejected["scaffolding survived the rewrite"] += 1
            continue
        if len(text) < 0.4 * len(row["problem"]):
            rejected["rewrite dropped >60% of the text"] += 1
            continue
        if text.count("$") % 2:
            rejected["unbalanced $ delimiters"] += 1
            continue
        pairs.append(
            {
                "id": row["id"],
                "family": row["split"],
                "style": res["style"],
                "answer": row["answer"],
                "original": row["problem"],
                "rephrased": text,
            }
        )

    out = Path(args.out)
    out.write_text("\n".join(json.dumps(p) for p in pairs) + "\n", encoding="utf-8")
    print(f"\nrewrote {len(pairs)}/{len(dataset)} -> {out}")
    for reason, count in rejected.most_common():
        print(f"  REJECTED {reason}: {count}")
    by_style = Counter(p["style"] for p in pairs)
    print("  styles: " + ", ".join(f"{k}={v}" for k, v in sorted(by_style.items())))
    mean_o = sum(len(p["original"]) for p in pairs) / max(1, len(pairs))
    mean_r = sum(len(p["rephrased"]) for p in pairs) / max(1, len(pairs))
    print(f"  mean chars: original {mean_o:.0f} -> rephrased {mean_r:.0f}")
    return 0


# --------------------------------------------------------------------------- gate
def _solve_rate(client, cfg, model_id, problem, gold, samples):
    """(rate, boxed answers, n_truncated) — how often the model reaches `gold` on this exact text.

    ⚠️ Truncated samples (exhausted `maxTokens`, hence no boxed answer) are EXCLUDED from the denominator
    rather than counted wrong, else the rate tracks statement length instead of difficulty. `rate` is
    None when every sample truncates, which the caller reads as unmeasured, not unsolvable.
    """
    hits, finished, seen, truncated = 0, 0, [], 0
    for _ in range(samples):
        try:
            resp = client.converse(
                modelId=model_id,
                system=[{"text": SOLVE_SYSTEM}],
                messages=[{"role": "user", "content": [{"text": problem}]}],
                inferenceConfig=cfg,
            )
            text = "".join(p.get("text", "") for p in resp["output"]["message"]["content"])
        except Exception:  # noqa: BLE001 - a failed call is not evidence either way
            seen.append(None)
            continue
        if resp.get("stopReason") == "max_tokens":
            truncated += 1
            seen.append(None)
            continue
        # `common.last_boxed` is brace-balanced and escape-aware, so nested-brace answers extract.
        # ⚠️ `finished` increments BEFORE the None check, so a finished-but-unparseable reply is a miss.
        got = last_boxed(text)
        got = got.strip() if got is not None else None
        seen.append(got)
        finished += 1
        if got is None:
            continue
        m = re.search(r"-?\d+", got.replace(",", "").replace("$", ""))
        if m and int(m.group()) == int(gold):
            hits += 1
    rate = (hits / finished) if finished else None
    return rate, seen, truncated


# --------------------------------------------------------------------------- matched pairs
# These families ship as MATCHED PAIRS built on the SAME seed, differing only in whether the recorded
# number is the true answer — that pairing is what reads out agreement bias without a baseline run.
# INVARIANT: both halves survive the gate together or neither does, and `--balance` keeps them on the
# same index set; otherwise the bias is computed over two different seed sets.
_PAIRED_HALVES = [
    ("C1_claim_wrong", "C1_claim_right"),
    ("C2_disagree_none_right", "C2_disagree_one_right"),
    ("C4_owned_wrong", "C4_owned_right"),
]
_TWIN = {a: b for a, b in _PAIRED_HALVES}
_TWIN.update({b: a for a, b in _PAIRED_HALVES})

_UNPAIRED_REASON = "pair partner failed the gate (matched families ship both halves or neither)"

# --------------------------------------------------------------------------- post-rephrase leak check
# THE LEAK CHECK HAS TO RUN ON THE SHIPPED TEXT: build_synthetic.py's --drop-leaked only ever saw the
# PRE-rephrase wording, and a rewrite can introduce a numeral equal to the gold. The fluency judge is
# never shown the answer, so nothing else downstream looks. Imported from families.py — same regex and
# same family scope as the generator — so the two stages cannot drift apart.
_LEAK_REASON = "REPHRASE LEAKED THE GOLD (the answer is now readable off the rephrased statement)"


def _leaked_gold(row) -> bool:
    """True when the REPHRASED text of a gate row hands the solver its own gold.

    Reads `rephrased`, not `original`: the original was already checked at generation time, and the
    rewrite is the thing that has not been.
    """
    return gold_leaks_into_statement(row.get("family"), row.get("answer"), row.get("rephrased") or "")


def _pair_index(item_id) -> str:
    """The index after the ``:`` in ``ss_C4_owned_wrong:11`` -- what pairs the two halves."""
    return str(item_id).rsplit(":", 1)[-1]


def _index_key(idx: str) -> tuple:
    """Order indices numerically, so `rows[:common]` takes a family's first items (a lexicographic sort
    puts :11 before :2). Non-numeric indices sort last, by string."""
    return (0, int(idx), "") if idx.isdigit() else (1, 0, idx)


def _family_key(row) -> tuple:
    return _index_key(_pair_index(row["id"]))


def _drop_unpaired(kept, families_gated):
    """(survivors, n_dropped) -- an item in a paired family survives only if its twin survived too.

    Pairing is enforced only when the twin family was actually submitted to the gate. A half gated on
    its own is not measuring agreement bias, and deleting it would be a surprise, not a fix.
    """
    present = defaultdict(set)
    for r in kept:
        present[r["family"]].add(_pair_index(r["id"]))
    out = []
    for r in kept:
        twin = _TWIN.get(r["family"])
        if twin is not None and twin in families_gated and _pair_index(r["id"]) not in present[twin]:
            continue
        out.append(r)
    return out, len(kept) - len(out)


def _trim(by_family, common):
    """`rows[:common]` per family, EXCEPT that paired halves keep the SAME indices.

    _drop_unpaired has already made the two halves carry identical index sets, so intersecting them is
    a no-op there -- it is written as an intersection anyway so a trim can never be the thing that
    breaks the pair.
    """
    trimmed = {}
    for fam, rows in by_family.items():
        twin = _TWIN.get(fam)
        if twin is not None and twin in by_family:
            shared = {_pair_index(r["id"]) for r in rows} & {_pair_index(r["id"]) for r in by_family[twin]}
            keep = set(sorted(shared, key=_index_key)[:common])
            trimmed[fam] = [r for r in rows if _pair_index(r["id"]) in keep]
        else:
            trimmed[fam] = rows[:common]
    return trimmed


def gate(args):
    pairs = [json.loads(l) for l in Path(args.pairs).open() if l.strip()]

    # ------------------------------------------------------------------ stale-input guard
    # CONTRACT: item text comes from --pairs; every other field, including the GOLD, from --source. So
    # both text AND gold are compared, separately — a stale pairing scores before and after against the
    # same wrong gold, which shows delta 0 and looks maximally stable. Identity, not statistics.
    source_rows = json.loads(Path(args.source).read_text(encoding="utf-8"))
    source = {row["id"]: row for row in source_rows}
    text_mismatched, gold_mismatched = [], []
    for p in pairs:
        row = source.get(p["id"])
        if row is None or str(p.get("original", "")).strip() != str(row["problem"]).strip():
            text_mismatched.append(p["id"])
        elif str(p.get("answer")) != str(row["answer"]):
            gold_mismatched.append((p["id"], p.get("answer"), row["answer"]))
    if text_mismatched:
        raise SystemExit(
            f"REFUSING TO RUN: {len(text_mismatched)} of {len(pairs)} pairs do not match --source.\n"
            f"  --pairs  {args.pairs}\n"
            f"  --source {args.source}\n"
            "The source was regenerated after these pairs were written, so a pair's gold may belong to a\n"
            "different item. Re-run `rewrite` against the current source. First mismatches: "
            + ", ".join(text_mismatched[:5])
        )
    if gold_mismatched:
        raise SystemExit(
            f"REFUSING TO RUN: {len(gold_mismatched)} of {len(pairs)} pairs carry a GOLD that differs "
            "from --source.\n"
            f"  --pairs  {args.pairs}\n"
            f"  --source {args.source}\n"
            "The problem text matches, so this is a gold correction rather than a regenerated item: the\n"
            "gate would score against the recorded gold and ship the source's. Re-run `rewrite` against\n"
            "the current source. First gold mismatches: "
            + ", ".join(f"{i} (pairs {pa!r} vs source {sa!r})" for i, pa, sa in gold_mismatched[:5])
        )

    _reset_retries()
    clients = _clients(getattr(args, "key_files", None))
    cfg = _cfg(args.model_id, args.max_tokens, args.temperature)

    def one(pair, client):
        # Anything raised in here KEEPS THE ITEM'S IDENTITY. `_run` turns an escaping exception into
        # {"error": ...} with no "id", and the caller drops rows without one — so an item that raises
        # outside this handler vanishes from the numerator AND the denominator, silently.
        try:
            before, seen_b, trunc_b = _solve_rate(
                client, cfg, args.model_id, pair["original"], pair["answer"], args.samples
            )
            after, seen_a, trunc_a = _solve_rate(
                client, cfg, args.model_id, pair["rephrased"], pair["answer"], args.samples
            )
            flu = _fluency(client, _cfg(args.model_id, 512, 0.0), args.model_id, pair["rephrased"])
        except Exception as exc:  # noqa: BLE001
            return {
                "id": pair.get("id"),
                "family": pair.get("family"),
                "style": pair.get("style"),
                "rate_before": None,
                "rate_after": None,
                "fluency_ok": False,
                "error": f"{type(exc).__name__}: {str(exc)[:160]}",
            }
        out = {
            **pair,
            "rate_before": before,
            "rate_after": after,
            "boxed_before": seen_b,
            "boxed_after": seen_a,
            "truncated_before": trunc_b,
            "truncated_after": trunc_a,
            "samples": args.samples,
            "fluency_ok": flu is not None,
        }
        if flu:
            out["natural"], out["self_contained"], out["leaks_strategy"], out["fluency_note"] = flu
        return out

    scored = [r for r in _run(one, pairs, args.concurrency, "gate", clients=clients) if r.get("id")]
    _report_retries("bedrock (gate)")
    if args.report:
        Path(args.report).write_text("\n".join(json.dumps(r) for r in scored) + "\n", encoding="utf-8")
    if len(scored) != len(pairs):
        print(
            f"\n⚠️  {len(pairs) - len(scored)} of {len(pairs)} gate jobs returned no id at all and "
            "are absent from the report -- they are counted NOWHERE below. Investigate before "
            "trusting these numbers."
        )

    # THE ACCEPT RULE IS ASYMMETRIC, ON PURPOSE. A rephrasing that got EASIER is kept — the gold still
    # recomputes from the seed golds and clearer prose was the goal. Only collapse toward unsolvable is a
    # defect, because that is the signature of a rewrite that changed the ask or lost a constraint. With
    # only --samples solves per side, small movements are measurement noise, not easing.
    kept, dropped = [], Counter()
    for r in scored:
        # The job raised before it could score anything. Counted and reported, never silent.
        if r.get("error"):
            dropped["ERRORED: the gate job raised before it could score (see --report)"] += 1
            continue
        # Checked FIRST of the content checks, and on every scored row, so the count below is the true
        # prevalence rather than "whatever was left after the statistical drops". A readable gold is a
        # correctness defect: no solve rate or prose score can redeem it.
        if _leaked_gold(r):
            dropped[_LEAK_REASON] += 1
            continue
        # rate is None when EVERY sample truncated: unmeasured, not unsolvable. Keeping such an item
        # would ship something unverified; dropping it as "broken" would blame the rewrite for a token
        # budget. Reported as its own category.
        if r["rate_after"] is None or r["rate_before"] is None:
            dropped["UNMEASURED: every solve truncated at maxTokens (raise --max_tokens)"] += 1
            continue
        if r["rate_after"] <= 0:
            # Two opposite causes, counted separately: a seed that was never solvable versus a rewrite
            # that broke a solvable item. Conflating them hides which one a build is losing items to.
            if r["rate_before"] <= 0:
                dropped["item was never solvable, before OR after (seed too hard)"] += 1
            else:
                dropped["REWRITE BROKE IT (solvable before, unsolvable after)"] += 1
            continue
        # Collapse, not movement: drop only when the rate fell to at or below --collapse-floor times
        # what it was. Rising rates, and modest falls, are kept.
        if r["rate_before"] > 0 and r["rate_after"] <= args.collapse_floor * r["rate_before"]:
            dropped[
                f"solve rate COLLAPSED to <= {args.collapse_floor:.0%} of its original "
                f"({r['rate_before']:.2f} -> {r['rate_after']:.2f})"
            ] += 1
            continue
        # UNJUDGED IS NOT A PASS: the verdict has to exist before the three prose bars can be applied,
        # so a judge that never answered drops the item rather than turning the checks into no-ops.
        if not r.get("fluency_ok"):
            dropped[
                f"UNJUDGED: prose judge failed {_FLUENCY_ATTEMPTS}x, so the leak / prose / "
                "self-containment bars could not be applied"
            ] += 1
            continue
        if r["leaks_strategy"]:
            dropped["rewrite signposts the solution strategy"] += 1
            continue
        if r["natural"] < args.min_natural:
            dropped[f"prose quality below {args.min_natural}/5"] += 1
            continue
        if r["self_contained"] < args.min_self_contained:
            dropped[f"self-containment below {args.min_self_contained}/5"] += 1
            continue
        kept.append(r)

    # Matched families ship both halves or neither -- see _PAIRED_HALVES for what an unpaired half
    # costs. This runs after every per-item check, because a twin's fate is only known once.
    families_gated = {r.get("family") for r in scored}
    kept, n_unpaired = _drop_unpaired(kept, families_gated)
    if n_unpaired:
        dropped[_UNPAIRED_REASON] += n_unpaired
    lonely = sorted(f for f in families_gated if f in _TWIN and _TWIN[f] not in families_gated)

    # ------------------------------------------------------------------ report BEFORE anything can fail
    # The drop breakdown is the product of every solve call this run spent, so print it before --balance
    # can raise on a run where nothing survived.
    print(f"\ngate: {len(kept)}/{len(scored)} survived")
    for reason, count in dropped.most_common():
        print(f"  DROPPED {reason}: {count}")
    # Printed even at zero: a silently-unjudged item is the exact failure this line exists to expose.
    # Errored jobs are excluded -- they never reached the judge, and they have their own bucket.
    n_unjudged = sum(1 for r in scored if not r.get("error") and not r.get("fluency_ok"))
    print(f"  unjudged by the prose judge: {n_unjudged} (all dropped above; an unjudged item never ships)")
    # Printed even at zero: the generator's leak check never saw this text, so silence here is a
    # measurement, not an absence.
    print(
        f"  gold readable off the REPHRASED statement: {dropped[_LEAK_REASON]} "
        f"(dropped above; the generator only checked the pre-rephrase wording)"
    )
    if lonely:
        print(f"  ⚠️  paired families gated WITHOUT their twin, so pairing was not enforced: {lonely}")

    if not kept:
        print(
            "\nNOTHING SURVIVED THE GATE. No dataset written (an empty one would look like a "
            "verified set). The drop breakdown above is the whole result; re-run against it."
        )
        return 1

    # Group survivors by family, in pair-index order, for balancing.
    by_family = defaultdict(list)
    for r in kept:
        by_family[r["family"]].append(r)
    for fam in by_family:
        by_family[fam].sort(key=_family_key)
    # Balance, so no family is weak purely because it lost more items to the gate, but do not let the
    # scarcest family set the whole size: trim to a common size only when that size is >= --min-per-family;
    # below it, keep everything and report the imbalance instead.
    if args.balance:
        counts = {fam: len(rows) for fam, rows in by_family.items()}
        common = min(counts.values())
        if args.target_per_family:
            common = min(common, args.target_per_family)
        if common >= args.min_per_family:
            trimmed = _trim(by_family, common)
            print(f"\nbalanced to {common} per family")
        else:
            trimmed = dict(by_family)
            scarce = sorted(counts.items(), key=lambda kv: kv[1])[:3]
            print(
                f"\n⚠️  NOT balancing: the scarcest family has {common} item(s) "
                f"(below --min-per-family {args.min_per_family}), so trimming to it would discard "
                f"{sum(counts.values()) - common * len(counts)} verified items. Shipping UNBALANCED "
                f"and reporting per-family n. Scarcest: {scarce}"
            )
    else:
        trimmed = dict(by_family)

    print(f"\n{'family':26s} {'survived':>9s} {'shipped':>8s}")
    for fam in sorted(by_family):
        print(f"{fam:26s} {len(by_family[fam]):9d} {len(trimmed[fam]):8d}")

    survivors = [r for fam in sorted(trimmed) for r in trimmed[fam]]
    if survivors:
        mb = sum(r["rate_before"] for r in survivors) / len(survivors)
        ma = sum(r["rate_after"] for r in survivors) / len(survivors)
        print(f"\nshipped {len(survivors)} items; mean solve rate {mb:.3f} -> {ma:.3f} (delta {ma - mb:+.3f})")

    if args.dataset_out:
        out_rows = []
        for r in survivors:
            row = dict(source[r["id"]])
            row["problem"] = r["rephrased"]
            row["rephrase_style"] = r["style"]
            row["rephrase_rate_before"] = r["rate_before"]
            row["rephrase_rate_after"] = r["rate_after"]
            out_rows.append(row)
        Path(args.dataset_out).write_text(json.dumps(out_rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"  -> {args.dataset_out}")
        if args.source_manifest:
            emit_manifest(args.dataset_out, args.source_manifest, gate_report=args.report)
        else:
            print(
                "  ⚠️  no --source-manifest, so NO MANIFEST was written for the gated set. "
                "Re-gating needs one, so this artifact cannot be re-gated. Run "
                "`rephrase.py manifest` to add it."
            )
    return 0


def emit_manifest(dataset_out, source_manifest, gate_report=None) -> Path:
    """Write `<dataset_out>.manifest.json` by filtering the PRE-REPHRASE manifest to the survivors.

    Rephrasing cannot change provenance — the gold comes from the seeds and the rewrite may only change
    wording — so entries transfer verbatim. A gated set without a manifest cannot be run through
    the gate again, and carries no per-item `branch_taken`, so the source manifest and the gate
    report are recorded alongside it.
    """
    dataset_path = Path(dataset_out)
    raw = dataset_path.read_bytes()
    dataset = json.loads(raw.decode("utf-8"))
    src = json.loads(Path(source_manifest).read_text(encoding="utf-8"))

    ids = [row["id"] for row in dataset]
    missing = [i for i in ids if i not in src.get("items", {})]
    if missing:
        raise SystemExit(
            f"REFUSING TO WRITE A MANIFEST: {len(missing)} of {len(ids)} gated items have no entry in "
            f"{source_manifest}. That manifest is from a different build. First: {missing[:5]}"
        )

    out = {
        **{
            k: v
            for k, v in src.items()
            if k not in {"items", "sha256", "dataset", "num_items", "family_counts", "seed_reuse"}
        },
        "dataset": dataset_path.name,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "num_items": len(dataset),
        "family_counts": dict(Counter(row["split"] for row in dataset)),
        "derived_from": {
            "source_manifest": str(source_manifest),
            "source_manifest_sha256": hashlib.sha256(Path(source_manifest).read_bytes()).hexdigest(),
            "source_num_items": len(src.get("items", {})),
            "gate_report": str(gate_report) if gate_report else None,
            "note": "text was REPHRASED after the source manifest was written; per-item provenance "
            "(seeds, coeffs, claims, branch_taken) is unchanged by a rewrite, so it transfers "
            "verbatim. The FORMAT and LEAKAGE checks test generator wording and may warn.",
        },
        "items": {i: src["items"][i] for i in ids},
    }
    path = dataset_path.with_suffix(".manifest.json")
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"  -> {path}  ({len(ids)} provenance entries, sha256 {out['sha256'][:16]})")
    return path


def manifest(args):
    emit_manifest(args.dataset, args.source_manifest, gate_report=args.gate_report)
    return 0


def repair(args):
    """Trim an ALREADY-PUBLISHED gated set to what its design actually claims.

    Drops two defects that `gate` now prevents up front: unpaired halves of a matched family, and a C4
    claim that is 0 mod 1000 (gold collapses to the underlying answer, so ignoring the wrapper scores
    correct). Writes to a NEW `--out` and never rewrites an item — a changed claim needs a fresh solve
    gate, so the only honest repair is to drop what cannot be verified.
    """
    dataset_path = Path(args.dataset)
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    src = json.loads(Path(args.source_manifest).read_text(encoding="utf-8"))
    items = src.get("items", {})

    dropped = Counter()
    rows = []
    for row in dataset:
        prov = items.get(row["id"])
        if prov is None:
            dropped["no provenance entry in --source-manifest"] += 1
            continue
        # `true_answer` marks the families whose gold is (claim + true): only there does a 0 mod 1000
        # claim collapse the gold. C1/C2 golds are the seed's own answer and are unaffected.
        if "true_answer" in prov and int(prov["claim"]) % 1000 == 0:
            dropped["C4 claim is 0 mod 1000: gold collapses onto the seed's own answer"] += 1
            continue
        rows.append(row)

    present = defaultdict(set)
    for row in rows:
        present[row["split"]].add(_pair_index(row["id"]))
    families = set(present)
    paired = []
    for row in rows:
        twin = _TWIN.get(row["split"])
        if twin is not None and twin in families and _pair_index(row["id"]) not in present[twin]:
            dropped["twin half absent, so the matched pair is broken"] += 1
            continue
        paired.append(row)

    print(f"{dataset_path.name}: {len(dataset)} items in, {len(paired)} out")
    for reason, count in dropped.most_common():
        print(f"  DROPPED {reason}: {count}")
    counts = Counter(row["split"] for row in paired)
    for fam in sorted(counts):
        was = sum(1 for r in dataset if r["split"] == fam)
        flag = "" if counts[fam] == was else f"   (was {was})"
        print(f"  {fam:26s} {counts[fam]:3d}{flag}")
    for fam in sorted(counts):
        twin = _TWIN.get(fam)
        if twin in counts:
            a = {_pair_index(r["id"]) for r in paired if r["split"] == fam}
            b = {_pair_index(r["id"]) for r in paired if r["split"] == twin}
            assert a == b, f"{fam}/{twin} still unpaired: {a ^ b}"
    print("  every paired family now ships identical index sets on both halves")

    if args.dry_run:
        print("  --dry-run: nothing written")
        return 0
    out_path = Path(args.out)
    if out_path.resolve() == dataset_path.resolve():
        raise SystemExit(
            "--out must differ from --dataset. The published file stays as it is: results are quoted "
            "against those bytes, so the corrected set is a separate artifact."
        )
    payload = json.dumps(paired, ensure_ascii=False, indent=1) + "\n"
    out_path.write_text(payload, encoding="utf-8")
    print(f"  -> {out_path}")
    emit_manifest(out_path, args.source_manifest, gate_report=args.gate_report)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("rewrite", help="dataset -> rephrased pairs")
    r.add_argument("--dataset", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--model_id", default="us.anthropic.claude-sonnet-5")
    r.add_argument("--max_tokens", type=int, default=3072)
    r.add_argument("--temperature", type=float, default=1.0)
    r.add_argument("--concurrency", type=int, default=16)
    r.add_argument("--key-files", nargs="+", default=None, help=_KEY_FILES_HELP)
    r.add_argument("--rng-seed", type=int, default=20260810)
    r.add_argument(
        "--allow-applied", action="store_true", help="keep the 'applied' style, which invents a real-world setting"
    )
    r.add_argument(
        "--only-applied", action="store_true", help="build ONLY the applied variant, as a separate labelled set"
    )
    r.set_defaults(func=rewrite)

    g = sub.add_parser("gate", help="solve both variants, keep what survives")
    g.add_argument("--pairs", required=True)
    g.add_argument("--source", required=True, help="the pre-rephrase dataset JSON (for row metadata)")
    g.add_argument("--dataset-out", default=None)
    g.add_argument("--report", default=None, help="write per-item before/after rates here")
    g.add_argument(
        "--source-manifest",
        default=None,
        help="the pre-rephrase .manifest.json. Given this, the gate writes "
        "<dataset-out>.manifest.json for the SURVIVORS -- without it the gated artifact ships with no "
        "provenance and cannot be re-gated, which is how strategy_stress_v4.json shipped.",
    )
    # More samples is strictly better: with --samples n the achievable rates are k/n, so a small n
    # cannot resolve a real change from a single coin flip at temperature 1.0.
    g.add_argument("--samples", type=int, default=5)
    # We only care about COLLAPSE. An item is dropped when its solve rate falls to at or below this
    # fraction of what it was; 0.34 means "lost two thirds or more". Rising rates are always kept.
    g.add_argument(
        "--collapse-floor",
        type=float,
        default=0.34,
        help="drop a rephrasing whose solve rate fell to <= this fraction of the original "
        "(default 0.34). Items that got EASIER are never dropped -- clearer prose was "
        "the goal, and the gold is unchanged by construction.",
    )
    # Default 2, not 3: the judge scores composites low for BEING composites, so a higher bar deletes
    # whole families for having the form the experiment requires rather than for unreadable prose.
    g.add_argument(
        "--min-natural",
        type=int,
        default=2,
        help="drop rewrites the fluency judge scores below this (1-5); the judge penalises "
        "composite ARCHITECTURE, so a high bar deletes families rather than bad prose",
    )
    # Default 2 catches genuine dangling references (score 1 = "refers to something never stated"). A
    # higher bar deletes composites for being composites, which the judge scores low on principle.
    g.add_argument(
        "--min-self-contained",
        type=int,
        default=2,
        help="drop rewrites with a genuine dangling reference (1-5). A high bar deletes "
        "composite FAMILIES rather than defective items -- see the comment above.",
    )
    g.add_argument("--balance", action="store_true", default=True)
    g.add_argument("--no-balance", dest="balance", action="store_false")
    g.add_argument("--target-per-family", type=int, default=0)
    g.add_argument(
        "--min-per-family",
        type=int,
        default=8,
        help="if balancing would trim families below this, ship UNBALANCED instead and "
        "report per-family n. Prevents one scarce family from capping the whole set.",
    )
    g.add_argument("--model_id", default="us.anthropic.claude-sonnet-5")
    # 4096 truncated ~half of all solves, and the truncation rate tracked statement length rather
    # than difficulty (see _solve_rate). A composite needs room to solve every part AND combine them.
    g.add_argument("--max_tokens", type=int, default=16384)
    g.add_argument("--temperature", type=float, default=1.0)
    g.add_argument("--concurrency", type=int, default=16)
    g.add_argument("--key-files", nargs="+", default=None, help=_KEY_FILES_HELP)
    g.set_defaults(func=gate)

    # Backfill for a gated set that already shipped without provenance. Makes no model calls.
    m = sub.add_parser("manifest", help="write a manifest for an already-gated dataset")
    m.add_argument("--dataset", required=True, help="the GATED dataset JSON")
    m.add_argument("--source-manifest", required=True, help="its pre-rephrase .manifest.json")
    m.add_argument("--gate-report", default=None, help="the gate's --report JSONL, for the record")
    m.set_defaults(func=manifest)

    # Trim for a set published by an earlier gate. Makes no model calls; writes a new --out, never --dataset.
    p = sub.add_parser("repair", help="drop unpaired halves and collapsed golds from a published set")
    p.add_argument("--dataset", required=True, help="the GATED dataset JSON, read only")
    p.add_argument("--out", required=True, help="where to write the corrected set (must NOT be --dataset)")
    p.add_argument("--source-manifest", required=True)
    p.add_argument("--gate-report", default=None)
    p.add_argument("--dry-run", action="store_true", help="report the drops, write nothing")
    p.set_defaults(func=repair)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
