"""Build Hermes RFT root datasets for Stage I, filtered by harness LEVEL, pooling window-1 + window-2.

Winner = correct final answer (reward>=0.5) AND delegated (>=1 successful subagent). SFT target =
the record's root.messages (window-2 records already carry the digest inside their first user
message, so those examples teach digest-conditioned continuation).

STRICT eligibility (default; --no-strict falls back to the legacy correct+delegated rule). A strict
winner additionally requires:
  - no parse failure, no mixed/invalid action, no context truncation;
  - every expected answer box present (has_box_list all true);
  - no ignored early ### RETURN on a delegating turn;
  - a valid DECLARED strategy on every delegating turn, and on the FIRST delegating turn that
    strategy must NOT reference prior work / a current answer / disagreement / supporting steps
    (none exist yet on turn 1);
  - the spec's per-turn fanout contract satisfied (when derivable from the schedule);
  - unique full source identity (aliased duplicates dropped, conflicting duplicates rejected);
  - normalized problem text disjoint from ALL eval prompts (contamination guard -- always on, even
    under --no-strict).
Rejection counts + rejected source identities are written into the dataset manifest / a sidecar.

--levels keeps rollouts by record["harness"]["level"]: `L1`, `L2`, or both for the combined arm.
Windows are pooled by a rollout's OWN level; digest presence is orthogonal. Inputs come from
repeatable --glob patterns over the window-1 / window-2 rollout JSONLs.
"""

import argparse
import collections
import glob
import hashlib
import json
import os
import re
from pathlib import Path

MODEL = "Qwen/Qwen3-4B-Instruct-2507"

# Default eval sets to hold out: dedup training rows against these by NORMALIZED prompt hash.
_DEFAULT_EVAL_DIR = Path(__file__).resolve().parent.parent / "harness" / "datasets"
_DEFAULT_EVAL_FILES = ["acereason_eval_60.json", "aime_2025.json", "hmmt_nov_2025.json"]
# the canonical in-domain eval set the release audit uses (60-row curated v2) — held out too.
_CANONICAL_INDOMAIN = _DEFAULT_EVAL_DIR / "curated" / "acereason60_indomain_v2.json"

# source-quality exclusions from the deep AceReason-940 audit. Both the confirmed-wrong-gold
# ids and the unresolved-high-risk ids are quarantined (a trajectory that "agrees" with a wrong or
# ambiguous gold is not a training winner). Loaded from the audit's decisions index so they can't drift.
_DEEP_AUDIT = Path(__file__).resolve().parent.parent / "data_curation" / "decisions" / "acereason_940.decisions.json"
_QUARANTINE_ACTIONS = ("quarantine_wrong_gold", "quarantine_high_risk")
_FETCH_HINT = "run `python data_curation/fetch_data.py` from src/"
# loose-fingerprint eval aliases (e.g. source 47108 aliases an AceReason-60 row) live in the
# RL dedup audit's `eval_leakage` list.
_LEAKAGE_AUDIT = Path(__file__).resolve().parent.parent / "rl" / "data" / "acereason_940_dedup_noeval.audit.json"


def real_source_id(problem_id) -> str:
    """Return the REAL source problem id. Window-2 units use a virtual id `<real_id>#<digest_id>`
    (select_harnesses); strip the digest suffix so allowlist / leakage / quarantine / unique-problem
    checks operate on the underlying problem, not the per-digest virtual unit."""
    return str(problem_id).split("#", 1)[0]


def is_window2(r) -> bool:
    """True iff this record is a genuine window-2 (digest-conditioned) example.

    Signals, in order of reliability: an incoming digest id on the chain; otherwise the rendered
    first user message contains a real '### PRIOR WORK SUMMARY' block (the rolling_cache W2 template)
    and NOT the '(none provided)' placeholder that window-1 renders. W2 sidecar records carry
    chain=None, so the prompt-text check is the load-bearing one for them."""
    if (r.get("chain") or {}).get("incoming_digest_id"):
        return True
    msgs = (r.get("root") or {}).get("messages") or []
    u1 = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
    return ("PRIOR WORK SUMMARY" in u1) and ("(none provided)" not in u1)


def load_quarantine_ids():
    """real source ids to exclude on source-quality grounds (deep audit): confirmed-wrong gold
    + unresolved-high-risk. Fail closed if the audit file is missing."""
    if not _DEEP_AUDIT.exists():
        raise SystemExit(f"deep audit decisions not found at {_DEEP_AUDIT}; cannot build release data")
    decisions = json.load(open(_DEEP_AUDIT))["decisions"]
    unknown = sorted(set(decisions.values()) - set(_QUARANTINE_ACTIONS))
    if unknown:
        raise SystemExit(f"unknown actions in {_DEEP_AUDIT}: {unknown}; cannot build release data")
    wrong = {str(i) for i, action in decisions.items() if action == "quarantine_wrong_gold"}
    risk = {str(i) for i, action in decisions.items() if action == "quarantine_high_risk"}
    return wrong, risk


def load_leakage_alias_ids():
    """real source ids flagged as eval leakage (exact OR loose-fingerprint) by the RL dedup
    audit — e.g. 47108 loose-matches an AceReason-60 row. Fail closed if the audit is missing."""
    if not _LEAKAGE_AUDIT.exists():
        raise SystemExit(f"leakage audit not found at {_LEAKAGE_AUDIT}; cannot build release data")
    a = json.load(open(_LEAKAGE_AUDIT))
    return {str(e["id"]) for e in a.get("eval_leakage", []) if "id" in e}


# Canonical strategy vocabulary (strategies.CANON, ladder-v3). Hardcoded so the builder stays
# standalone (no cross-tree import); validated against strategies.py below when it is importable.
_CANON_IDS = frozenset(
    {
        "search_decompose_parallel",
        "search_independent_diverse",
        "search_independent_identical",
        "search_alternative_approach",
        "verify_answer_targeted",
        "verify_supporting_steps",
        "verify_resolve_disagreement",
        "search_counterexample",
    }
)
# Strategies that reference prior work / a current answer / disagreement / supporting steps: the
# whole verify family plus the two step>=2 search strategies (strategies.CANON: category=="verify"
# OR min_step>=2). Declaring one on the FIRST delegating turn is a state violation — the first-turn
# prompt states no answer or results exist yet. L2/L3 menus already gate these off turn 1; this
# makes the identical requirement explicit for L1 (which offers the full menu on turn 1).
_FIRST_TURN_INVALID = frozenset(
    {
        "verify_answer_targeted",
        "verify_supporting_steps",
        "verify_resolve_disagreement",
        "search_counterexample",
        "search_alternative_approach",
    }
)

# Line-anchored ### RETURN marker (matches runner.RETURN_LINE_RE semantics): a mid-sentence quote
# of the marker while reasoning does not count, only a marker starting a line.
_RETURN_LINE_RE = re.compile(r"^[ \t]*### RETURN\b", re.MULTILINE)


def _maybe_sync_strategy_vocab():
    """Best-effort validation that the hardcoded strategy sets still match strategies.CANON.

    Import is optional: if the meta_harness tree is on sys.path we assert parity so the hardcoded
    copy cannot silently drift; otherwise we keep the standalone constants."""
    try:
        import strategies as _S  # noqa: PLC0415 - optional, meta_harness on path
    except Exception:
        return
    canon = set(_S.CANON.keys())
    first_invalid = {sid for sid, v in _S.CANON.items() if v.get("category") == "verify" or v.get("min_step", 1) >= 2}
    assert canon == set(_CANON_IDS), f"strategy id drift: {canon ^ set(_CANON_IDS)}"
    assert first_invalid == set(_FIRST_TURN_INVALID), (
        f"first-turn-invalid drift: {first_invalid ^ set(_FIRST_TURN_INVALID)}"
    )


# --------------------------------------------------------------------------- prompt normalization


def normalize_prompt(p: str) -> str:
    """Normalize a problem statement for cross-dataset duplicate detection.

    Rule: casefold, then collapse every run of Unicode whitespace to a single space and strip. This
    is what makes training pid 49471 collide with AceReason-60 pid 48189 (identical up to
    whitespace/case)."""
    return " ".join((p or "").split()).casefold()


def prompt_hash(p: str) -> str:
    return hashlib.sha256(normalize_prompt(p).encode("utf-8")).hexdigest()


def load_eval_prompt_hashes(eval_files, require_all=False):
    """Return (hashes, used_files_with_sha) for every prompt in the eval json files.

    with require_all=True a missing eval file is a FAIL-CLOSED error, not a skipped warning —
    a release build must hold out every canonical eval set, so a missing one cannot silently pass."""
    hashes = set()
    used = []
    for fp in eval_files:
        p = Path(fp)
        if not p.exists():
            if require_all:
                raise SystemExit(f"required eval file missing, refusing to build: {p}; {_FETCH_HINT}")
            print(f"[eval-dedup] WARNING: eval file not found, skipping: {p}")
            continue
        rows = json.load(open(p))
        for r in rows:
            prob = r.get("problem") if isinstance(r, dict) else None
            if prob:
                hashes.add(prompt_hash(prob))
        used.append(
            {"path": str(p), "sha256": _file_sha256(p), "rows": len(rows) if hasattr(rows, "__len__") else None}
        )
    return hashes, used


# --------------------------------------------------------------------------- record accessors / checks


def _n_successful_delegations(r):
    """Count subagents that actually ran (non-empty message list). Empty-message subagents are a
    protocol/parse artifact, not a successful delegation."""
    return sum(1 for s in (r.get("subagents") or []) if s.get("messages"))


def _delegating_turn_indices(r):
    """Turn indices of delegating (non-return) turns. turn_types uses open/search/verify for
    delegating turns and 'report' for the terminal return turn."""
    return [i for i, t in enumerate(r.get("turn_types") or []) if t != "report"]


def _missing_box(r):
    hbl = r.get("has_box_list")
    if hbl is not None:
        return not all(hbl)
    return not r.get("has_box", True)


def _ignored_early_return(r):
    """A delegating turn whose assistant text emits a line-anchored ### RETURN that the runner
    parsed as tasks instead of a return."""
    msgs = (r.get("root") or {}).get("messages") or []
    asst = [m.get("content", "") for m in msgs if m.get("role") == "assistant"]
    for typ, a in zip(r.get("turn_types") or [], asst):
        if typ != "report" and _RETURN_LINE_RE.search(a or ""):
            return True
    return False


def _fanout_reason(r):
    """Reject if a delegating turn's realized subagent count falls outside the spec fanout.

    Derivable only for scheduled specs (schedule + fanout present); returns None otherwise so
    dynamic/derived records are not penalized on an underivable contract."""
    spec = (r.get("harness") or {}).get("spec") or {}
    sched = spec.get("schedule")
    fan = spec.get("fanout")
    if not sched or not fan:
        return None
    lo, hi = fan
    per = collections.Counter(s.get("spawn_turn") for s in (r.get("subagents") or []))
    for i, t in enumerate(sched):
        if t.get("action") == "delegate":
            c = per.get(i + 1, 0)
            if c < lo or c > hi:
                return "fanout"
    return None


def reject_reason(r, strict=True, eval_hashes=frozenset(), quarantine_ids=frozenset(), leakage_ids=frozenset()):
    """First strict-eligibility rejection reason for a record, or None if it passes.

    Correctness + successful delegation, eval-disjointness, source-quality quarantine, and eval
    leakage aliases are ALWAYS enforced; the protocol-quality checks only when strict=True.
    Source-identity uniqueness and normalized cross-ID prompt dedup are cross-record properties
    handled by the caller, not here.

    The first-delegating-turn "no prior-work strategy" rule applies ONLY to genuine window-1
    records. Window-2 prompts explicitly invite verify/build-on-prior (compiler rolling_cache
    template), so verification/counterexample/alternative strategies are LEGITIMATE on a W2 first
    turn and must not be rejected as first_turn_state."""
    if float(r.get("reward", 0.0)) < 0.5:
        return "not_correct"
    if _n_successful_delegations(r) < 1:
        return "no_delegation"
    rid = real_source_id(r.get("problem_id"))
    # source quality: a trajectory agreeing with a wrong/ambiguous gold is not a winner.
    if rid in quarantine_ids:
        return "wrong_gold_quarantine"
    # leakage aliases (loose-fingerprint eval overlap the normalized-hash check may miss).
    if rid in leakage_ids:
        return "eval_leakage_alias"
    # Contamination guard: always on, even under --no-strict.
    if eval_hashes and prompt_hash(r.get("problem", "")) in eval_hashes:
        return "eval_overlap"
    if not strict:
        return None
    # ---- protocol-quality checks ----
    if r.get("parse_failed"):
        return "parse_failed"
    if r.get("mixed_action"):
        return "mixed_action"
    if r.get("context_truncated") is True:  # tolerate ABSENCE (older records) -> not truncated
        return "context_truncated"
    if _missing_box(r):
        return "missing_box"
    if _ignored_early_return(r):
        return "ignored_return"
    w2 = is_window2(r)  # window determines whether prior-work strategies are valid on turn 1
    sc = r.get("strategy_choices") or []
    for pos, i in enumerate(_delegating_turn_indices(r)):
        ch = sc[i] if i < len(sc) else None
        if ch is None or ch not in _CANON_IDS:
            return "bad_strategy"
        # first-turn prior-work strategies are invalid ONLY in window 1 (no prior work exists yet).
        if pos == 0 and (not w2) and ch in _FIRST_TURN_INVALID:
            return "first_turn_state"
    fr = _fanout_reason(r)
    if fr:
        return fr
    return None


def is_strict_winner(r, eval_hashes=frozenset()):
    """A record is a strict winner iff it passes every per-record eligibility check (correctness,
    successful delegation, no protocol defect, eval-disjoint). Uniqueness is enforced separately."""
    return reject_reason(r, strict=True, eval_hashes=eval_hashes) is None


# ---- legacy predicate kept for --no-strict and for the "winners" (candidate) count ----
def is_winner(r):
    return float(r.get("reward", 0.0)) >= 0.5 and _n_successful_delegations(r) >= 1


# --------------------------------------------------------------------------- source identity


def source_identity(r):
    """Full immutable source identity of a record (spec, model, problem, rollout, chain link)."""
    return (
        (r.get("harness") or {}).get("spec_id", ""),
        r.get("model", ""),
        str(r.get("problem_id")),
        r.get("rollout_id", 0),
        (r.get("chain") or {}).get("link_index", -1),
    )


def content_hash(r):
    """Hash of the SFT-bearing content (root.messages) — used to tell an aliased byte-identical
    duplicate (drop) from a conflicting duplicate with the same identity (reject)."""
    blob = json.dumps(
        (r.get("root") or {}).get("messages", []), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- core selection


def select_examples(
    record_iter, levels, strict, eval_hashes, max_seq_len, ntok, quarantine_ids=frozenset(), leakage_ids=frozenset()
):
    """Pure filtering + dedup core (no I/O, no tokenizer construction) — the testable unit.

    record_iter yields (record, source_file). Returns (examples, stats, conflicts) where
    `examples` are the accepted {messages,_level,_win,_pid,_rid} dicts, `stats` a dict of counters,
    and `conflicts` the list of same-identity-different-content duplicates.

    Ordering (dedup BEFORE eligibility so acceptance is order-independent): identity dedup ->
    eligibility -> length -> normalized cross-ID prompt dedup. Aliased byte-identical duplicates are
    dropped; conflicting same-identity duplicates are surfaced for a fail-closed abort. A
    second acceptance of an already-seen NORMALIZED prompt (distinct source ids, e.g. 30140/30991)
    is dropped so a prompt cannot be over-weighted or leak across the ID boundary."""
    levels = set(levels)
    examples = []
    seen_by = collections.Counter()
    cand_by = collections.Counter()
    win_by = collections.Counter()
    rejected = collections.Counter()
    rejected_ids = []
    conflicts = []
    seen_identity = {}
    dup_dropped = 0
    drop_len = 0
    seen_norm_prompt = {}  # normalized-prompt-hash -> real source id that first claimed it
    norm_dup_dropped = 0

    for r, fp in record_iter:
        lvl = (r.get("harness") or {}).get("level")
        seen_by[lvl] += 1
        if lvl not in levels:
            continue
        if not is_winner(r):
            continue
        cand_by[lvl] += 1

        # identity dedup first, so a later good record can't be masked by an earlier bad one
        # sharing its identity (and vice-versa). content_hash covers root.messages only, which is the
        # SFT-bearing payload; a genuine identity collision with different payload is a conflict.
        ident = source_identity(r)
        chash = content_hash(r)
        if ident in seen_identity:
            if seen_identity[ident] != chash:
                conflicts.append({"identity": list(ident), "file": fp})
            else:
                dup_dropped += 1
            continue
        seen_identity[ident] = chash

        reason = reject_reason(
            r, strict=strict, eval_hashes=eval_hashes, quarantine_ids=quarantine_ids, leakage_ids=leakage_ids
        )
        if reason:
            rejected[reason] += 1
            rejected_ids.append(
                {
                    "spec_id": ident[0],
                    "model": ident[1],
                    "problem_id": ident[2],
                    "rollout_id": ident[3],
                    "link_index": ident[4],
                    "reason": reason,
                }
            )
            continue

        msgs = r["root"]["messages"]
        if ntok(msgs) > max_seq_len:
            drop_len += 1
            continue

        # normalized cross-ID prompt dedup. Two distinct source ids with the SAME normalized
        # problem must not both contribute (they are the same problem under different ids). Keep the
        # first-seen id's trajectories; drop the alias id's. (Per-id repeated rollouts are NOT dropped
        # here — that is exposure, handled by the experiment's per-problem cap, not curation.)
        ph = prompt_hash(r.get("problem", ""))
        rid = real_source_id(r.get("problem_id"))
        if ph in seen_norm_prompt and seen_norm_prompt[ph] != rid:
            norm_dup_dropped += 1
            rejected["norm_prompt_dup"] += 1
            rejected_ids.append(
                {
                    "spec_id": ident[0],
                    "model": ident[1],
                    "problem_id": ident[2],
                    "rollout_id": ident[3],
                    "link_index": ident[4],
                    "reason": "norm_prompt_dup",
                }
            )
            continue
        seen_norm_prompt.setdefault(ph, rid)

        win = "w2" if is_window2(r) else "w1"
        examples.append({"messages": msgs, "_level": lvl, "_win": win, "_pid": str(r["problem_id"]), "_rid": rid})
        win_by[lvl] += 1

    stats = {
        "seen_by": seen_by,
        "cand_by": cand_by,
        "win_by": win_by,
        "rejected": rejected,
        "rejected_ids": rejected_ids,
        "dup_dropped": dup_dropped,
        "drop_len": drop_len,
        "norm_dup_dropped": norm_dup_dropped,
    }
    return examples, stats, conflicts


# --------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--levels", nargs="+", required=True, choices=["L1", "L2", "L3"])
    ap.add_argument("--glob", action="append", required=True, help="finalized jsonl globs; repeatable")
    ap.add_argument("--max_seq_len", type=int, default=8192)
    ap.add_argument(
        "--strict",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="apply strict H8 eligibility filtering (default: on; --no-strict = legacy)",
    )
    ap.add_argument(
        "--eval_json",
        action="append",
        default=None,
        help="eval json file(s) to dedup against by normalized prompt hash (H9); "
        "default = acereason_eval_60/aime_2025/hmmt_nov_2025 + curated in-domain v2",
    )
    ap.add_argument(
        "--release",
        action="store_true",
        help="/release mode: require ALL eval files present (fail closed), apply "
        "deep-audit quarantine + leakage-alias exclusions, and write a source-hashed "
        "release manifest. Off = legacy/dev behavior.",
    )
    args = ap.parse_args()

    _maybe_sync_strategy_vocab()

    # Without --eval_json, hold out the canonical in-domain v2 set too. The default hold-out sets are
    # built by data_curation/fetch_data.py, so they are required in every mode: a missing one would
    # otherwise silently weaken the contamination guard. Release mode requires every eval file.
    if args.eval_json is not None:
        eval_files = list(args.eval_json)
    else:
        eval_files = [str(_DEFAULT_EVAL_DIR / f) for f in _DEFAULT_EVAL_FILES] + [str(_CANONICAL_INDOMAIN)]
    eval_hashes, eval_used = load_eval_prompt_hashes(eval_files, require_all=args.release or args.eval_json is None)
    print(f"[eval-dedup] {len(eval_hashes)} eval prompts from {len(eval_used)} files")

    # source-quality quarantine + eval leakage aliases (release mode only; both fail closed if
    # their audit files are missing, so a release can't quietly skip them).
    quarantine_ids = leakage_ids = frozenset()
    audit_meta = {}
    if args.release:
        wrong, risk = load_quarantine_ids()
        quarantine_ids = wrong | risk
        leakage_ids = load_leakage_alias_ids()
        audit_meta = {
            "deep_audit": {
                "path": str(_DEEP_AUDIT),
                "sha256": _file_sha256(_DEEP_AUDIT),
                "confirmed_wrong": sorted(wrong),
                "unresolved_high_risk": sorted(risk),
            },
            "leakage_audit": {
                "path": str(_LEAKAGE_AUDIT),
                "sha256": _file_sha256(_LEAKAGE_AUDIT),
                "alias_ids": sorted(leakage_ids),
            },
        }
        print(f"[release] quarantine ids: {len(quarantine_ids)} | leakage-alias ids: {len(leakage_ids)}")

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)

    def ntok(msgs):
        return len(tok.apply_chat_template(msgs, tokenize=True, return_dict=True)["input_ids"])

    levels = set(args.levels)

    # Deduplicate the globbed file LIST by realpath first (overlapping globs), then hash each file
    # for provenance. Record-level identity dedup below catches aliased-but-differently-named
    # copies (e.g. w1.l1_3step.jsonl == l1_3step.l1_3step.jsonl).
    raw_files = []
    for g in args.glob:
        raw_files += glob.glob(g)
    files, seen_paths = [], set()
    for fp in sorted(raw_files):
        rp = os.path.realpath(fp)
        if rp in seen_paths:
            continue
        seen_paths.add(rp)
        files.append(fp)
    source_files = [{"path": fp, "sha256": _file_sha256(fp), "rows": sum(1 for _ in open(fp))} for fp in files]

    def _records():
        for fp in files:
            for line in open(fp):
                line = line.strip()
                if line:
                    yield json.loads(line), fp

    examples, stats, conflicts = select_examples(
        _records(),
        levels,
        args.strict,
        eval_hashes,
        args.max_seq_len,
        ntok,
        quarantine_ids=quarantine_ids,
        leakage_ids=leakage_ids,
    )
    seen_by = stats["seen_by"]
    cand_by = stats["cand_by"]
    win_by = stats["win_by"]
    rejected = stats["rejected"]
    rejected_ids = stats["rejected_ids"]
    dup_dropped = stats["dup_dropped"]
    drop_len = stats["drop_len"]

    # Conflicting duplicates are a provenance failure: never last-write-wins. Fail closed.
    if conflicts:
        print(f"ERROR: {len(conflicts)} conflicting duplicate source identities (same identity, different content):")
        for c in conflicts[:20]:
            print("  ", c)
        raise SystemExit("refusing to build: resolve conflicting duplicate sources first")

    # in release mode refuse to overwrite an existing dataset dir (immutable builds).
    if args.release and (args.out_dir / "train_rft_root.jsonl").exists():
        raise SystemExit(
            f"{args.out_dir}/train_rft_root.jsonl exists; release builds are immutable — use a NEW versioned --out_dir"
        )

    import random

    random.Random(0).shuffle(examples)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.out_dir / "train_rft_root.jsonl"
    with open(out_jsonl, "w") as f:
        for ex in examples:
            f.write(json.dumps({"messages": ex["messages"]}) + "\n")

    rejected_total = sum(rejected.values())
    eval_overlap = rejected.get("eval_overlap", 0)
    leakage_alias = rejected.get("eval_leakage_alias", 0)
    wrong_gold = rejected.get("wrong_gold_quarantine", 0)
    manifest = {
        "schema_version": 2,
        "release": args.release,
        "levels": sorted(levels),
        "n_files": len(files),
        "max_seq_len": args.max_seq_len,
        "strict": args.strict,
        "model": MODEL,
        "total_examples": len(examples),
        "dropped_len": drop_len,
        "candidate_winners_by_level": dict(cand_by),  # correct + delegated (legacy rule)
        "winners_by_level": dict(win_by),  # accepted after strict + dedup + len
        "seen_by_level": dict(seen_by),
        "examples_by_window": dict(collections.Counter(e["_win"] for e in examples)),
        "examples_by_level": dict(collections.Counter(e["_level"] for e in examples)),
        # count UNIQUE REAL source problems (virtual W2 ids share a real id), not virtual units.
        "unique_problems": len({e["_rid"] for e in examples}),
        "unique_virtual_units": len({e["_pid"] for e in examples}),
        # ---- data-quality provenance ----
        "rejected_total": rejected_total,
        "rejected_by_reason": dict(rejected),
        "eval_dedup": {
            "files": eval_used,
            "n_eval_prompts": len(eval_hashes),
            "rows_dropped_eval_overlap": eval_overlap,
            "rows_dropped_leakage_alias": leakage_alias,
        },
        "source_quality": {"rows_dropped_wrong_gold_quarantine": wrong_gold, **audit_meta},
        "dedup": {
            "duplicate_identities_dropped": dup_dropped,
            "conflicting_identities": len(conflicts),
            "norm_prompt_dups_dropped": stats["norm_dup_dropped"],
        },
        "source_files": source_files,
        # ---- authentication: hashes train.py must re-verify before spending the budget ----
        "train_jsonl_sha256": _file_sha256(out_jsonl),
        "curation_code_sha256": _file_sha256(Path(__file__).resolve()),
    }
    # release assertions: fail closed if any leakage / wrong-gold slipped through.
    if args.release:
        # The manifest's rows_dropped_* counts are DROPPED rows (good); the release invariant is that
        # ZERO leaked rows remain in the OUTPUT, which holds by construction. Assert the guards ran.
        if not eval_hashes:
            raise SystemExit("release build has no eval hashes loaded; refusing")
        if quarantine_ids == frozenset() or leakage_ids == frozenset():
            raise SystemExit("release build missing quarantine/leakage sets; refusing")
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    # Full rejected source identities go to a sidecar next to the output (kept out of the compact
    # manifest for readability; this is the audit trail for the strict filter).
    (args.out_dir / "rejected_identities.json").write_text(json.dumps(rejected_ids, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
