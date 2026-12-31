"""Hermes inference worker: any HarnessSpec x {vLLM, Bedrock} backend.

Reuses src/harness infrastructure unchanged: the vLLM generate_fn wrapper
(generate.make_vllm_generate_fn), the Bedrock Converse backend (generate_bedrock.
BedrockGenerator), and the chunk-claim/steal/resume sharding protocol. One invocation =
one worker; many workers share a --shard_dir. Records extend the unified per-rollout
schema additively (harness/spec_id, n_turns, terminated_by, ...), so finalize_meta.py and
harness/evaluation.py consume them.

Spec selection: --spec <name> (library.SPECS). One shard dir per (spec x model) run — the
run manifest pins one identity per shard dir, and metrics are per spec.

Chain mode: --chain_links T (>1) runs chain.run_chain instead of single episodes; the
spec must have start_context=rolling_cache and digest.enabled (every library spec does). Each
link is written as its own record (chain/digest keys attached).

Examples (never run vLLM on a login node — launch through your scheduler):
  # vLLM (Qwen3-4B), spec l1_3step:
  python3 generate_meta.py --backend vllm --spec l1_3step --model_path Qwen/Qwen3-4B-Instruct-2507 \
      --dataset_path ../harness/datasets/aime_2025.json --shard_dir outputs/l1_3step_qwen4b/shards \
      --model_tag qwen3-4b --n 4
  # Bedrock (Sonnet 5):
  python3 generate_meta.py --backend bedrock --spec l1_3step --model_id us.anthropic.claude-sonnet-5 \
      --dataset_path ../harness/datasets/aime_2025.json --shard_dir outputs/l1_3step_sonnet5/shards \
      --model_tag sonnet-5 --n 4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import threading
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_INFERENCE = _HERE.parent / "harness"
sys.path.insert(0, str(_HERE))
sys.path.insert(1, str(_INFERENCE))

import library
from compiler import compile_spec
from dataset_io import load_dataset  # harness/dataset_io.py: decides which fields survive onto a record
from runner import MetaHarnessRolloutGenerator
from spec import HarnessSpec, StartContextSpec

# --------------------------------------------------------------------------- provenance
# An immutable run manifest is written to <shard_dir>.parent/run_manifest.json BEFORE any
# generation. It pins every knob that would make two shard sets incompatible if mixed. On
# resume the identity block is compared EXACTLY; any mismatch fails closed. A directory that
# already holds shards but NO manifest is treated as legacy: the current config is adopted as
# authoritative (with a warning), so pre-existing collected dirs keep resuming.
MANIFEST_NAME = "run_manifest.json"
MANIFEST_SCHEMA_VERSION = 1

# Ceiling on --depth. Agents per rollout grow like (delegating steps x fan-out cap)^(depth-1), so for
# l1_3step: 6 agents at depth 2, 42 at depth 3, 258 at depth 4. A mistyped depth would not fail — it
# would look like a hang and consume the whole wall — so the flag refuses anything past the range the
# sweep actually covers. Raise this deliberately, with a cost estimate, if a deeper run is wanted.
MAX_DELEGATION_DEPTH = 3

# --------------------------------------------------------------------------- leases
# Shard claims are expiring leases (owner + acquired + heartbeat). Phase 1 acquires free
# chunks (exclusive create only). Phase 2 recovers missing chunks but steals ONLY a lease
# whose heartbeat is older than LEASE_TTL_S — a chunk a live worker still heartbeats is left
# alone, so two workers never redo the same stochastic generation. A background thread
# heartbeats the lease while a (possibly multi-minute) chunk generates.
HEARTBEAT_INTERVAL_S = 60.0  # background heartbeat cadence during generation
LEASE_TTL_S = 300.0  # a lease not heartbeated for this long (5x cadence) is stealable


def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def _spec_identity(args, spec: HarnessSpec, behavior_id, spec_dict_sha, chain_links) -> dict:
    """The manifest's `identity.spec` block.

    ⚠️ ADD NEW KEYS ONLY WHEN THEY ARE SET. check_or_write_manifest compares identity blocks with
    _diff_identity, which counts `<absent>` vs a default value as a DIFFERENCE and fails closed
    ("Pick a NEW OUT_DIR"). A manifest written before a key existed lacks it, so stamping a new key
    unconditionally -- even as False/None -- breaks resume for every existing shard dir. The ablation
    keys therefore appear only in an ablated run's identity, exactly as ChainSpec.spec_id() does.
    """
    ident = {
        "name": spec.name,
        "legacy_spec_id": spec.spec_id(),
        "behavior_id": behavior_id,
        "spec_dict_sha256": spec_dict_sha,
        "chain_links": chain_links,
        "digest_template_id": spec.digest.template_id,
        # splice overrides behavior_id's compiler-default subagent prompts with these .txt
        # bytes; bind them into identity so an edited prompt file fails the resume check.
        "spliced_subagent_prompts": _spliced_subagent_prompt_identity(args),
    }
    # The control is part of the run's IDENTITY: an ablated cell must never resume from, or be
    # merged with, a treatment cell's shards.
    if getattr(args, "ablate_digest", False):
        ident["ablate_digest"] = True
        ident["ablate_mode"] = args.ablate_mode
    # Same rule: a run that also digests its terminal link writes different records (a digest is
    # present where there would be none), so it must never share shards with one that does not.
    if getattr(args, "emit_final_digest", False):
        ident["emit_final_digest"] = True
    return ident


def _resolved_budgets(args, spec: HarnessSpec) -> dict:
    return {
        "root_context_length": args.root_context_length or spec.root_context_length,
        "subagent_context_length": args.subagent_context_length or spec.subagent_context_length,
        "root_gen_cap": args.root_gen_cap or spec.root_gen_cap,
        "subagent_solve_budget": args.subagent_solve_budget or spec.subagent_solve_budget,
    }


def resolve_run_spec(args, spec: HarnessSpec) -> HarnessSpec:
    """Resolve prompt behavior that is specific to this run before hashing its identity."""
    # No-declaration variant. Applied HERE, before behavior_id is computed, so the run identity
    # records which prompt family actually executed -- a collection that silently used the declaring
    # prompts while claiming otherwise would be indistinguishable downstream.
    if getattr(args, "no_declare_strategy", False):
        spec = replace(spec, declare_strategy=False)
    # Subagent-cap sweep. spec.fanout is the SINGLE source of both halves of the cap: the compiler
    # renders it into the prompt and the runner enforces it. Override before behavior_id is hashed so
    # wording, enforcement and run identity stay in lockstep.
    # `is not None`, not truthiness: --max_subagents 0 must raise, not fall through to the spec's cap.
    if getattr(args, "max_subagents", None) is not None:
        cap = int(args.max_subagents)
        if cap < 1:
            raise SystemExit(f"--max_subagents must be >= 1, got {cap}")
        # A per-turn TurnSpec.fanout SHADOWS spec.fanout in both the prompt and the enforcement, so
        # overriding only spec.fanout would silently no-op on such a spec. Refuse instead of lying.
        overridden = [i for i, t in enumerate(spec.schedule or ()) if t.fanout is not None]
        if overridden:
            raise SystemExit(
                f"--max_subagents cannot be applied to spec {spec.name!r}: turns {overridden} carry "
                "their own TurnSpec.fanout, which shadows spec.fanout in both the compiled prompt and "
                "the runner's cap. Edit the spec instead."
            )
        spec = replace(spec, fanout=(min(spec.fanout[0], cap), cap))
    # Recursive-delegation depth. depth=1 is the flat harness; depth=2 makes each subagent run the
    # same harness one level down, with depth-1 leaves (compiler.derive_subspec). Prompt-neutral: all
    # depths >= 1 compile byte-identical prompts, so depth is pure plumbing. Applied before
    # behavior_id is hashed, so a depth-2 cell can never resume from or merge with a depth-1 shard;
    # no new manifest key is added, because spec_dict_sha256 and behavior_id already cover the spec.
    if getattr(args, "depth", None) is not None:
        d = int(args.depth)
        if d < 1:
            raise SystemExit(
                f"--depth must be >= 1, got {d}. depth=0 (no delegation at all) is a property of "
                "specific specs like `rc`, not a sweep point; select that spec instead."
            )
        # See MAX_DELEGATION_DEPTH: a typo like `--depth 22` would look like a hang, not fail.
        if d > MAX_DELEGATION_DEPTH:
            fanout = (len([t for t in (spec.schedule or ()) if t.action == "delegate"]) * spec.fanout[1]) or 1
            raise SystemExit(
                f"--depth {d} exceeds MAX_DELEGATION_DEPTH={MAX_DELEGATION_DEPTH}. Spec {spec.name!r} "
                f"spawns up to {fanout} children per agent, so depth {d} is up to {fanout ** (d - 1)} "
                f"agents per rollout. Raise MAX_DELEGATION_DEPTH deliberately if that is really wanted."
            )
        # Guard depth-0 specs against ANY explicit --depth, not just d>1. `rc` is depth-0 by design and
        # compiles a solo-SOLVER system prompt; `--depth 1` on it is accepted by every other check yet
        # silently swaps in the delegating meta-agent prompt and changes its spec_id, so a cell labelled
        # "the explicit depth-1 baseline" would measure a harness no published rc number came from.
        if spec.depth == 0:
            raise SystemExit(
                f"--depth {d} cannot be applied to spec {spec.name!r}, which is depth-0 by design "
                "(its schedule never delegates, and it compiles a solo-solver prompt). Pick a "
                "delegating spec, or drop --depth to run it as specified."
            )
        if d > 1 and spec.schedule is None:
            # derive_subspec inherits schedule=None fine and _run_dynamic does nest correctly, so this
            # is a deliberate restriction rather than a mechanical limit: no library spec is dynamic,
            # so the combination is untested and nothing in this study needs it.
            raise SystemExit(
                f"--depth {d} is only validated for SCHEDULED specs; {spec.name!r} is dynamic "
                "(schedule=None). Nesting a dynamic spec is untested — add coverage before using it."
            )
        if d > 1 and max(int(getattr(args, "chain_links", 1) or 1), 1) > 1:
            # Depth and chaining are orthogonal mechanisms and each is fine alone, but the combination
            # has no test and no result depending on it; the digester would summarise only root turns
            # while nested episodes ran per window. Refuse rather than quietly produce a cell nobody
            # can interpret (the splice refuses chain mode for the same reason).
            raise SystemExit(
                f"--depth {d} with --chain_links {args.chain_links} is untested. Depth sweeps run "
                "single-window (W=1); run the chain sweep at depth 1."
            )
        spec = replace(spec, depth=d)
    # Optional digester budget override: cap the transcript packing so the whole digester call
    # (system + packed W1 root trajectory + generated digest) fits an 8K engine. Default DigestSpec
    # packs 24576 in + 2048 out (~27.6K engine); --digest_input_budget 6144 -> ~8K total.
    if getattr(args, "digest_input_budget", None):
        spec = replace(spec, digest=replace(spec.digest, input_context_budget=args.digest_input_budget))
    if not args.bare_start_context:
        return spec
    if args.start_context_path:
        raise SystemExit("--bare_start_context cannot be combined with --start_context_path")
    if args.chain_links != 1:
        raise SystemExit("--bare_start_context is only valid for a single-window run")
    if spec.start_context.kind != "rolling_cache":
        raise SystemExit(f"--bare_start_context expected a rolling-cache spec, got {spec.start_context.kind!r}")
    # A single-window bare run has no prior window, so the digest has no behavioral role. Disable it
    # so both the context ceiling AND the behavior_id (built from this resolved spec) reflect the
    # run that actually executes.
    return replace(spec, start_context=StartContextSpec(), digest=replace(spec.digest, enabled=False))


def load_start_context(args, spec: HarnessSpec, dataset) -> tuple[dict[str, str], dict]:
    """Load and validate the model-visible opening context, then describe it for run identity."""
    path = args.start_context_path
    raw: dict = {}
    if path:
        try:
            loaded = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise SystemExit(f"cannot load start-context sidecar {path}: {exc}") from exc
        if not isinstance(loaded, dict):
            raise SystemExit(f"start-context sidecar {path} must be a JSON object")
        raw = {str(k): v for k, v in loaded.items()}
        bad_values = [key for key, value in raw.items() if not isinstance(value, str) or not value.strip()]
        if bad_values:
            raise SystemExit(
                f"start-context sidecar has {len(bad_values)} empty/non-string values, e.g. {bad_values[:5]}"
            )

    expected = {str(row["problem_id"]) for row in dataset}
    actual = set(raw)
    if args.require_start_context_coverage:
        if spec.start_context.kind != "rolling_cache":
            raise SystemExit("--require_start_context_coverage needs a rolling-cache effective spec")
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        if missing or extra:
            raise SystemExit(
                "start-context sidecar coverage differs from the dataset: "
                f"missing={len(missing)} {missing[:5]}, extra={len(extra)} {extra[:5]}"
            )

    identity = {
        "mode": spec.start_context.kind,
        "coverage_required": bool(args.require_start_context_coverage),
        "sidecar": (
            {
                "path": str(path.resolve()),
                "sha256": _sha256_file(path),
                "key_count": len(actual),
                "key_set_sha256": _sha256_str(_canonical(sorted(actual))),
            }
            if path
            else None
        ),
    }
    return raw, identity


def _spliced_subagent_prompt_identity(args) -> dict:
    """Identity of the training subagent prompt files the splice overrides onto the compiled
    harness. `spec.behavior_id()` hashes only the COMPILER-DEFAULT prompts, so without this a change
    to either .txt would leave the manifest identity unchanged and a worker could resume into shards
    generated with different prompts. A .txt edit necessarily changes its sha256, so hashing
    the override bytes is sufficient; no re-compile is needed (keeps the compile lazy on the chain
    path). None when the flag is unset, so runs that don't splice keep their current identity."""
    out = {}
    for role in ("solve", "report"):
        p = getattr(args, f"subagent_{role}_prompt_path", None)
        out[role] = {"path": str(Path(p).resolve()), "sha256": _sha256_file(Path(p))} if p else None
    return out


def build_manifest(args, spec: HarnessSpec, dataset, chunks, start_context_identity: dict | None = None) -> dict:
    """Assemble the run manifest. `identity` is the EXACT-compare block; `coverage` and the
    top-level informational fields are additive (finalize_meta may read coverage)."""
    # behavior_id hashes all behavior-affecting fields plus compiled prompts. The effective
    # W1 bare-start spec and W2 rolling-cache spec therefore cannot collide on resume.
    behavior_id = spec.behavior_id()
    spec_dict_sha = _sha256_str(_canonical(spec.to_dict()))

    if args.backend == "vllm":
        root_model, root_tok = args.model_path, (args.tokenizer_path or args.model_path)
        sub_model = args.subagent_model_path
        sub_tok = args.subagent_tokenizer_path or args.subagent_model_path
    else:
        root_model = args.model_id
        root_tok = args.tokenizer_path or "Qwen/Qwen3-4B-Instruct-2507"
        sub_model = args.subagent_model_id
        sub_tok = args.subagent_tokenizer_path or args.tokenizer_path

    problem_ids = [d["problem_id"] for d in dataset]
    chain_links = max(int(args.chain_links), 1)
    identity = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "backend": args.backend,
        "dataset": {
            "sha256": _sha256_file(args.dataset_path),
            "num_problems": len(dataset),
            "problem_order_hash": _sha256_str(_canonical(problem_ids)),
        },
        "model": {
            "root_model": root_model,
            "root_tokenizer": root_tok,
            "subagent_model": sub_model,
            "subagent_tokenizer": sub_tok,
            "model_tag": args.model_tag,
            "subagent_model_tag": args.subagent_model_tag,
            "region": args.region if args.backend == "bedrock" else None,
        },
        "spec": _spec_identity(args, spec, behavior_id, spec_dict_sha, chain_links),
        "start_context": start_context_identity
        or {
            "mode": spec.start_context.kind,
            "coverage_required": False,
            "sidecar": None,
        },
        "generation": {
            "n": args.n,
            "seed": args.seed,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "min_p": args.min_p,
            "use_think_tags": bool(args.use_think_tags),
            "thinking": args.thinking,
            "send_sampling": bool(args.send_sampling),
            "rollout_id_offset": args.rollout_id_offset,
            "min_new_tokens": args.min_new_tokens,
            "eos_reserve": args.eos_reserve,
            "context_overflow_policy": args.context_overflow_policy,
            "subagent_report_context_policy": args.subagent_report_context_policy,
        },
        "budgets": _resolved_budgets(args, spec),
        "sharding": {"chunk_size": args.chunk_size, "num_chunks": len(chunks)},
    }
    coverage = {
        "expected_chunks": [
            {
                "ci": ci,
                "start": s,
                "end": e,
                "problem_ids": problem_ids[s:e],
                "expected_records": (e - s) * args.n * chain_links,
            }
            for ci, s, e in chunks
        ]
    }
    return {
        "identity": identity,
        "identity_hash": _sha256_str(_canonical(identity)),
        "coverage": coverage,
        "created_utc": time.time(),
        "created_by": f"generate_meta worker={args.worker_id}",
    }


def _diff_identity(old: dict, new: dict, prefix: str = "") -> list:
    """Recursively list (path, old, new) for every field that differs."""
    diffs = []
    keys = set(old) | set(new)
    for k in sorted(keys, key=str):
        po, pn = old.get(k, "<absent>"), new.get(k, "<absent>")
        path = f"{prefix}{k}"
        if isinstance(po, dict) and isinstance(pn, dict):
            diffs += _diff_identity(po, pn, prefix=f"{path}.")
        elif po != pn:
            diffs.append((path, po, pn))
    return diffs


def _write_json_atomic(path: Path, obj) -> None:
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def validate_shards(shard_dir: Path, manifest: dict, fail_closed: bool, log=print) -> list:
    """Check existing chunk_*.jsonl against the manifest coverage.

    Hard problems (unknown chunk index, a record whose problem_id is not expected for that
    chunk, or a non-exact record count) mean incompatible/mixed data -> raised when fail_closed.
    Chunk writes are atomic, so a present short/long shard is corrupt rather than resumable; the
    worker skips present shard files and therefore cannot repair one in place."""
    cov = {c["ci"]: c for c in manifest.get("coverage", {}).get("expected_chunks", [])}
    hard = []
    for sp in sorted(shard_dir.glob("chunk_*.jsonl")):
        try:
            ci = int(sp.stem.split("_")[1])
        except (IndexError, ValueError):
            hard.append(f"{sp.name}: unparseable chunk index")
            continue
        if ci not in cov:
            hard.append(f"{sp.name}: chunk index {ci} is outside expected range")
            continue
        expected_pids = set(cov[ci]["problem_ids"])
        n = 0
        with sp.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                n += 1
                pid = str(json.loads(line).get("problem_id"))
                if pid not in expected_pids:
                    hard.append(f"{sp.name}: record problem_id {pid!r} not expected for chunk {ci}")
                    break
        if n != cov[ci]["expected_records"]:
            hard.append(
                f"{sp.name}: {n} records != expected {cov[ci]['expected_records']} "
                "(present shards are skipped; use a fresh OUT_DIR or remove this shard explicitly)"
            )
    if hard:
        msg = "existing shards are incompatible with the run manifest:\n  " + "\n  ".join(hard)
        if fail_closed:
            raise SystemExit("[manifest] " + msg + "\nPick a NEW OUT_DIR.")
        log("[manifest] WARNING (legacy dir) " + msg)
    return hard


def check_or_write_manifest(shard_dir: Path, manifest: dict, log=print) -> Path:
    """Run-manifest gate. Manifest lives in the shard dir's PARENT (finalize_meta reads it there).

    - present + identity matches  -> validate shards (fail closed), reuse.
    - present + identity differs   -> FAIL CLOSED (mixing incompatible runs).
    - absent + shards exist        -> LEGACY dir: adopt current config, warn, validate (warn only).
    - absent + fresh               -> write manifest, proceed.
    """
    manifest_path = shard_dir.parent / MANIFEST_NAME
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        diffs = _diff_identity(existing.get("identity", {}), manifest["identity"])
        if diffs:
            lines = "\n  ".join(f"{p}: manifest={o!r} vs requested={n!r}" for p, o, n in diffs)
            raise SystemExit(
                f"[manifest] {manifest_path} was written for a DIFFERENT run:\n  {lines}\n"
                "Reusing this OUT_DIR would mix incompatible records. Pick a NEW OUT_DIR "
                "(or delete this one if the old data is disposable)."
            )
        log(f"[manifest] resume OK: identity matches {manifest_path}")
        validate_shards(shard_dir, existing, fail_closed=True, log=log)
        return manifest_path
    if any(shard_dir.glob("chunk_*.jsonl")):
        log(
            f"[manifest] WARNING: {shard_dir} has shards but no {MANIFEST_NAME}; treating as a "
            "legacy run and adopting the CURRENT config as authoritative (cannot verify the "
            "pre-existing shards were generated with it). Future resumes will be checked."
        )
        validate_shards(shard_dir, manifest, fail_closed=False, log=log)
    _write_json_atomic(manifest_path, manifest)
    log(f"[manifest] wrote {manifest_path} (identity_hash={manifest['identity_hash'][:12]})")
    return manifest_path


def _lease_path(claims_dir: Path, ci: int) -> Path:
    return claims_dir / f"chunk_{ci}.lease"


def acquire_lease(
    claims_dir: Path, ci: int, owner: str, now_fn=time.time, ttl: float = LEASE_TTL_S, *, steal: bool
) -> bool:
    """Acquire the lease for chunk ci. Returns True iff this owner now holds it.

    steal=False: succeed only if the lease does not exist (exclusive create) -> phase-1 claim.
    steal=True:  additionally take over a lease whose heartbeat is older than `ttl` (a
    demonstrably-stale/abandoned claim). A lease a live worker still heartbeats is NEVER stolen.
    now_fn is injectable so the expiry logic is deterministic under test."""
    path = _lease_path(claims_dir, ci)
    now = float(now_fn())
    lease = {"owner": owner, "acquired": now, "heartbeat": now}
    try:
        fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        pass
    else:
        with os.fdopen(fd, "w") as f:
            json.dump(lease, f)
        return True
    if not steal:
        return False
    try:
        cur = json.loads(path.read_text())
    except (OSError, ValueError):
        cur = None
    if cur is not None:
        hb = float(cur.get("heartbeat", cur.get("acquired", 0.0)))
        if now - hb <= ttl:
            return False  # live lease held by another worker -> do NOT steal
    # stale or unreadable: steal atomically, then confirm WE won any concurrent steal race.
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(json.dumps(lease))
    os.replace(tmp, path)
    try:
        back = json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    return back.get("owner") == owner and back.get("acquired") == now


def heartbeat_lease(claims_dir: Path, ci: int, owner: str, now_fn=time.time) -> bool:
    """Refresh our lease's heartbeat so live work is not mistaken for a stale claim."""
    path = _lease_path(claims_dir, ci)
    try:
        cur = json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    if cur.get("owner") != owner:
        return False
    cur["heartbeat"] = float(now_fn())
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(json.dumps(cur))
    os.replace(tmp, path)
    return True


def _run_with_heartbeat(do_one, ci: int, claims_dir: Path, owner: str, heartbeat: bool, interval: float) -> None:
    if not heartbeat:
        do_one(ci)
        return
    stop = threading.Event()

    def _beat():
        while not stop.wait(interval):
            heartbeat_lease(claims_dir, ci, owner)

    th = threading.Thread(target=_beat, daemon=True)
    th.start()
    try:
        do_one(ci)
    finally:
        stop.set()
        th.join(timeout=1.0)


class _RequestCounter:
    """Thread-safe backend-request counter shared across root+subagent generate_fns (--max_requests).
    One backend request == one (prompt, sample): each Bedrock generate_fn call expands to
    len(prompts)*n Converse requests, the same granularity the fixed worker's n_calls uses."""

    def __init__(self):
        self._n = 0
        self._lock = threading.Lock()

    def bump(self, k=1):
        with self._lock:
            self._n += k

    @property
    def n(self):
        with self._lock:
            return self._n


def _counting_fn(fn, counter):
    """Wrap a generate_fn so every call bumps the shared request counter (--max_requests)."""
    if fn is None:
        return None

    def wrapped(prompts, n, caps):
        counter.bump(len(prompts) * n)
        return fn(prompts, n, caps)

    return wrapped


def run_sharding(
    order,
    shard_path_fn,
    do_one,
    claims_dir: Path,
    owner: str,
    *,
    now_fn=time.time,
    sleep_fn=time.sleep,
    lease_ttl: float = LEASE_TTL_S,
    heartbeat_interval: float = HEARTBEAT_INTERVAL_S,
    heartbeat: bool = True,
    max_idle_polls: int = 240,
    stop_fn=None,
    log=lambda *_: None,
):
    """Two-phase lease-guarded sharding. Returns (n_done, n_stolen).

    Phase 1: claim free chunks (exclusive create). Phase 2: recover chunks that are still
    missing, stealing ONLY free/stale leases. If every remaining chunk is held by a LIVE lease
    we poll (its holder will either finish -> shard appears, or die -> its lease goes stale and
    becomes stealable), so the loop terminates. do_one/now_fn/sleep_fn are injectable for tests.

    stop_fn: optional predicate checked BETWEEN chunks (--max_requests). When it returns
    True we stop claiming/stealing new chunks — a chunk already started finishes so its shard
    stays atomic/complete for finalize's coverage check."""
    n_done = n_stolen = 0
    for ci in order:  # phase 1: claim-and-do (create only)
        if stop_fn is not None and stop_fn():
            log("request budget reached; stopping before next chunk (phase 1)")
            return n_done, n_stolen
        if shard_path_fn(ci).exists():
            continue
        if acquire_lease(claims_dir, ci, owner, now_fn, lease_ttl, steal=False):
            _run_with_heartbeat(do_one, ci, claims_dir, owner, heartbeat, heartbeat_interval)
            n_done += 1
    idle = 0
    prev_missing = None
    while True:  # phase 2: recover, steal only stale
        if stop_fn is not None and stop_fn():
            log("request budget reached; stopping recovery (phase 2)")
            break
        missing = [ci for ci in order if not shard_path_fn(ci).exists()]
        if not missing:
            break
        did_work = False
        for ci in missing:
            if stop_fn is not None and stop_fn():
                break
            if shard_path_fn(ci).exists():
                continue
            if acquire_lease(claims_dir, ci, owner, now_fn, lease_ttl, steal=True):
                _run_with_heartbeat(do_one, ci, claims_dir, owner, heartbeat, heartbeat_interval)
                n_stolen += 1
                did_work = True
        missing = [ci for ci in order if not shard_path_fn(ci).exists()]
        if not missing:
            break
        # Reset the idle counter on ANY progress — ours (did_work) or a peer's (the missing set
        # shrank). Only when nothing at all advances do we count toward the give-up cap.
        if did_work or missing != prev_missing:
            idle = 0
        else:
            idle += 1
            if idle > max_idle_polls:
                log("giving up: remaining chunks held by live leases past the poll cap")
                break
        prev_missing = missing
        sleep_fn(min(heartbeat_interval, lease_ttl))
    return n_done, n_stolen


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Meta-harness inference worker.")
    p.add_argument("--backend", choices=["vllm", "bedrock"], required=True)
    p.add_argument("--spec", type=str, required=True, help="spec name in library.SPECS")
    p.add_argument("--dataset_path", type=Path, required=True)
    p.add_argument("--shard_dir", type=Path, required=True)
    p.add_argument(
        "--start_context_path",
        type=Path,
        default=None,
        help="sidecar JSON {problem_id: prior-work block} (rl/scripts/digestion_perturb.py build)",
    )
    p.add_argument(
        "--bare_start_context",
        action="store_true",
        help="compile a rolling-cache spec with a bare problem opening for window 1",
    )
    p.add_argument(
        "--require_start_context_coverage",
        action="store_true",
        help="require a nonempty sidecar value for every dataset id and no extra keys",
    )
    p.add_argument(
        "--no_declare_strategy",
        action="store_true",
        help="compile with declare_strategy=False: no STRATEGY: line, no canonical ids in "
        "the menu, no choose-one instruction, and altapp/counterexample dropped",
    )
    p.add_argument(
        "--max_subagents",
        type=int,
        default=None,
        help="override the per-step subagent cap (spec.fanout upper bound). Changes BOTH "
        "the prompt wording and the runner's enforcement, since both read spec.fanout",
    )
    p.add_argument(
        "--depth",
        type=int,
        default=None,
        help="recursive delegation depth. 1 = current harness (subagents solve inline and "
        "report); 2 = each subagent runs the SAME harness one level down and its own "
        "subagents are the inline leaves. Prompt-neutral: changes only where the "
        "recursion stops, never a byte of any prompt",
    )
    # Splice the subagent turns from files instead of using the compiler's own templates. The two are
    # byte-identical at HEAD, pinned in both directions by tests/test_subagent_prompt_parity.py, so a
    # splice only changes the bytes when it points at a historical copy (e.g. one that still carries
    # the four trailing spaces stripped from the tracked files).
    p.add_argument(
        "--subagent_solve_prompt_path",
        type=Path,
        default=None,
        help="use these exact bytes for the subagent SOLVE turn (must contain {task}); "
        "for training-matched eval point at src/harness/prompts/subagent_solve_prompt.txt",
    )
    p.add_argument(
        "--subagent_report_prompt_path",
        type=Path,
        default=None,
        help="use these exact bytes for the subagent REPORT turn; "
        "for training-matched eval point at src/harness/prompts/subagent_report_prompt.txt",
    )
    p.add_argument("--chain_links", type=int, default=1, help=">1 runs chain mode: T digest-linked windows per rollout")
    p.add_argument(
        "--emit_final_digest",
        action="store_true",
        help="also digest the TERMINAL link (run_chain skips it by default: take_last never reads "
        "it). With --chain_links 1 this runs the one window through run_chain, so each record "
        "carries the digest the next window would open on -- how the digestion-training buffer is "
        "collected without paying for a second window.",
    )
    p.add_argument(
        "--ablate_digest",
        action="store_true",
        help="CONTROL for chain mode: still run (and record) every digester call, but hand "
        "the next link no task information. treatment - control isolates digest "
        "CONTENT from the extra attempt. See --ablate_mode.",
    )
    p.add_argument(
        "--ablate_mode",
        choices=("filler", "placeholder"),
        default="filler",
        help="how --ablate_digest removes the information. filler (default): a "
        "LENGTH-MATCHED information-free string, so prompt length / prefill / "
        "generation budget match the treatment (compute-matched). placeholder: the "
        "link-0 no-prior-work opening (runner.NO_PRIOR_WORK), which is ~9-13%% "
        "CHEAPER than the treatment and so is NOT compute-matched.",
    )
    # vLLM backend (ROOT / meta-agent turns)
    p.add_argument("--model_path", type=str, default=None)
    p.add_argument("--tokenizer_path", type=str, default=None)
    p.add_argument("--tp_size", type=int, default=1)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    p.add_argument("--enforce_eager", action="store_true")
    # Bedrock backend (ROOT / meta-agent turns)
    p.add_argument("--model_id", type=str, default="us.anthropic.claude-sonnet-5")
    p.add_argument("--region", type=str, default=os.environ.get("AWS_REGION", "us-east-2"))
    p.add_argument("--send_sampling", action="store_true")
    p.add_argument("--thinking", type=str, default="disabled", choices=["disabled", "adaptive", "none"])
    p.add_argument("--max_concurrency", type=int, default=24)
    p.add_argument("--max_requests", type=int, default=0)
    # ---- PER-ROLE subagent model (optional): generate SUBAGENT solve/report turns with a
    # DIFFERENT model than the root. Must be the SAME backend as the root (vllm and boto3 live in
    # separate venvs; a process cannot host both). If unset, subagents reuse the root model.
    p.add_argument(
        "--subagent_model_id", type=str, default=None, help="Bedrock model id for SUBAGENT turns (same backend as root)"
    )
    p.add_argument(
        "--subagent_model_path",
        type=str,
        default=None,
        help="vLLM model path for SUBAGENT turns (needs a 2nd GPU; same backend)",
    )
    p.add_argument("--subagent_tokenizer_path", type=str, default=None)
    p.add_argument(
        "--subagent_model_tag",
        type=str,
        default="",
        help="model tag stamped on subagent records when a per-role model is used",
    )
    p.add_argument(
        "--subagent_region", type=str, default=None, help="Bedrock region for the subagent model (default: --region)"
    )
    p.add_argument("--subagent_thinking", type=str, default=None, choices=["disabled", "adaptive", "none"])
    p.add_argument(
        "--subagent_send_sampling", type=int, default=None, help="0/1 override; default: same as root --send_sampling"
    )
    p.add_argument("--subagent_tp_size", type=int, default=None)
    # sharding
    p.add_argument("--chunk_size", type=int, default=10)
    p.add_argument("--worker_id", type=int, default=0)
    p.add_argument("--num_workers", type=int, default=1)
    # generation
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_p", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=None)
    p.add_argument("--min_p", type=float, default=None)
    p.add_argument("--use_think_tags", action="store_true")
    p.add_argument("--model_tag", type=str, default="")
    p.add_argument("--rollout_id_offset", type=int, default=0)
    p.add_argument("--min_new_tokens", type=int, default=16)
    p.add_argument("--eos_reserve", type=int, default=2)
    p.add_argument(
        "--context_overflow_policy",
        choices=("tail", "error"),
        default="tail",
        help="legacy tail truncation or fail before an over-ceiling backend request",
    )
    p.add_argument(
        "--subagent_report_context_policy",
        choices=("none", "truncate_solve_tail"),
        default="none",
        help="opt-in Bedrock policy: preserve U1 and tail-truncate only the solve replay "
        "to subagent_solve_budget before the forced report turn",
    )
    # budget OVERRIDES (default: budgets come from the spec — compute parity)
    p.add_argument("--root_context_length", type=int, default=None)
    p.add_argument("--subagent_context_length", type=int, default=None)
    p.add_argument("--root_gen_cap", type=int, default=None)
    p.add_argument(
        "--digest_input_budget",
        type=int,
        default=None,
        help="override DigestSpec.input_context_budget (transcript packing cap); "
        "e.g. 6144 so system+transcript+2048 digest fits an 8192 engine",
    )
    p.add_argument("--subagent_solve_budget", type=int, default=None)
    return p.parse_args()


# load_dataset is imported from harness/dataset_io (above): it preserves answer_schema onto every
# record so evaluation.grade_records uses the dataset-declared rule rather than falling back to
# plain math_verify (which mis-grades e.g. ordered_pair / unordered_set / aime_integer_3digit, where
# \boxed{4} would grade TRUE against gold 004). Keeping one loader means the field set can't drift.


def chunk_bounds(num: int, size: int):
    return [(c, s, min(s + size, num)) for c, s in enumerate(range(0, num, size))]


def write_shard_atomic(shard_path: Path, records):
    tmp = shard_path.with_name(f"{shard_path.name}.tmp.{os.getpid()}")
    with tmp.open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, shard_path)


def _ctx_ceiling(args, spec: HarnessSpec) -> int:
    max_ctx = max(
        args.root_context_length or spec.root_context_length,
        args.subagent_context_length or spec.subagent_context_length,
    )
    # The digester only runs BETWEEN windows, so at one link its budget is not part of the execution
    # plan (counting it would ask an 8K model for 26,624 tokens). --emit_final_digest runs the
    # digester at one link, so then the ceiling has to cover its budget too.
    _digests = (getattr(args, "chain_links", 1) or 1) > 1 or getattr(args, "emit_final_digest", False)
    if spec.digest.enabled and _digests:
        # digester prompt (system + wrapper + problem + transcript) is bounded by
        # input_context_budget as a WHOLE (run_digest reserves overhead before packing), so the
        # engine needs input_context_budget (full prompt) + gen_cap (digest output).
        max_ctx = max(max_ctx, spec.digest.input_context_budget + spec.digest.gen_cap)
    return max_ctx


def _model_max_ctx(model_path) -> int | None:
    """The model's own context ceiling from its config.json (max_position_embeddings), or None if it
    cannot be read. Cheap: reads config only, not weights."""
    try:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        n = getattr(cfg, "max_position_embeddings", None)
        return int(n) if n else None
    except Exception:
        return None


def _build_vllm(model_path, tok_path, tp_size, max_ctx, args):
    import vllm
    from transformers import AutoTokenizer

    from generate import make_vllm_generate_fn  # harness/generate.py

    # fail preflight (before the expensive engine init) if the requested context exceeds what the
    # model declares. vLLM would otherwise raise deep in initialization; this names the actual numbers.
    model_max = _model_max_ctx(model_path)
    if model_max is not None and max_ctx > model_max:
        raise SystemExit(
            f"requested context {max_ctx} exceeds {model_path} max_position_embeddings {model_max}. "
            f"For a single-window run pass --bare_start_context (disables the digest, which is what "
            f"inflates the ceiling to input_context_budget + gen_cap), or lower --root_context_length / "
            f"--subagent_context_length / --digest_input_budget."
        )
    tokenizer = AutoTokenizer.from_pretrained(tok_path)
    llm = vllm.LLM(
        model=model_path,
        tokenizer=tok_path,
        dtype="bfloat16",
        tensor_parallel_size=tp_size,
        seed=args.seed,
        enforce_eager=args.enforce_eager,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=max_ctx,
        trust_remote_code=True,
    )
    base_sp = vllm.SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k if args.top_k is not None else -1,
        min_p=args.min_p or 0.0,
        seed=args.seed,
    )
    gen_fn = make_vllm_generate_fn(llm, base_sp)
    # ALWAYS decorrelate, not just in chain mode. The n=1 defect described in
    # _decorrelate_request_seeds is NOT chain-specific: every subagent solve/report call is n=1
    # (fixed.py `_run_subagents`), so in the single-window path too a root that sends the SAME task
    # to k subagents gets k byte-identical replays of one sample. On one trained checkpoint, 91% of
    # rollouts sent >=2 identical round-1 tasks and 48% of those pairs came back byte-identical,
    # which turns a 3-subagent ensemble into 1 sample and shuts off disagreement resolution.
    gen_fn = _decorrelate_request_seeds(llm, gen_fn, base_sp, args.seed)
    return gen_fn, tokenizer


def _decorrelate_request_seeds(llm, gen_fn, base_sp, root_seed):
    """Give every n=1 request its own seed so identical prompts still sample apart.

    ⚠️ TRAP: with n==1 vLLM skips ParentRequest, so `child_sampling_params.seed = seed + index` --
    the only thing that decorrelates same-prompt samples -- never runs. Every n=1 request then keeps
    the single fixed `--seed` and byte-identical prompts replay ONE sample. Both n=1 paths are hit:
    chain links > 0, and every subagent solve/report turn.

    The seed is a pure function of (root_seed, the request's own prompt text, its rank among
    identical prompts in the batch). Keying on the prompt rather than on a call counter is what keeps
    the run reproducible AND shard-order independent across --num_workers changes and resumes.

    Eval-only: training samples at temperature 1.0 with no per-request seed, so its duplicates
    already diverge. Throughput is unchanged -- one generate() call, only the SamplingParams differ.
    """

    def wrapped(prompts, n, max_tokens_per_prompt):
        assert len(max_tokens_per_prompt) == len(prompts)
        if n != 1:
            # n>1 already gets per-child seeds from vLLM's ParentRequest fan-out; leave it alone.
            return gen_fn(prompts, n, max_tokens_per_prompt)
        seen = Counter()
        sp_list = []
        for prompt, max_toks in zip(prompts, max_tokens_per_prompt):
            digest = hashlib.sha1(prompt.encode()).digest()
            rank = seen[prompt]
            seen[prompt] += 1
            sp = base_sp.clone()
            sp.n = 1
            sp.max_tokens = max_toks
            sp.seed = (root_seed + int.from_bytes(digest[:4], "big") + 1_000_003 * rank) % (2**31 - 1)
            sp_list.append(sp)
        outputs = llm.generate(prompts, sp_list)
        return [o.text for req_out in outputs for o in req_out.outputs]

    return wrapped


def _build_bedrock(model_id, tok_path, region, thinking, send_sampling, args):
    from transformers import AutoTokenizer

    from generate_bedrock import BedrockGenerator  # harness/generate_bedrock.py

    tokenizer = AutoTokenizer.from_pretrained(tok_path or "Qwen/Qwen3-4B-Instruct-2507")
    backend = BedrockGenerator(
        model_id=model_id,
        region=region,
        temperature=args.temperature,
        top_p=args.top_p,
        max_concurrency=args.max_concurrency,
        send_sampling=send_sampling,
        thinking=(None if thinking == "none" else thinking),
        top_k=args.top_k,
        min_p=args.min_p,
    )
    return backend.generate_fn, tokenizer


def build_backend(args, spec: HarnessSpec):
    """Returns (root_fn, root_tok, sub_fn, sub_tok). sub_* are None unless a per-role subagent
    model was requested. Imports are lazy: vllm and boto3 live in different venvs
    (.venv_unified vs .venv-bedrock), so the subagent model MUST share the root's backend."""
    max_ctx = _ctx_ceiling(args, spec)
    sub_requested = bool(args.subagent_model_id or args.subagent_model_path)

    if args.backend == "vllm":
        assert args.model_path, "--model_path required for vllm backend"
        if args.subagent_model_id:
            raise SystemExit(
                "--subagent_model_id is a Bedrock id but --backend=vllm; use "
                "--subagent_model_path for a per-role vLLM subagent model."
            )
        root_fn, root_tok = _build_vllm(
            args.model_path, args.tokenizer_path or args.model_path, args.tp_size, max_ctx, args
        )
        if not sub_requested:
            return root_fn, root_tok, None, None
        sub_fn, sub_tok = _build_vllm(
            args.subagent_model_path,
            args.subagent_tokenizer_path or args.subagent_model_path,
            args.subagent_tp_size or args.tp_size,
            max_ctx,
            args,
        )
        return root_fn, root_tok, sub_fn, sub_tok

    # bedrock
    if args.subagent_model_path:
        raise SystemExit(
            "--subagent_model_path is a vLLM path but --backend=bedrock; use "
            "--subagent_model_id for a per-role Bedrock subagent model."
        )
    root_fn, root_tok = _build_bedrock(
        args.model_id, args.tokenizer_path, args.region, args.thinking, args.send_sampling, args
    )
    if not sub_requested:
        return root_fn, root_tok, None, None
    sub_send = bool(args.subagent_send_sampling) if args.subagent_send_sampling is not None else args.send_sampling
    sub_fn, sub_tok = _build_bedrock(
        args.subagent_model_id,
        args.subagent_tokenizer_path or args.tokenizer_path,
        args.subagent_region or args.region,
        args.subagent_thinking or args.thinking,
        sub_send,
        args,
    )
    return root_fn, root_tok, sub_fn, sub_tok


def compile_harness_with_training_prompts(spec: HarnessSpec, args: argparse.Namespace):
    """Compile the spec, overriding the subagent solve/report prompts with bytes read from files.

    The compiler's templates and src/harness/prompts/subagent_{solve,report}_prompt.txt are
    byte-identical at HEAD, so a splice only changes anything when it points at a historical copy.
    Pass neither flag to keep the compiler's own strings. Single-window only; the caller refuses the
    flags in chain mode before reaching here.
    """
    compiled = compile_spec(spec)
    solve_path = getattr(args, "subagent_solve_prompt_path", None)
    report_path = getattr(args, "subagent_report_prompt_path", None)
    if solve_path is None and report_path is None:
        return compiled
    kw = {}
    if solve_path is not None:
        solve_text = Path(solve_path).read_text()
        if "{task}" not in solve_text:
            raise SystemExit(f"subagent solve prompt {solve_path} has no {{task}} placeholder")
        kw["subagent_solve_template"] = solve_text
    if report_path is not None:
        kw["subagent_report_prompt"] = Path(report_path).read_text()
    return replace(compiled, **kw)


def run_worker(args: argparse.Namespace):
    spec = resolve_run_spec(args, library.get(args.spec))
    dataset = load_dataset(args.dataset_path)
    start_context_map, start_context_identity = load_start_context(args, spec, dataset)
    generate_fn, tokenizer, sub_fn, sub_tok = build_backend(args, spec)
    # Enforce --max_requests (a Bedrock cost guard): wrap both role fns in a shared thread-safe counter.
    req_counter = _RequestCounter()
    generate_fn = _counting_fn(generate_fn, req_counter)
    sub_fn = _counting_fn(sub_fn, req_counter)
    # The subagent model tag is what stamps `model` on subagent records; the actual routing is
    # decided by whether a per-role model was built (sub_fn). Tie the two together so records
    # cannot mislabel who generated them: require the tag iff a per-role subagent model exists.
    # A tag with no model would label root-generated subagents as the subagent model; a model with
    # no tag would leave per-role subagents unlabeled.
    if (sub_fn is not None) != bool(args.subagent_model_tag):
        if sub_fn is not None:
            raise SystemExit(
                "per-role subagent model requested but --subagent_model_tag is "
                "empty; set it so subagent records are labeled with their model."
            )
        raise SystemExit(
            "--subagent_model_tag was set but no per-role subagent model was built; "
            "pass --subagent_model_id (bedrock) or --subagent_model_path (vllm), or "
            "drop the tag."
        )
    if sub_fn is not None:
        root_model = args.model_path if args.backend == "vllm" else args.model_id
        sub_model = args.subagent_model_path if args.backend == "vllm" else args.subagent_model_id
        print(
            f"[per-role] root={root_model} tag={args.model_tag!r} | "
            f"subagent={sub_model} tag={args.subagent_model_tag!r}",
            flush=True,
        )

    if spec.start_context.kind != "none" and not start_context_map and spec.start_context.kind != "rolling_cache":
        raise SystemExit(f"spec {spec.name} needs --start_context_path (kind={spec.start_context.kind})")

    config = {k: v for k, v in vars(args).items() if v is not None}
    chunks = chunk_bounds(len(dataset), args.chunk_size)
    shard_dir = args.shard_dir
    claims_dir = shard_dir / ".claims"
    shard_dir.mkdir(parents=True, exist_ok=True)
    claims_dir.mkdir(parents=True, exist_ok=True)
    tag = f"worker={args.worker_id} spec={spec.name}({spec.spec_id()}) backend={args.backend}"
    print(f"[{tag}] {len(dataset)} problems, {len(chunks)} chunks", flush=True)

    # Pin/verify the immutable run manifest BEFORE any generation. Fails closed if this
    # OUT_DIR already holds a manifest for a different run; adopts the current config (with a
    # warning) for a legacy dir that has shards but no manifest.
    manifest = build_manifest(args, spec, dataset, chunks, start_context_identity=start_context_identity)
    check_or_write_manifest(shard_dir, manifest, log=lambda m: print(m, flush=True))

    # The splice is single-window only. Refuse the flags in chain mode rather than ignoring them: a
    # silent fallback to the compiler's templates would mis-score a run pinned to historical bytes.
    if (args.chain_links != 1 or args.emit_final_digest) and (
        args.subagent_solve_prompt_path is not None or args.subagent_report_prompt_path is not None
    ):
        raise SystemExit(
            "--subagent_{solve,report}_prompt_path is single-window only "
            "(the chain path is not used for the training-matched eval)"
        )

    # --ablate_digest only has meaning when something would have been folded forward. Refuse it on a
    # single-window run rather than silently producing a cell that LOOKS like a control but is not.
    if args.ablate_digest and args.chain_links <= 1:
        raise SystemExit(
            "--ablate_digest requires --chain_links > 1 (there is no digest to ablate in a single-window run)"
        )

    # --emit_final_digest routes even a one-window run through run_chain, so it inherits the chain path's
    # restrictions: no splice, no bare start, and no sidecar (link 0 always opens on NO_PRIOR_WORK).
    # Refuse the combinations here -- before any engine or manifest exists -- rather than dropping a flag.
    use_chain = args.chain_links > 1 or args.emit_final_digest
    if args.emit_final_digest:
        if args.bare_start_context or args.start_context_path:
            raise SystemExit(
                "--emit_final_digest runs the chain path: it cannot be combined with "
                "--bare_start_context or --start_context_path"
            )
        if spec.start_context.kind != "rolling_cache" or not spec.digest.enabled:
            raise SystemExit(
                f"--emit_final_digest needs a rolling-cache spec with the digest enabled; {spec.name} has "
                f"start_context={spec.start_context.kind!r} digest.enabled={spec.digest.enabled}"
            )

    if use_chain:
        import chain as chain_mod

        cspec = chain_mod.ChainSpec(
            name=f"{spec.name}_x{args.chain_links}",
            link_spec=spec,
            n_links=args.chain_links,
            ablate_digest=args.ablate_digest,
            ablate_mode=args.ablate_mode,
        )

        def do_batch(batch):
            per_problem = chain_mod.run_chain(
                cspec,
                batch,
                [generate_fn],
                tokenizer,
                config,
                subagent_generate_fn=sub_fn,
                subagent_tokenizer=sub_tok,
                emit_final_digest=args.emit_final_digest,
            )
            return [rec for recs in per_problem for rec in recs]
    else:
        # Splice the exact training subagent prompt bytes into the compiled harness so eval scores the
        # model on the byte-identical prompts it trained on. Compiled here (not above) so the chain path
        # above doesn't pay for a discarded compile — it re-compiles inside run_chain.
        compiled = compile_harness_with_training_prompts(spec, args)
        gen = MetaHarnessRolloutGenerator(
            spec,
            generate_fn,
            tokenizer,
            config,
            start_context_map=start_context_map,
            _compiled=compiled,
            subagent_generate_fn=sub_fn,
            subagent_tokenizer=sub_tok,
        )
        # Log one exact wrapped request per phase (worker 0), as generate.py does.
        if args.worker_id == 0:
            log_path = shard_dir.parent / f"{args.dataset_path.stem}.{spec.name}.requests.txt"
            seen = set()

            def request_logger(phase, prompts, caps, n):
                if phase in seen or not prompts:
                    return
                seen.add(phase)
                with open(log_path, "a") as f:
                    f.write(
                        f"{'=' * 80}\nPHASE: {phase} (n={n}, max_new={caps[0]})\n{'-' * 80}\n{prompts[0]}\n[[END]]\n\n"
                    )

            log_path.write_text(f"# spec={spec.name} id={spec.spec_id()} backend={args.backend}\n\n")
            gen.request_logger = request_logger

        def do_batch(batch):
            return [st.to_record() for st in gen.generate_rollouts(batch)]

    def shard_path(ci):
        return shard_dir / f"chunk_{ci}.jsonl"

    def do_chunk(ci):
        _, s, e = chunks[ci]
        records = do_batch(dataset[s:e])
        write_shard_atomic(shard_path(ci), records)
        print(f"[{tag}] chunk {ci} [{s},{e}) -> {len(records)} records", flush=True)

    order = list(range(len(chunks)))
    if args.num_workers > 1 and chunks:
        off = args.worker_id % len(chunks)
        order = order[off:] + order[:off]

    # Expiring leases (owner + timestamp + heartbeat). Phase 2 recovers a missing chunk only
    # by stealing a FREE or STALE lease; a chunk a live worker still heartbeats is left to it, so
    # two workers never redo the same stochastic generation.
    owner = f"w{args.worker_id}:pid{os.getpid()}:{platform.node()}"
    stop_fn = None
    if args.max_requests:

        def stop_fn():
            if req_counter.n >= args.max_requests:
                print(
                    f"[{tag}] max_requests={args.max_requests} reached ({req_counter.n} backend requests)", flush=True
                )
                return True
            return False

    n_done, n_stolen = run_sharding(
        order,
        shard_path,
        do_chunk,
        claims_dir,
        owner,
        # Keep leases live even for an initially single-worker run: additional credential workers
        # may be attached later, and must not steal a long in-flight chunk from that first worker.
        heartbeat=True,
        stop_fn=stop_fn,
        log=lambda m: print(f"[{tag}] {m}", flush=True),
    )
    print(f"[{tag}] DONE: {n_done} chunks, {n_stolen} stolen.", flush=True)


if __name__ == "__main__":
    run_worker(parse_args())
