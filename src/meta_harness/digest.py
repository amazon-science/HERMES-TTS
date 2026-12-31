"""Standalone digest generation, decoupled from rollout collection.

`chain.run_digest` only runs inside `chain.run_chain`, so a single-window run emits no digest unless
generate_meta.py --emit_final_digest is set. This module reads FINISHED offline rollout records (any
single-window JSONL from generate_meta.py + finalize_meta.py) and digests each one with a chosen
model, which need not be the model that generated the rollout.

Each output record is the input record plus four keys; `chain` has the same fields chain.py attaches:
    rec["digest"] = {text, digest_id, template_id, model, truncated_input, token accounting}
    rec["chain"]  = {chain_id, link_index: 0, incoming_digest_id: "", incoming_digest}
    rec["source_key"], rec["source_content_hash"]  (resume identity and conflict check)

The digest summarizes ONLY the episode's ROOT CONTEXT (root turns + the subagent reports the root
received), as chain.pack_transcript defines it. Choosing WHICH records to digest is the caller's
job: pre-filter the input JSONL, since this module digests every record it is given.

Usage (never run vLLM on a login node — launch through your scheduler):
  python3 digest.py --backend bedrock --model_id deepseek.v3.2 --model_tag deepseek-v3.2 \
      --thinking none --input outputs/w1/*.jsonl --output outputs/w1_digests.jsonl
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List

_HERE = Path(__file__).resolve().parent
_INFERENCE = _HERE.parent / "harness"
sys.path.insert(0, str(_HERE))
sys.path.insert(1, str(_INFERENCE))

from chain import pack_transcript  # canonical root-context packer
from compiler import DIGEST_TEMPLATES
from runner import NO_PRIOR_WORK
from runner import fill as _fill
from spec import DigestSpec

GenerateFn = Callable[[List[str], int, List[int]], List[str]]


# --------------------------------------------------------------------------- pure core


def _digest_prompt(
    record: Dict[str, Any],
    previous_digest: str,
    digest_spec: DigestSpec,
    tokenizer: Any,
    use_think_tags: bool,
    total_context_length: int = 0,
    eos_reserve: int = 2,
):
    """Build one digester prompt, optionally enforcing a full-request context ceiling."""
    tpl = DIGEST_TEMPLATES[digest_spec.template_id]

    def token_len(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    def render(transcript_budget: int):
        transcript = pack_transcript(record, token_len, transcript_budget)
        user = _fill(
            tpl["user"],
            problem=record["problem"],
            previous_digest=previous_digest or NO_PRIOR_WORK,
            transcript=transcript,
        )
        prompt = tokenizer.apply_chat_template(
            [{"role": "system", "content": tpl["system"]}, {"role": "user", "content": user}],
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=use_think_tags,
        )
        return prompt, transcript

    transcript_budget = digest_spec.input_context_budget
    prompt, transcript = render(transcript_budget)
    if total_context_length:
        max_prompt_tokens = total_context_length - digest_spec.gen_cap - eos_reserve
        if max_prompt_tokens <= 0:
            raise ValueError(
                f"digest total_context_length={total_context_length} leaves no prompt budget "
                f"after gen_cap={digest_spec.gen_cap} and eos_reserve={eos_reserve}"
            )
        if token_len(prompt) > max_prompt_tokens:
            # Search the largest transcript packing budget whose fully rendered chat request fits.
            lo, hi = 0, transcript_budget
            best = None
            while lo <= hi:
                mid = (lo + hi) // 2
                candidate_prompt, candidate_transcript = render(mid)
                if token_len(candidate_prompt) <= max_prompt_tokens:
                    best = (mid, candidate_prompt, candidate_transcript)
                    lo = mid + 1
                else:
                    hi = mid - 1
            if best is None:
                empty_prompt, _ = render(0)
                raise ValueError(
                    "digest problem/template overhead exceeds the total context ceiling: "
                    f"prompt_tokens={token_len(empty_prompt)}, max_prompt_tokens={max_prompt_tokens}"
                )
            transcript_budget, prompt, transcript = best

    prompt_tokens = token_len(prompt)
    if total_context_length and prompt_tokens + digest_spec.gen_cap + eos_reserve > total_context_length:
        raise AssertionError("digest request exceeds its total context ceiling")
    info = {
        "truncated_input": "[transcript truncated" in transcript,
        "prompt_tokens": prompt_tokens,
        "transcript_budget": transcript_budget,
        "gen_cap": digest_spec.gen_cap,
        "total_context_length": total_context_length or None,
        "eos_reserve": eos_reserve,
    }
    return prompt, info


def _chain_id(rec: Dict[str, Any]) -> str:
    """Legacy display chain_id stamped on single-window digest records (model:problem:rollout).

    Kept in this shape for downstream consumers. This is NOT the resume identity: it omits the spec
    and chain link (see _identity_key)."""
    return f"{rec.get('model', '')}:{rec.get('problem_id')}:{rec.get('rollout_id', 0)}"


def _source_content_hash(rec: Dict[str, Any]) -> str:
    """Hash the source ROLLOUT view a digest is derived from (root messages + subagents).

    Excludes the digest/chain/source_key this module writes, so re-reading a digested record
    yields the SAME hash as its pristine input. Two records with the same provenance identity but
    a different content hash are a genuine conflict (mixed/corrupt data), never a re-digest."""
    view = {
        "problem": rec.get("problem"),
        "root": rec.get("root"),
        "subagents": rec.get("subagents"),
        "reward_list": rec.get("reward_list"),
    }
    return hashlib.sha1(json.dumps(view, sort_keys=True).encode()).hexdigest()[:16]


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _digest_run_identity(args: argparse.Namespace) -> Dict[str, Any]:
    source_paths = []
    for pattern in args.input:
        source_paths.extend(Path(path).resolve() for path in sorted(glob.glob(pattern)))
    return {
        "schema_version": 1,
        "backend": args.backend,
        "model": {
            "model_id": args.model_id,
            "model_path": args.model_path,
            "model_tag": args.model_tag,
            "tokenizer_estimator": (args.tokenizer_path or args.model_path or "Qwen/Qwen3-4B-Instruct-2507"),
            "region": args.region if args.backend == "bedrock" else None,
            "thinking": args.thinking,
            "send_sampling": bool(args.send_sampling),
            "use_think_tags": bool(args.use_think_tags),
        },
        "digest": {
            "template_id": args.template_id,
            "gen_cap": args.gen_cap,
            "input_context_budget": args.input_context_budget,
            "total_context_length": args.total_context_length,
            "eos_reserve": args.eos_reserve,
        },
        "sampling": {
            "seed": args.seed,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "min_p": args.min_p,
        },
        "sources": [{"path": str(path), "sha256": _file_sha256(path)} for path in source_paths],
    }


def _check_or_write_run_manifest(args: argparse.Namespace) -> Path:
    manifest_path = args.output.with_suffix(args.output.suffix + ".run_manifest.json")
    identity = _digest_run_identity(args)
    manifest = {
        "identity": identity,
        "identity_hash": hashlib.sha256(
            json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
    }
    if args.resume and args.output.exists() and not manifest_path.exists():
        raise SystemExit(f"[digest] refusing resume: {args.output} exists without {manifest_path}")
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        if existing.get("identity") != identity:
            raise SystemExit(f"[digest] run identity differs from {manifest_path}; use a fresh OUTPUT")
        return manifest_path
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = manifest_path.with_name(f"{manifest_path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    os.replace(tmp, manifest_path)
    return manifest_path


def _identity_key(rec: Dict[str, Any]) -> str:
    """FULL immutable PROVENANCE identity of a source rollout, used as the resume key.

    Spec and chain link MUST be in the key: without them a combined multi-spec digest collapses
    distinct harness trajectories that share a problem and rollout id. A record digested by an
    earlier pass carries its identity in ``rec['source_key']`` and we return that verbatim, so
    resume is stable regardless of the synthetic chain field this module writes back. Legacy records
    recompute from their own fields, absent components contributing "". Content is deliberately NOT
    in the identity — it is the conflict check (see _source_content_hash)."""
    stamped = rec.get("source_key")
    if stamped:
        return stamped
    h = rec.get("harness") or {}
    ch = rec.get("chain") or {}
    ident = {
        "run_id": str(rec.get("run_id", "")),
        "behavior_id": str(h.get("behavior_id", "")),
        "spec_id": str(h.get("spec_id", "")),
        "spec_name": str(h.get("name", "")),
        "model": str(rec.get("model", "")),
        "problem_id": str(rec.get("problem_id")),
        "rollout_id": rec.get("rollout_id", 0),
        "chain_id": str(ch.get("chain_id", "")),
        "link_index": ch.get("link_index", ""),
    }
    return json.dumps(ident, sort_keys=True, separators=(",", ":"))


# Back-compat alias: the module used to expose _record_key for the resume identity.
_record_key = _identity_key


def digest_records(
    records: List[Dict[str, Any]],
    generate_fn: GenerateFn,
    tokenizer: Any,
    digest_spec: DigestSpec,
    use_think_tags: bool = False,
    digest_model_tag: str = "",
    total_context_length: int = 0,
    eos_reserve: int = 2,
    tokenizer_estimator: str = "",
    require_backend_usage: bool = False,
) -> List[Dict[str, Any]]:
    """Digest a batch of finished rollout records in ONE generate_fn call.

    Returns the SAME record objects with `digest` and `chain` keys added. previous_digest is read
    from rec["chain"]["incoming_digest"] when present (chain records), else "" (single-window).
    Pure except for the generate_fn call: no IO, no globals."""
    if not records:
        return records
    prompts, budget_infos, prevs, idents, chain_ids = [], [], [], [], []
    for rec in records:
        prev = (rec.get("chain") or {}).get("incoming_digest", "")
        prevs.append(prev)
        # Capture identity + display chain_id from the SOURCE state, BEFORE this pass overwrites
        # rec["chain"] with the synthetic single-window chain block below.
        idents.append((_identity_key(rec), _source_content_hash(rec)))
        chain_ids.append((rec.get("chain") or {}).get("chain_id") or _chain_id(rec))
        p, budget_info = _digest_prompt(
            rec,
            prev,
            digest_spec,
            tokenizer,
            use_think_tags,
            total_context_length=total_context_length,
            eos_reserve=eos_reserve,
        )
        budget_info["prompt_sha256"] = hashlib.sha256(p.encode()).hexdigest()
        prompts.append(p)
        budget_infos.append(budget_info)
    caps = [digest_spec.gen_cap] * len(prompts)
    outs = generate_fn(prompts, 1, caps)  # one batched call; backend handles concurrency
    if len(outs) != len(records):
        raise RuntimeError(f"digest backend returned {len(outs)} outputs for {len(records)} records")
    for rec, out, budget_info, prev, (skey, chash), cid in zip(records, outs, budget_infos, prevs, idents, chain_ids):
        text = (out or "").strip()
        if not text:
            raise RuntimeError(f"digest backend returned empty text for source_key={skey[:160]}")
        output_tokens = len(tokenizer(text, add_special_tokens=False)["input_ids"])
        actual_total_tokens = budget_info["prompt_tokens"] + output_tokens + eos_reserve
        if total_context_length and actual_total_tokens > total_context_length:
            raise RuntimeError(
                "generated digest exceeds the local total context ceiling after re-tokenization: "
                f"prompt={budget_info['prompt_tokens']} + output={output_tokens} + "
                f"eos={eos_reserve} > {total_context_length}"
            )
        backend_input_tokens = getattr(out, "input_tokens", None)
        backend_output_tokens = getattr(out, "output_tokens", None)
        if require_backend_usage and not all(
            isinstance(value, int) and value > 0 for value in (backend_input_tokens, backend_output_tokens)
        ):
            raise RuntimeError("Bedrock digest response is missing exact input/output token usage")
        backend_total_tokens = (
            backend_input_tokens + backend_output_tokens + eos_reserve
            if isinstance(backend_input_tokens, int) and isinstance(backend_output_tokens, int)
            else None
        )
        if total_context_length and backend_total_tokens is not None and backend_total_tokens > total_context_length:
            raise RuntimeError(
                "generated digest exceeds the Bedrock total context ceiling: "
                f"input={backend_input_tokens} + output={backend_output_tokens} + "
                f"eos={eos_reserve} > {total_context_length}"
            )
        rec["digest"] = {
            "text": text,
            "digest_id": hashlib.sha1(text.encode()).hexdigest()[:12],
            "template_id": digest_spec.template_id,
            "model": digest_model_tag,
            "tokenizer_estimator": tokenizer_estimator,
            "output_tokens": output_tokens,
            "reserved_total_tokens": (budget_info["prompt_tokens"] + digest_spec.gen_cap + eos_reserve),
            "actual_total_tokens": actual_total_tokens,
            "backend_input_tokens": backend_input_tokens,
            "backend_output_tokens": backend_output_tokens,
            "backend_total_tokens": backend_total_tokens,
            **budget_info,
        }
        # Stamp the FULL immutable source identity + content hash so resume dedupes on real
        # provenance (not model:problem:rollout) and can reject a non-byte-identical collision.
        rec["source_key"] = skey
        rec["source_content_hash"] = chash
        rec["chain"] = {
            "chain_id": cid,  # legacy display id (model:problem:rollout) preserved
            "link_index": 0,
            "incoming_digest_id": "",
            "incoming_digest": prev or "",
        }
    return records


# --------------------------------------------------------------------------- IO + CLI


def load_records(patterns: Iterable[str]) -> List[Dict[str, Any]]:
    paths: List[Path] = []
    for pat in patterns:
        paths += [Path(p) for p in sorted(glob.glob(pat))]
    if not paths:
        raise SystemExit(f"no input files matched: {list(patterns)}")
    records: List[Dict[str, Any]] = []
    for p in paths:
        with p.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    return records


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Standalone digester over offline rollout records.")
    p.add_argument("--backend", choices=["vllm", "bedrock"], required=True)
    p.add_argument("--input", nargs="+", required=True, help="rollout JSONL(s); globs allowed")
    p.add_argument("--output", type=Path, required=True, help="enriched JSONL (records + digest)")
    p.add_argument("--resume", action="store_true", help="skip source rollouts already present in --output")
    p.add_argument(
        "--overwrite_digest", action="store_true", help="re-digest records that already carry a `digest` key"
    )
    # model
    p.add_argument("--model_path", type=str, default="")  # vllm
    p.add_argument("--model_id", type=str, default="")  # bedrock
    p.add_argument("--model_tag", type=str, default="", help="stamped into digest['model']")
    p.add_argument("--tokenizer_path", type=str, default="")
    p.add_argument("--region", type=str, default="us-east-2")
    p.add_argument("--thinking", choices=["disabled", "adaptive", "none"], default="none")
    p.add_argument("--send_sampling", action="store_true")
    p.add_argument("--use_think_tags", action="store_true")
    # digest budgets (default to DigestSpec defaults)
    _dd = DigestSpec(enabled=True)
    p.add_argument("--template_id", type=str, default=_dd.template_id)
    p.add_argument("--gen_cap", type=int, default=_dd.gen_cap)
    p.add_argument("--input_context_budget", type=int, default=_dd.input_context_budget)
    p.add_argument(
        "--total_context_length",
        type=int,
        default=0,
        help="full prompt + generated digest + EOS ceiling (0 disables; use 8192 for RFT)",
    )
    p.add_argument("--eos_reserve", type=int, default=2)
    # engine / sampling knobs (mirror generate_meta so _build_* can be reused)
    p.add_argument("--tp_size", type=int, default=1)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    p.add_argument("--enforce_eager", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_p", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=None)
    p.add_argument("--min_p", type=float, default=None)
    p.add_argument("--max_concurrency", type=int, default=32)
    p.add_argument("--chunk_size", type=int, default=64, help="records per incremental write (crash-safety)")
    return p.parse_args()


def _build_backend(args, max_ctx: int):
    """Reuse generate_meta's backend builders so digest and rollout share one code path."""
    from generate_meta import _build_bedrock, _build_vllm

    if args.backend == "vllm":
        if not args.model_path:
            raise SystemExit("--model_path required for --backend vllm")
        return _build_vllm(args.model_path, args.tokenizer_path or args.model_path, args.tp_size, max_ctx, args)
    if not args.model_id:
        raise SystemExit("--model_id required for --backend bedrock")
    return _build_bedrock(args.model_id, args.tokenizer_path, args.region, args.thinking, args.send_sampling, args)


def main() -> None:
    args = parse_args()
    digest_spec = DigestSpec(
        enabled=True, template_id=args.template_id, gen_cap=args.gen_cap, input_context_budget=args.input_context_budget
    )
    records = load_records(args.input)
    run_manifest = _check_or_write_run_manifest(args)
    print(f"[digest] run manifest: {run_manifest}", flush=True)

    # Dedupe on the FULL source identity, and NEVER silently last-write-wins. A same-identity
    # collision is allowed only when the source content is byte-identical (a genuine duplicate);
    # a same-identity/different-content pair is corruption and fails closed.
    done: Dict[str, Dict[str, Any]] = {}
    content: Dict[str, str] = {}

    def _stow(rec: Dict[str, Any], k: str) -> None:
        ch = _source_content_hash(rec)
        if k in content and content[k] != ch:
            raise SystemExit(
                "[digest] identity collision with DIFFERENT source content — refusing to "
                f"drop a record (last-write-wins would lose data):\n  identity={k}\n  "
                f"content {content[k]} vs {ch}. This means two distinct rollouts share a full "
                "provenance identity; fix the source data before digesting."
            )
        content[k] = ch
        done[k] = rec

    # resume: keep already-digested source rollouts, skip re-computing them
    if args.resume and args.output.exists():
        with args.output.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    _stow(r, _identity_key(r))

    todo = []
    for rec in records:
        k = _identity_key(rec)
        if args.resume and k in done:
            # already digested in a prior run: keep the resumed record, but verify the input we
            # are skipping is byte-identical (a differing content raises inside _stow).
            if _source_content_hash(rec) != content.get(k):
                _stow(rec, k)  # -> conflict SystemExit (same identity, different source)
            continue
        if rec.get("digest") and not args.overwrite_digest:
            _stow(rec, k)  # already carries a digest; keep as-is
            continue
        todo.append(rec)
    print(
        f"[digest] {len(records)} records, {len(done)} kept, {len(todo)} to digest "
        f"(model={args.model_tag or args.model_id or args.model_path}, "
        f"tpl={digest_spec.template_id}, gen_cap={digest_spec.gen_cap})",
        flush=True,
    )

    if todo:
        max_ctx = args.total_context_length or (digest_spec.input_context_budget + digest_spec.gen_cap + 1024)
        generate_fn, tokenizer = _build_backend(args, max_ctx)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        for i in range(0, len(todo), args.chunk_size):
            chunk = todo[i : i + args.chunk_size]
            digest_records(
                chunk,
                generate_fn,
                tokenizer,
                digest_spec,
                use_think_tags=args.use_think_tags,
                digest_model_tag=args.model_tag,
                total_context_length=args.total_context_length,
                eos_reserve=args.eos_reserve,
                tokenizer_estimator=(args.tokenizer_path or args.model_path or "Qwen/Qwen3-4B-Instruct-2507"),
                require_backend_usage=args.backend == "bedrock",
            )
            for rec in chunk:
                # after digest_records, _identity_key reads the stamped source_key (== the pre-
                # digest identity), so resume stays stable across passes.
                _stow(rec, _identity_key(rec))
            _write_all(args.output, done.values())  # atomic full rewrite each chunk
            print(f"[digest] {min(i + args.chunk_size, len(todo))}/{len(todo)} digested", flush=True)
    else:
        _write_all(args.output, done.values())
    n_trunc = sum(1 for r in done.values() if (r.get("digest") or {}).get("truncated_input"))
    print(f"[digest] DONE: {len(done)} records -> {args.output} ({n_trunc} truncated inputs)", flush=True)


def _write_all(path: Path, records) -> None:
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with tmp.open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, path)


if __name__ == "__main__":
    main()
