"""Bedrock (Claude) inference worker for the fixed 3-turn harness — reuses fixed.py unchanged.

Drives the SAME `fixed.FixedHarnessRolloutGenerator` as the vLLM worker (`generate.py`), so the
harness logic, per-step output budgets, accumulating root context and record schema are identical.
Only the injected `generate_fn` differs: it calls Amazon Bedrock's Converse API instead of a local
vLLM engine.

The harness hands `generate_fn` a rendered Qwen chat-template string plus a per-request output cap,
but Converse wants structured role/content messages — so `parse_qwen_template` round-trips the
string back to (system, messages) and the cap becomes `inferenceConfig.maxTokens`. Every generation
bound we use for Qwen is therefore honoured on Claude verbatim. The one approximation is that the
PROMPT side of the budget is measured with the Qwen tokenizer rather than Claude's. An estimate
suffices: the 8K budget is a constraint of the harness design, not Claude's ~200K context limit.

Auth: expects AWS_BEARER_TOKEN_BEDROCK in the environment (bedrock-runtime bearer auth) OR standard
IAM creds. Region from AWS_REGION. Concurrency is TPM-bounded on Bedrock (no local GPU); requests run
in a thread pool with exponential backoff on ThrottlingException.

Modes:
  --probe        : ramp concurrency with tiny calls to find the practical throughput ceiling, print, exit.
  (default)      : chunk-pull generation, same worker_common coordination/resume/steal as generate.py.

Never commit the bearer token. Run via the isolated .venv-bedrock (boto3).
"""

import argparse
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import boto3
from botocore.config import Config
from transformers import AutoTokenizer

from dataset_io import load_dataset
from fixed import FixedHarnessRolloutGenerator
from worker_common import chunk_bounds, prepare_shard_dir, run_chunks, worker_order, write_jsonl_atomic

# --------------------------------------------------------------------------- template <-> messages
_BLOCK_RE = re.compile(r"<\|im_start\|>(system|user|assistant)\n(.*?)<\|im_end\|>", re.DOTALL)


class GeneratedText(str):
    """String-compatible Bedrock output carrying the service's exact token accounting."""

    def __new__(cls, text, *, input_tokens=None, output_tokens=None):
        value = super().__new__(cls, text)
        value.input_tokens = input_tokens
        value.output_tokens = output_tokens
        return value


_RETRYABLE_ERROR_NAMES = {
    "ConnectTimeoutError",
    "ConnectionClosedError",
    "EndpointConnectionError",
    "HTTPClientError",
    "ProxyConnectionError",
    "ReadTimeoutError",
    "ResponseStreamingError",
    "SSLError",
}
_RETRYABLE_SERVICE_CODES = {
    "InternalFailure",
    "InternalServerException",
    "RequestTimeout",
    "RequestTimeoutException",
    "ServiceUnavailableException",
    "Throttling",
    "ThrottlingException",
    "TooManyRequestsException",
}


def _classify_retryable_error(error):
    """Return (retryable, throttle) for Bedrock and botocore failures."""
    name = type(error).__name__
    message = str(error)
    response = getattr(error, "response", {}) or {}
    code = str((response.get("Error") or {}).get("Code") or "")
    status = (response.get("ResponseMetadata") or {}).get("HTTPStatusCode")
    throttle = "Throttl" in name or "Throttl" in code or "TooManyRequests" in message or "TooManyRequests" in code
    retryable = (
        throttle
        or name in _RETRYABLE_ERROR_NAMES
        or code in _RETRYABLE_SERVICE_CODES
        or status in {429, 500, 502, 503, 504}
        or "ServiceUnavailable" in name
    )
    return retryable, throttle


def parse_qwen_template(rendered: str):
    """Round-trip a Qwen chat-template string back to (system_text, converse_messages).

    Converse takes the system prompt separately and messages as
    [{"role": "user"|"assistant", "content": [{"text": ...}]}]. We drop the trailing
    generation-prompt marker (`<|im_start|>assistant\\n` with no closing `<|im_end|>`) since that is
    just the cue to generate. Defensive: any leading fragment that is not a complete
    `<|im_start|>...<|im_end|>` block (e.g. from tail-truncation) is skipped.
    """
    system_text = ""
    messages = []
    for m in _BLOCK_RE.finditer(rendered):
        role, content = m.group(1), m.group(2)
        if role == "system":
            system_text = content
        else:
            # Converse REJECTS empty text content blocks ("text content blocks must be non-empty").
            # An upstream turn can be empty (e.g. a subagent solve that returned no text because it
            # hit maxTokens); that empty string becomes an assistant turn in the NEXT call's prompt.
            # Substitute a minimal placeholder so one empty generation can't poison the downstream
            # call. Harmless: it only affects what the model SEES as prior context, not our records.
            text = content if content.strip() else "(no response)"
            messages.append({"role": role, "content": [{"text": text}]})
    return system_text, messages


# --------------------------------------------------------------------------- Bedrock generate_fn
class BedrockGenerator:
    """Wraps bedrock-runtime.converse as a `generate_fn(prompts, n, max_tokens_per_prompt)`.

    Matches the harness contract: returns a flat list of len(prompts)*n texts, ordered
    [p0_s0..p0_s(n-1), p1_s0..]. Bedrock has no native n-sampling, so n>1 is expanded to n
    independent Converse calls per prompt. All (prompt, sample) calls in one generate_fn invocation
    run concurrently in a bounded thread pool with retry/backoff on throttling.
    """

    def __init__(
        self,
        model_id,
        region,
        temperature,
        top_p,
        max_concurrency,
        max_retries=8,
        base_backoff=2.0,
        send_sampling=False,
        thinking="disabled",
        top_k=None,
        min_p=None,
    ):
        self.model_id = model_id
        self.temperature = temperature
        self.top_p = top_p
        # top_k / min_p are not in Converse inferenceConfig; for models that support them (Qwen)
        # they go in additionalModelRequestFields. Only sent when send_sampling and non-None.
        self.top_k = top_k
        self.min_p = min_p
        # Sonnet 5 (and other newer reasoning models) REJECT temperature/topP in inferenceConfig
        # ("temperature is deprecated for this model"). Only send them when send_sampling=True
        # (older models). maxTokens is always sent — that carries the harness's per-step budget.
        self.send_sampling = send_sampling
        # Sonnet 5 runs ADAPTIVE thinking by default (hidden reasoningContent block emitted before
        # the text answer). For SFT-distillation trajectories we want ONLY the visible text (hidden
        # CoT can't be learned from and, worse, it consumes maxTokens so the answer can get
        # truncated to empty). `thinking="disabled"` turns it off via Converse's
        # additionalModelRequestFields; "adaptive" keeps the default. Non-Anthropic models: leave
        # unset (self.thinking=None) so we don't send an unsupported field.
        self.thinking = thinking
        self.max_retries = max_retries
        self.base_backoff = base_backoff
        # generous client-side timeouts; adaptive retry as a second layer under our own backoff.
        cfg = Config(
            region_name=region, retries={"max_attempts": 2, "mode": "adaptive"}, read_timeout=900, connect_timeout=60
        )
        self.client = boto3.client("bedrock-runtime", config=cfg)
        self.set_concurrency(max_concurrency)
        # lightweight telemetry
        self.n_calls = 0
        self.n_throttles = 0
        self.n_errors = 0
        self._lock = threading.Lock()

    def set_concurrency(self, max_concurrency):
        """Set the in-flight request limit, keeping the thread pool and the semaphore in step.

        Both matter: the semaphore throttles requests, and `generate_fn` sizes its pool from
        `max_concurrency`. Sizing the pool from the semaphore's FREE-permit count instead would
        collapse to one worker whenever two generate_fn calls overlap.
        """
        self.max_concurrency = max_concurrency
        self.sem = threading.Semaphore(max_concurrency)

    def _one_call(self, system_text, messages, max_tokens):
        """One Converse call with throttling backoff; hard failures abort the collection."""
        inf = {"maxTokens": int(max(1, max_tokens))}
        if self.send_sampling:
            inf["temperature"] = float(self.temperature)
            inf["topP"] = float(self.top_p)
        kwargs = {"modelId": self.model_id, "messages": messages, "inferenceConfig": inf}
        if system_text.strip():
            kwargs["system"] = [{"text": system_text}]
        # additionalModelRequestFields carries model-specific params Converse's inferenceConfig
        # lacks: Anthropic thinking control, and Qwen top_k/min_p.
        extra = {}
        if self.thinking in ("disabled", "adaptive"):
            extra["thinking"] = {"type": self.thinking}  # Anthropic only
        if self.send_sampling:
            if self.top_k is not None:
                extra["top_k"] = int(self.top_k)  # Qwen
            if self.min_p is not None:
                extra["min_p"] = float(self.min_p)  # Qwen
        if extra:
            kwargs["additionalModelRequestFields"] = extra
        delay = self.base_backoff
        for attempt in range(self.max_retries):
            err_name, err_msg, retryable, throttle = None, None, False, False
            with self.sem:
                try:
                    resp = self.client.converse(**kwargs)
                    with self._lock:
                        self.n_calls += 1
                    parts = resp["output"]["message"]["content"]
                    usage = resp.get("usage") or {}
                    return GeneratedText(
                        "".join(p.get("text", "") for p in parts),
                        input_tokens=usage.get("inputTokens"),
                        output_tokens=usage.get("outputTokens"),
                    )
                except Exception as e:  # noqa: BLE001 — classify by name (botocore ClientError etc.)
                    err_name, err_msg = type(e).__name__, str(e)
                    retryable, throttle = _classify_retryable_error(e)
                    with self._lock:
                        if throttle:
                            self.n_throttles += 1
                        else:
                            self.n_errors += 1
            # Validation and authorization failures are not transient.
            # An empty return would let callers write apparently complete corrupt shards, so fail.
            if not retryable:
                raise RuntimeError(f"Bedrock non-retryable error ({err_name}): {err_msg[:500]}")
            if attempt == self.max_retries - 1:
                raise RuntimeError(
                    f"Bedrock exhausted {self.max_retries} retryable attempts ({err_name}): {err_msg[:500]}"
                )
            # exponential backoff (outside the semaphore so we don't hold a slot while sleeping)
            time.sleep(delay)
            delay = min(delay * 2, 60.0)
        raise RuntimeError("Bedrock request exited retry loop without a response")

    def generate_fn(self, prompts, n, max_tokens_per_prompt):
        assert len(max_tokens_per_prompt) == len(prompts)
        # expand to flat (prompt_idx, sample_idx) jobs preserving [p0_s0..p0_s(n-1), p1_s0..] order
        jobs = []
        for pi, (prompt, cap) in enumerate(zip(prompts, max_tokens_per_prompt)):
            sys_text, msgs = parse_qwen_template(prompt)
            for _ in range(n):
                jobs.append((sys_text, msgs, cap))
        results = [""] * len(jobs)
        # thread pool sized to concurrency; the semaphore is the real throttle guard
        with ThreadPoolExecutor(max_workers=max(1, self.max_concurrency)) as pool:
            fut = {pool.submit(self._one_call, s, m, c): k for k, (s, m, c) in enumerate(jobs)}
            for f in as_completed(fut):
                results[fut[f]] = f.result()
        return results


# --------------------------------------------------------------------------- probe mode
def run_probe(gen: BedrockGenerator, tokenizer):
    """Ramp concurrency with tiny identical calls; report latency + where throttling starts."""
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Reply with exactly the single token: OK"}],
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=False,
    )
    print(f"[probe] model={gen.model_id} region={gen.client.meta.region_name}")
    for c in [1, 2, 4, 8, 16, 24, 32]:
        gen.set_concurrency(c)
        gen.n_calls = gen.n_throttles = gen.n_errors = 0
        t0 = time.time()
        out = gen.generate_fn([prompt] * c, 1, [16] * c)
        dt = time.time() - t0
        ok = sum(1 for o in out if o.strip())
        print(
            f"[probe] concurrency={c:>3} | wall={dt:5.1f}s | ok={ok}/{c} | "
            f"throttles={gen.n_throttles} errors={gen.n_errors}",
            flush=True,
        )
        if gen.n_throttles > 0:
            print(f"[probe] throttling began at concurrency={c}; practical ceiling ~= {max(1, c // 2)}–{c}")
            break
        time.sleep(2)
    print("[probe] done. Use a concurrency safely below the first throttling point.")


# --------------------------------------------------------------------------- CLI + worker
def parse_args():
    p = argparse.ArgumentParser(description="Bedrock (Claude) fixed-harness inference worker.")
    p.add_argument("--dataset_path", type=Path, required=("--probe" not in sys.argv))
    p.add_argument("--system_prompt_path", type=Path)
    p.add_argument("--search_prompt_path", type=Path)
    p.add_argument("--verification_prompt_path", type=Path)
    p.add_argument("--report_prompt_path", type=Path)
    p.add_argument("--subagent_solve_prompt_path", type=Path)
    p.add_argument("--subagent_report_prompt_path", type=Path)
    p.add_argument("--shard_dir", type=Path)
    # model / api
    p.add_argument(
        "--model_id",
        type=str,
        default="us.anthropic.claude-sonnet-5",
        help="Bedrock inference-profile id (regional prefix required; bare id is rejected)",
    )
    p.add_argument("--region", type=str, default=os.environ.get("AWS_REGION", "us-east-2"))
    p.add_argument(
        "--send_sampling",
        action="store_true",
        help="send temperature/topP (older models); OMIT for Sonnet 5 which rejects them",
    )
    p.add_argument(
        "--thinking",
        type=str,
        default="disabled",
        choices=["disabled", "adaptive", "none"],
        help="Sonnet 5 thinking: 'disabled' (default; visible text only, for SFT "
        "distillation), 'adaptive' (default model behavior, hidden CoT), or 'none' "
        "= don't send the field (non-Anthropic models)",
    )
    p.add_argument(
        "--tokenizer_path",
        type=str,
        default="Qwen/Qwen3-4B-Instruct-2507",
        help="length-estimator tokenizer for the context budget (NOT Claude's tokenizer)",
    )
    p.add_argument("--max_concurrency", type=int, default=24, help="TPM-bounded; start conservative")
    # sharding / work distribution
    p.add_argument("--chunk_size", type=int, default=10)
    p.add_argument("--worker_id", type=int, default=0)
    p.add_argument("--num_workers", type=int, default=1)
    # generation
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--max_search_tasks", type=int, default=3)
    p.add_argument("--max_verify_tasks", type=int, default=3)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_p", type=float, default=0.8)
    p.add_argument(
        "--top_k",
        type=int,
        default=None,
        help="Qwen: sent via additionalModelRequestFields (Converse inferenceConfig lacks it)",
    )
    p.add_argument("--min_p", type=float, default=None, help="Qwen: sent via additionalModelRequestFields")
    # multi-model dataset tagging (flows into config -> fixed.py)
    p.add_argument("--model_tag", type=str, default="", help="tag stamped into each record (e.g. sonnet-5, qwen3-235b)")
    p.add_argument(
        "--rollout_id_offset",
        type=int,
        default=0,
        help="added to each rollout_id so model/collection groups don't collide",
    )
    # budgets (same semantics as generate.py)
    p.add_argument("--root_context_length", type=int, default=8192)
    p.add_argument("--subagent_context_length", type=int, default=8192)
    p.add_argument("--min_new_tokens", type=int, default=16)
    p.add_argument("--eos_reserve", type=int, default=2)
    p.add_argument("--root_gen_cap", type=int, default=1024)
    p.add_argument("--subagent_solve_budget", type=int, default=7680)
    # safety
    p.add_argument(
        "--max_requests",
        type=int,
        default=0,
        help="hard cap on total Converse calls this worker makes (0 = unlimited); safety for cost",
    )
    p.add_argument("--probe", action="store_true", help="probe throughput ceiling and exit")
    return p.parse_args()


def run_worker(args):
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)
    gen_backend = BedrockGenerator(
        model_id=args.model_id,
        region=args.region,
        temperature=args.temperature,
        top_p=args.top_p,
        max_concurrency=args.max_concurrency,
        send_sampling=args.send_sampling,
        thinking=(None if args.thinking == "none" else args.thinking),
        top_k=args.top_k,
        min_p=args.min_p,
    )

    if args.probe:
        run_probe(gen_backend, tokenizer)
        return

    for req in [
        "dataset_path",
        "system_prompt_path",
        "search_prompt_path",
        "verification_prompt_path",
        "report_prompt_path",
        "subagent_solve_prompt_path",
        "subagent_report_prompt_path",
        "shard_dir",
    ]:
        if getattr(args, req) is None:
            raise SystemExit(f"--{req} is required for generation (omit only with --probe)")

    dataset = load_dataset(args.dataset_path)
    chunks = chunk_bounds(len(dataset), args.chunk_size)
    shard_dir = args.shard_dir
    claims_dir = prepare_shard_dir(shard_dir)
    tag = f"worker={args.worker_id} model={args.model_id}"
    print(
        f"[{tag}] {len(dataset)} problems, {len(chunks)} chunks of <= {args.chunk_size}, "
        f"concurrency={args.max_concurrency}",
        flush=True,
    )

    gen = FixedHarnessRolloutGenerator(
        generate_fn=gen_backend.generate_fn,
        tokenizer=tokenizer,
        system_prompt=args.system_prompt_path.read_text(),
        search_prompt_template=args.search_prompt_path.read_text(),
        verification_prompt_template=args.verification_prompt_path.read_text(),
        report_prompt_template=args.report_prompt_path.read_text(),
        subagent_solve_prompt_template=args.subagent_solve_prompt_path.read_text(),
        subagent_report_prompt_template=args.subagent_report_prompt_path.read_text(),
        config=vars(args),
    )

    def shard_path(ci):
        return shard_dir / f"chunk_{ci}.jsonl"

    def fuse_tripped():
        """The --max_requests cost fuse, checked by run_chunks before every chunk."""
        if args.max_requests and gen_backend.n_calls >= args.max_requests:
            print(
                f"[{tag}] max_requests={args.max_requests} reached ({gen_backend.n_calls} calls); stopping.", flush=True
            )
            return True
        return False

    def do_chunk(ci, s, e):
        rollouts = gen.generate_rollouts(dataset[s:e])
        records = [st.to_record() for st in rollouts]
        write_jsonl_atomic(shard_path(ci), records)
        print(
            f"[{tag}] chunk {ci} [{s},{e}) -> {len(records)} rollouts | "
            f"calls={gen_backend.n_calls} throttles={gen_backend.n_throttles} errors={gen_backend.n_errors} "
            f"-> {shard_path(ci).name}",
            flush=True,
        )

    order = worker_order(len(chunks), args.worker_id, args.num_workers)
    n_done, n_stolen = run_chunks(chunks, order, shard_path, do_chunk, claims_dir, should_stop=fuse_tripped)

    print(
        f"[{tag}] DONE: generated {n_done}, stole {n_stolen}. "
        f"total calls={gen_backend.n_calls} throttles={gen_backend.n_throttles} errors={gen_backend.n_errors}",
        flush=True,
    )


if __name__ == "__main__":
    run_worker(parse_args())
