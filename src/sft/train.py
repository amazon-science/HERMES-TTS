"""Stage I training entry point: one RFT / DPO / RPO arm, selected by --config.

Usage (from src/, venv active, offline HF env set); arm configs live in sft/configs/ (mh4_arm*.yaml,
olmo3_7b_it_mh4arm4.yaml) and resolve relative to sft/:
  python sft/train.py --config configs/mh4_arm4_mixed_all.yaml --seed 0
  python sft/train.py --config configs/mh4_arm4_mixed_all.yaml --smoke   # tiny: few steps, few samples

Arms share the data build, assistant-only loss (RFT: SFTConfig.assistant_only_loss; DPO/RPO:
MaskedDPOTrainer) and per-distribution logp eval (RFT: RFTLogpDiffCallback; DPO/RPO: the trainer's
own metrics), so they differ only by objective: rft = SFT (NLL) on winners, dpo = length-normalized
sigmoid_norm, rpo = [sigmoid_norm, sft] with loss_weights=[1.0, alpha].
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, SFTConfig, create_reference_model

from datasets import Dataset, load_dataset
from masking import ensure_generation_markers
from trainer_ext import (
    MaskedDPOTrainer,
    RFTLogpDiffCallback,
    SaveConfigEvalFixCallback,
    WSDSFTTrainer,
    patch_config_for_eval,
)

HERE = Path(__file__).resolve().parent
SAFE_RUN_SUFFIX_RE = re.compile(r"^_[A-Za-z0-9][A-Za-z0-9._-]*$")


def load_config(
    path: Path, data_dir: str | None = None, run_suffix: str | None = None, seed: int | None = None
) -> dict:
    common = yaml.safe_load((HERE / "configs" / "common.yaml").read_text())
    # Resolve the arm config relative to sft/, like common.yaml above, so `--config configs/<arm>.yaml`
    # works from any cwd. A path that exists as given still wins, so absolute paths are unaffected.
    arm_path = Path(path)
    if not arm_path.is_file():
        arm_path = HERE / path
    arm = yaml.safe_load(arm_path.read_text())
    common.update(arm)  # arm keys win
    # Optional overrides so ONE set of arm configs can target different data builds without
    # duplicating files. --data_dir overrides the data dir; --run_suffix is appended to run_name so
    # the run lands in a SEPARATE output dir and wandb run; --seed overrides the training seed for
    # multi-seed arms. CLI args (not env) so they propagate through `srun` on a multi-node launch.
    if data_dir:
        common["data_dir"] = data_dir
    if seed is not None:
        common["seed"] = seed
    if run_suffix and not SAFE_RUN_SUFFIX_RE.fullmatch(run_suffix):
        raise ValueError("--run_suffix must begin with '_' and contain only letters, digits, '.', '_', or '-'")
    if run_suffix:
        common["run_name"] = f"{common['run_name']}{run_suffix}"
    return common


def load_jsonl_dataset(path: Path):
    return load_dataset("json", data_files=str(path), split="train")


def _manifest_train_rows(manifest: dict) -> int | None:
    rows = manifest.get("total_examples")
    if rows is None:
        rows = (manifest.get("achieved") or {}).get("rows")
    return rows


def load_authenticated_jsonl_dataset(path: Path, manifest: dict):
    """Build a Dataset only from the exact bytes authenticated at consumption time."""
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise SystemExit(f"cannot read authenticated train JSONL: {path}") from exc
    actual_sha256 = hashlib.sha256(payload).hexdigest()
    expected_sha256 = manifest.get("train_jsonl_sha256")
    if actual_sha256 != expected_sha256:
        raise SystemExit(
            f"train JSONL changed before consumption: {path}\n"
            f"  manifest: {expected_sha256}\n  consumed: {actual_sha256}"
        )

    rows = []
    try:
        text = payload.decode("utf-8")
        for line_number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise TypeError(f"line {line_number} is not a JSON object")
            rows.append(row)
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError) as exc:
        raise SystemExit(f"malformed authenticated train JSONL {path}: {exc}") from exc

    expected_rows = _manifest_train_rows(manifest)
    if expected_rows is not None and len(rows) != expected_rows:
        raise SystemExit(
            f"consumed train row-count mismatch for {path}: manifest={expected_rows}, consumed={len(rows)}"
        )
    return Dataset.from_list(rows)


def common_training_kwargs(cfg: dict, out_dir: str, smoke: bool, has_eval: bool = False) -> dict:
    kw = dict(
        output_dir=out_dir,
        run_name=cfg["run_name"],
        max_length=cfg["max_length"],
        learning_rate=cfg["learning_rate"],
        num_train_epochs=cfg["num_train_epochs"],
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        warmup_ratio=cfg["warmup_ratio"],
        lr_scheduler_type=cfg["lr_scheduler_type"],
        lr_scheduler_kwargs=cfg.get("lr_scheduler_kwargs", {}),
        bf16=cfg["bf16"],
        gradient_checkpointing=cfg["gradient_checkpointing"],
        seed=cfg["seed"],
        logging_steps=cfg["logging_steps"],
        save_only_model=cfg.get("save_only_model", False),
        report_to=[] if smoke else cfg["report_to"],
    )
    for key in (
        "optim",
        "max_grad_norm",
        "loss_type",
        "truncation_mode",
        "shuffle_dataset",
        "data_seed",
        "adam_beta1",
        "adam_beta2",
        "adam_epsilon",
        "weight_decay",
        "label_smoothing_factor",
        "torch_compile",
        "use_liger_kernel",
        "dataloader_drop_last",
        "dataloader_num_workers",
        "full_determinism",
        "completion_only_loss",
        "average_tokens_across_devices",
        "optim_args",
        "fp16",
        "tf32",
        "train_sampling_strategy",
    ):
        if key in cfg:
            kw[key] = cfg[key]
    # Checkpoint cadence. save_epoch_fraction=F (e.g. 0.5) -> save every F epochs, expressed as a
    # FRACTIONAL save_steps ratio = F / num_epochs (transformers treats save_steps in (0,1) as a
    # ratio of TOTAL training steps; validated at training_args.py:1677 which only int-checks >1).
    # This avoids hardcoding per-arm step counts (they differ by dataset size / world size).
    # Independent of eval_steps (the save%eval multiple check only applies with
    # load_best_model_at_end=True, which we keep False).
    save_frac = cfg.get("save_epoch_fraction")
    if save_frac:
        kw["save_strategy"] = "steps"
        kw["save_steps"] = float(save_frac) / float(cfg["num_train_epochs"])
    else:
        kw["save_strategy"] = cfg.get("save_strategy", "steps")
        kw["save_steps"] = cfg.get("save_steps", 500)
    # TRL's built-in eval (loss; for DPO/RPO also rewards/margins, accuracies, logps on a held-out
    # preference set) runs when an eval_dataset is provided, and requires eval_strategy != "no".
    # For RFT, RFTLogpDiffCallback derives per-distribution logp diffs from those eval losses. The
    # eval_dataset goes through the same _prepare_dataset, so the eval metrics are assistant-masked.
    if has_eval:
        kw["eval_strategy"] = "steps"
        # eval_steps is INDEPENDENT of save_steps: the save-must-be-a-multiple-of-eval constraint
        # (training_args.py:1682) fires ONLY under load_best_model_at_end=True, which we keep False
        # (incompatible with save_only_model+FSDP). So use the configured integer eval_steps (20)
        # even while save_steps is a fractional-epoch ratio.
        kw["eval_steps"] = cfg["eval_steps"]
        kw["per_device_eval_batch_size"] = cfg.get("per_device_eval_batch_size", 1)
    else:
        # No eval_<dataset>_*.jsonl in data_dir: no evaluation during training.
        kw["eval_strategy"] = "no"
    if smoke:
        kw.update(max_steps=4, logging_steps=1, save_steps=1000)
        if has_eval:
            kw["eval_steps"] = 2
    return kw


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_model_assets(cfg: dict):
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    ensure_generation_markers(tokenizer)
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], dtype="bfloat16")
    return tokenizer, model


def validate_release_manifest(data_dir: Path, train_file: str):
    """Authenticate a release dataset before spending the training budget on it.

    Requires data_dir/manifest.json with release==true and a train_jsonl_sha256 that matches the
    actual train_file bytes on disk. Fail-closed: a missing manifest, a non-release manifest, or a
    hash mismatch (stale / partial / manually-replaced file) aborts training rather than silently
    training on unauthenticated data."""
    man_path = data_dir / "manifest.json"
    try:
        manifest_payload = man_path.read_bytes()
    except OSError as err:
        raise SystemExit(f"no manifest.json in {data_dir}; refusing (build with --release)") from err
    manifest_sha256 = hashlib.sha256(manifest_payload).hexdigest()
    try:
        man = json.loads(manifest_payload)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"malformed release manifest: {man_path}") from exc
    if not isinstance(man, dict):
        raise SystemExit(f"release manifest must be a JSON object: {man_path}")
    if not man.get("release"):
        raise SystemExit(f"{man_path} is not a release manifest (release!=true); refusing")
    train_path = data_dir / train_file
    if not train_path.exists():
        raise SystemExit(f"{train_path} missing")
    actual = _file_sha256(train_path)
    expected = man.get("train_jsonl_sha256")
    if actual != expected:
        raise SystemExit(
            f"train JSONL hash mismatch for {train_path}\n"
            f"  manifest: {expected}\n  on-disk:  {actual}\n"
            f"  (stale/partial/replaced file — rebuild the release dataset)"
        )
    n_ex = _manifest_train_rows(man)
    actual_rows = sum(1 for line in train_path.open() if line.strip())
    if n_ex is not None and actual_rows != n_ex:
        raise SystemExit(f"train row-count mismatch for {train_path}: manifest={n_ex}, on-disk={actual_rows}")

    artifacts = man.get("release_artifacts")
    sources = man.get("source_files")

    for artifact in artifacts or []:
        if not isinstance(artifact, dict) or not artifact.get("path") or not artifact.get("sha256"):
            raise SystemExit(f"malformed release artifact entry: {artifact}")
        artifact_path = data_dir / artifact["path"]
        try:
            artifact_path.resolve().relative_to(data_dir.resolve())
        except ValueError as exc:
            raise SystemExit(f"release artifact escapes its immutable directory: {artifact_path}") from exc
        if not artifact_path.is_file():
            raise SystemExit(f"authenticated release artifact missing: {artifact_path}")
        artifact_hash = _file_sha256(artifact_path)
        if artifact_hash != artifact.get("sha256"):
            raise SystemExit(
                f"release artifact hash mismatch for {artifact_path}\n"
                f"  manifest: {artifact.get('sha256')}\n  on-disk:  {artifact_hash}"
            )

    for source in sources or []:
        if (
            not isinstance(source, dict)
            or not source.get("path")
            or not source.get("sha256")
            or not isinstance(source.get("rows"), int)
        ):
            raise SystemExit(f"malformed pinned source entry: {source}")
        source_path = Path(source["path"])
        if not source_path.is_absolute():
            source_path = (HERE / source_path).resolve()
        if not source_path.is_file():
            raise SystemExit(f"pinned source file missing: {source_path}")
        source_hash = _file_sha256(source_path)
        if source_hash != source.get("sha256"):
            raise SystemExit(
                f"pinned source hash mismatch for {source_path}\n"
                f"  manifest: {source.get('sha256')}\n  on-disk:  {source_hash}"
            )
        source_rows = sum(1 for line in source_path.open() if line.strip())
        if source_rows != source["rows"]:
            raise SystemExit(
                f"pinned source row-count mismatch for {source_path}: manifest={source['rows']}, on-disk={source_rows}"
            )

    parent = man.get("unique_release")
    if parent:
        parent_path = Path(parent["path"])
        parent_manifest_payload = None
        for name, key in (
            ("manifest.json", "manifest_sha256"),
            ("train_rft_root.jsonl", "train_jsonl_sha256"),
        ):
            path = parent_path / name
            try:
                payload = path.read_bytes()
            except OSError as exc:
                raise SystemExit(f"balanced-release parent authentication failed: {path}") from exc
            if hashlib.sha256(payload).hexdigest() != parent.get(key):
                raise SystemExit(f"balanced-release parent authentication failed: {path}")
            if name == "manifest.json":
                parent_manifest_payload = payload
        parent_manifest = json.loads(parent_manifest_payload)
        if parent_manifest.get("release_kind") != "strategy_relabel_unique":
            raise SystemExit("balanced-release parent is not a unique strategy release")
    print(
        f"[release-gate] manifest OK: {n_ex} examples, "
        f"{len(man.get('release_artifacts', []))} internal artifacts, "
        f"{len(man.get('source_files', []))} sources, "
        f"manifest_sha256={manifest_sha256[:16]}…, "
        f"train_jsonl_sha256={actual[:16]}… verified"
    )
    return man


def run_training(
    cfg: dict,
    data_dir: Path,
    out_dir: str,
    args,
    *,
    release_manifest: dict | None,
) -> None:
    method = cfg["method"]
    tokenizer, model = load_model_assets(cfg)

    # Optional eval distributions, read from data_dir/eval_<dataset>_*.jsonl when present
    # (acereason = held-out ID, aime + hmmt = OOD external validation). Metrics log under these names.
    dist_files = {"acereason": "acereason", "aime": "aime", "hmmt": "hmmt"}
    smoke_cap = (lambda ds: ds.select(range(min(16, len(ds))))) if args.smoke else (lambda ds: ds)
    authenticated_train_ds = None
    if release_manifest is not None:
        authenticated_train_ds = load_authenticated_jsonl_dataset(data_dir / cfg["train_file"], release_manifest)

    if method == "rft":
        # Correct/incorrect are SEPARATE eval datasets per distribution (SFT has no
        # chosen/rejected). TRL logs eval_<name>_loss per set; RFTLogpDiffCallback turns those
        # into logp_correct/incorrect/diff. 6 sets: {acereason,aime,hmmt} x {correct,incorrect}.
        eval_dict = {}
        for dist, stem in dist_files.items():
            for grp in ("correct", "incorrect"):
                f = data_dir / f"eval_{stem}_{grp}.jsonl"
                if f.exists():
                    eval_dict[f"{dist}_{grp}"] = smoke_cap(load_jsonl_dataset(f))
        sft_kwargs = common_training_kwargs(cfg, out_dir, args.smoke, has_eval=bool(eval_dict))
        sft_kwargs["assistant_only_loss"] = cfg["assistant_only_loss"]
        sft_kwargs["packing"] = cfg.get("packing", False)
        sft_kwargs["padding_free"] = cfg.get("padding_free", False)
        sft_config = SFTConfig(**sft_kwargs)
        sft_config.wsd_decay_ratio = cfg.get("wsd_decay_ratio", 0.1)  # read by WSDDecayStepsMixin
        train_ds = smoke_cap(
            authenticated_train_ds
            if authenticated_train_ds is not None
            else load_jsonl_dataset(data_dir / cfg["train_file"])
        )
        trainer = WSDSFTTrainer(
            model=model,
            args=sft_config,
            train_dataset=train_ds,
            eval_dataset=eval_dict or None,
            processing_class=tokenizer,
        )
        callback = RFTLogpDiffCallback(list(dist_files.keys()))

    elif method in ("dpo", "rpo"):
        # One preference (pairs) eval set per distribution, passed as a NAMED dict so
        # MaskedDPOTrainer prefixes metrics per distribution. Built-in metrics
        # (rewards/margins, logps/chosen, ...) are kept AS-IS (token-summed); the trainer adds
        # length-normalized companions (logps/*_norm, kl/*_norm, rewards/margins_norm).
        eval_dict = {}
        for dist, stem in dist_files.items():
            f = data_dir / f"eval_{stem}_pairs.jsonl"
            if f.exists():
                eval_dict[dist] = smoke_cap(load_jsonl_dataset(f))
        dpo_kwargs = common_training_kwargs(cfg, out_dir, args.smoke, has_eval=bool(eval_dict))
        dpo_kwargs["loss_type"] = cfg["loss_type"]
        dpo_kwargs["beta"] = cfg["beta"]
        dpo_kwargs["precompute_ref_log_probs"] = cfg.get("precompute_ref_log_probs", False)
        # truncation_mode: keep_start drops the END (loses A3, the final answer that defines
        # chosen/rejected) on over-length pairs; keep_end drops the FRONT (system+U1+A1) but
        # preserves the discriminative answer. RPO configs set keep_end so max_length can cap the
        # logits-grad OOM without corrupting the preference label. Both cap seq at max_length.
        dpo_kwargs["truncation_mode"] = cfg.get("truncation_mode", "keep_start")
        if "loss_weights" in cfg:
            dpo_kwargs["loss_weights"] = cfg["loss_weights"]
        dpo_config = DPOConfig(**dpo_kwargs)
        dpo_config.wsd_decay_ratio = cfg.get("wsd_decay_ratio", 0.1)  # read by WSDDecayStepsMixin
        train_ds = smoke_cap(
            authenticated_train_ds
            if authenticated_train_ds is not None
            else load_jsonl_dataset(data_dir / cfg["train_file"])
        )
        # Explicit device-correct ref deep-copy (avoids TRL's from-path reload landing on the
        # wrong device); TRL then FSDP-shards it across the 8 GPUs (~1GB/GPU).
        ref_model = create_reference_model(model)
        trainer = MaskedDPOTrainer(
            model=model,
            ref_model=ref_model,
            args=dpo_config,
            train_dataset=train_ds,
            eval_dataset=eval_dict or None,
            processing_class=tokenizer,
        )
        callback = None  # DPO/RPO metrics are logged by the trainer itself

    else:
        raise ValueError(f"unknown method: {method}")

    if callback is not None:
        callback.trainer = trainer  # callback events don't receive `trainer` in kwargs
        trainer.add_callback(callback)
    # Compat shim: add legacy rope_theta/dtype keys to every saved config.json so checkpoints stay
    # loadable by transformers-4.x consumers (silent 500x RoPE error otherwise). Inert for our own
    # unified transformers-5 stack (see trainer_ext.patch_config_for_eval).
    trainer.add_callback(SaveConfigEvalFixCallback())
    trainer.train()
    trainer.save_model(out_dir)
    # save_model writes config.json AFTER train(); patch the final (run-root) save too. Main
    # process only -- save_model is guarded the same way, and out_dir is the world-shared save.
    if trainer.is_world_process_zero():
        actions = patch_config_for_eval(out_dir)
        if actions:
            print(f"[config-eval-fix] {out_dir}: {'; '.join(actions)}")
    print(f"Done: {method} -> {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true", help="few steps + few eval samples, no wandb")
    ap.add_argument("--data_dir", default=None, help="override data_dir (e.g. a length-filtered build)")
    ap.add_argument("--run_suffix", default=None, help="append to run_name -> separate output dir + wandb run")
    ap.add_argument(
        "--seed", type=int, default=None, help="override training seed (init + dataloader shuffle) for multi-seed arms"
    )
    ap.add_argument(
        "--require_release_manifest",
        action="store_true",
        help="authenticate data_dir/manifest.json (release==true) + verify the "
        "train JSONL hash before training; abort on mismatch. Use for real runs.",
    )
    args = ap.parse_args()

    cfg = load_config(
        args.config,
        data_dir=args.data_dir,
        run_suffix=args.run_suffix,
        seed=args.seed,
    )
    data_dir = HERE / cfg["data_dir"]
    release_manifest = None
    if args.require_release_manifest:
        release_manifest = validate_release_manifest(data_dir, cfg["train_file"])
    output_root = (HERE / cfg["output_root"]).resolve()
    out_path = (output_root / cfg["run_name"]).resolve()
    try:
        out_path.relative_to(output_root)
    except ValueError as exc:
        raise SystemExit(f"output directory escapes output root: {out_path}") from exc
    out_dir = str(out_path)

    run_training(
        cfg,
        data_dir,
        out_dir,
        args,
        release_manifest=release_manifest,
    )


if __name__ == "__main__":
    main()
