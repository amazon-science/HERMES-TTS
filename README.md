<div align="center">

# Hermes: Learning Contextual Reasoning Unlocks Test-Time Scaling

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-1F6FEB)](https://openreview.net/forum?id=FqA1av3hjG)
[![arXiv](https://img.shields.io/static/v1?label=arXiv&message=2609.38332&color=B31B1B&logo=arXiv)](https://arxiv.org/abs/2609.38332)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20HF-Paper-FFD21E)](https://huggingface.co/papers/2609.38332)
[![Project page](https://img.shields.io/badge/Project-Page-4B2E83)](https://rachellxy.github.io/blog/2026/hermes)
[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/)

</div>

> 🎉 Hermes has been accepted to **ICLR 2027**. See the [OpenReview page](https://openreview.net/forum?id=FqA1av3hjG).

**Want test-time scaling from Qwen3-4B with just an 8K-token context?**

Using test-time compute across many context windows requires deciding how to allocate fresh contexts
and what information to carry between them. We call this ability **contextual reasoning**. Existing
harnesses prescribe these decisions: Reasoning Cache compresses and continues, Recursive Agent
Optimization delegates subproblems. **Hermes** instead progressively shifts them to the model, and
**Hermes-Learn** teaches a small open model to make them.

## ✨ Highlights

- **There is a contextual reasoning gap.** Given up to seven 8K-token contexts under Hermes, capable
  models gain — Claude Sonnet 5 goes from 55.3% to 76.7% on AIME and HMMT — while Qwen3-4B loses more
  than half its accuracy, 37.1% to 16.2%. The flexibility is only useful to a model that can exploit it.
- **Hermes-Learn closes it.** The same 4B model reaches 47.3%, on par with GRPO trained in a single
  56K-token context (46.2%): the upper bound for a model whose own contexts hold 8K tokens.
- **The learned strategies adapt and generalize.** They vary with the problem and the progress of
  reasoning, and the gains carry over to new benchmarks, larger compute budgets, other test-time scaling
  methods and Olmo-3-7B.

Full results are in the [paper](https://arxiv.org/abs/2609.38332) and on the
[project page](https://rachellxy.github.io/blog/2026/hermes).

## 🧭 The Hermes harness

<div align="center">
  <img src="assets/hermes_harness.gif" alt="One window of the Hermes harness, phase by phase: the problem enters the root agent's context, a steering message offers delegation strategies, subagents run in fresh contexts and return reports, the window ends in a return, and a digest seeds the next window." width="820">
</div>

Hermes is **simple**: two generic mechanisms allocate fresh contexts and carry useful information
across them.

| | Mechanism | How it works |
|---|---|---|
| ⇉ parallel | **Delegation** | The agent writes tasks; each runs on the same model in a fresh context that sees only its task, and returns a short report. Subagents may delegate too, up to depth *D*. |
| → sequential | **Digestion** | At the end of a window the agent compresses its progress into a digest; the next window starts from the problem plus the digest, for up to *W* windows. |

It is **flexible**: the mechanisms prescribe no fixed form of computation, so the model decides how
additional contexts are used as reasoning unfolds. Each fresh context either searches or verifies.
*Search* makes progress: it solves the whole problem again with no set approach (*Same*), with different
named approaches (*Different*), or by splitting it into subproblems (*Split*). *Verify* checks the
current answer directly (*Answer*), through the steps behind it (*Steps*), or by finding why candidates
disagree (*Disagreement*).

It is **configurable**: steering sets who chooses, from prescribing a strategy to letting the model
choose one itself.

| Level | The harness fixes | The model chooses |
|:---:|---|---|
| L3 | the strategy | — |
| L2 | the category: search or verify | a strategy within it |
| L1 | nothing | any strategy, as reasoning unfolds |

L1 is the most flexible harness: the model makes every contextual reasoning decision. We evaluate under
L1 and train for it, and the steered levels are stepping stones that double as a curriculum. The root
agent takes *T* steps per window and may launch up to *B* subagents at each step but the last; the
paper's setting (*T* = 3, *B* = 3, *D* = 1, *W* = 1) spends at most seven 8K-token contexts, 56K tokens.

## 🎓 Hermes-Learn

**Stage I** warm-starts on successful trajectories from two strong teachers, Claude Sonnet 5 and
DeepSeek-V3.2, working under L1 and L2, so the model sees effective delegation under different levels of
steering. **Stage II** trains delegation with RL over a curriculum that shifts from L2 to L1. It rewards
only a correct final answer, so the model learns for itself which delegation strategies pay off. The
second part of Stage II then trains [reasoning from digests](tutorials/04_reasoning_from_digests.ipynb).

## 📦 Installation

Two environments, because verl's pinned vLLM requires `transformers<5` while inference uses
`transformers` 5. Both need Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
cd src
uv venv --python 3.12 .venv_unified                                      # inference, evaluation, SFT
uv pip install --python .venv_unified/bin/python -r requirements-unified.lock.txt
bash setup_env.sh                                                        # .venv_verl: RL with verl
```

Teacher trajectories and the LLM judges call [Amazon Bedrock](https://aws.amazon.com/bedrock/) from a
third environment: `python3.10 -m venv .venv-bedrock && .venv-bedrock/bin/pip install -r requirements-bedrock.txt`.

Verify the installation (CPU only):

```bash
.venv_unified/bin/python -m pytest tests -q
.venv_unified/bin/python tests/check_readme_commands.py
.venv_verl/bin/python tests/check_rl_config.py
```

## 📥 Data

The release does not redistribute the benchmark files or the training pool. From `src/` with
`.venv_unified` active, download them from their public sources at pinned commits and verify each
file's sha256:

```bash
python data_curation/fetch_data.py           # download, rebuild and verify
python data_curation/fetch_data.py --check   # verify only, without network access
```

## 🚀 Quick start

Evaluate a model under Hermes L1 on the 238 AIME and HMMT problems, from `src/` with `.venv_unified`
active (one GPU):

```bash
CELL=outputs/eval/qwen3_4b/l1_3step/pooled_aime_hmmt_238
python meta_harness/generate_meta.py --backend vllm --no_declare_strategy \
  --spec l1_3step --bare_start_context --model_path Qwen/Qwen3-4B-Instruct-2507 --n 16 \
  --dataset_path harness/datasets/curated/pooled_aime_hmmt_238.json --shard_dir $CELL/shards
python meta_harness/finalize_meta.py --shard_dir $CELL/shards --output $CELL/merged.jsonl \
  --dataset harness/datasets/curated/pooled_aime_hmmt_238.json --n 16
```

Avg@16 is in `$CELL/merged.jsonl.metrics.json`.

## 🏋️ Training

The minimal Hermes-Learn pipeline. Run every step from `src/`, in the environment it names.
`<train.parquet>` is the RL training set: the 5,239 AceReason-5K problems that step 3 rebuilds, plus
the 500 [synthetic problems](tutorials/06_synthetic_problems.ipynb) that
`benchmarks/synthetic/build_rl_mix.py assemble` appends. The [tutorials](#-tutorials) explain each
step in full.

**1. Collect SFT examples.** A teacher solves the 1,000-problem training pool under Hermes
(`.venv-bedrock`). Repeat for each teacher and for `--spec l2_3step_sv` and `l2_3step_ss` with
`--n 2`, each run in its own directory.

```bash
python meta_harness/generate_meta.py --backend bedrock --no_declare_strategy --spec l1_3step \
  --model_id <bedrock-model-id> --dataset_path harness/datasets/subsample/acereason_1k.json \
  --shard_dir runs/teacher_l1/shards
python meta_harness/finalize_meta.py --shard_dir runs/teacher_l1/shards --output runs/teacher_l1/merged.jsonl
```

**2. Train the SFT model.** Keep the trajectories that delegate at least once and end with a correct
answer, then fine-tune (`.venv_unified`).

```bash
python sft/build_meta_rft.py --levels L1 L2 --glob 'runs/teacher_*/merged.jsonl' \
  --out_dir sft/outputs/datasets/mh4_arm4_mixed_all --release
python sft/train.py --config configs/mh4_arm4_mixed_all.yaml --seed 0
```

**3. Train delegation with RL.** Continue from the SFT checkpoint over the L2 → L1 curriculum
(`.venv_verl`). The first command downloads the pinned source and rebuilds AceReason-5K as
`rl/data/reasoning_cache_stage1_train_release.parquet` (`.venv_unified`); the second builds the
validation set.

```bash
python data_curation/build_reasoning_cache_release.py --download \
  --validation-json harness/datasets/curated/aime_validation_v1.json \
  --validation-json harness/datasets/curated/hmmt_validation_v1.json \
  --validation-json harness/datasets/curated/acereason60_indomain_v2.json
python data_curation/export_verl_dataset.py harness/datasets/curated/aime_validation_v1.json \
  --curation-manifest harness/datasets/curated/aime_validation_v1.manifest.json \
  --output rl/data/aime_validation_v1.parquet --output-manifest rl/data/aime_validation_v1.parquet.manifest.json
python rl/prepare_checkpoint.py --max_pos 8192 --checkpoint sft/outputs/runs/mh4_arm4_mixed_all/checkpoint-684 \
  --base_tokenizer Qwen/Qwen3-4B-Instruct-2507 --output rl/prepared/mh4_arm4_all_s0_ckpt684
HARNESS_ROOT=$PWD python rl/main_curriculum.py --config-name hermes_curriculum_grpo \
  data.train_files=<train.parquet> data.seed=42
```

**4. Identify hard samples.** Export the RL checkpoint, then let it attempt every training problem
(`.venv_unified`). Run each of the four pool parts for each RL seed. Every attempt also writes the
digest that its window ends with.

```bash
python -m verl.model_merger merge --backend fsdp \
  --local_dir <rl-run>/global_step_492/actor --target_dir rl/merged/stage2_s42
python rl/scripts/digestion.py pool-dataset --parquet <train.parquet>
python meta_harness/generate_meta.py --backend vllm --no_declare_strategy --spec l1_3step \
  --max_subagents 3 --digest_input_budget 5120 --chain_links 1 --emit_final_digest --n 2 \
  --model_path rl/merged/stage2_s42 --dataset_path rl/outputs/digestion/pool/train_p0.json \
  --shard_dir runs/pool/s42_p0/shards
python meta_harness/finalize_meta.py --shard_dir runs/pool/s42_p0/shards --output runs/pool/s42_p0/merged.jsonl
```

**5. Generate digests.** Keep the problems the model solves in 1–5 of its 6 attempts, with the
model's own digests; repeat `--cells` for each RL seed. Then add counterfactual digests, with the
answer masked or a wrong answer planted, and score the model on each condition at training sampling.
The condition without a digest (`none`) takes no `--start_context_path`.

```bash
python rl/scripts/digestion.py prepare --cells s42='runs/pool/s42_*/merged.jsonl' \
  --src_parquet <train.parquet> --tokenizer rl/merged/stage2_s42
python rl/scripts/digestion.py prepare --cells s42='runs/pool/s42_*/merged.jsonl' \
  --src_parquet <train.parquet> --tokenizer rl/merged/stage2_s42 --band 1 3 \
  --exclude_rows rl/outputs/digestion/data/digestion_rows.json --out_dir rl/outputs/digestion/data_p2
python rl/scripts/digestion_perturb.py build
python meta_harness/generate_meta.py --backend vllm --no_declare_strategy --spec l1_3step \
  --max_subagents 3 --digest_input_budget 5120 --chain_links 1 --n 8 \
  --temperature 1.0 --top_p 1.0 --top_k -1 --model_path rl/merged/stage2_s42 \
  --dataset_path rl/outputs/digestion/perturb/<cond>_p<i>.json \
  --start_context_path rl/outputs/digestion/perturb/<cond>_p<i>.sidecar.json \
  --shard_dir runs/perturb/<cond>_p<i>/shards
python meta_harness/finalize_meta.py --shard_dir runs/perturb/<cond>_p<i>/shards \
  --output runs/perturb/<cond>_p<i>/merged.jsonl
python rl/scripts/digestion_perturb.py score --cells runs/perturb \
  --states rl/outputs/digestion/perturb/states_before_t1.jsonl \
  --json rl/outputs/digestion/perturb/score_before_t1.json
```

**6. Train with digests.** RL on windows that open on a digest, with a penalty for copying a digest's
wrong answer (`.venv_verl`). The run continues from the delegation checkpoint under a new experiment
name.

```bash
python rl/scripts/digestion_recipe_b.py prepare --recipe B1 --src_parquet <train.parquet> \
  --tokenizer rl/merged/stage2_s42
HARNESS_ROOT=$PWD python rl/main_curriculum.py --config-name hermes_curriculum_grpo \
  actor_rollout_ref.model.path=rl/merged/stage2_s42 \
  data.train_files=rl/outputs/digestion/data_rb1/digestion_train.parquet \
  harness.curriculum_start_context_path=rl/outputs/digestion/data_rb1/digestion_sidecar.json \
  'harness.curriculum.stages=[{until_step:200,weights:{rl_l1_3step_sv_digest:0.75,rl_l2_3step_sv_digest:0.125,rl_l2_3step_ss_digest:0.125}}]' \
  trainer.total_training_steps=200 trainer.total_epochs=107 trainer.save_freq=25 \
  harness.digest_false_reliance_beta=0.5 algorithm.filter_groups.metric=reward_binary \
  data.seed=42 trainer.experiment_name=digestion_b1_s42
```

## 🧑‍🏫 Tutorials

- [Hermes in ten minutes](tutorials/01_hermes_harness.ipynb): build a harness, read its prompts, and run
  an episode on a CPU, with no GPU or API key
- [Evaluation](tutorials/02_evaluation.ipynb): L1 and L2, single-context baselines, larger compute
  budgets, all five benchmarks, RSA and DSM
- [Training with Hermes-Learn](tutorials/03_training.ipynb): Stage I and Stage II, GRPO baselines at 8K
  and 56K, Olmo-3-7B, and the ablations
- [Reasoning from digests](tutorials/04_reasoning_from_digests.ipynb): the second part of Stage II
- [Strategy analysis](tutorials/05_strategy_judge.ipynb): label the strategies a rollout executes
- [Synthetic problems](tutorials/06_synthetic_problems.ipynb): build problems that reward each strategy

## 📂 Repository structure

```
src/
├── meta_harness/    Hermes: the harness library, prompt compiler, runner and digest chaining
├── harness/         inference backends, grading, baselines, and the benchmark datasets
├── sft/             Stage I: supervised fine-tuning
├── rl/              Stage II: curriculum RL with verl, digestion training, the trajectory judge
├── benchmarks/      benchmark builders, official judges, and the synthetic-problem generator
├── data_curation/   training-set curation: deduplication, decontamination, answer verification
└── tests/           unit tests and GPU smoke tests
third_party/verl/    verl 0.7.0, with the changes listed in OUR_PATCHES.md
tutorials/           the notebooks above
```

The project page's source is on the `docs` branch.

`src/meta_harness/library.py` defines every harness and is the best place to start reading.

## 📝 Citation

```bibtex
@inproceedings{li2027hermes,
  title     = {Hermes: Learning Contextual Reasoning Unlocks Test-Time Scaling},
  author    = {Li, Xinyu and Goswami, Mononito and Liu, Hao and Kanakaris, Nikos and
               Huang, Langlin and Jana, Prithwish and Bl{\"o}baum, Patrick and Jain, Purak},
  booktitle = {The Fifteenth International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=FqA1av3hjG}
}
```

## 🛡️ Security

If you discover a potential security issue in this project, please notify AWS/Amazon Security via the
[vulnerability reporting page](https://aws.amazon.com/security/vulnerability-reporting/). Please do
not create a public GitHub issue.

## 📃 License

This project is licensed under the [CC BY-NC 4.0](LICENSE) license. The vendored verl in
`third_party/verl/` and our changes to it remain under the Apache 2.0 license, and datasets remain under
the terms of their original sources. See [NOTICE](NOTICE) for details.

This code is being released solely for academic and scientific reproducibility purposes, in support
of the methods and findings described in the associated publication. Pull requests are not being
accepted in order to maintain the code exactly as it was used in the paper.
