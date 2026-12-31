#!/usr/bin/env bash
# Run the Stage II recipe for two optimizer steps, on one node, from the real Stage I checkpoint.
#
# `check_rl_config.py` proves the recipe composes and the preflight passes. This proves the next
# thing: that rollouts actually come back through the async vLLM server, that the delegation agent
# loop scores them, and that the optimizer steps -- i.e. that GRPO runs at all. Two steps on a
# 4-problem batch, so it is one node for minutes instead of four nodes for 83 hours.
#
#   sbatch --gres=gpu:8 --exclusive --time 4:00:00 src/tests/smoke_rl.sh
#
# Everything the recipe itself decides is left ALONE. The overrides below only shrink the run: one
# node, two steps, a small batch, no checkpoint. The curriculum, the objective and every
# hyperparameter in the paper's table come from the config unchanged.
set -uo pipefail

# Locate src/. Under `sbatch`, $0 is Slurm's spool copy (/var/spool/slurmd/job*/slurm_script), so
# $0-relative alone lands outside the tree; it is still tried FIRST so `srun path/to/script` tests the
# tree the script lives in. SMOKE_SRC overrides; the marker file makes a wrong guess loud.
if [ -n "${SMOKE_SRC:-}" ] && [ ! -f "${SMOKE_SRC}/rl/main_curriculum.py" ]; then
	echo "SMOKE rl: FAIL (SMOKE_SRC=$SMOKE_SRC has no rl/main_curriculum.py; it must name src/ itself)"
	exit 1
fi
_found=
for _c in "${SMOKE_SRC:-}" "$(dirname "$0")/.." "${SLURM_SUBMIT_DIR:+$SLURM_SUBMIT_DIR/src}" "$PWD"; do
	if [ -n "$_c" ] && [ -f "$_c/rl/main_curriculum.py" ]; then
		cd "$_c" || {
			echo "SMOKE rl: FAIL (cannot cd $_c)"
			exit 1
		}
		_found=1
		break
	fi
done
if [ -z "$_found" ]; then
	echo "SMOKE rl: FAIL (cannot locate src/; set SMOKE_SRC=/path/to/src)"
	exit 1
fi
SRC=$PWD
echo "src=$SRC" # with two clones present, the only record of which one was tested
export HARNESS_ROOT=$SRC
PY=$SRC/.venv_verl/bin/python

# Defaults name what the recipe itself names (hermes_curriculum_grpo.yaml `model.path`) and what the
# README's training steps write. $SRC-absolute because Hydra is handed these verbatim and its own cwd
# is not guaranteed to be this one.
CKPT=${SMOKE_RL_CKPT:-$SRC/rl/prepared/mh4_arm4_all_s0_ckpt684}
TRAIN=${SMOKE_RL_TRAIN:-$SRC/rl/data/reasoning_cache_stage1_train_release.parquet}
VAL=${SMOKE_RL_VAL:-$SRC/rl/data/aime_validation_v1.parquet}

# None of the three artifacts is in the repo, so name the variable alongside the path -- otherwise the
# message sends the reader looking for a file they were always going to have to build.
for spec in "SMOKE_RL_CKPT=$CKPT" "SMOKE_RL_TRAIN=$TRAIN" "SMOKE_RL_VAL=$VAL"; do
	var=${spec%%=*}
	p=${spec#*=}
	if [ ! -e "$p" ]; then
		echo "SMOKE rl: FAIL (missing $p)"
		echo "  -> set $var; this artifact is not in the repo (see tutorials/03_training.ipynb, 'Smoke tests')."
		exit 1
	fi
done
echo "ckpt=$CKPT"
echo "train=$TRAIN  ($(basename "$TRAIN"))"

# Always tear Ray down on exit. `run_grpo` calls ray.shutdown(), but the vLLM HTTP server actors can
# outlive it and keep tens of GiB on a GPU. Slurm cannot see a leaked GPU process, so the next job on
# the node fails at engine init.
cleanup() {
	"$SRC/.venv_verl/bin/ray" stop --force >/dev/null 2>&1 || true
}
trap cleanup EXIT

# Hydra takes one argv word per override, so SMOKE_RL_EXTRA="a=1 b=2" is split into an array.
read -r -a _extra <<<"${SMOKE_RL_EXTRA:-}"

"$PY" rl/main_curriculum.py --config-name hermes_curriculum_grpo \
	"actor_rollout_ref.model.path=$CKPT" \
	"data.train_files=$TRAIN" \
	"data.val_files=$VAL" \
	trainer.nnodes=1 \
	trainer.total_training_steps=2 \
	trainer.total_epochs=1 \
	trainer.save_freq=-1 \
	trainer.logger='[console]' \
	trainer.experiment_name=smoke_rl \
	data.train_batch_size=4 \
	data.gen_batch_size=4 \
	actor_rollout_ref.rollout.n=4 \
	actor_rollout_ref.actor.ppo_mini_batch_size=2 \
	harness.rollout_n=4 \
	algorithm.filter_groups.max_num_gen_batches=2 \
	${_extra[@]+"${_extra[@]}"}
status=$?

if [ $status -eq 0 ]; then echo "SMOKE rl: PASS"; else echo "SMOKE rl: FAIL (exit $status)"; fi
exit $status
