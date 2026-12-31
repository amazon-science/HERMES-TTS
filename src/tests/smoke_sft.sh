#!/usr/bin/env bash
# Train the paper's flagship SFT arm for a handful of steps, on the paper's own dataset.
#
# `--smoke` caps the data at 16 rows and the run at a few steps, so this answers "does Stage I
# train" in minutes without claiming to reproduce its numbers. What it does establish is the whole
# path: the recipe composes, assistant-only loss finds its generation markers, FSDP shards the 4B
# across the node, and a from_pretrained-loadable checkpoint comes out the far end.
#
#   sbatch --gres=gpu:8 --exclusive --time 4:00:00 src/tests/smoke_sft.sh
#
# SMOKE_ARM selects the arm (default: the flagship, both teachers' full set).
# SMOKE_DATA must hold the arm's built dataset; the default is where the paper's build landed.
set -uo pipefail

# Locate src/, then sft/. Under `sbatch`, $0 is Slurm's spool copy (/var/spool/slurmd/job*/slurm_script),
# so $0-relative alone lands outside the tree; it is still tried FIRST so `srun path/to/script` tests the
# tree the script lives in. SMOKE_SRC overrides; "$PWD/.." covers being run from src/sft itself.
if [ -n "${SMOKE_SRC:-}" ] && [ ! -f "${SMOKE_SRC}/sft/train.py" ]; then
	echo "SMOKE sft: FAIL (SMOKE_SRC=$SMOKE_SRC has no sft/train.py; it must name src/ itself)"
	exit 1
fi
_found=
for _c in "${SMOKE_SRC:-}" "$(dirname "$0")/.." "${SLURM_SUBMIT_DIR:+$SLURM_SUBMIT_DIR/src}" "$PWD" "$PWD/.."; do
	if [ -n "$_c" ] && [ -f "$_c/sft/train.py" ]; then
		cd "$_c/sft" || {
			echo "SMOKE sft: FAIL (cannot cd $_c/sft)"
			exit 1
		}
		_found=1
		break
	fi
done
if [ -z "$_found" ]; then
	echo "SMOKE sft: FAIL (cannot locate src/sft; set SMOKE_SRC=/path/to/src)"
	exit 1
fi
echo "sft=$PWD" # with two clones present, the only record of which one was tested
ARM=${SMOKE_ARM:-mh4_arm4_mixed_all}
FSDP=${SMOKE_FSDP:-configs/fsdp_rft_nooffload.yaml}
ACC=../.venv_unified/bin/accelerate

# The data_dir the arm configs name, relative to src/sft/. SMOKE_DATA overrides it for a dataset
# built elsewhere.
DATA=${SMOKE_DATA:-outputs/datasets/$ARM}

echo "arm=$ARM data=$DATA fsdp=$FSDP"
if [ ! -f "$DATA/train_rft_root.jsonl" ]; then
	echo "no train_rft_root.jsonl under $DATA"
	echo "Build it first:  python sft/build_meta_rft.py --levels L1 L2 --glob '<teacher>/*.jsonl' \\"
	echo "                   --out_dir sft/outputs/datasets/$ARM --release"
	echo "or point SMOKE_DATA at an existing build."
	echo "SMOKE sft: FAIL (dataset absent)"
	exit 1
fi
echo "rows: $(wc -l <"$DATA/train_rft_root.jsonl")  sha256: $(sha256sum "$DATA/train_rft_root.jsonl" | cut -c1-16)..."

# --data_dir carries SMOKE_DATA through; without it train.py reads the arm config's
# `data_dir: outputs/datasets/<arm>` (relative to src/sft/) and ignores SMOKE_DATA.
"$ACC" launch --config_file "$FSDP" train.py \
	--config "configs/$ARM.yaml" --data_dir "$DATA" --smoke --run_suffix _smoke
status=$?

if [ $status -eq 0 ]; then echo "SMOKE sft: PASS"; else echo "SMOKE sft: FAIL (exit $status)"; fi
exit $status
