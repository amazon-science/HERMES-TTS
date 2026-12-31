#!/usr/bin/env bash
# Run every inference path the paper uses against a REAL model, on four problems.
#
# The CPU suite (tests/) proves the harness logic with a scripted backend. This proves the other
# half: that a vLLM engine, the tokenizer budgeting, the shard protocol and the graders work on real
# generations. Four problems and two samples, so it is minutes rather than GPU-days.
#
#   sbatch --gres=gpu:1 --time 3:00:00 src/tests/smoke_gpu.sh              # verified, ~1h52m
#   SMOKE_GPUS=8 sbatch --gres=gpu:8 --exclusive src/tests/smoke_gpu.sh    # see the caveat below
#
# Runs one cell at a time by DEFAULT, the configuration verified to pass: all ten, on one GPU, in 1h52m.
#
# The cells are independent -- each has its own output directory and they share only the read-only
# model and dataset -- so SMOKE_GPUS=N fans them out N-at-a-time, one per card, bounded by the slowest
# cell (DSM, ~20 min). That path is OPT-IN and unverified: its runs failed vLLM's memory check, as a
# sequential run does on a card another tenant is using. SMOKE_GPU_UTIL is the knob that matters there.
#
# Every cell prints "SMOKE <name>: PASS|FAIL". The script keeps going after a failure and exits
# non-zero if any cell failed, so one run tells you everything that is broken rather than the first.
set -uo pipefail

# Locate src/. Under `sbatch`, $0 is Slurm's spool copy (/var/spool/slurmd/job*/slurm_script), so
# $0-relative alone lands outside the tree; it is still tried FIRST so `srun path/to/script` tests the
# tree the script lives in. SMOKE_SRC overrides; the marker file makes a wrong guess loud.
if [ -n "${SMOKE_SRC:-}" ] && [ ! -f "${SMOKE_SRC}/harness/single_shot.py" ]; then
	echo "SMOKE gpu: FAIL (SMOKE_SRC=$SMOKE_SRC has no harness/single_shot.py; it must name src/ itself)"
	exit 1
fi
_found=
for _c in "${SMOKE_SRC:-}" "$(dirname "$0")/.." "${SLURM_SUBMIT_DIR:+$SLURM_SUBMIT_DIR/src}" "$PWD"; do
	if [ -n "$_c" ] && [ -f "$_c/harness/single_shot.py" ]; then
		cd "$_c" || {
			echo "SMOKE gpu: FAIL (cannot cd $_c)"
			exit 1
		}
		_found=1
		break
	fi
done
if [ -z "$_found" ]; then
	echo "SMOKE gpu: FAIL (cannot locate src/; set SMOKE_SRC=/path/to/src)"
	exit 1
fi
SRC=$PWD
echo "src=$SRC" # the only record of which clone was tested, and the cells below rm -rf under it
PY=$SRC/.venv_unified/bin/python
# The paper's base model, as a Hub id, so this needs no author artifact -- only network or a warm HF cache.
MODEL=${SMOKE_MODEL:-Qwen/Qwen3-4B-Instruct-2507}
# Check a local path here: a missing one otherwise clears the free-memory gate, spends the allocation,
# then fails every cell with a HuggingFace "Repo id must be in the form 'namespace/repo_name'" error,
# visible only in the per-cell logs. A Hub id is `namespace/name` -- exactly one slash. Anything with
# none or several, including a relative path such as `rl/prepared/base_qwen3_4b`, is a path.
case "$MODEL" in
*/*/*| /*) _is_path=1 ;;
*/*) _is_path= ;;
*) _is_path=1 ;;
esac
if [ -n "$_is_path" ] && [ ! -e "$MODEL" ]; then
	echo "SMOKE gpu: FAIL (no model at $MODEL)"
	echo "  -> set SMOKE_MODEL to an existing directory, or to a Hub id like Qwen/Qwen3-4B-Instruct-2507."
	exit 1
fi
if [ ! -f harness/datasets/curated/pooled_aime_hmmt_238.json ]; then
	echo "SMOKE gpu: FAIL (no harness/datasets/curated/pooled_aime_hmmt_238.json)"
	echo "  -> run \`python data_curation/fetch_data.py\` from src/ to download and build it."
	exit 1
fi
OUT=${SMOKE_OUT:-$SRC/outputs/smoke_gpu}
DATA=$OUT/problems.json
N=${SMOKE_N:-2}
# vLLM's --gpu_memory_utilization is a fraction of the card's TOTAL memory, and it refuses to start if
# that fraction exceeds what is currently FREE. On a shared card a fixed fraction fails with an opaque
# "Engine core initialization failed", so size it from free memory less a 1 GiB margin, capped at
# SMOKE_GPU_UTIL.
UTIL_CAP=${SMOKE_GPU_UTIL:-0.85}
GPUS=${SMOKE_GPUS:-1}  # 1 = the verified path; see the header before raising it

mkdir -p "$OUT"

# Size the engine to the memory that is actually free, and refuse up front with a readable message if
# there is not enough for the model. A 4B model in bf16 is ~8 GiB; below ~10 GiB there is no room left
# for a KV cache and the run is not worth starting.
read -r FREE_MIB TOTAL_MIB < <(nvidia-smi --query-gpu=memory.free,memory.total --format=csv,noheader,nounits |
	head -1 | tr -d ',')
UTIL=$("$PY" -c "
import sys
free, total, cap = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
print(f'{min(cap, max(0.0, (free - 1024.0) / total)):.2f}')
" "$FREE_MIB" "$TOTAL_MIB" "$UTIL_CAP")
NEED_MIB=$("$PY" -c "print(int(float('$UTIL') * float('$TOTAL_MIB')))")
echo "model=$MODEL out=$OUT n=$N gpus=$GPUS"
echo "gpu: ${FREE_MIB}/${TOTAL_MIB} MiB free -> gpu_memory_utilization=$UTIL (~${NEED_MIB} MiB)"
if [ "$NEED_MIB" -lt 10240 ]; then
	echo "SMOKE ABORT: only ${FREE_MIB} MiB free on this GPU; the 4B model plus a usable KV cache needs"
	echo "  ~10 GiB. Another tenant is holding the card -- get a freer one (--exclusive), or point"
	echo "  SMOKE_MODEL at a smaller model."
	exit 1
fi
"$PY" - "$DATA" <<'EOF'
import json, sys
# Four problems spread across the panel, so one bad contest cannot make the smoke look fine.
rows = json.load(open("harness/datasets/curated/pooled_aime_hmmt_238.json"))
picked = [rows[0], rows[1], rows[120], rows[121]]
json.dump(picked, open(sys.argv[1], "w"), indent=1)
print(f"wrote {sys.argv[1]}: {[r['id'] for r in picked]}")
EOF

# Engine flags every worker shares. enforce_eager skips CUDA-graph capture, which dominates start-up
# on a run this short.
ENGINE=(--model_path "$MODEL" --dataset_path "$DATA" --enforce_eager --gpu_memory_utilization "$UTIL")
HARNESS=(--backend vllm --no_declare_strategy "${ENGINE[@]}")

# Two directory rules:
#   * the run manifest is written to <shard_dir>.parent and it pins the spec, so every cell needs its
#     OWN parent or the second cell refuses to start against the first cell's manifest;
#   * finalize removes the shard dir when it is done, so --output must live OUTSIDE it.
#
# A single-window run needs no --bare_start_context: _ctx_ceiling counts the digester's budget only
# when --chain_links > 1 (or --emit_final_digest), because otherwise the digester does not run.
cell_harness() { # name, extra args...
	local name=$1
	shift
	local cell=$OUT/$name
	rm -rf "$cell" && mkdir -p "$cell"
	# Finalize WITH the coverage gate. Each cell carries its own --n and may carry --chain_links, so
	# read them back off the arguments rather than assuming $N: passing the wrong n makes the gate
	# fail on a healthy cell, which is worse than not gating it.
	local _n=$N _links=1 _prev= _a
	for _a in "$@"; do
		case $_a in
		--n=*) _n=${_a#*=} ;;
		--chain_links=*) _links=${_a#*=} ;;
		esac
		case $_prev in
		--n) _n=$_a ;;
		--chain_links) _links=$_a ;;
		esac
		_prev=$_a
	done
	"$PY" meta_harness/generate_meta.py "${HARNESS[@]}" --shard_dir "$cell/shards" "$@" &&
		"$PY" meta_harness/finalize_meta.py --shard_dir "$cell/shards" --output "$cell/merged.jsonl" \
			--dataset "$DATA" --n "$_n" --n_links "$_links"
}

cell_inline() { # name, context_length
	local cell=$OUT/$1
	rm -rf "$cell" && mkdir -p "$cell"
	"$PY" harness/single_shot.py --shard_dir "$cell/shards" --n "$N" --context_length "$2" "${ENGINE[@]}" &&
		"$PY" harness/finalize.py --shard_dir "$cell/shards" --output "$cell/merged.jsonl" \
			--dataset "$DATA" --n "$N"
}

cell_scaffold() { # rsa|dsm
	local cell=$OUT/$1
	rm -rf "$cell" && mkdir -p "$cell"
	"$PY" "harness/${1}_agent.py" --shard_dir "$cell/shards" "${ENGINE[@]}"
}

# name -> the command that runs it. Kept as one table so the fan-out below needs no special cases.
declare -A CELLS=(
	# the three evaluated harnesses (Tab. 2, 3)
	[l1_3step]="cell_harness l1_3step --spec l1_3step --n $N"
	[l2_3step_sv]="cell_harness l2_3step_sv --spec l2_3step_sv --n $N"
	[l2_3step_ss]="cell_harness l2_3step_ss --spec l2_3step_ss --n $N"
	# the untrained mechanisms (Tab. 7, 14)
	[depth2]="cell_harness depth2 --spec l1_3step --depth 2 --n 1"
	[fanout4]="cell_harness fanout4 --spec l1_3step --max_subagents 4 --n 1"
	[windows2]="cell_harness windows2 --spec l1_3step --chain_links 2 --digest_input_budget 6144 --n 1"
	[windows2_control]="cell_harness windows2_control --spec l1_3step --chain_links 2 --digest_input_budget 6144 --ablate_digest --n 1"
	# the inline baseline (Tab. 3)
	[inline_8k]="cell_inline inline_8k 8192"
	# the foreign harnesses (Tab. 6)
	[rsa]="cell_scaffold rsa"
	[dsm]="cell_scaffold dsm"
)

# The 56K inline reference needs a model whose max_position_embeddings reaches it; the prepared RL
# checkpoints are clamped to 8192 by prepare_checkpoint.py --max_pos. Add the cell only when the model
# can serve it, and only with SMOKE_56K=1: it roughly doubles the wall time the header quotes, and its
# ~8 GiB KV cache clears the 10 GiB floor above but fails at engine init on a partly-occupied card.
if [ -n "${SMOKE_56K:-}" ]; then
	# AutoConfig, not json.load on a path: a Hub id is a valid SMOKE_MODEL and has no local config.json.
	MODEL_MAX=$("$PY" -c "
import sys
from transformers import AutoConfig
try:
    print(getattr(AutoConfig.from_pretrained(sys.argv[1]), 'max_position_embeddings', 0) or 0)
except Exception as exc:
    print(f'unreadable: {exc}', file=sys.stderr)
    print(0)
" "$MODEL" || echo 0)
	if [ "$MODEL_MAX" -ge 57344 ]; then
		CELLS[inline_56k]="cell_inline inline_56k 57344"
	else
		echo "SMOKE inline_56k: SKIP (model max_position_embeddings=$MODEL_MAX < 57344)"
	fi
fi

# SMOKE_ONLY="l1_3step inline_8k" runs just those cells, which is how you check a change to one
# worker, or this script itself, without spending two GPU-hours.
if [ -n "${SMOKE_ONLY:-}" ]; then
	for name in "${!CELLS[@]}"; do
		case " $SMOKE_ONLY " in
		*" $name "*) ;;
		*) unset "CELLS[$name]" ;;
		esac
	done
	echo "SMOKE_ONLY=$SMOKE_ONLY -> ${#CELLS[@]} cell(s): ${!CELLS[*]}"
fi

# --- run the cells ------------------------------------------------------------------------------
# Each cell records its own exit status to a file. A subshell cannot set a variable in this shell,
# and report_smoke.py cannot stand in for it: it reports an absent cell as ABSENT, not failed, so its
# exit code passes a run in which every cell died before writing anything.
i=0
for name in "${!CELLS[@]}"; do
	(
		export CUDA_VISIBLE_DEVICES=$((i % GPUS))
		if eval "${CELLS[$name]}" >"$OUT/$name.log" 2>&1; then
			echo PASS >"$OUT/$name.status"
			echo "SMOKE $name: PASS"
		else
			echo FAIL >"$OUT/$name.status"
			echo "SMOKE $name: FAIL (see $OUT/$name.log)"
		fi
	) &
	i=$((i + 1))
	# Keep at most GPUS engines resident: each holds gpu_memory_utilization of one card.
	if [ $((i % GPUS)) -eq 0 ]; then wait; fi
done
wait

failed=0
for name in "${!CELLS[@]}"; do
	[ "$(cat "$OUT/$name.status" 2>/dev/null)" = "PASS" ] || failed=1
done

# --- one report over everything that landed ----------------------------------------------------
"$PY" tests/report_smoke.py "$OUT" || failed=1

echo "=================================================================="
if [ $failed -eq 0 ]; then
	echo "SMOKE ALL PASS (${#CELLS[@]} cells)"
else
	echo "SMOKE HAD FAILURES (see $OUT/*.log)"
fi
exit $failed
