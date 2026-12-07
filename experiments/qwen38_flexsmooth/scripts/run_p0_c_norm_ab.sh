#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 4 ]]; then
  echo "Usage: $0 <capture_dir> <search_A_old_scales.pt> <search_B_task_balanced.pt> <output_root> [physical_npu_ids...]"
  echo "Example: $0 /path/capture /path/A.pt /path/B/search.pt /path/p0_c_norm 0 1 2 3"
  exit 2
fi

CAPTURE=$(realpath "$1")
SEARCH_A=$(realpath "$2")
SEARCH_B=$(realpath "$3")
OUT_ROOT=$(realpath -m "$4")
shift 4
if [[ $# -gt 0 ]]; then
  DEVICES=("$@")
else
  DEVICES=(0 1 2 3)
fi

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

run_arm() {
  local label="$1"
  local search="$2"
  local out="$OUT_ROOT/$label"
  mkdir -p "$out"

  echo "=== Initialize $label ==="
  python -m experiments.qwen38_flexsmooth.mlp_block_forward \
    --capture "$CAPTURE" --search "$search" --output "$out" --init-only

  mkdir -p "$out/logs"
  local worker_count=${#DEVICES[@]}
  local per_worker=$(( (64 + worker_count - 1) / worker_count ))
  local pids=()
  local failed=0

  for ((worker=0; worker<worker_count; worker++)); do
    local start=$((worker * per_worker))
    local end=$((start + per_worker - 1))
    (( end > 63 )) && end=63
    (( start > 63 )) && continue
    local layers=()
    for ((layer=start; layer<=end; layer++)); do layers+=("$layer"); done
    local card="${DEVICES[$worker]}"
    echo "[$label] NPU $card layers ${layers[*]}"
    (
      export ASCEND_RT_VISIBLE_DEVICES="$card"
      python -m experiments.qwen38_flexsmooth.mlp_block_forward \
        --capture "$CAPTURE" \
        --search "$search" \
        --output "$out" \
        --device npu:0 \
        --layers "${layers[@]}" \
        --fp32-samples 2 \
        --resume \
        --no-aggregate
    ) >"$out/logs/npu-${card}.log" 2>&1 &
    pids+=("$!")
  done

  for pid in "${pids[@]}"; do
    if ! wait "$pid"; then failed=1; fi
  done
  if [[ "$failed" -ne 0 ]]; then
    echo "ERROR: $label has failed workers. Results are retained for --resume."
    return 1
  fi

  echo "=== Aggregate $label ==="
  python -m experiments.qwen38_flexsmooth.mlp_block_forward \
    --capture "$CAPTURE" --search "$search" --output "$out" --aggregate-only
  echo "=== Completed $label ==="
}

run_arm A_old_global "$SEARCH_A"
run_arm B_task_balanced "$SEARCH_B"

echo "P0 complete. Compare:"
echo "  $OUT_ROOT/A_old_global/mlp_bf16_norm_ablation.csv"
echo "  $OUT_ROOT/B_task_balanced/mlp_bf16_norm_ablation.csv"
echo "  $OUT_ROOT/A_old_global/mlp_norm_gamma_precision.csv"
echo "  $OUT_ROOT/B_task_balanced/mlp_norm_gamma_precision.csv"
