#!/bin/bash
# Score all 217 substitution assays for one CV scheme, as submitted.
# Takes several days on one GPU.
set -e

# Run from anywhere: paths in the config and below are relative to the repository root.
cd "$(dirname "${BASH_SOURCE[0]}")/../../../.."

SPLIT_METHOD="${1:-fold_random_5}"
MAX_IDX="${2:-216}"

export PYTHONHASHSEED=42
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TRITON_DEFAULT_FP_FUSION=1

for ((i=0; i<=MAX_IDX; i++)); do
    echo -e "\n\nDMS_idx=$i  split_method=$SPLIT_METHOD"
    python proteingym/baselines/pypef/benchmark_runs/pgym_cv_benchmark.py \
        DMS_idx="$i" \
        split_method="$SPLIT_METHOD" \
        llm=prosst+esm+pmpnn
done
