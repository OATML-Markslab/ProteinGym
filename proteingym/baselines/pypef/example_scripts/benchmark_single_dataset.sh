#!/bin/bash
# Score one DMS assay with one CV scheme.
set -e

# Run from anywhere: paths in the config and below are relative to the repository root.
cd "$(dirname "${BASH_SOURCE[0]}")/../../../.."

export PYTHONHASHSEED=42
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TRITON_DEFAULT_FP_FUSION=1   # ProSST's structure quantizer is torch.compile'd

python proteingym/baselines/pypef/benchmark_runs/pgym_cv_benchmark.py \
    DMS_idx=0 \
    split_method=fold_random_5 \
    llm=prosst+esm+pmpnn
