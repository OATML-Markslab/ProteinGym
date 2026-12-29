#!/bin/bash
# Turns PyPEF's raw predictions into the two artefacts the benchmark needs:
#   1. prediction files on the standardized target scale of the published baselines, which is
#      what proteingym/merge_supervised.py expects to find in <DMS_output_score_folder_subs>,
#   2. the long-format table consumed by performance_DMS_supervised_benchmarks.py
#      (results/pypef_hybrid_scores.csv in this folder).
# Step 2 reads the raw predictions and standardizes them internally, and takes the targets from
# the benchmark's own supervised score files, so that PyPEF is compared against the same
# target column as every other model (see aggregate_scores.py).
set -e

# Run from anywhere: paths in the config and below are relative to the repository root.
cd "$(dirname "${BASH_SOURCE[0]}")/../../../.."

python proteingym/baselines/pypef/benchmark_runs/standardize_predictions.py \
    --scores_dir model_scores/supervised_substitutions \
    --output_dir model_scores_standardized/supervised_substitutions

PROTEINGYM_CACHE="${PROTEINGYM_CACHE:-$HOME/.cache/ProteinGym}"

python proteingym/baselines/pypef/benchmark_runs/aggregate_scores.py \
    --scores_dir model_scores/supervised_substitutions \
    --input_scale raw \
    --benchmark_scores "${PROTEINGYM_CACHE}/DMS_supervised_substitutions_scores.zip" \
    --output_file proteingym/baselines/pypef/results/pypef_hybrid_scores.csv
