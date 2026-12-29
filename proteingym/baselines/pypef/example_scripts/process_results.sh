#!/bin/bash
# Turns PyPEF's raw predictions into the two artefacts the benchmark needs:
#   1. prediction files on the standardized target scale of the published baselines, which is
#      what proteingym/merge_supervised.py expects to find in <DMS_output_score_folder_subs>,
#   2. the long-format table consumed by performance_DMS_supervised_benchmarks.py
#      (results/pypef_hybrid_scores.csv in this folder).
# Step 2 reads the raw predictions and standardizes them internally, and takes the targets from
# the benchmark's own supervised score files, so that PyPEF is compared against the same
# target column as every other model (see aggregate_scores.py).
#
# Both steps cover whatever is present under model_scores/supervised_substitutions, so a run
# over a subset of the assays or CV schemes writes a correspondingly partial table over
# results/pypef_hybrid_scores.csv. That file is tracked, so
#   git checkout -- proteingym/baselines/pypef/results/pypef_hybrid_scores.csv
# restores the committed one; pass --output_file below to write somewhere else instead.
set -e

# Run from anywhere: paths in the config and below are relative to the repository root.
cd "$(dirname "${BASH_SOURCE[0]}")/../../../.."

python proteingym/baselines/pypef/benchmark_runs/standardize_predictions.py \
    --scores_dir model_scores/supervised_substitutions \
    --output_dir model_scores_standardized/supervised_substitutions

PROTEINGYM_CACHE="${PROTEINGYM_CACHE:-$HOME/.cache/ProteinGym}"
BENCHMARK_SCORES="${PROTEINGYM_CACHE}/DMS_supervised_substitutions_scores.zip"

if [ ! -e "${BENCHMARK_SCORES}" ]; then
    echo "Missing ${BENCHMARK_SCORES}" >&2
    echo "It holds the benchmark's own target column; download_data.sh fetches it." >&2
    echo "Without it aggregate_scores.py falls back to PyPEF's own targets, which puts the" >&2
    echo "MSE on a slightly different scale (0.556 instead of 0.558 after aggregation)." >&2
    exit 1
fi

python proteingym/baselines/pypef/benchmark_runs/aggregate_scores.py \
    --scores_dir model_scores/supervised_substitutions \
    --input_scale raw \
    --benchmark_scores "${BENCHMARK_SCORES}" \
    --output_file proteingym/baselines/pypef/results/pypef_hybrid_scores.csv
