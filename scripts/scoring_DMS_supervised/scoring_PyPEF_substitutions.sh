#!/bin/bash

source ../zero_shot_config.sh
source activate pypef_env

# Supervised 5-fold CV scoring of one DMS assay with the PyPEF hybrid model.
# See proteingym/baselines/pypef/README.md for the installation and the data download.

export DMS_index="Experiment index to run (e.g. 0,1,...,216)"
export split_method="fold_random_5"   # fold_random_5 | fold_modulo_5 | fold_contiguous_5
export llm="prosst+esm+pmpnn"         # esm | prosst | pmpnn, or any '+'-combination

# Root of the supervised score files. zero_shot_config.sh only defines folders for the
# zero-shot benchmarks, so this follows the supervised layout that merge_supervised.py
# expects by default (--model_scores_location), i.e. one subfolder per CV scheme below:
#   <root>/<split_method>/pypef_hybrid/<llm>/<DMS_id>.csv
# Pass the same path to merge_all_scores.sh as DMS_output_score_folder_subs, and to
# the scripts in proteingym/baselines/pypef/benchmark_runs as --scores_dir.
export DMS_output_score_folder_supervised_subs="${PROTEINGYM_CACHE}/model_scores/supervised_substitutions"

# Reproducibility: ProSST's structure quantizer is torch.compile'd, and Triton >= 3.10
# changed the default of floating point fusion.
export PYTHONHASHSEED=42
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TRITON_DEFAULT_FP_FUSION=1

python ../../proteingym/baselines/pypef/benchmark_runs/pgym_cv_benchmark.py \
            DMS_idx=${DMS_index} \
            split_method=${split_method} \
            llm=${llm} \
            DMS_reference_file_path=${DMS_reference_file_path_subs} \
            DMS_data_folder_singles=${PROTEINGYM_CACHE}/cv_folds_singles_substitutions \
            DMS_data_folder_multiples=${PROTEINGYM_CACHE}/cv_folds_multiples_substitutions \
            DMS_MSA_data_path=${DMS_MSA_data_folder} \
            DMS_PDB_data_path=${PROTEINGYM_CACHE}/ProteinGym_AF2_structures \
            output_scores_folder=${DMS_output_score_folder_supervised_subs}
