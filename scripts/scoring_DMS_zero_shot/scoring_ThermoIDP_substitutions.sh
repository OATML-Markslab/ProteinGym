#!/bin/bash

source ../zero_shot_config.sh

export output_scores_folder="${DMS_output_score_folder_subs}/ThermoIDP"

# Optional: pass a single 0-based DMS_index (0..216) for array jobs,
# or omit --DMS_index to score all 217 ProteinGym v1.3 assays in ~90s on CPU.
if [ -n "${DMS_index}" ]; then
    python ../../proteingym/baselines/thermo_idp/compute_fitness.py \
        --DMS_reference_file_path "${DMS_reference_file_path_subs}" \
        --DMS_data_folder "${DMS_data_folder_subs}" \
        --DMS_index "${DMS_index}" \
        --output_scores_folder "${output_scores_folder}" \
        --mode additive \
        --score_column ThermoIDP_score
else
    python ../../proteingym/baselines/thermo_idp/compute_fitness.py \
        --DMS_reference_file_path "${DMS_reference_file_path_subs}" \
        --DMS_data_folder "${DMS_data_folder_subs}" \
        --output_scores_folder "${output_scores_folder}" \
        --mode additive \
        --score_column ThermoIDP_score
fi
