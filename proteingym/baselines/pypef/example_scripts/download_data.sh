#!/bin/bash
# Downloads the ProteinGym files needed to score the supervised substitution benchmark
# with PyPEF into $PROTEINGYM_CACHE (the default of configs/proteingym_data_setup.yaml).
# DMS_substitutions.csv ships with this repository (reference_files/).
set -e

VERSION="v1.3"
PROTEINGYM_CACHE="${PROTEINGYM_CACHE:-$HOME/.cache/ProteinGym}"
BASE_URL="https://marks.hms.harvard.edu/proteingym/ProteinGym_${VERSION}"
mkdir -p "$PROTEINGYM_CACHE"
cd "$PROTEINGYM_CACHE"

for FILENAME in \
    "cv_folds_singles_substitutions.zip" \
    "cv_folds_multiples_substitutions.zip" \
    "DMS_msa_files.zip" \
    "ProteinGym_AF2_structures.zip"
do
    echo "Downloading $FILENAME ..."
    curl -O "${BASE_URL}/${FILENAME}"
    unzip -q -o "$FILENAME" && rm "$FILENAME"
done

# The published baselines' per-mutant predictions. aggregate_scores.py takes the benchmark's
# target column (normalized_targets) from here, so that PyPEF is scored against the same
# targets as every other model. Needed only for that step, and kept zipped: it reads members
# straight out of the archive (3.3 GB unzipped, 270 MB as a zip).
echo "Downloading DMS_supervised_substitutions_scores.zip (kept zipped) ..."
curl -O "${BASE_URL}/DMS_supervised_substitutions_scores.zip"
