#!/bin/bash
# PyPEF is on PyPI; hydra-core is only needed for the benchmark script itself.
# For a CUDA build of torch, add the index of your CUDA version, e.g.
#   pip install pypef==0.6.1 --extra-index-url https://download.pytorch.org/whl/cu132
# This script runs in its own shell and so cannot leave the environment active in yours.
set -e

conda create -y -n pypef_env python=3.13
eval "$(conda shell.bash hook)"
conda activate pypef_env
pip install pypef==0.6.1 hydra-core

echo
echo "Activate the environment before scoring:"
echo "    conda activate pypef_env"
