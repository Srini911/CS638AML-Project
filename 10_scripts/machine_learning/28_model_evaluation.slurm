#!/bin/bash
#SBATCH --job-name=AD_FINAL_TEST
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=11_logs/AD_FINAL_TEST_%j.out
#SBATCH --error=11_logs/AD_FINAL_TEST_%j.err

set -euo pipefail

cd "${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}"

source "$(conda info --base)/etc/profile.d/conda.sh"

conda activate gse303472_ml

export OPENBLAS_NUM_THREADS=4
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

python -u \
10_scripts/machine_learning/27_model_evaluation.py

