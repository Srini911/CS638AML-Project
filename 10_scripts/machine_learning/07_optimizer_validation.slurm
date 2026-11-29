#!/bin/bash
#SBATCH --job-name=AD_GD_VERIFY
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=11_logs/AD_GD_VERIFY_%j.out
#SBATCH --error=11_logs/AD_GD_VERIFY_%j.err

set -euo pipefail

cd "${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}"

source "$(conda info --base)/etc/profile.d/conda.sh"

conda activate gse303472_ml

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

python -u \
10_scripts/machine_learning/06_optimizer_validation.py

