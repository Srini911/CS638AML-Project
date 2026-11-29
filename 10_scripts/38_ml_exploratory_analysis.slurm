#!/bin/bash
#SBATCH --job-name=AD_ML_EDA
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=11_logs/ML_EDA_%j.out
#SBATCH --error=11_logs/ML_EDA_%j.err

set -euo pipefail

cd "${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}"

source "$(conda info --base)/etc/profile.d/conda.sh"

conda activate gse303472_ml

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4

date

python -u 10_scripts/37_ml_exploratory_analysis.py

date
