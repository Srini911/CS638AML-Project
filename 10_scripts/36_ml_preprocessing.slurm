#!/bin/bash
#SBATCH --job-name=AD_ML_PREP
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=11_logs/ML_PREP_%j.out
#SBATCH --error=11_logs/ML_PREP_%j.err

set -euo pipefail

cd "${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}"

source "$(conda info --base)/etc/profile.d/conda.sh"

conda activate gse303472_ml

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4

echo "=== ML PREPROCESSING START ==="
date
hostname

python -u 10_scripts/35_ml_preprocessing.py

echo "=== OUTPUT STORAGE ==="

du -sh 07_ml/preprocessing
du -sh 08_results/ml_preprocessing

echo "=== JOB COMPLETE ==="
date
