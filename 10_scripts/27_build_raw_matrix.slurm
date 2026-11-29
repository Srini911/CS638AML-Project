#!/bin/bash
#SBATCH --job-name=AD_RAW_MATRIX
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=11_logs/RAW_MATRIX_%j.out
#SBATCH --error=11_logs/RAW_MATRIX_%j.err

set -euo pipefail

cd "${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate gse303472_ml

echo "=== MATRIX CONSTRUCTION START ==="
date

python -u 10_scripts/26_build_raw_psi_matrix.py

echo "=== OUTPUT STORAGE ==="
du -sh 06_feature_matrix/production_raw

echo "=== JOB COMPLETE ==="
date
