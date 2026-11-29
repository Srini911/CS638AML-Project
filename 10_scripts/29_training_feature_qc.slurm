#!/bin/bash
#SBATCH --job-name=AD_ML_QC
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=11_logs/ML_QC_%j.out
#SBATCH --error=11_logs/ML_QC_%j.err

set -euo pipefail

cd "${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate gse303472_ml

date

python -u 10_scripts/28_training_feature_qc.py

date
