#!/bin/bash
#SBATCH --job-name=AD_LEARNING
#SBATCH --partition=cpu
#SBATCH --array=0-20%8
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=11_logs/AD_LEARNING_%A_%a.out
#SBATCH --error=11_logs/AD_LEARNING_%A_%a.err

set -euo pipefail

cd "${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}"

source "$(conda info --base)/etc/profile.d/conda.sh"

conda activate gse303472_ml

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

date
hostname

python -u \
10_scripts/machine_learning/12_learning_curve_analysis.py \
"$SLURM_ARRAY_TASK_ID"

date
