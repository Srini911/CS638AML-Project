#!/bin/bash
#SBATCH --job-name=AD_LECTURE_ML
#SBATCH --partition=cpu
#SBATCH --array=0-15%8
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=11_logs/LECTURE_ML_%A_%a.out
#SBATCH --error=11_logs/LECTURE_ML_%A_%a.err

set -euo pipefail

cd "${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}"

source "$(conda info --base)/etc/profile.d/conda.sh"

conda activate gse303472_ml

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

date
hostname

python -u \
10_scripts/machine_learning/03_hyperparameter_tuning.py \
"$SLURM_ARRAY_TASK_ID"

date
