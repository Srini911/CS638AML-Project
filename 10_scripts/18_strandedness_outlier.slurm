#!/bin/bash
#SBATCH --job-name=AD_STRAND_CHECK
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=11_logs/STRAND_CHECK_%j.out
#SBATCH --error=11_logs/STRAND_CHECK_%j.err

set -euo pipefail

BASE="${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}"
SCRATCH="/scratch3/workspace/${USER}-ad_star_overnight"

cd "$BASE"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate gse125583_strandedness

SRR="SRR8482780"

BAM="$SCRATCH/04_alignment/$SRR/Aligned.sortedByCoord.out.bam"
BED="$BASE/03_qc/strandedness/Homo_sapiens.GRCh38.115.bed"

OUT="$BASE/03_qc/strandedness_recheck"

mkdir -p "$OUT"

test -s "$BAM"
test -s "$BED"

for N in 2000000 10000000; do

    echo "=== SAMPLE SIZE: $N ==="
    date

    infer_experiment.py \
    -r "$BED" \
    -i "$BAM" \
    -s "$N" \
    -q 30 \
    | tee "$OUT/${SRR}_${N}_strandedness.txt"

done

echo "=== STRANDEDNESS RECHECK COMPLETE ==="
date
