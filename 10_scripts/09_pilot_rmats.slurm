#!/bin/bash
#SBATCH --job-name=AD_PILOT_RMATS
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=11_logs/PILOT_RMATS_%j.out
#SBATCH --error=11_logs/PILOT_RMATS_%j.err

set -euo pipefail

BASE="${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}"

cd "$BASE"

source "$(conda info --base)/etc/profile.d/conda.sh"

conda activate gse296540_rmats

GTF="$BASE/01_reference/annotation/Homo_sapiens.GRCh38.115.gtf"

PILOT="$BASE/05_rmats/pilot"

echo "=== rMATS PILOT START ==="
date
hostname

rmats.py --version

echo "=== INPUT BAM FILES ==="

cat "$PILOT/input/AD_bam.txt"
cat "$PILOT/input/Control_bam.txt"

echo "=== RUNNING rMATS ==="

rmats.py \
    --b1 "$PILOT/input/AD_bam.txt" \
    --b2 "$PILOT/input/Control_bam.txt" \
    --gtf "$GTF" \
    --od "$PILOT/output" \
    --tmp "$PILOT/tmp" \
    -t single \
    --readLength 50 \
    --libType fr-unstranded \
    --anchorLength 8 \
    --nthread "$SLURM_CPUS_PER_TASK" \
    --task both \
    --statoff

echo "=== VALIDATING OUTPUTS ==="

for TYPE in SE A5SS A3SS MXE RI; do

    FILE="$PILOT/output/${TYPE}.MATS.JC.txt"

    test -s "$FILE"

    echo "$TYPE: PASS"
    wc -l "$FILE"

done

echo "=== OUTPUT STORAGE ==="
du -sh "$PILOT/output" "$PILOT/tmp"

echo "=== rMATS PILOT COMPLETED ==="
date
