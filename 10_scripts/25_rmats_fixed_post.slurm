#!/bin/bash
#SBATCH --job-name=AD_FIXED_POST
#SBATCH --partition=cpu
#SBATCH --array=0-1%2
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=11_logs/RMATS_FIXED_POST_%A_%a.out
#SBATCH --error=11_logs/RMATS_FIXED_POST_%A_%a.err

set -euo pipefail

BASE="${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}"

SCRATCH="/scratch3/workspace/${USER}-ad_star_overnight"
ROOT="$SCRATCH/rmats_production"

cd "$BASE"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate gse296540_rmats

SPLITS=(validation test)

SPLIT="${SPLITS[$SLURM_ARRAY_TASK_ID]}"

GTF="$SCRATCH/01_reference/annotation/Homo_sapiens.GRCh38.115.gtf"

BAM_LIST="$ROOT/input/${SPLIT}_bam.txt"

TMP="$ROOT/combined_prep/$SPLIT"

OUT="$ROOT/post/$SPLIT"

FINAL="$BASE/05_rmats/production/$SPLIT"

FIXED="$BASE/05_rmats/production/fixed_events"

echo "=== FIXED EVENT QUANTIFICATION START ==="

date
hostname

echo "Dataset: $SPLIT"

rmats.py --version

test -s "$GTF"
test -s "$BAM_LIST"

test -f "$BASE/05_rmats/production/training/TRAINING_POST_SUCCESS"

test "$(find "$TMP" -maxdepth 1 -name '*.rmats' | wc -l)" -eq 58

test "$(tr ',' '\n' < "$BAM_LIST" | wc -l)" -eq 58

echo "=== VERIFY FROZEN EVENT CATALOGUE ==="

(
    cd "$FIXED"
    sha256sum -c SHA256SUMS
)

test ! -e "$OUT"
test ! -e "$FINAL"

mkdir -p "$OUT"

ARGS=(
    --b1 "$BAM_LIST"
    --gtf "$GTF"
    --od "$OUT"
    --tmp "$TMP"
    -t single
    --readLength 50
    --libType fr-firststrand
    --anchorLength 8
    --nthread "$SLURM_CPUS_PER_TASK"
    --statoff
    --fixed-event-set "$FIXED"
)

echo "=== RMATS INTEGRITY CHECK ==="

rmats.py "${ARGS[@]}" --task inte

echo "=== FIXED EVENT QUANTIFICATION ==="

rmats.py "${ARGS[@]}" --task post

echo "=== VALIDATE OUTPUT FILES ==="

for TYPE in SE A5SS A3SS MXE RI; do

    test -s "$OUT/fromGTF.${TYPE}.txt"
    test -s "$OUT/${TYPE}.MATS.JC.txt"
    test -s "$OUT/JC.raw.input.${TYPE}.txt"

    EXPECTED=$(awk 'END {print NR-1}' \
        "$FIXED/fromGTF.${TYPE}.txt")

    OBSERVED=$(awk 'END {print NR-1}' \
        "$OUT/${TYPE}.MATS.JC.txt")

    echo "$TYPE: Expected=$EXPECTED Observed=$OBSERVED"

    test "$EXPECTED" -eq "$OBSERVED"

done

echo "=== TRANSFER PERMANENT OUTPUTS ==="

mkdir -p "$FINAL"

rsync -av "$OUT/" "$FINAL/"

echo "=== VERIFY ORIGINAL CATALOGUE UNCHANGED ==="

(
    cd "$FIXED"
    sha256sum -c SHA256SUMS
)

touch "$FINAL/FIXED_POST_SUCCESS"

echo "=== FINAL SUMMARY ==="

cat "$FINAL/summary.txt"

du -sh "$FINAL"

echo "=== FIXED EVENT QUANTIFICATION COMPLETE ==="

date
