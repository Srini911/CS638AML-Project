#!/bin/bash
#SBATCH --job-name=AD_TRAIN_POST
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=11_logs/RMATS_TRAIN_POST_%j.out
#SBATCH --error=11_logs/RMATS_TRAIN_POST_%j.err

set -euo pipefail

BASE="${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}"

SCRATCH="/scratch3/workspace/${USER}-ad_star_overnight"
ROOT="$SCRATCH/rmats_production"

cd "$BASE"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate gse296540_rmats

GTF="$SCRATCH/01_reference/annotation/Homo_sapiens.GRCh38.115.gtf"

BAM_LIST="$ROOT/input/training_bam.txt"

TMP="$ROOT/combined_prep/training"

OUT="$ROOT/post/training"

FINAL="$BASE/05_rmats/production/training"
FIXED="$BASE/05_rmats/production/fixed_events"

echo "=== TRAINING POST-PROCESSING START ==="
date
hostname

rmats.py --version

test -s "$GTF"
test -s "$BAM_LIST"

test "$(find "$TMP" -maxdepth 1 -name '*.rmats' | wc -l)" -eq 173

test "$(tr ',' '\n' < "$BAM_LIST" | wc -l)" -eq 173

test ! -e "$OUT"
test ! -e "$FINAL"
test ! -e "$FIXED"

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
)

echo "=== RMATS INTEGRITY CHECK ==="

rmats.py "${ARGS[@]}" --task inte

echo "=== INTEGRITY COMMAND COMPLETED ==="

echo "=== TRAINING EVENT DISCOVERY ==="
date

rmats.py "${ARGS[@]}" --task post

echo "=== VALIDATING OUTPUT FILES ==="

for TYPE in SE A5SS A3SS MXE RI; do

    test -s "$OUT/fromGTF.${TYPE}.txt"
    test -s "$OUT/${TYPE}.MATS.JC.txt"
    test -s "$OUT/JC.raw.input.${TYPE}.txt"

    echo "$TYPE: PASS"

    echo "Discovered events:"
    awk 'END {print NR-1}' "$OUT/fromGTF.${TYPE}.txt"

    echo "Quantified JC events:"
    awk 'END {print NR-1}' "$OUT/${TYPE}.MATS.JC.txt"

done

echo "=== TRANSFERRING PERMANENT RESULTS ==="

mkdir -p "$FINAL" "$FIXED"

rsync -av "$OUT/" "$FINAL/"

for TYPE in SE A5SS A3SS MXE RI; do

    cp -p \
    "$FINAL/fromGTF.${TYPE}.txt" \
    "$FIXED/"

done

(
    cd "$FIXED"
    sha256sum fromGTF.*.txt > SHA256SUMS
    sha256sum -c SHA256SUMS
)

touch "$FINAL/TRAINING_POST_SUCCESS"

echo "=== FINAL OUTPUT STORAGE ==="

du -sh "$FINAL" "$FIXED"

echo "=== TRAINING POST-PROCESSING COMPLETED ==="
date
