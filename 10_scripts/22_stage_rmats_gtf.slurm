#!/bin/bash
#SBATCH --job-name=AD_GTF_STAGE
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=02:00:00
#SBATCH --output=11_logs/GTF_STAGE_%j.out
#SBATCH --error=11_logs/GTF_STAGE_%j.err

set -euo pipefail

BASE="${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}"
SCRATCH="/scratch3/workspace/${USER}-ad_star_overnight"

SOURCE="$BASE/01_reference/annotation/Homo_sapiens.GRCh38.115.gtf"

DEST="$SCRATCH/01_reference/annotation"

mkdir -p "$DEST"

echo "=== GTF STAGING START ==="
date

rsync -av --partial "$SOURCE" "$DEST/"

TARGET="$DEST/Homo_sapiens.GRCh38.115.gtf"

echo "=== FILE SIZE VALIDATION ==="

test "$(stat -c%s "$SOURCE")" \
-eq "$(stat -c%s "$TARGET")"

echo "FILE SIZE: PASS"

echo "=== CHECKSUM VALIDATION ==="

SOURCE_MD5=$(md5sum "$SOURCE" | awk '{print $1}')
TARGET_MD5=$(md5sum "$TARGET" | awk '{print $1}')

test "$SOURCE_MD5" = "$TARGET_MD5"

echo "MD5 CHECKSUM: PASS"

ls -lh "$TARGET"

echo "=== GTF STAGING COMPLETED ==="
date
