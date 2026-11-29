#!/bin/bash
#SBATCH --job-name=AD_FULL_STRAND
#SBATCH --partition=cpu
#SBATCH --array=0-288%20
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=11_logs/FULL_STRAND_%A_%a.out
#SBATCH --error=11_logs/FULL_STRAND_%A_%a.err

set -euo pipefail

BASE="${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}"
SCRATCH="/scratch3/workspace/${USER}-ad_star_overnight"

cd "$BASE"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate gse125583_strandedness

MANIFEST="$BASE/00_metadata/GSE125583_master_metadata.tsv"

SRR=$(python - "$MANIFEST" "$SLURM_ARRAY_TASK_ID" <<'PY'
import csv
import sys

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f, delimiter="\t"))

assert len(rows) == 289
assert len({r["run_accession"] for r in rows}) == 289

print(rows[int(sys.argv[2])]["run_accession"])
PY
)

BED="$BASE/03_qc/strandedness/Homo_sapiens.GRCh38.115.bed"

OUT="$BASE/03_qc/strandedness_full"

mkdir -p "$OUT"

PROJECT_BAM="$BASE/04_alignment/$SRR/Aligned.sortedByCoord.out.bam"

SCRATCH_BAM="$SCRATCH/04_alignment/$SRR/Aligned.sortedByCoord.out.bam"

test -s "$PROJECT_BAM"
test -s "${PROJECT_BAM}.bai"
test -s "$BED"

if [ -s "$SCRATCH_BAM" ] && [ -s "${SCRATCH_BAM}.bai" ]; then
    BAM="$SCRATCH_BAM"
else
    BAM="$PROJECT_BAM"
fi

echo "=== SAMPLE: $SRR ==="
date

echo "=== INPUT BAM ==="
echo "$BAM"

echo "=== STRANDEDNESS INFERENCE ==="

TMP="$OUT/${SRR}_strandedness.txt.part"
FINAL="$OUT/${SRR}_strandedness.txt"

infer_experiment.py \
-r "$BED" \
-i "$BAM" \
-s 200000 \
-q 30 > "$TMP"

grep -q "This is SingleEnd Data" "$TMP"
grep -q 'Fraction of reads explained by "++,--"' "$TMP"
grep -q 'Fraction of reads explained by "+-,-+"' "$TMP"

mv -- "$TMP" "$FINAL"

cat "$FINAL"

echo "=== STRANDEDNESS COMPLETED ==="
date
