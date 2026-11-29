#!/bin/bash
#SBATCH --job-name=AD_RMATS_PREP
#SBATCH --partition=cpu
#SBATCH --array=0-288%20
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=11_logs/RMATS_PREP_%A_%a.out
#SBATCH --error=11_logs/RMATS_PREP_%A_%a.err

set -euo pipefail

BASE="${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}"
SCRATCH="/scratch3/workspace/${USER}-ad_star_overnight"
ROOT="$SCRATCH/rmats_production"

cd "$BASE"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate gse296540_rmats

MANIFEST="$ROOT/input/prep_tasks.tsv"

read -r SRR SPLIT BAM BAM_LIST < <(
python - "$MANIFEST" "$SLURM_ARRAY_TASK_ID" <<'PY'
import csv
import sys

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f, delimiter="\t"))

row = rows[int(sys.argv[2])]

assert int(row["task_id"]) == int(sys.argv[2])

print(
    row["run_accession"],
    row["split"],
    row["bam_path"],
    row["bam_list"]
)
PY
)

GTF="$SCRATCH/01_reference/annotation/Homo_sapiens.GRCh38.115.gtf"

TASK="$ROOT/prep/$SPLIT/$SRR"

test ! -e "$TASK"

mkdir -p "$TASK/tmp" "$TASK/output"

echo "=== RMATS PREPARATION START ==="
date
hostname

echo "Sample: $SRR"
echo "Split: $SPLIT"
echo "BAM: $BAM"

rmats.py --version

test -s "$BAM"
test -s "$BAM_LIST"
test -s "$GTF"

echo "=== RUNNING RMATS PREP ==="

rmats.py \
    --b1 "$BAM_LIST" \
    --gtf "$GTF" \
    --od "$TASK/output" \
    --tmp "$TASK/tmp" \
    -t single \
    --readLength 50 \
    --libType fr-firststrand \
    --anchorLength 8 \
    --nthread "$SLURM_CPUS_PER_TASK" \
    --task prep \
    --statoff

echo "=== VALIDATING INTERMEDIATE FILE ==="

shopt -s nullglob

FILES=("$TASK/tmp/"*.rmats)

test "${#FILES[@]}" -eq 1
test -s "${FILES[0]}"

ls -lh "${FILES[0]}"

echo "=== RMATS PREP COMPLETED ==="
date

touch "$TASK/PREP_SUCCESS"
