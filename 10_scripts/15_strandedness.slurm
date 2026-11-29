#!/bin/bash
#SBATCH --job-name=AD_STRAND
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=11_logs/STRAND_%j.out
#SBATCH --error=11_logs/STRAND_%j.err

set -euo pipefail

BASE="${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}"
cd "$BASE"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate gse125583_strandedness

OUT="$BASE/03_qc/strandedness"
TMP="/scratch3/workspace/${USER}-ad_star_overnight/strandedness"

mkdir -p "$OUT" "$TMP"

GTF="$BASE/01_reference/annotation/Homo_sapiens.GRCh38.115.gtf"

echo "=== ANNOTATION CONVERSION ==="

gtfToGenePred "$GTF" "$TMP/genes.genePred"

genePredToBed "$TMP/genes.genePred" "$TMP/genes.bed"

test -s "$TMP/genes.bed"

echo "=== BED12 VALIDATION ==="

awk -F '\t' '
NF != 12 {bad++}
END {
    print "Annotation records:", NR
    print "Invalid records:", bad+0
    if (bad || NR==0) exit 1
}' "$TMP/genes.bed"

cp "$TMP/genes.bed" \
"$OUT/Homo_sapiens.GRCh38.115.bed"

echo "=== STRANDEDNESS INFERENCE ==="

for SRR in SRR8482663 SRR8482865 SRR8482897 SRR8482757; do

    BAM="$BASE/04_alignment/$SRR/Aligned.sortedByCoord.out.bam"

    test -s "$BAM"

    echo "=== SAMPLE: $SRR ==="

    infer_experiment.py \
        -r "$TMP/genes.bed" \
        -i "$BAM" \
        -s 200000 \
        -q 30 \
        | tee "$OUT/${SRR}_strandedness.txt"

done

echo "=== STRANDEDNESS ANALYSIS COMPLETED ==="
date
