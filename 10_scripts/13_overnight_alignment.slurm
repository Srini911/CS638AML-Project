#!/bin/bash
#SBATCH --job-name=AD_FULL_STAR
#SBATCH --partition=cpu
#SBATCH --array=0-284%10
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=11_logs/FULL_STAR_%A_%a.out
#SBATCH --error=11_logs/FULL_STAR_%A_%a.err

set -euo pipefail

BASE="/scratch3/workspace/${USER}-ad_star_overnight"

cd "$BASE"

source "$(conda info --base)/etc/profile.d/conda.sh"

conda activate gse303472_ml

MANIFEST="00_metadata/GSE125583_remaining_download_manifest.tsv"

read -r SRR MD5 BYTES < <(
python - "$MANIFEST" "$SLURM_ARRAY_TASK_ID" <<'PY'
import pandas as pd
import sys

df = pd.read_csv(sys.argv[1], sep="\t")
row = df.iloc[int(sys.argv[2])]

print(
    row["run_accession"],
    row["fastq_md5"],
    int(row["fastq_bytes"])
)
PY
)

FASTQ="$BASE/02_fastq/${SRR}.fastq.gz"
INDEX="$BASE/01_reference/STAR_index"
OUT="$BASE/04_alignment/${SRR}"
QC="$BASE/03_qc/fastqc"

mkdir -p "$OUT" "$QC"

echo "=== SAMPLE: $SRR ==="
date
hostname

echo "=== FASTQ INTEGRITY ==="

test -s "$FASTQ"
test "$(stat -c%s "$FASTQ")" -eq "$BYTES"

printf '%s  %s\n' "$MD5" "$FASTQ" | md5sum -c -

gzip -t "$FASTQ"

echo "FASTQ INTEGRITY: PASS"

echo "=== INDEX VALIDATION ==="

for f in Genome SA SAindex genomeParameters.txt chrName.txt; do
    test -s "$INDEX/$f"
done

echo "STAR INDEX: PASS"

echo "=== FASTQC ==="

conda activate \
"/work/pi_mukulika_ray_umb_edu/$USER/.conda/envs/rna-cli-2025-08"

fastqc --version

fastqc \
    --threads 4 \
    --outdir "$QC" \
    "$FASTQ"

echo "=== STAR ALIGNMENT ==="

conda activate gse296540_rmats

STAR --version

STAR \
    --runThreadN "$SLURM_CPUS_PER_TASK" \
    --genomeDir "$INDEX" \
    --readFilesIn "$FASTQ" \
    --readFilesCommand zcat \
    --outFileNamePrefix "$OUT/" \
    --outSAMtype BAM SortedByCoordinate \
    --outSAMattributes NH HI AS nM XS \
    --alignIntronMin 20 \
    --alignIntronMax 1000000 \
    --outFilterMultimapNmax 20 \
    --limitBAMsortRAM 8000000000

echo "=== BAM VALIDATION ==="

conda activate gse296540_sra

BAM="$OUT/Aligned.sortedByCoord.out.bam"

test -s "$BAM"

samtools quickcheck -v "$BAM"

samtools index \
    -@ 4 \
    "$BAM"

samtools flagstat \
    -@ 4 \
    "$BAM" \
    > "$OUT/flagstat.txt"

samtools idxstats "$BAM" \
    > "$OUT/idxstats.txt"

echo "=== ALIGNMENT STATISTICS ==="

cat "$OUT/Log.final.out"

echo "=== OUTPUT FILES ==="

ls -lh "$OUT"

echo "=== ALIGNMENT COMPLETED ==="
date

echo "=== PRESERVING FINAL OUTPUTS ==="

PROJECT="${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}"

DEST="$PROJECT/04_alignment/$SRR"
TEMP="$PROJECT/12_tmp/${SRR}_${SLURM_JOB_ID}_transfer"

test ! -e "$DEST"
test ! -e "$TEMP"

mkdir -p "$TEMP"

rsync -a "$OUT/" "$TEMP/"

samtools quickcheck -v "$TEMP/Aligned.sortedByCoord.out.bam"

test -s "$TEMP/Aligned.sortedByCoord.out.bam.bai"

samtools idxstats "$TEMP/Aligned.sortedByCoord.out.bam" > /dev/null

grep -q "ALL DONE!" "$TEMP/Log.out"

rsync -a "$QC/${SRR}_fastqc.html" \
"$QC/${SRR}_fastqc.zip" \
"$PROJECT/03_qc/fastqc/"

mv -T -- "$TEMP" "$DEST"

echo "=== FINAL OUTPUT PRESERVED ==="
date
