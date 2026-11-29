#!/bin/bash

#SBATCH --job-name=AD_STAR_INDEX
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=11_logs/STAR_INDEX_%j.out
#SBATCH --error=11_logs/STAR_INDEX_%j.err

set -euo pipefail

cd "${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate gse296540_rmats

FASTA="01_reference/genome/Homo_sapiens.GRCh38.dna.primary_assembly.fa"

GTF="01_reference/annotation/Homo_sapiens.GRCh38.115.gtf"

INDEX="01_reference/STAR_index"

echo "=== JOB START ==="
date
hostname

echo "=== DECOMPRESSING REFERENCE ==="

gzip -dc "${FASTA}.gz" > "$FASTA"
gzip -dc "${GTF}.gz" > "$GTF"

echo "=== REFERENCE FILES ==="
ls -lh "$FASTA" "$GTF"

echo "=== STAR VERSION ==="
STAR --version

echo "=== BUILDING STAR INDEX ==="

STAR \
    --runMode genomeGenerate \
    --runThreadN "$SLURM_CPUS_PER_TASK" \
    --genomeDir "$INDEX" \
    --genomeFastaFiles "$FASTA" \
    --sjdbGTFfile "$GTF" \
    --sjdbOverhang 49 \
    --limitGenomeGenerateRAM 60000000000 \
    --outFileNamePrefix "$INDEX/"

echo "=== VALIDATING INDEX ==="

for f in Genome SA SAindex genomeParameters.txt chrName.txt; do
    test -s "$INDEX/$f"
    echo "$f: PASS"
done

du -sh "$INDEX"

echo "=== STAR INDEX COMPLETED ==="
date
