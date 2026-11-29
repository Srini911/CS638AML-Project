#!/bin/bash
#SBATCH --job-name=AD_STAGE
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=03:00:00
#SBATCH --output=11_logs/STAGE_%j.out
#SBATCH --error=11_logs/STAGE_%j.err

set -euo pipefail

BASE="${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}"
SCRATCH="/scratch3/workspace/${USER}-ad_star_overnight"

test -d "$SCRATCH"
test -w "$SCRATCH"

mkdir -p "$SCRATCH"/{00_metadata,02_fastq,03_qc/fastqc,04_alignment,01_reference,11_logs}

echo "=== STAGING START ==="
date

echo "=== COPYING STAR INDEX ==="

rsync -a "$BASE/01_reference/STAR_index/" \
"$SCRATCH/01_reference/STAR_index/"

echo "=== COPYING FASTQ FILES ==="

rsync -a "$BASE/02_fastq/" \
"$SCRATCH/02_fastq/"

echo "=== COPYING METADATA ==="

rsync -a "$BASE/00_metadata/" \
"$SCRATCH/00_metadata/"

echo "=== VALIDATING STAGED FILES ==="

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate gse303472_ml

python - "$SCRATCH" <<'PY'
import sys
import pandas as pd
from pathlib import Path

base = Path(sys.argv[1])

df = pd.read_csv(
    base / "00_metadata/GSE125583_full_download_manifest.tsv",
    sep="\t"
)

assert len(df) == 289
assert df["run_accession"].nunique() == 289

for row in df.itertuples():
    p = base / "02_fastq" / f"{row.run_accession}.fastq.gz"
    assert p.is_file(), f"Missing: {p}"
    assert p.stat().st_size == int(row.fastq_bytes), f"Size mismatch: {p}"

print("ALL 289 FASTQ FILES: PASS")
PY

for f in Genome SA SAindex genomeParameters.txt chrName.txt; do
    test -s "$SCRATCH/01_reference/STAR_index/$f"
    test "$(stat -c%s "$SCRATCH/01_reference/STAR_index/$f")" \
        -eq "$(stat -c%s "$BASE/01_reference/STAR_index/$f")"
done

echo "STAR INDEX: PASS"
echo "STAGING COMPLETED SUCCESSFULLY"
date
