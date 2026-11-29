#!/bin/bash
#SBATCH --job-name=AD_FASTQ
#SBATCH --partition=cpu
#SBATCH --array=0-3
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=03:00:00
#SBATCH --output=11_logs/FASTQ_%A_%a.out
#SBATCH --error=11_logs/FASTQ_%A_%a.err

set -euo pipefail

cd "${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate gse303472_ml

MANIFEST="00_metadata/GSE125583_pilot_download_manifest.tsv"

read -r SRR URL MD5 BYTES < <(
python - "$MANIFEST" "$SLURM_ARRAY_TASK_ID" <<'PY'
import pandas as pd
import sys

df = pd.read_csv(sys.argv[1], sep="\t")
row = df.iloc[int(sys.argv[2])]

print(
    row["run_accession"],
    row["fastq_ftp"],
    row["fastq_md5"],
    int(row["fastq_bytes"])
)
PY
)

OUT="02_fastq/${SRR}.fastq.gz"

echo "=== SAMPLE: $SRR ==="
date

if [ -f "$OUT" ]; then
    if [ "$(stat -c%s "$OUT")" -eq "$BYTES" ] \
        && echo "$MD5  $OUT" | md5sum -c -; then
        echo "Already downloaded and verified."
        exit 0
    fi
fi

echo "=== DOWNLOAD ==="

wget -c --tries=5 --timeout=60 \
    "https://${URL}" \
    -O "${OUT}.part"

echo "=== FILE SIZE VALIDATION ==="

ACTUAL_BYTES=$(stat -c%s "${OUT}.part")
test "$ACTUAL_BYTES" -eq "$BYTES"

echo "File size: PASS"

echo "=== MD5 VALIDATION ==="

echo "$MD5  ${OUT}.part" | md5sum -c -

echo "=== GZIP VALIDATION ==="

gzip -t "${OUT}.part"

echo "GZIP: PASS"

mv "${OUT}.part" "$OUT"

ls -lh "$OUT"

echo "=== DOWNLOAD COMPLETED ==="
date
