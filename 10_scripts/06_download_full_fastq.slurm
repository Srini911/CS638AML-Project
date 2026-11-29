#!/bin/bash
#SBATCH --job-name=AD_FULL_FASTQ
#SBATCH --partition=cpu
#SBATCH --array=0-284%20
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=04:00:00
#SBATCH --output=11_logs/FULL_FASTQ_%A_%a.out
#SBATCH --error=11_logs/FULL_FASTQ_%A_%a.err

set -euo pipefail

cd "${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}"

MANIFEST="00_metadata/GSE125583_remaining_download_manifest.tsv"

LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 2))p" "$MANIFEST")

IFS=$'\t' read -r SRR URL MD5 BYTES DIAGNOSIS SPLIT <<< "$LINE"

test -n "$SRR"
test -n "$URL"
test -n "$MD5"
test -n "$BYTES"

OUT="02_fastq/${SRR}.fastq.gz"
PART="${OUT}.part"

mkdir -p 02_fastq
mkdir -p 12_tmp/download_locks

LOCK="12_tmp/download_locks/${SRR}.lock"

exec 9>"$LOCK"

if ! flock -n 9; then
    echo "Another download task owns this file."
    exit 1
fi

echo "=== DOWNLOAD START ==="
date
hostname

echo "Sample: $SRR"
echo "Diagnosis: $DIAGNOSIS"
echo "Split: $SPLIT"
echo "Expected bytes: $BYTES"
echo "URL: $URL"

verify_file() {
    local FILE="$1"

    test -f "$FILE" || return 1

    test "$(stat -c%s "$FILE")" -eq "$BYTES" \
        || return 1

    printf '%s  %s\n' "$MD5" "$FILE" \
        | md5sum -c - || return 1

    gzip -t "$FILE" || return 1
}

if [ -f "$OUT" ]; then

    echo "Existing FASTQ found. Validating..."

    if verify_file "$OUT"; then
        echo "Existing FASTQ: PASS"
        echo "Download unnecessary."
        exit 0
    else
        echo "Existing FASTQ failed validation."
        mv "$OUT" "${OUT}.invalid.${SLURM_JOB_ID}"
    fi
fi

for ATTEMPT in 1 2 3; do

    echo "=== ATTEMPT $ATTEMPT ==="

    if wget \
        --continue \
        --tries=5 \
        --timeout=60 \
        --retry-connrefused \
        --waitretry=10 \
        --progress=dot:mega \
        "https://${URL}" \
        -O "$PART"; then

        echo "=== VALIDATING FASTQ ==="

        if verify_file "$PART"; then

            mv "$PART" "$OUT"

            echo "File size: PASS"
            echo "MD5: PASS"
            echo "GZIP: PASS"

            ls -lh "$OUT"

            echo "=== DOWNLOAD COMPLETED ==="
            date

            exit 0

        else

            echo "Integrity validation failed."
            echo "Restarting from a clean partial file."

            rm -f -- "$PART"

        fi

    else

        echo "Download interrupted."
        echo "Partial file retained for resuming."

    fi

    sleep 15

done

echo "ERROR: Download failed after three attempts."

exit 1
