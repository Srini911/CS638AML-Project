#!/bin/bash
#SBATCH --job-name=AD_FINAL_QC
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=11_logs/FINAL_QC_%j.out
#SBATCH --error=11_logs/FINAL_QC_%j.err

set -euo pipefail

BASE="${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}"
cd "$BASE"

source "$(conda info --base)/etc/profile.d/conda.sh"

conda activate gse296540_sra

mkdir -p 03_qc/final_alignment
mkdir -p 08_results/alignment_qc

echo "=== FINAL ALIGNMENT QC START ==="
date

python - <<'PY'
import csv
import subprocess
from pathlib import Path
from collections import Counter

base = Path.cwd()

with open(
    base / "00_metadata/GSE125583_master_metadata.tsv"
) as f:
    samples = list(csv.DictReader(f, delimiter="\t"))

assert len(samples) == 289
assert len({s["run_accession"] for s in samples}) == 289

results = []

def parse_star(path):
    result = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            if "|" in line:
                key, value = line.split("|", 1)
                result[key.strip()] = value.strip()
    return result

for sample in samples:

    srr = sample["run_accession"]

    folder = base / "04_alignment" / srr

    bam = folder / "Aligned.sortedByCoord.out.bam"
    bai = folder / "Aligned.sortedByCoord.out.bam.bai"
    log = folder / "Log.out"
    final = folder / "Log.final.out"

    issues = []

    if not bam.is_file() or bam.stat().st_size == 0:
        issues.append("MISSING_BAM")

    elif subprocess.run(
        ["samtools", "quickcheck", "-v", str(bam)],
        capture_output=True
    ).returncode != 0:
        issues.append("INVALID_BAM")

    if not bai.is_file() or bai.stat().st_size == 0:
        issues.append("MISSING_INDEX")

    if not issues:
        try:
            with open(bai, "rb") as f:
                if f.read(4) != b"BAI\x01":
                    issues.append("INVALID_INDEX")
        except OSError:
            issues.append("INVALID_INDEX")

    if not log.is_file() or "ALL DONE!" not in log.read_text():
        issues.append("STAR_INCOMPLETE")

    if not final.is_file() or final.stat().st_size == 0:
        issues.append("MISSING_STAR_STATS")

    stats = parse_star(final)

    expected_reads = int(sample["read_count"])
    observed_reads = stats.get("Number of input reads", "")

    if not observed_reads:
        issues.append("MISSING_READ_COUNT")
    elif int(observed_reads) != expected_reads:
        issues.append("READ_COUNT_MISMATCH")

    results.append({
        "run_accession": srr,
        "diagnosis": sample["diagnosis"],
        "expected_reads": expected_reads,
        "observed_reads": observed_reads,
        "unique_mapping_pct":
            stats.get("Uniquely mapped reads %", ""),
        "multimapping_pct":
            stats.get("% of reads mapped to multiple loci", ""),
        "mismatch_rate_pct":
            stats.get("Mismatch rate per base, %", ""),
        "total_splices":
            stats.get("Number of splices: Total", ""),
        "annotated_splices":
            stats.get("Number of splices: Annotated (sjdb)", ""),
        "bam_size_GB":
            round(bam.stat().st_size / 1e9, 4)
            if bam.is_file() else 0,
        "status": "PASS" if not issues else "FAIL",
        "issues": ";".join(issues)
    })

output = base / "08_results/alignment_qc/final_alignment_qc.tsv"

with output.open("w") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(results[0]),
        delimiter="\t"
    )
    writer.writeheader()
    writer.writerows(results)

failed = [r for r in results if r["status"] == "FAIL"]

with open(
    base / "08_results/alignment_qc/failed_samples.txt",
    "w"
) as f:
    for row in failed:
        f.write(row["run_accession"] + "\n")

counts = Counter(r["status"] for r in results)

print("=== FINAL ALIGNMENT QC SUMMARY ===")
print("Expected samples:", len(samples))
print("Passed:", counts["PASS"])
print("Failed:", counts["FAIL"])
print("Report:", output)

for row in failed:
    print(row["run_accession"], row["issues"])

PY

echo "=== GENERATING MULTIQC REPORT ==="

conda activate "/work/pi_mukulika_ray_umb_edu/$USER/.conda/envs/rna-cli-2025-08"

multiqc \
    03_qc/fastqc \
    04_alignment \
    --outdir 03_qc/final_alignment \
    --filename GSE125583_final_multiqc.html \
    --force

echo "=== FINAL PASS/FAIL COUNTS ==="

awk -F '\t' 'NR>1 {count[$11]++}
END {for (s in count) print s, count[s]}' \
08_results/alignment_qc/final_alignment_qc.tsv

echo "=== FINAL QC REPORTS GENERATED ==="
date

if [ -s 08_results/alignment_qc/failed_samples.txt ]; then
    echo "WARNING: Some alignments require attention."
    exit 1
fi

echo "ALL 289 SAMPLES PASSED BASIC ALIGNMENT QC"
