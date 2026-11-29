from pathlib import Path
import pandas as pd

BASE = Path.cwd().resolve()

SOURCE = BASE / "00_metadata/GSE125583_three_way_splits.tsv"

OUT = BASE / "05_rmats/production/input"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(SOURCE, sep="\t")

assert len(df) == 289
assert df["run_accession"].is_unique
assert df["case_id"].is_unique

expected = {
    "training": 173,
    "validation": 58,
    "test": 58
}

assert df["split"].value_counts().to_dict() == expected

qc = pd.read_csv(
    BASE / "08_results/alignment_qc/final_alignment_qc.tsv",
    sep="\t"
)

assert len(qc) == 289
assert qc["run_accession"].is_unique
assert qc["status"].eq("PASS").all()

assert set(qc["run_accession"]) == set(df["run_accession"])

rows = []

for _, row in df.iterrows():

    srr = row["run_accession"]

    bam = (
        BASE / "04_alignment" / srr /
        "Aligned.sortedByCoord.out.bam"
    )

    bai = Path(str(bam) + ".bai")

    assert bam.is_file(), bam
    assert bam.stat().st_size > 0, bam

    assert bai.is_file(), bai
    assert bai.stat().st_size > 0, bai

    rows.append({
        **row.to_dict(),
        "bam_path": str(bam)
    })

manifest = pd.DataFrame(rows)

print("\n=== RMATS INPUT ALLOCATION ===")

for split, n_expected in expected.items():

    group = manifest[
        manifest["split"] == split
    ].copy()

    group = group.sort_values(
        "run_accession"
    ).reset_index(drop=True)

    group["rmats_column_index"] = range(len(group))

    assert len(group) == n_expected

    bam_file = OUT / f"{split}_bam.txt"

    bam_file.write_text(
        ",".join(group["bam_path"]) + "\n"
    )

    group.to_csv(
        OUT / f"{split}_manifest.tsv",
        sep="\t",
        index=False
    )

    print(f"\n{split.upper()}")
    print("Patients:", len(group))
    print(group["diagnosis"].value_counts())
    print("BAM list:", bam_file)

manifest.to_csv(
    OUT / "all_patients_manifest.tsv",
    sep="\t",
    index=False
)

print("\n=== VALIDATION ===")
print("All 289 BAM files: PASS")
print("All 289 BAM indexes: PASS")
print("Alignment QC: PASS")
print("Patient independence: PASS")
print("Training/validation/test allocation: PRESERVED")

print("\n=== INPUT PREPARATION COMPLETE ===")
