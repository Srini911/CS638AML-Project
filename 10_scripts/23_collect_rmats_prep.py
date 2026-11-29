from pathlib import Path
import pandas as pd
import os

BASE = Path.cwd().resolve()

SCRATCH = Path(
    f"/scratch3/workspace/{os.environ['USER']}-ad_star_overnight"
)

ROOT = SCRATCH / "rmats_production"

manifest = pd.read_csv(
    ROOT / "input/prep_tasks.tsv",
    sep="\t"
)

expected = {
    "training": 173,
    "validation": 58,
    "test": 58
}

assert len(manifest) == 289
assert manifest["run_accession"].is_unique
assert manifest["bam_path"].is_unique
assert manifest["split"].value_counts().to_dict() == expected

records = []

for split, n_expected in expected.items():

    group = manifest[
        manifest["split"] == split
    ].sort_values("rmats_column_index")

    assert len(group) == n_expected

    target = ROOT / "combined_prep" / split
    target.mkdir(parents=True, exist_ok=True)

    expected_names = set()

    for _, row in group.iterrows():

        srr = row["run_accession"]
        bam = Path(row["bam_path"])

        source = ROOT / "prep" / split / srr

        assert bam.is_file(), bam
        assert (source / "PREP_SUCCESS").is_file(), source

        files = list((source / "tmp").glob("*.rmats"))

        assert len(files) == 1, source
        assert files[0].stat().st_size > 0

        destination = target / f"{srr}_{files[0].name}"

        if destination.is_symlink():
            assert destination.resolve() == files[0].resolve()
        else:
            assert not destination.exists()
            destination.symlink_to(files[0].resolve())

        expected_names.add(destination.name)

        records.append({
            "run_accession": srr,
            "split": split,
            "bam_path": str(bam),
            "rmats_file": str(files[0]),
            "combined_file": str(destination),
            "file_bytes": files[0].stat().st_size
        })

    actual_names = {
        p.name for p in target.glob("*.rmats")
    }

    assert actual_names == expected_names

    print(f"{split.upper()}: {len(actual_names)} / {n_expected} PASS")

report = pd.DataFrame(records)

assert len(report) == 289
assert report["run_accession"].is_unique

out = BASE / "08_results/rmats_qc"
out.mkdir(parents=True, exist_ok=True)

report.to_csv(
    out / "rmats_preparation_manifest.tsv",
    sep="\t",
    index=False
)

print("\n=== INTERMEDIATE FILE SIZE SUMMARY ===")

print(
    report.groupby("split")["file_bytes"]
    .agg(["count", "sum", "min", "max", "median"])
)

print("\nTotal patients:", len(report))
print("Unique intermediate files: PASS")
print("Preparation success markers: PASS")
print("Split independence: PASS")
print("Nonempty intermediate files: PASS")

print("\n=== COLLECTION COMPLETE ===")
