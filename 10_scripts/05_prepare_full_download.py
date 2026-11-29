import pandas as pd
from pathlib import Path

META = Path("00_metadata")

master = pd.read_csv(
    META / "GSE125583_sample_splits.tsv",
    sep="\t"
)

links = pd.read_csv(
    META / "GSE125583_fastq_links.tsv",
    sep="\t"
)

pilot = pd.read_csv(
    META / "GSE125583_pilot_samples.tsv",
    sep="\t"
)

assert len(master) == 289
assert len(links) == 289
assert len(pilot) == 4

assert master["run_accession"].is_unique
assert links["run_accession"].is_unique
assert pilot["run_accession"].is_unique

merged = master.merge(
    links,
    on="run_accession",
    how="left",
    validate="one_to_one",
    suffixes=("", "_ena")
)

assert len(merged) == 289

assert merged["fastq_ftp"].notna().all()
assert merged["fastq_md5"].notna().all()

assert merged["fastq_ftp"].str.count(";").eq(0).all()

assert merged["fastq_md5"].str.fullmatch(
    r"[a-fA-F0-9]{32}"
).all()

assert merged["fastq_bytes"].eq(
    merged["fastq_bytes_ena"]
).all()

columns = [
    "run_accession",
    "fastq_ftp",
    "fastq_md5",
    "fastq_bytes",
    "diagnosis",
    "split"
]

full = merged[columns].copy()

full.to_csv(
    META / "GSE125583_full_download_manifest.tsv",
    sep="\t",
    index=False
)

remaining = full[
    ~full["run_accession"].isin(
        pilot["run_accession"]
    )
].copy()

remaining = remaining.reset_index(drop=True)

assert len(remaining) == 285

remaining.to_csv(
    META / "GSE125583_remaining_download_manifest.tsv",
    sep="\t",
    index=False
)

print("\n=== FULL DATASET ===")
print("Total samples:", len(full))
print("Total GB:", full["fastq_bytes"].sum() / 1e9)

print("\n=== REMAINING DOWNLOADS ===")
print("Samples:", len(remaining))
print("Total GB:", remaining["fastq_bytes"].sum() / 1e9)

print("\n=== DIAGNOSIS COUNTS ===")
print(remaining["diagnosis"].value_counts())

print("\n=== DATA SPLIT ===")
print(pd.crosstab(
    remaining["split"],
    remaining["diagnosis"]
))

print("\nDownload manifests: PASS")
