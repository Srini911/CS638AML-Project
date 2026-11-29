import gzip
import re
import pandas as pd
from pathlib import Path

META = Path("00_metadata")

records = []
current = None

with gzip.open(
    META / "GSE125583_family.soft.gz",
    "rt"
) as f:

    for line in f:
        line = line.strip()

        if line.startswith("^"):
            if current is not None:
                records.append(current)
                current = None

            if line.startswith("^SAMPLE = "):
                current = {
                    "gsm": line.split(" = ", 1)[1]
                }

        elif current is not None:

            if line.startswith("!Sample_title = "):
                current["title"] = line.split(
                    " = ", 1
                )[1]

            elif line.startswith(
                "!Sample_characteristics_ch1 = "
            ):
                value = line.split(" = ", 1)[1]

                if ":" in value:
                    key, val = value.split(":", 1)

                    key = (
                        key.strip()
                        .lower()
                        .replace(" ", "_")
                        .replace(".", "_")
                    )

                    current[key] = val.strip()

            elif line.startswith("!Sample_relation = "):

                biosample = re.search(
                    r"SAMN\d+", line
                )

                experiment = re.search(
                    r"SRX\d+", line
                )

                if biosample:
                    current["sample_accession"] = (
                        biosample.group()
                    )

                if experiment:
                    current["experiment_accession"] = (
                        experiment.group()
                    )

if current is not None:
    records.append(current)

geo = pd.DataFrame(records)

runs = pd.read_csv(
    META / "GSE125583_run_metadata.tsv",
    sep="\t"
)

print("\n=== GEO METADATA ===")
print("GEO samples:", len(geo))
print("Columns:", geo.columns.tolist())

print("\n=== ENA METADATA ===")
print("Sequencing runs:", len(runs))

assert geo["sample_accession"].notna().all()
assert runs["sample_accession"].notna().all()

master = geo.merge(
    runs,
    on="sample_accession",
    how="outer",
    validate="one_to_one",
    indicator=True
)

print("\n=== MAPPING VALIDATION ===")
print(master["_merge"].value_counts())

assert len(master) == 289
assert master["_merge"].eq("both").all()

master = master.drop(columns="_merge")

master["read_length"] = (
    master["base_count"] /
    master["read_count"]
)

master["fastq_GB"] = (
    master["fastq_bytes"] / 1e9
)

master["age"] = pd.to_numeric(
    master["age"], errors="coerce"
)

master.to_csv(
    META / "GSE125583_master_metadata.tsv",
    sep="\t",
    index=False
)

print("\n=== DIAGNOSIS COUNTS ===")
print(master["diagnosis"].value_counts(dropna=False))

print("\n=== UNIQUE IDENTIFIERS ===")
for col in [
    "gsm", "case_id", "sample_accession",
    "run_accession", "experiment_accession"
]:
    print(col, ":", master[col].nunique())

print("\n=== DUPLICATE CASE IDs ===")
duplicates = master[
    master["case_id"].duplicated(keep=False)
]
print(duplicates[["gsm", "case_id", "diagnosis"]])

print("\n=== SEX BY DIAGNOSIS ===")
print(pd.crosstab(
    master["diagnosis"],
    master["sex"],
    dropna=False
))

print("\n=== AGE BY DIAGNOSIS ===")
print(master.groupby("diagnosis")["age"].describe())

print("\n=== BRAAK SCORE BY DIAGNOSIS ===")
print(pd.crosstab(
    master["diagnosis"],
    master["braak_score"],
    dropna=False
))

print("\n=== TISSUE ===")
print(master["tissue"].value_counts(dropna=False))

print("\n=== READ DEPTH BY DIAGNOSIS ===")
print(master.groupby("diagnosis")["read_count"].describe())

print("\n=== FASTQ SIZE BY DIAGNOSIS (GB) ===")
print(master.groupby("diagnosis")["fastq_GB"].sum())

print("\n=== MISSING VALUES ===")
print(master.isna().sum())

print("\n=== FINAL METADATA ===")
print(master.shape)
print(master.head().to_string(index=False))

print("\nSaved:", META / "GSE125583_master_metadata.tsv")
