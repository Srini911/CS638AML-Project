import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv(
    "00_metadata/GSE125583_master_metadata.tsv",
    sep="\t",
    keep_default_na=False
)

assert len(df) == 289
assert df["case_id"].is_unique

df["label"] = df["diagnosis"].map({
    "Alzheimer's disease": 1,
    "control": 0
})

assert df["label"].notna().all()

development, test = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["label"]
)

development = development.copy()
test = test.copy()

development["split"] = "development"
test["split"] = "test"

assert not set(development["case_id"]) & set(test["case_id"])

splits = pd.concat([development, test])

splits.to_csv(
    "00_metadata/GSE125583_sample_splits.tsv",
    sep="\t",
    index=False
)

pilot = []

for diagnosis, group in development.groupby("diagnosis"):

    for name, quantile in [
        ("median_depth", 0.50),
        ("lower_depth", 0.25)
    ]:

        target = group["read_count"].quantile(quantile)

        idx = (
            group["read_count"] - target
        ).abs().idxmin()

        sample = group.loc[idx].copy()
        sample["pilot_type"] = name

        pilot.append(sample)

        group = group.drop(index=idx)

pilot = pd.DataFrame(pilot)

assert len(pilot) == 4
assert pilot["run_accession"].is_unique

pilot.to_csv(
    "00_metadata/GSE125583_pilot_samples.tsv",
    sep="\t",
    index=False
)

print("\n=== DATA SPLIT ===")
print(pd.crosstab(
    splits["split"],
    splits["diagnosis"]
))

print("\n=== PILOT SAMPLES ===")
print(pilot[[
    "run_accession",
    "case_id",
    "diagnosis",
    "age",
    "sex",
    "read_count",
    "fastq_GB",
    "pilot_type"
]].to_string(index=False))

print("\nPilot download size (GB):",
      round(pilot["fastq_GB"].sum(), 3))

print("\nSUCCESS")
