from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

SOURCE = Path(
    "00_metadata/GSE125583_sample_splits.tsv"
)

OUTPUT = Path(
    "00_metadata/GSE125583_three_way_splits.tsv"
)

df = pd.read_csv(SOURCE, sep="\t")

assert len(df) == 289
assert df["run_accession"].is_unique
assert df["case_id"].is_unique
assert df["label"].value_counts().to_dict() == {
    1: 219, 0: 70
}

development = df[df["split"] == "development"].copy()
test = df[df["split"] == "test"].copy()

assert len(development) == 231
assert len(test) == 58

original_test_ids = set(test["run_accession"])

train, validation = train_test_split(
    development,
    train_size=173,
    test_size=58,
    random_state=42,
    stratify=development["label"]
)

train = train.copy()
validation = validation.copy()

train["split"] = "training"
validation["split"] = "validation"
test["split"] = "test"

final = pd.concat(
    [train, validation, test],
    ignore_index=True
)


train_ids = set(train["case_id"])
validation_ids = set(validation["case_id"])
test_ids = set(test["case_id"])

assert not train_ids.intersection(validation_ids)
assert not train_ids.intersection(test_ids)
assert not validation_ids.intersection(test_ids)

assert len(final) == 289
assert final["case_id"].is_unique
assert final["run_accession"].is_unique

assert set(
    final.loc[
        final["split"] == "test",
        "run_accession"
    ]
) == original_test_ids

assert final["split"].value_counts().to_dict() == {
    "training": 173,
    "validation": 58,
    "test": 58
}

print("\n=== FINAL DATASET ALLOCATION ===")

print(pd.crosstab(
    final["split"],
    final["diagnosis"],
    margins=True
))

print("\n=== SPLIT PROPORTIONS (%) ===")
print(
    (100 * final["split"].value_counts() / len(final))
    .round(2)
)

print("\n=== VALIDATION ===")
print("Unique patients: PASS")
print("Patient overlap: NONE")
print("Original test allocation: UNCHANGED")
print("Total patients:", len(final))
print("Random seed: 42")

if OUTPUT.exists():
    existing = pd.read_csv(OUTPUT, sep="\t")

    cols = ["run_accession", "split"]

    old = existing[cols].sort_values(
        "run_accession"
    ).reset_index(drop=True)

    new = final[cols].sort_values(
        "run_accession"
    ).reset_index(drop=True)

    if not old.equals(new):
        raise RuntimeError(
            "Existing allocation differs. "
            "Refusing to overwrite."
        )

    print("Existing allocation verified.")
else:
    final.to_csv(OUTPUT, sep="\t", index=False)

print("\n=== SAVED FILE ===")
print(OUTPUT)

print("\n=== SPLIT FINALIZATION COMPLETE ===")
