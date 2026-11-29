from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path("08_results/machine_learning")
OUT = BASE / "learning_curves"

files = sorted(OUT.glob("task_*.tsv"))

assert len(files) == 21

df = pd.concat(
    [pd.read_csv(p, sep="\t") for p in files],
    ignore_index=True
)

assert len(df) == 336
assert df["converged"].all()

df["feature_setting"] = (
    df["feature_setting"].astype(str)
)

keys = [
    "model",
    "feature_setting",
    "training_size",
    "repeat"
]

assert not df.duplicated(keys).any()

metrics = [
    "train_cost",
    "validation_cost",
    "train_balanced_accuracy",
    "validation_balanced_accuracy",
    "train_accuracy",
    "validation_accuracy",
    "train_roc_auc",
    "validation_roc_auc",
    "BA_gap",
    "cost_gap",
    "actual_features"
]

assert np.isfinite(
    df[metrics].to_numpy()
).all()

groups = [
    "model",
    "feature_setting",
    "training_size",
    "parameter_value"
]

summary = (
    df.groupby(groups)[metrics]
    .agg(["mean", "std"])
    .reset_index()
)

summary.columns = [
    "_".join(str(x) for x in col if x != "")
    for col in summary.columns
]

counts = (
    df.groupby(groups)
    .size()
    .reset_index(name="repetitions")
)

summary = summary.merge(
    counts,
    on=groups,
    validate="one_to_one"
)

assert len(summary) == 80

assert (
    summary.loc[
        summary["training_size"] < 173,
        "repetitions"
    ] == 5
).all()

assert (
    summary.loc[
        summary["training_size"] == 173,
        "repetitions"
    ] == 1
).all()



best = pd.read_csv(
    BASE / "consolidated"
    / "best_parameter_per_feature_count.tsv",
    sep="\t"
)

best["feature_setting"] = (
    best["feature_setting"].astype(str)
)

full = df.loc[
    df["training_size"] == 173
].copy()

comparison = full.merge(
    best,
    on=[
        "model",
        "feature_setting",
        "parameter_value"
    ],
    suffixes=("_learning", "_tuning"),
    validate="one_to_one"
)

assert len(comparison) == 16

for metric in [
    "train_cost",
    "validation_cost",
    "train_balanced_accuracy",
    "validation_balanced_accuracy"
]:

    comparison[f"{metric}_difference"] = (
        comparison[f"{metric}_learning"]
        - comparison[f"{metric}_tuning"]
    )

diff_columns = [
    c for c in comparison.columns
    if c.endswith("_difference")
]

print("=== FULL TRAINING ENDPOINT CHECK ===")

print(
    comparison[
        ["model", "feature_setting"]
        + diff_columns
    ].to_string(index=False)
)

comparison.to_csv(
    OUT / "full_training_endpoint_check.tsv",
    sep="\t",
    index=False
)

df.to_csv(
    OUT / "all_learning_curve_fits.tsv",
    sep="\t",
    index=False
)

summary.to_csv(
    OUT / "learning_curve_summary.tsv",
    sep="\t",
    index=False
)

print("\n=== 50-FEATURE LEARNING CURVES ===")

cols = [
    "model",
    "training_size",
    "train_cost_mean",
    "validation_cost_mean",
    "train_balanced_accuracy_mean",
    "validation_balanced_accuracy_mean",
    "validation_balanced_accuracy_std",
    "BA_gap_mean"
]

print(
    summary.loc[
        summary["feature_setting"] == "50",
        cols
    ].to_string(index=False)
)

print("\n=== EXPERIMENT SUMMARY ===")

print("Completed fits:", len(df))
print("Converged fits:", df["converged"].sum())
print("Training subsets:", df["task_id"].nunique())
print("Learning curve summary rows:", len(summary))

print("Test PSI accessed: NO")

(OUT / "LEARNING_SUMMARY_SUCCESS").touch()

