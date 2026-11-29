from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path("08_results/machine_learning")
OUT = BASE / "consolidated"

OUT.mkdir(parents=True, exist_ok=True)

KEYS = [
    "model",
    "feature_setting",
    "parameter_value"
]

def load_results(folder):

    files = sorted(folder.glob("task_*.tsv"))

    assert files, f"No results in {folder}"

    df = pd.concat(
        [pd.read_csv(f, sep="\t") for f in files],
        ignore_index=True
    )

    df["feature_setting"] = (
        df["feature_setting"].astype(str)
    )

    assert not df.duplicated(KEYS).any()

    return df


original = load_results(BASE / "tuning")

recovery = load_results(
    BASE / "convergence_recovery"
)

assert len(original) == 144
assert len(recovery) == 45

failed = original.loc[
    ~original["converged"]
].copy()

successful = original.loc[
    original["converged"]
].copy()

assert len(failed) == 45
assert len(successful) == 99
assert recovery["converged"].all()

assert set(
    failed[KEYS].itertuples(
        index=False, name=None
    )
) == set(
    recovery[KEYS].itertuples(
        index=False, name=None
    )
)

successful["result_source"] = "initial"
recovery["result_source"] = "recovery"

df = pd.concat(
    [successful, recovery],
    ignore_index=True
)

assert len(df) == 144
assert not df.duplicated(KEYS).any()
assert df["converged"].all()

metrics = [
    "train_cost",
    "validation_cost",
    "train_balanced_accuracy",
    "validation_balanced_accuracy"
]

assert np.isfinite(
    df[metrics].to_numpy()
).all()

df = df.sort_values([
    "model",
    "actual_features",
    "parameter_value"
])

df.to_csv(
    OUT / "all_converged_configurations.tsv",
    sep="\t",
    index=False
)

print("=== FINAL CONVERGENCE SUMMARY ===")

print(pd.crosstab(
    [df["model"], df["feature_setting"]],
    df["converged"]
))





df["regularization_tiebreak"] = np.where(
    df["model"] == "Logistic_Regression",
    -df["parameter_value"],
    df["parameter_value"]
)

ranked = df.sort_values(
    [
        "validation_balanced_accuracy",
        "validation_cost",
        "regularization_tiebreak"
    ],
    ascending=[False, True, True]
)

best = (
    ranked
    .groupby(
        ["model", "feature_setting"],
        sort=False
    )
    .head(1)
    .sort_values([
        "model", "actual_features"
    ])
)

assert len(best) == 16

best.to_csv(
    OUT / "best_parameter_per_feature_count.tsv",
    sep="\t",
    index=False
)

cols = [
    "model",
    "actual_features",
    "parameter_value",
    "train_cost",
    "validation_cost",
    "train_balanced_accuracy",
    "validation_balanced_accuracy",
    "BA_gap"
]

print("\n=== BEST PARAMETER PER FEATURE COUNT ===")

print(
    best[cols].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\n=== LEADING CONFIGURATION PER MODEL ===")

leaders = (
    best.sort_values(
        [
            "validation_balanced_accuracy",
            "validation_cost",
            "actual_features"
        ],
        ascending=[False, True, True]
    )
    .groupby("model", sort=False)
    .head(1)
)

print(leaders[cols].to_string(index=False))

leaders.to_csv(
    OUT / "provisional_model_leaders.tsv",
    sep="\t",
    index=False
)

print("\nConfigurations:", len(df))
print("Converged:", df["converged"].sum())
print("Unique configurations:", len(df))
print("Test PSI accessed: NO")

(OUT / "CONSOLIDATION_SUCCESS").touch()

print("\n=== CONSOLIDATION COMPLETE ===")
