from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler

BASE = Path.cwd().resolve()

RAW = BASE / "06_feature_matrix/production_raw"
OUT = BASE / "07_ml/preprocessing"
RESULTS = BASE / "08_results/ml_preprocessing"

OUT.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

SEED = 42
MAX_MISSING = 0.20

CONFIGS = {
    "relaxed": 5,
    "moderate": 10,
    "strict": 20
}

EXPECTED = {
    "relaxed": 66194,
    "moderate": 41107,
    "strict": 22711
}

assert (RAW / "RAW_MATRIX_SUCCESS").is_file()

meta = pd.read_csv(
    RAW / "patient_metadata.tsv",
    sep="\t"
)

features = pd.read_csv(
    RAW / "feature_metadata.tsv.gz",
    sep="\t",
    low_memory=False
)

PSI = np.load(
    RAW / "PSI.npy",
    mmap_mode="r"
)

IJC = np.load(
    RAW / "IJC.npy",
    mmap_mode="r"
)

SJC = np.load(
    RAW / "SJC.npy",
    mmap_mode="r"
)

assert PSI.shape == (289, 389202)
assert IJC.shape == PSI.shape
assert SJC.shape == PSI.shape

assert meta["case_id"].is_unique
assert features["feature_id"].is_unique

assert np.array_equal(
    features["matrix_column"].to_numpy(),
    np.arange(PSI.shape[1])
)

train = meta.loc[
    meta["split"] == "training"
].sort_values("matrix_row").copy()

val = meta.loc[
    meta["split"] == "validation"
].sort_values("matrix_row").copy()

train_idx = train["matrix_row"].to_numpy(dtype=int)
val_idx = val["matrix_row"].to_numpy(dtype=int)

y_train = train["label"].to_numpy(dtype=int)
y_val = val["label"].to_numpy(dtype=int)

assert len(train_idx) == 173
assert len(val_idx) == 58

assert (y_train == 1).sum() == 131
assert (y_train == 0).sum() == 42

assert (y_val == 1).sum() == 44
assert (y_val == 0).sum() == 14

assert not set(train_idx) & set(val_idx)

print("=== DATASET ALLOCATION ===")

print("Training:", len(train_idx))
print("Validation:", len(val_idx))
print("Test feature values: NOT ACCESSED")


X_raw_train = np.asarray(
    PSI[train_idx, :],
    dtype=np.float32
)

C_train = (
    np.asarray(IJC[train_idx, :], dtype=np.int64)
    + np.asarray(SJC[train_idx, :], dtype=np.int64)
)

ad_mask = y_train == 1
ctrl_mask = y_train == 0

summary_records = []
patient_records = []
feature_type_records = []
distribution_records = []

def describe_array(array):

    values = np.asarray(array).ravel()
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return {}

    q = np.quantile(
        values,
        [0, 0.01, 0.25, 0.50, 0.75, 0.99, 1]
    )

    return {
        "count": int(len(values)),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(q[0]),
        "p01": float(q[1]),
        "p25": float(q[2]),
        "median": float(q[3]),
        "p75": float(q[4]),
        "p99": float(q[5]),
        "max": float(q[6])
    }


for name, min_support in CONFIGS.items():

    print(
        f"\n=== CONFIGURATION: {name.upper()} ===",
        flush=True
    )

    target = OUT / name
    target.mkdir(parents=True, exist_ok=True)





    valid = (
        np.isfinite(X_raw_train)
        & (C_train >= min_support)
    )

    ad_coverage = valid[ad_mask].mean(axis=0)

    ctrl_coverage = valid[ctrl_mask].mean(axis=0)

    eligible = (
        (ad_coverage >= 1-MAX_MISSING-1e-10)
        & (ctrl_coverage >= 1-MAX_MISSING-1e-10)
    )





    masked = np.where(
        valid,
        X_raw_train,
        np.nan
    )

    with warnings.catch_warnings():

        warnings.simplefilter(
            "ignore",
            RuntimeWarning
        )

        variance = np.nanvar(
            masked,
            axis=0,
            dtype=np.float64
        )

    keep = (
        eligible
        & np.isfinite(variance)
        & (variance > 0)
    )

    cols = np.flatnonzero(keep)

    assert len(cols) == EXPECTED[name], (
        name,
        len(cols),
        EXPECTED[name]
    )

    print("Coverage threshold:", min_support)

    print(
        "Eligible variable features:",
        f"{len(cols):,}"
    )





    X_train = masked[:, cols].copy()

    del masked

    X_val = np.asarray(
        PSI[np.ix_(val_idx, cols)],
        dtype=np.float32
    )

    C_val = (
        np.asarray(
            IJC[np.ix_(val_idx, cols)],
            dtype=np.int64
        )
        + np.asarray(
            SJC[np.ix_(val_idx, cols)],
            dtype=np.int64
        )
    )

    X_val[C_val < min_support] = np.nan

    assert X_train.shape == (173, len(cols))
    assert X_val.shape == (58, len(cols))





    train_missing = ~np.isfinite(X_train)
    val_missing = ~np.isfinite(X_val)

    print(
        "Training missingness:",
        f"{100*train_missing.mean():.4f}%"
    )

    print(
        "Validation missingness:",
        f"{100*val_missing.mean():.4f}%"
    )

    for split, m, missing in [
        ("training", train, train_missing),
        ("validation", val, val_missing)
    ]:

        for row, fraction in enumerate(
            missing.mean(axis=1)
        ):

            patient_records.append({
                "configuration": name,
                "split": split,
                "run_accession":
                    m.iloc[row]["run_accession"],
                "diagnosis":
                    m.iloc[row]["diagnosis"],
                "missing_pct":
                    100*float(fraction)
            })





    medians = np.nanmedian(
        X_train,
        axis=0
    ).astype(np.float32)

    assert np.all(np.isfinite(medians))

    X_train_imp = np.where(
        train_missing,
        medians,
        X_train
    )

    X_val_imp = np.where(
        val_missing,
        medians,
        X_val
    )

    assert np.isfinite(X_train_imp).all()
    assert np.isfinite(X_val_imp).all()


    imputed_variance = np.var(
        X_train_imp,
        axis=0,
        dtype=np.float64
    )

    nonconstant = (
        np.isfinite(imputed_variance)
        & (imputed_variance > 0)
    )

    removed_after_imputation = int(
        (~nonconstant).sum()
    )

    cols = cols[nonconstant]

    medians = medians[nonconstant]

    X_train = X_train[:, nonconstant]
    X_val = X_val[:, nonconstant]

    X_train_imp = X_train_imp[:, nonconstant]
    X_val_imp = X_val_imp[:, nonconstant]

    train_missing = train_missing[:, nonconstant]
    val_missing = val_missing[:, nonconstant]

    assert len(cols) > 0





    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(
        X_train_imp
    ).astype(np.float32)

    X_val_scaled = scaler.transform(
        X_val_imp
    ).astype(np.float32)

    assert np.isfinite(X_train_scaled).all()
    assert np.isfinite(X_val_scaled).all()

    mean_error = float(
        np.max(np.abs(
            X_train_scaled.mean(
                axis=0,
                dtype=np.float64
            )
        ))
    )

    std_error = float(
        np.max(np.abs(
            X_train_scaled.std(
                axis=0,
                dtype=np.float64
            ) - 1
        ))
    )

    assert mean_error < 1e-4
    assert std_error < 1e-4

    print("Standardization: PASS")
    print("Maximum mean error:", mean_error)
    print("Maximum std error:", std_error)





    selected = features.iloc[cols].copy()

    selected.insert(
        0,
        "ml_column",
        np.arange(len(cols))
    )

    selected["training_ad_coverage"] = (
        ad_coverage[cols]
    )

    selected["training_control_coverage"] = (
        ctrl_coverage[cols]
    )

    selected["training_median"] = medians

    selected["training_variance_before_imputation"] = (
        variance[cols]
    )

    selected["training_variance_after_imputation"] = (
        imputed_variance[nonconstant]
    )

    selected["scaler_mean"] = scaler.mean_
    selected["scaler_scale"] = scaler.scale_

    for event_type, count in (
        selected["event_type"].value_counts().items()
    ):

        feature_type_records.append({
            "configuration": name,
            "event_type": event_type,
            "features": int(count)
        })





    for stage, matrix in [
        ("observed_psi", X_train),
        ("imputed_psi", X_train_imp),
        ("standardized_psi", X_train_scaled)
    ]:

        distribution_records.append({
            "configuration": name,
            "stage": stage,
            **describe_array(matrix)
        })





    np.save(
        target / "selected_columns.npy",
        cols
    )

    np.save(
        target / "training_medians.npy",
        medians
    )

    np.savez(
        target / "scaler_parameters.npz",
        mean=scaler.mean_,
        scale=scaler.scale_,
        variance=scaler.var_
    )

    np.save(
        target / "X_train_imputed.npy",
        X_train_imp
    )

    np.save(
        target / "X_validation_imputed.npy",
        X_val_imp
    )

    np.save(
        target / "X_train_scaled.npy",
        X_train_scaled
    )

    np.save(
        target / "X_validation_scaled.npy",
        X_val_scaled
    )

    np.save(target / "y_train.npy", y_train)
    np.save(target / "y_validation.npy", y_val)

    train.to_csv(
        target / "training_metadata.tsv",
        sep="\t",
        index=False
    )

    val.to_csv(
        target / "validation_metadata.tsv",
        sep="\t",
        index=False
    )

    selected.to_csv(
        target / "selected_features.tsv.gz",
        sep="\t",
        index=False,
        compression="gzip"
    )

    record = {
        "configuration": name,
        "minimum_junction_support": min_support,
        "maximum_missingness_per_class": MAX_MISSING,
        "raw_features": PSI.shape[1],
        "eligible_features": EXPECTED[name],
        "final_features": len(cols),
        "removed_after_imputation":
            removed_after_imputation,
        "training_patients": len(train_idx),
        "validation_patients": len(val_idx),
        "training_missing_pct":
            float(100*train_missing.mean()),
        "validation_missing_pct":
            float(100*val_missing.mean()),
        "features_per_training_patient":
            float(len(cols)/len(train_idx)),
        "imputation": "training median",
        "scaling": "training StandardScaler",
        "test_accessed": False,
        "status": "PASS"
    }

    summary_records.append(record)

    with open(
        target / "preprocessing_config.json",
        "w"
    ) as f:
        json.dump(record, f, indent=2)

    (target / "PREPROCESSING_SUCCESS").touch()

    print(
        "Training matrix:",
        X_train_scaled.shape
    )

    print(
        "Validation matrix:",
        X_val_scaled.shape
    )

    print(
        f"{name.upper()} PREPROCESSING: PASS",
        flush=True
    )

    del (
        valid, X_train, X_val, C_val,
        X_train_imp, X_val_imp,
        X_train_scaled, X_val_scaled,
        selected
    )






summary = pd.DataFrame(summary_records)

summary.to_csv(
    RESULTS / "preprocessing_summary.tsv",
    sep="\t",
    index=False
)

pd.DataFrame(patient_records).to_csv(
    RESULTS / "patient_missingness.tsv",
    sep="\t",
    index=False
)

pd.DataFrame(feature_type_records).to_csv(
    RESULTS / "selected_event_types.tsv",
    sep="\t",
    index=False
)

pd.DataFrame(distribution_records).to_csv(
    RESULTS / "feature_distributions.tsv",
    sep="\t",
    index=False
)

print("\n=== FINAL PREPROCESSING SUMMARY ===")

print(summary.to_string(index=False))

print("\n=== EVENT TYPE DISTRIBUTION ===")

print(
    pd.DataFrame(feature_type_records)
    .pivot(
        index="event_type",
        columns="configuration",
        values="features"
    )
    .to_string()
)

print("\n=== PATIENT MISSINGNESS SUMMARY ===")

patient_summary = (
    pd.DataFrame(patient_records)
    .groupby(["configuration", "split"])
    ["missing_pct"]
    .describe()
)

print(patient_summary.to_string())

print("\n=== TRAINING FEATURE DISTRIBUTIONS ===")

print(
    pd.DataFrame(distribution_records)
    .to_string(index=False)
)

(RESULTS / "ALL_PREPROCESSING_SUCCESS").touch()

print("\n=== ALL PREPROCESSING COMPLETE ===")
print("Test PSI values were not accessed.")
