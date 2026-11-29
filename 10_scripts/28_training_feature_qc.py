from pathlib import Path
import numpy as np
import pandas as pd
import warnings

BASE = Path.cwd().resolve()

ROOT = BASE / "06_feature_matrix/production_raw"
OUT = BASE / "08_results/ml_data_qc"

OUT.mkdir(parents=True, exist_ok=True)

assert (ROOT / "RAW_MATRIX_SUCCESS").is_file()

meta = pd.read_csv(
    ROOT / "patient_metadata.tsv",
    sep="\t"
)

features = pd.read_csv(
    ROOT / "feature_metadata.tsv.gz",
    sep="\t",
    low_memory=False
)

PSI = np.load(ROOT / "PSI.npy", mmap_mode="r")
IJC = np.load(ROOT / "IJC.npy", mmap_mode="r")
SJC = np.load(ROOT / "SJC.npy", mmap_mode="r")

assert PSI.shape == (289, 389202)
assert IJC.shape == PSI.shape
assert SJC.shape == PSI.shape

train = meta.loc[
    meta["split"] == "training"
].sort_values("matrix_row").copy()

idx = train["matrix_row"].to_numpy(dtype=int)

labels = train["label"].to_numpy(dtype=int)

assert len(idx) == 173
assert (labels == 1).sum() == 131
assert (labels == 0).sum() == 42

assert np.array_equal(
    features["matrix_column"].to_numpy(),
    np.arange(PSI.shape[1])
)

X = np.asarray(PSI[idx, :])

C = (
    np.asarray(IJC[idx, :], dtype=np.int64)
    + np.asarray(SJC[idx, :], dtype=np.int64)
)

observed = np.isfinite(X)

print("=== TRAINING DATASET ===")
print("Shape:", X.shape)
print("AD:", (labels == 1).sum())
print("Control:", (labels == 0).sum())

print("\n=== RAW PSI MISSINGNESS ===")

missing_fraction = 1 - observed.mean(axis=0)

for threshold in [0, 0.05, 0.10, 0.20,
                  0.30, 0.40, 0.50, 1.0]:

    n = (missing_fraction <= threshold + 1e-10).sum()

    print(
        f"Missingness <= {100*threshold:5.1f}%:"
        f" {n:,}"
    )

print("Entirely missing features:",
      (~observed.any(axis=0)).sum())

print("\n=== FEATURE VARIABILITY ===")

with warnings.catch_warnings():

    warnings.simplefilter("ignore", RuntimeWarning)

    variance = np.nanvar(
        X,
        axis=0,
        dtype=np.float64
    )

    psi_mean = np.nanmean(
        X,
        axis=0,
        dtype=np.float64
    )

print(
    "Constant observed features:",
    np.sum(np.isfinite(variance) & (variance == 0))
)

print(
    "Variable features:",
    np.sum(np.isfinite(variance) & (variance > 0))
)

print("\n=== TRAINING COVERAGE ANALYSIS ===")

records = []

feature_qc = features[
    ["matrix_column", "feature_id", "event_type"]
].copy()

feature_qc["raw_missing_fraction"] = missing_fraction
feature_qc["raw_psi_mean"] = psi_mean
feature_qc["raw_psi_variance"] = variance

for min_reads in [1, 5, 10, 20]:

    valid = observed & (C >= min_reads)

    missing = 1 - valid.mean(axis=0)

    ad_coverage = valid[labels == 1].mean(axis=0)

    ctrl_coverage = valid[labels == 0].mean(axis=0)

    masked = np.where(valid, X, np.nan)

    with warnings.catch_warnings():

        warnings.simplefilter("ignore", RuntimeWarning)

        var = np.nanvar(
            masked,
            axis=0,
            dtype=np.float64
        )

    variable = np.isfinite(var) & (var > 0)

    feature_qc[
        f"missing_fraction_cov{min_reads}"
    ] = missing

    feature_qc[
        f"ad_coverage_cov{min_reads}"
    ] = ad_coverage

    feature_qc[
        f"control_coverage_cov{min_reads}"
    ] = ctrl_coverage

    feature_qc[
        f"variance_cov{min_reads}"
    ] = var

    for max_missing in [0.0, 0.05, 0.10,
                        0.20, 0.30, 0.50]:

        keep = missing <= max_missing + 1e-10

        both_classes = (
            (ad_coverage >= 1-max_missing-1e-10)
            & (ctrl_coverage >= 1-max_missing-1e-10)
        )

        records.append({
            "min_junction_count": min_reads,
            "max_missing_pct": 100*max_missing,
            "coverage_eligible": int(keep.sum()),
            "variable_eligible": int(
                (keep & variable).sum()
            ),
            "both_classes_variable": int(
                (both_classes & variable).sum()
            )
        })

    del masked, valid

summary = pd.DataFrame(records)

print(summary.to_string(index=False))

summary.to_csv(
    OUT / "training_filter_threshold_summary.tsv",
    sep="\t",
    index=False
)

print("\n=== PATIENT-LEVEL QUALITY ===")

patient_qc = train[
    ["run_accession", "case_id", "diagnosis",
     "matrix_row"]
].copy()

patient_qc["raw_observed_pct"] = (
    100 * observed.mean(axis=1)
)

patient_qc["raw_missing_pct"] = (
    100 - patient_qc["raw_observed_pct"]
)

for threshold in [5, 10, 20]:

    patient_qc[f"coverage_ge{threshold}_pct"] = (
        100 * (
            observed & (C >= threshold)
        ).mean(axis=1)
    )

quality_columns = [
    "raw_missing_pct",
    "coverage_ge5_pct",
    "coverage_ge10_pct",
    "coverage_ge20_pct"
]

print(
    patient_qc[quality_columns]
    .describe().to_string()
)

print("\n=== QUALITY BY DIAGNOSIS ===")

print(
    patient_qc.groupby("diagnosis")[quality_columns]
    .mean().to_string()
)

print("\n=== TEN HIGHEST MISSINGNESS PATIENTS ===")

print(
    patient_qc.sort_values(
        "raw_missing_pct",
        ascending=False
    ).head(10).to_string(index=False)
)

print("\n=== EVENT TYPE QUALITY ===")

type_summary = feature_qc.groupby("event_type").agg(
    features=("feature_id", "count"),
    mean_missing=("raw_missing_fraction", "mean"),
    median_missing=("raw_missing_fraction", "median")
)

print(type_summary.to_string())

type_summary.to_csv(
    OUT / "training_event_type_quality.tsv",
    sep="\t"
)

feature_qc.to_csv(
    OUT / "training_feature_quality.tsv.gz",
    sep="\t",
    index=False,
    compression="gzip"
)

patient_qc.to_csv(
    OUT / "training_patient_quality.tsv",
    sep="\t",
    index=False
)

print("\n=== OUTPUT DIRECTORY ===")
print(OUT)

print("\n=== TRAINING FEATURE QC COMPLETE ===")
