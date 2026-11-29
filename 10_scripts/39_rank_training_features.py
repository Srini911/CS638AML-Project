from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

BASE = Path.cwd().resolve()
RAW = BASE / "06_feature_matrix/production_raw"
FEATURE_OUT = BASE / "07_ml/feature_selection"
FEATURE_OUT.mkdir(parents=True, exist_ok=True)
MIN_SUPPORT = 10
MAX_MISSING = 0.20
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

assert np.array_equal(
    features["matrix_column"].to_numpy(),
    np.arange(PSI.shape[1])
)

train_meta = meta.loc[
    meta["split"] == "training"
].sort_values("matrix_row").reset_index(drop=True)

rows = train_meta[
    "matrix_row"
].to_numpy(dtype=int)

y = train_meta[
    "label"
].to_numpy(dtype=int)

assert len(y) == 173

assert (y == 1).sum() == 131
assert (y == 0).sum() == 42

assert train_meta["case_id"].is_unique

X_raw = np.asarray(
    PSI[rows, :],
    dtype=np.float32
)

coverage = (
    np.asarray(IJC[rows, :], dtype=np.int64)
    +
    np.asarray(SJC[rows, :], dtype=np.int64)
)




X_raw[coverage < MIN_SUPPORT] = np.nan

del coverage

print("\n=== LOADED TRAINING DATA ===")

print("Patients:", X_raw.shape[0])
print("Candidate features:", X_raw.shape[1])
print("AD:", int((y == 1).sum()))
print("Control:", int((y == 0).sum()))

print("External validation PSI: NOT ACCESSED")
print("Test PSI: NOT ACCESSED")





def welch_ranking(X, labels):

    ad = X[labels == 1]
    ctrl = X[labels == 0]

    n_ad = np.isfinite(ad).sum(axis=0)
    n_ctrl = np.isfinite(ctrl).sum(axis=0)

    with warnings.catch_warnings():

        warnings.simplefilter(
            "ignore",
            RuntimeWarning
        )

        mean_ad = np.nanmean(
            ad, axis=0, dtype=np.float64
        )

        mean_ctrl = np.nanmean(
            ctrl, axis=0, dtype=np.float64
        )

        var_ad = np.nanvar(
            ad, axis=0,
            ddof=1,
            dtype=np.float64
        )

        var_ctrl = np.nanvar(
            ctrl, axis=0,
            ddof=1,
            dtype=np.float64
        )

    delta = mean_ad - mean_ctrl

    with np.errstate(
        divide="ignore",
        invalid="ignore"
    ):

        standard_error = np.sqrt(
            var_ad / n_ad
            +
            var_ctrl / n_ctrl
        )

        score = np.divide(
            np.abs(delta),
            standard_error,
            out=np.zeros_like(delta),
            where=standard_error > 0
        )



    perfect = (
        (standard_error == 0)
        & (np.abs(delta) > 0)
    )

    score[perfect] = np.inf

    score[np.isnan(score)] = 0.0

    assert np.all(n_ad >= 2)
    assert np.all(n_ctrl >= 2)

    return score, delta, mean_ad, mean_ctrl

def fit_preprocessing(X, labels):

    observed = np.isfinite(X)

    ad_coverage = observed[
        labels == 1
    ].mean(axis=0)

    ctrl_coverage = observed[
        labels == 0
    ].mean(axis=0)

    eligible = (
        (ad_coverage >= 1-MAX_MISSING-1e-10)
        &
        (ctrl_coverage >= 1-MAX_MISSING-1e-10)
    )

    cols = np.flatnonzero(eligible)

    assert len(cols) > 0

    observed_X = X[:, cols].copy()

    variance = np.nanvar(
        observed_X,
        axis=0,
        dtype=np.float64
    )

    variable = (
        np.isfinite(variance)
        &
        (variance > 0)
    )

    cols = cols[variable]

    observed_X = observed_X[:, variable]

    eligible_variable = len(cols)

    assert eligible_variable > 0



    medians = np.nanmedian(
        observed_X,
        axis=0
    ).astype(np.float32)

    assert np.isfinite(medians).all()

    imputed = np.where(
        np.isfinite(observed_X),
        observed_X,
        medians
    )

    variable_after = (
        np.var(
            imputed,
            axis=0,
            dtype=np.float64
        ) > 0
    )

    cols = cols[variable_after]

    medians = medians[variable_after]

    observed_X = observed_X[:, variable_after]

    imputed = imputed[:, variable_after]



    scaler = StandardScaler()

    scaled = scaler.fit_transform(
        imputed
    ).astype(np.float32)

    assert np.isfinite(scaled).all()




    _, representative = np.unique(
        scaled.T,
        axis=0,
        return_index=True
    )

    representative = np.sort(representative)

    duplicate_copies = (
        scaled.shape[1] - len(representative)
    )

    cols = cols[representative]

    medians = medians[representative]

    observed_X = observed_X[:, representative]

    scaled = scaled[:, representative]

    means = scaler.mean_[representative]

    scales = scaler.scale_[representative]




    score, delta, ad_mean, ctrl_mean = welch_ranking(
        observed_X,
        labels
    )






    order = np.lexsort((
        cols,
        -np.abs(delta),
        -score
    ))

    result = {
        "columns": cols[order],
        "medians": medians[order],
        "means": means[order],
        "scales": scales[order],
        "welch_score": score[order],
        "delta_psi": delta[order],
        "ad_mean_psi": ad_mean[order],
        "control_mean_psi": ctrl_mean[order],
        "X_train": np.ascontiguousarray(
            scaled[:, order]
        ),
        "eligible_variable": eligible_variable,
        "duplicate_copies": duplicate_copies
    }

    return result


full = fit_preprocessing(
    X_raw,
    y
)

cols = full["columns"]

ranked = features.iloc[cols].copy()

ranked.insert(
    0,
    "feature_rank",
    np.arange(1, len(cols)+1)
)

ranked["absolute_welch_t"] = (
    full["welch_score"]
)

ranked["delta_PSI_AD_minus_control"] = (
    full["delta_psi"]
)

ranked["AD_mean_observed_PSI"] = (
    full["ad_mean_psi"]
)

ranked["control_mean_observed_PSI"] = (
    full["control_mean_psi"]
)

ranked["training_median"] = (
    full["medians"]
)

ranked["scaler_mean"] = (
    full["means"]
)

ranked["scaler_scale"] = (
    full["scales"]
)

ranked.to_csv(
    FEATURE_OUT / "moderate_ranked_features.tsv.gz",
    sep="\t",
    index=False,
    compression="gzip"
)

np.savez(
    FEATURE_OUT / "moderate_ranked_preprocessing.npz",
    columns=full["columns"],
    medians=full["medians"],
    means=full["means"],
    scales=full["scales"]
)

np.save(
    FEATURE_OUT / "X_training_ranked_scaled.npy",
    full["X_train"]
)

np.save(
    FEATURE_OUT / "y_training.npy",
    y
)

print(
    "Full training eligible features:",
    full["eligible_variable"]
)

print(
    "Duplicate copies:",
    full["duplicate_copies"]
)

print(
    "Unique ranked features:",
    len(cols)
)

