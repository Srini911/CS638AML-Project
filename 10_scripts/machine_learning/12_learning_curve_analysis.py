from pathlib import Path
import importlib.util
import sys
import time

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score
)

BASE = Path.cwd()

RAW = BASE / "06_feature_matrix/production_raw"

FEATURE = BASE / "07_ml/feature_selection"

OUT = (
    BASE
    / "08_results/machine_learning/learning_curves"
)

OUT.mkdir(parents=True, exist_ok=True)

SCRIPTS = BASE / "10_scripts/machine_learning"


def load_module(name, filename):

    spec = importlib.util.spec_from_file_location(
        name,
        SCRIPTS / filename
    )

    module = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(module)

    return module


lr_module = load_module(
    "fast_gd",
    "05_gradient_descent.py"
)

svm_module = load_module(
    "lecture_models",
    "01_classifiers.py"
)





settings = pd.read_csv(
    BASE
    / "08_results/machine_learning/consolidated"
    / "best_parameter_per_feature_count.tsv",
    sep="\t"
)

assert len(settings) == 16

assert settings["converged"].all()

settings["feature_setting"] = (
    settings["feature_setting"].astype(str)
)





SIZES = [35, 69, 104, 138, 173]

TASKS = [
    (n, repeat)
    for n in SIZES
    for repeat in range(
        1 if n == 173 else 5
    )
]

assert len(TASKS) == 21

task_id = int(sys.argv[1])

n_train, repeat = TASKS[task_id]

print("Task:", task_id)
print("Training patients:", n_train)
print("Repeat:", repeat)

meta = pd.read_csv(
    RAW / "patient_metadata.tsv",
    sep="\t"
)

train_meta = meta.loc[
    meta["split"] == "training"
].sort_values("matrix_row")

val_meta = meta.loc[
    meta["split"] == "validation"
].sort_values("matrix_row")

assert len(train_meta) == 173
assert len(val_meta) == 58

assert not (
    set(train_meta["case_id"])
    & set(val_meta["case_id"])
)





rng = np.random.default_rng(42 + repeat)

if n_train == 173:

    subset = train_meta.copy()

else:

    negative = train_meta.loc[
        train_meta["label"] == 0
    ]

    positive = train_meta.loc[
        train_meta["label"] == 1
    ]

    n_negative = round(
        n_train * len(negative) / 173
    )

    n_positive = n_train - n_negative

    negative_order = rng.permutation(
        len(negative)
    )

    positive_order = rng.permutation(
        len(positive)
    )

    subset = pd.concat([
        negative.iloc[
            negative_order[:n_negative]
        ],
        positive.iloc[
            positive_order[:n_positive]
        ]
    ])

subset = subset.sort_values("matrix_row")

rows = subset["matrix_row"].to_numpy(
    dtype=int
)

y_train = subset["label"].to_numpy(
    dtype=int
)

val_rows = val_meta["matrix_row"].to_numpy(
    dtype=int
)

y_val = val_meta["label"].to_numpy(
    dtype=int
)

assert len(rows) == n_train

assert set(y_train) == {0, 1}

print(
    "Training class counts:",
    np.bincount(y_train)
)

print(
    "Validation class counts:",
    np.bincount(y_val)
)

subset.to_csv(
    OUT / f"patient_membership_{task_id:02d}.tsv",
    sep="\t",
    index=False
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





if n_train == 173:




    params = np.load(
        FEATURE / "moderate_ranked_preprocessing.npz"
    )

    columns = params["columns"]
    medians = params["medians"]
    means = params["means"]
    scales = params["scales"]

    X_train = np.load(
        FEATURE / "X_training_ranked_scaled.npy"
    )

    saved_y = np.load(
        FEATURE / "y_training.npy"
    )

    assert np.array_equal(
        y_train, saved_y
    )

    assert X_train.shape == (173, 34189)

    preprocessing_source = "full_training_saved"

else:



    X = np.asarray(
        PSI[rows, :],
        dtype=np.float64
    )



    block_size = 10000

    for start in range(
        0, X.shape[1], block_size
    ):

        stop = min(
            start + block_size,
            X.shape[1]
        )

        coverage = (
            IJC[rows, start:stop].astype(
                np.int64
            )
            + SJC[rows, start:stop].astype(
                np.int64
            )
        )

        block = X[:, start:stop]

        block[coverage < 10] = np.nan

        block[~np.isfinite(block)] = np.nan




    observed_0 = np.mean(
        np.isfinite(X[y_train == 0]),
        axis=0
    )

    observed_1 = np.mean(
        np.isfinite(X[y_train == 1]),
        axis=0
    )

    keep = (
        (observed_0 >= 0.80)
        & (observed_1 >= 0.80)
    )

    columns = np.flatnonzero(keep)

    X = X[:, columns]



    variance = np.nanvar(X, axis=0)

    keep = (
        np.isfinite(variance)
        & (variance > 0)
    )

    X = X[:, keep]
    columns = columns[keep]




    group_0 = X[y_train == 0]

    group_1 = X[y_train == 1]

    count_0 = np.sum(
        np.isfinite(group_0),
        axis=0
    )

    count_1 = np.sum(
        np.isfinite(group_1),
        axis=0
    )

    mean_0 = np.nanmean(
        group_0, axis=0
    )

    mean_1 = np.nanmean(
        group_1, axis=0
    )

    var_0 = np.nanvar(
        group_0,
        axis=0,
        ddof=1
    )

    var_1 = np.nanvar(
        group_1,
        axis=0,
        ddof=1
    )

    delta = mean_1 - mean_0

    denominator = np.sqrt(
        var_0 / count_0
        + var_1 / count_1
    )

    t_abs = np.divide(
        np.abs(delta),
        denominator,
        out=np.zeros_like(delta),
        where=denominator > 0
    )

    t_abs[
        (denominator == 0)
        & (np.abs(delta) > 0)
    ] = np.inf

    del group_0, group_1




    medians = np.nanmedian(
        X, axis=0
    )

    X = np.where(
        np.isfinite(X),
        X,
        medians
    )

    keep = np.var(X, axis=0) > 0

    X = X[:, keep]

    columns = columns[keep]
    medians = medians[keep]
    t_abs = t_abs[keep]
    delta = delta[keep]



    scaler = StandardScaler()

    X = scaler.fit_transform(X)

    means = scaler.mean_
    scales = scaler.scale_




    _, unique_indices = np.unique(
        X.T,
        axis=0,
        return_index=True
    )

    unique_indices = np.sort(
        unique_indices
    )

    X = X[:, unique_indices]

    columns = columns[unique_indices]
    medians = medians[unique_indices]
    means = means[unique_indices]
    scales = scales[unique_indices]

    t_abs = t_abs[unique_indices]
    delta = delta[unique_indices]




    order = np.lexsort((
        columns,
        -np.abs(delta),
        -t_abs
    ))

    columns = columns[order]
    medians = medians[order]
    means = means[order]
    scales = scales[order]

    X_train = X[:, order]

    preprocessing_source = "subset_only"

    del X

print(
    "Available unique features:",
    len(columns),
    flush=True
)

assert len(columns) >= 1000

assert np.isfinite(X_train).all()





idx = np.ix_(
    val_rows,
    columns
)

X_val = np.asarray(
    PSI[idx],
    dtype=np.float64
)

coverage = (
    IJC[idx].astype(np.int64)
    + SJC[idx].astype(np.int64)
)

X_val[coverage < 10] = np.nan

X_val = np.where(
    np.isfinite(X_val),
    X_val,
    medians
)

X_val = (
    X_val - means
) / scales

assert np.isfinite(X_val).all()

assert X_train.shape == (
    n_train, len(columns)
)

assert X_val.shape == (
    58, len(columns)
)

np.savez_compressed(
    OUT / f"preprocessing_{task_id:02d}.npz",
    columns=columns,
    medians=medians,
    means=means,
    scales=scales
)

print("Test PSI accessed: NO")





def evaluate(model, X, y):

    pred = model.predict(X)

    scores = model.decision_function(X)

    return {
        "cost": model.cost(
            X, y,
            regularized=False
        ),

        "accuracy": accuracy_score(
            y, pred
        ),

        "balanced_accuracy":
            balanced_accuracy_score(
                y, pred
            ),

        "precision": precision_score(
            y, pred,
            zero_division=0
        ),

        "recall": recall_score(
            y, pred,
            zero_division=0
        ),

        "f1": f1_score(
            y, pred,
            zero_division=0
        ),

        "roc_auc": roc_auc_score(
            y, scores
        )
    }


results = []

for setting in settings.itertuples(
    index=False
):

    model_name = setting.model

    feature_setting = setting.feature_setting

    value = setting.parameter_value

    K = (
        len(columns)
        if feature_setting == "all"
        else int(feature_setting)
    )

    Xt = np.ascontiguousarray(
        X_train[:, :K],
        dtype=np.float64
    )

    Xv = np.ascontiguousarray(
        X_val[:, :K],
        dtype=np.float64
    )

    start = time.perf_counter()

    if model_name == "Logistic_Regression":

        model = (
            lr_module.FastLectureLogisticRegression(
                lambda_=value,
                max_iter=200000,
                tol=1e-6
            )
        )

    else:

        model = svm_module.LectureLinearSVM(
            C=value
        )

        model.model.set_params(
            max_iter=1000000
        )

    model.fit(Xt, y_train)

    train = evaluate(
        model, Xt, y_train
    )

    val = evaluate(
        model, Xv, y_val
    )

    record = {
        "task_id": task_id,
        "training_size": n_train,
        "repeat": repeat,
        "model": model_name,
        "feature_setting": feature_setting,
        "actual_features": K,
        "parameter_value": value,
        "preprocessing_source":
            preprocessing_source,
        "converged": bool(
            model.converged_
        ),
        "fit_seconds":
            time.perf_counter() - start,

        "BA_gap":
            train["balanced_accuracy"]
            - val["balanced_accuracy"],

        "cost_gap":
            val["cost"] - train["cost"]
    }

    if model_name == "Logistic_Regression":

        record["gradient_norm"] = (
            model.gradient_norm_
        )

        record["iterations"] = (
            model.n_iter_
        )

    record.update({
        f"train_{k}": v
        for k, v in train.items()
    })

    record.update({
        f"validation_{k}": v
        for k, v in val.items()
    })

    results.append(record)

    pd.DataFrame(results).to_csv(
        OUT / f"task_{task_id:02d}.tsv",
        sep="\t",
        index=False
    )

    print(
        f"{model_name} | "
        f"n={n_train} | "
        f"k={K} | "
        f"Train cost={train['cost']:.4f} | "
        f"Val cost={val['cost']:.4f} | "
        f"Train BA={train['balanced_accuracy']:.4f} | "
        f"Val BA={val['balanced_accuracy']:.4f} | "
        f"Converged={model.converged_}",
        flush=True
    )

assert len(results) == 16

(OUT / f"TASK_{task_id:02d}_SUCCESS").touch()

print("\n=== LEARNING CURVE TASK COMPLETE ===")

print("Models fitted:", len(results))

print(
    "Converged:",
    sum(r["converged"] for r in results)
)

print("Test PSI accessed: NO")
