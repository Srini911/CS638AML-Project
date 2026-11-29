from pathlib import Path
import importlib.util
import sys
import time

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

BASE = Path.cwd()

OUT = BASE / "08_results/machine_learning/convergence_recovery"

OUT.mkdir(parents=True, exist_ok=True)

FEATURE = BASE / "07_ml/feature_selection"
RAW = BASE / "06_feature_matrix/production_raw"



spec = importlib.util.spec_from_file_location(
    "lecture_models",
    BASE / "10_scripts/machine_learning/01_classifiers.py"
)

module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

fast_spec = importlib.util.spec_from_file_location(
    "fast_gd",
    BASE / "10_scripts/machine_learning/05_gradient_descent.py"
)

fast_module = importlib.util.module_from_spec(fast_spec)
fast_spec.loader.exec_module(fast_module)


FEATURE_SETTINGS = [
    "10", "25", "50", "100",
    "250", "500", "1000", "all"
]

MODEL_SETTINGS = [
    "Logistic_Regression",
    "Linear_SVM"
]

LAMBDA_VALUES = [
    0.001, 0.01, 0.1, 1, 10,
    100, 1000, 10000, 100000
]

C_VALUES = [
    1e-6, 1e-5, 1e-4, 1e-3,
    1e-2, 0.1, 1, 10, 100
]

TASKS = [
    (model, k)
    for model in MODEL_SETTINGS
    for k in FEATURE_SETTINGS
]

task_id = int(sys.argv[1])

model_name, setting = TASKS[task_id]

print("Model:", model_name, flush=True)
print("Feature setting:", setting, flush=True)

params = np.load(
    FEATURE / "moderate_ranked_preprocessing.npz"
)

K = (
    len(params["columns"])
    if setting == "all"
    else int(setting)
)

columns = params["columns"][:K]
medians = params["medians"][:K]
means = params["means"][:K]
scales = params["scales"][:K]

X_train = np.ascontiguousarray(
    np.load(
        FEATURE / "X_training_ranked_scaled.npy"
    )[:, :K],
    dtype=np.float64
)

y_train = np.load(
    FEATURE / "y_training.npy"
)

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

assert np.array_equal(
    train_meta["label"].to_numpy(),
    y_train
)

assert not (
    set(train_meta["case_id"])
    & set(val_meta["case_id"])
)

rows = val_meta["matrix_row"].to_numpy(dtype=int)
y_val = val_meta["label"].to_numpy(dtype=int)

PSI = np.load(RAW / "PSI.npy", mmap_mode="r")
IJC = np.load(RAW / "IJC.npy", mmap_mode="r")
SJC = np.load(RAW / "SJC.npy", mmap_mode="r")

idx = np.ix_(rows, columns)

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

X_val = np.ascontiguousarray(
    (X_val - means) / scales
)

assert X_train.shape == (173, K)
assert X_val.shape == (58, K)

assert np.isfinite(X_train).all()
assert np.isfinite(X_val).all()

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Test PSI accessed: NO")

def evaluate(model, X, y):

    pred = model.predict(X)
    score = model.decision_function(X)

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    return {
        "cost": model.cost(
            X, y,
            regularized=False
        ),
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy":
            balanced_accuracy_score(y, pred),
        "precision":
            precision_score(y, pred, zero_division=0),
        "recall":
            recall_score(y, pred, zero_division=0),
        "specificity": tn / (tn + fp),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, score),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn)
    }

values = (
    LAMBDA_VALUES
    if model_name == "Logistic_Regression"
    else C_VALUES
)

original_results = pd.read_csv(
    BASE / "08_results/machine_learning/tuning"
    / f"task_{task_id:02d}.tsv",
    sep="\t"
)

values = original_results.loc[
    original_results["converged"] == False,
    "parameter_value"
].tolist()

assert len(values) > 0

print("Configurations to retry:", values)

results = []
histories = []

for value in values:

    start = time.time()

    if model_name == "Logistic_Regression":

        model = fast_module.FastLectureLogisticRegression(
            lambda_=value,
            max_iter=200000,
            tol=1e-6
        )

        parameter = "lambda"

    else:

        model = module.LectureLinearSVM(
            C=value
        )

        model.model.set_params(max_iter=1000000)

        parameter = "C"

    model.fit(X_train, y_train)

    train = evaluate(model, X_train, y_train)
    val = evaluate(model, X_val, y_val)

    record = {
        "model": model_name,
        "feature_setting": setting,
        "actual_features": K,
        "parameter": parameter,
        "parameter_value": value,
        "converged": bool(model.converged_),
        "fit_seconds": time.time() - start,
        "weight_norm": float(
            np.linalg.norm(model.w)
        ),
        "training_regularized_objective":
            model.cost(
                X_train, y_train,
                regularized=True
            ),
        "BA_gap":
            train["balanced_accuracy"]
            - val["balanced_accuracy"],
        "cost_gap":
            val["cost"] - train["cost"]
    }

    if model_name == "Logistic_Regression":

        record["iterations"] = model.n_iter_
        record["gradient_norm"] = model.gradient_norm_
        record["optimization_dimensions"] = (
            model.optimization_dimensions_
        )

        for i, cost in enumerate(model.cost_history):

            histories.append({
                "model": model_name,
                "feature_setting": setting,
                "lambda": value,
                "history_index": i,
                "regularized_cost": cost
            })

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

    if histories:

        pd.DataFrame(histories).to_csv(
            OUT / f"gradient_history_{task_id:02d}.tsv",
            sep="\t",
            index=False
        )

    print(
        f"{parameter}={value:g} | "
        f"Train cost={train['cost']:.4f} | "
        f"Val cost={val['cost']:.4f} | "
        f"Train BA={train['balanced_accuracy']:.4f} | "
        f"Val BA={val['balanced_accuracy']:.4f} | "
        f"Converged={model.converged_} | "
        f"Seconds={record['fit_seconds']:.2f}",
        flush=True
    )

assert len(results) == len(values)

(OUT / f"TASK_{task_id:02d}_SUCCESS").touch()

print("\n=== PARAMETER EXPERIMENT COMPLETE ===")
print("Configurations:", len(results))
print("Converged:", sum(r["converged"] for r in results))
print("Test PSI accessed: NO")
