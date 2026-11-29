from pathlib import Path

import importlib.util

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score
)

BASE = Path.cwd()

MODEL_FILE = (
    BASE
    / "10_scripts/machine_learning/01_classifiers.py"
)

spec = importlib.util.spec_from_file_location(
    "lecture_models",
    MODEL_FILE
)

module = importlib.util.module_from_spec(spec)

spec.loader.exec_module(module)

LogisticRegression = (
    module.LectureLogisticRegression
)

LinearSVM = module.LectureLinearSVM

FEATURE = BASE / "07_ml/feature_selection"

RAW = BASE / "06_feature_matrix/production_raw"




K = 10

params = np.load(
    FEATURE / "moderate_ranked_preprocessing.npz"
)

columns = params["columns"][:K]
medians = params["medians"][:K]
means = params["means"][:K]
scales = params["scales"][:K]

X_train = np.load(
    FEATURE / "X_training_ranked_scaled.npy"
)[:, :K]

y_train = np.load(
    FEATURE / "y_training.npy"
)

meta = pd.read_csv(
    RAW / "patient_metadata.tsv",
    sep="\t"
)

validation = meta.loc[
    meta["split"] == "validation"
].sort_values("matrix_row")

rows = validation["matrix_row"].to_numpy()

y_val = validation["label"].to_numpy()

index = np.ix_(rows, columns)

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

X_val = np.asarray(
    PSI[index],
    dtype=np.float64
)

coverage = (
    IJC[index].astype(np.int64)
    + SJC[index].astype(np.int64)
)

X_val[coverage < 10] = np.nan

X_val = np.where(
    np.isfinite(X_val),
    X_val,
    medians
)

X_val = (X_val - means) / scales

assert X_train.shape == (173, K)
assert X_val.shape == (58, K)

assert np.isfinite(X_train).all()
assert np.isfinite(X_val).all()

print("=== DATA VERIFICATION ===")

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Test data used: NO")

models = {
    "Logistic_Regression":
        LogisticRegression(lambda_=1.0),

    "Linear_SVM":
        LinearSVM(C=1.0)
}

for name, model in models.items():

    print(f"\n=== {name} ===")

    model.fit(X_train, y_train)

    print("Converged:", model.converged_)

    if name == "Logistic_Regression":

        print("Iterations:", model.n_iter_)
        print("Learning rate:", model.alpha)

        history = np.array(
            model.cost_history
        )

        print("Initial cost:", history[0])
        print("Final cost:", model.final_cost_)

        print(
            "Cost decreasing:",
            bool(
                np.all(
                    np.diff(history) <= 1e-8
                )
            )
        )

    for split, X, y in [
        ("Training", X_train, y_train),
        ("Validation", X_val, y_val)
    ]:

        pred = model.predict(X)

        score = model.decision_function(X)

        print(f"\n{split}:")

        print(
            "Cost:",
            round(model.cost(X, y), 6)
        )

        print(
            "Accuracy:",
            round(accuracy_score(y, pred), 6)
        )

        print(
            "Balanced accuracy:",
            round(
                balanced_accuracy_score(y, pred),
                6
            )
        )

        print(
            "Precision:",
            round(
                precision_score(
                    y, pred,
                    zero_division=0
                ),
                6
            )
        )

        print(
            "Recall:",
            round(
                recall_score(
                    y, pred,
                    zero_division=0
                ),
                6
            )
        )

        print(
            "F1:",
            round(
                f1_score(
                    y, pred,
                    zero_division=0
                ),
                6
            )
        )

        print(
            "ROC-AUC:",
            round(roc_auc_score(y, score), 6)
        )

print("\n=== MODEL VERIFICATION COMPLETE ===")

print("Previous models modified: NO")
print("Test data used: NO")
