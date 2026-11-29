from pathlib import Path
import sys
import importlib.util

import numpy as np
import pandas as pd

from sklearn.metrics import roc_curve, roc_auc_score

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

BASE = Path.cwd()

SCRIPTS = BASE / "10_scripts/machine_learning"
FEATURE = BASE / "07_ml/feature_selection"
RAW = BASE / "06_feature_matrix/production_raw"

OUT = BASE / "08_results/machine_learning/roc_auc"
FIG = BASE / "09_figures/machine_learning/roc_auc"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SCRIPTS))


def load_module(name, filename):

    spec = importlib.util.spec_from_file_location(
        name, SCRIPTS / filename
    )

    module = importlib.util.module_from_spec(spec)

    sys.modules[name] = module

    spec.loader.exec_module(module)

    return module


original = load_module(
    "lecture_models",
    "01_classifiers.py"
)

fast = load_module(
    "fast_lecture_models",
    "05_gradient_descent.py"
)





X_train = np.load(
    FEATURE / "X_training_ranked_scaled.npy"
).astype(np.float64)

y_train = np.load(
    FEATURE / "y_training.npy"
).ravel().astype(int)

assert X_train.shape == (173, 34189)

params = np.load(
    FEATURE / "moderate_ranked_preprocessing.npz"
)



columns = params["columns"][:50].astype(int)
medians = params["medians"][:50]
means = params["means"][:50]
scales = params["scales"][:50]

X_train = X_train[:, :50]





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

assert np.array_equal(
    train_meta["label"].to_numpy(),
    y_train
)

y_val = val_meta["label"].to_numpy(dtype=int)

assert np.bincount(y_train).tolist() == [42, 131]
assert np.bincount(y_val).tolist() == [14, 44]

assert not (
    set(train_meta["case_id"])
    & set(val_meta["case_id"])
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


def reconstruct(rows):

    idx = np.ix_(rows, columns)

    X = np.asarray(
        PSI[idx], dtype=np.float64
    )

    coverage = (
        IJC[idx].astype(np.int64)
        + SJC[idx].astype(np.int64)
    )

    X[coverage < 10] = np.nan

    X = np.where(
        np.isfinite(X),
        X,
        medians
    )

    return (X - means) / scales


assert np.allclose(
    reconstruct(
        train_meta["matrix_row"].to_numpy(dtype=int)
    ),
    X_train,
    atol=1e-5,
    rtol=1e-5
)

X_val = reconstruct(
    val_meta["matrix_row"].to_numpy(dtype=int)
)

assert X_val.shape == (58, 50)

assert np.isfinite(X_train).all()
assert np.isfinite(X_val).all()

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Test PSI accessed: NO")





settings = [
    ("Logistic_Regression", 50, 0.01, "#DC2626"),
    ("Logistic_Regression", 10, 0.01, "#2563EB"),
    ("Linear_SVM", 50, 10, "#9333EA"),
    ("Linear_SVM", 10, 10, "#059669")
]

results = []
coordinates = []
predictions = []

for model_name, k, parameter, color in settings:

    if model_name == "Logistic_Regression":

        model = fast.FastLectureLogisticRegression(
            lambda_=parameter,
            max_iter=200000,
            tol=1e-6
        )

        short = "LR"

    else:

        model = original.LectureLinearSVM(
            C=parameter
        )

        model.model.set_params(
            max_iter=1000000,
            tol=1e-6
        )

        short = "SVM"

    model.fit(
        X_train[:, :k],
        y_train
    )

    assert model.converged_

    for split, X, y, patient_meta in [

        ("Training", X_train, y_train, train_meta),

        ("Validation", X_val, y_val, val_meta)

    ]:

        scores = np.asarray(
            model.decision_function(X[:, :k])
        ).ravel()

        assert np.isfinite(scores).all()

        auc = roc_auc_score(y, scores)

        fpr, tpr, thresholds = roc_curve(
            y,
            scores,
            pos_label=1,
            drop_intermediate=False
        )

        results.append({
            "model": model_name,
            "features": k,
            "parameter_value": parameter,
            "split": split,
            "patients": len(y),
            "ROC_AUC": auc
        })

        for f, t, threshold in zip(
            fpr, tpr, thresholds
        ):

            coordinates.append({
                "model": model_name,
                "features": k,
                "split": split,
                "FPR": f,
                "TPR": t,
                "threshold": threshold
            })

        for patient, label, score in zip(
            patient_meta["case_id"],
            y,
            scores
        ):

            predictions.append({
                "model": model_name,
                "features": k,
                "split": split,
                "case_id": patient,
                "label": label,
                "decision_score": score
            })

        print(
            f"{short} | k={k} | "
            f"{split} | AUC={auc:.6f}"
        )





results = pd.DataFrame(results)
coordinates = pd.DataFrame(coordinates)



old = pd.read_csv(
    BASE /
    "08_results/machine_learning/consolidated/"
    "all_converged_configurations.tsv",
    sep="\t"
)

checks = []

for _, row in results.iterrows():

    match = old.loc[
        (old["model"] == row["model"])
        &
        (
            old["feature_setting"].astype(str)
            == str(row["features"])
        )
        &
        np.isclose(
            old["parameter_value"],
            row["parameter_value"]
        )
    ]

    assert len(match) == 1

    metric = (
        "train_roc_auc"
        if row["split"] == "Training"
        else "validation_roc_auc"
    )

    previous = float(match.iloc[0][metric])

    checks.append({
        **row.to_dict(),
        "previous_AUC": previous,
        "absolute_difference":
            abs(previous - row["ROC_AUC"])
    })

checks = pd.DataFrame(checks)

checks.to_csv(
    OUT / "ROC_reproducibility_check.tsv",
    sep="\t",
    index=False
)

print("\n=== ROC REPRODUCIBILITY ===")
print(checks.to_string(index=False))

assert checks["absolute_difference"].max() < 1e-5

results.to_csv(
    OUT / "ROC_AUC_results.tsv",
    sep="\t",
    index=False
)

coordinates.to_csv(
    OUT / "ROC_coordinates.tsv",
    sep="\t",
    index=False
)

pd.DataFrame(predictions).to_csv(
    OUT / "patient_decision_scores.tsv",
    sep="\t",
    index=False
)





plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 13,
    "axes.spines.top": False,
    "axes.spines.right": False
})


def save(fig, name):

    fig.tight_layout()

    for ext in ["png", "pdf"]:

        fig.savefig(
            FIG / f"{name}.{ext}",
            dpi=300,
            bbox_inches="tight",
            facecolor="white"
        )

    plt.close(fig)

    print("Generated:", name)


for split in ["Training", "Validation"]:

    fig, ax = plt.subplots(
        figsize=(9, 8)
    )

    for model_name, k, parameter, color in settings:

        d = coordinates.loc[
            (coordinates["model"] == model_name)
            & (coordinates["features"] == k)
            & (coordinates["split"] == split)
        ]

        auc = results.loc[
            (results["model"] == model_name)
            & (results["features"] == k)
            & (results["split"] == split),
            "ROC_AUC"
        ].iloc[0]

        short = (
            "LR"
            if model_name == "Logistic_Regression"
            else "SVM"
        )

        ax.plot(
            d["FPR"],
            d["TPR"],
            color=color,
            linewidth=2.5,
            linestyle="-" if k == 10 else "--",
            label=(
                f"{short} | {k} features "
                f"(AUC = {auc:.3f})"
            )
        )

    ax.plot(
        [0, 1],
        [0, 1],
        color="gray",
        linestyle=":",
        label="Random classifier (AUC = 0.5)"
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")

    ax.set_title(
        f"{split} ROC Curves\n"
        "Alzheimer's Disease Classification",
        fontsize=19,
        fontweight="bold"
    )

    ax.set_aspect("equal", adjustable="box")

    ax.legend(
        loc="lower right",
        fontsize=11
    )

    ax.grid(alpha=0.2)

    save(
        fig,
        f"{split}_ROC_Comparison"
    )





fig, ax = plt.subplots(
    figsize=(11, 7)
)

labels = [
    "LR\n50 features",
    "LR\n10 features",
    "SVM\n50 features",
    "SVM\n10 features"
]

x = np.arange(4)
width = 0.35

for i, split in enumerate(
    ["Training", "Validation"]
):

    values = []

    for model_name, k, _, _ in settings:

        value = results.loc[
            (results["model"] == model_name)
            & (results["features"] == k)
            & (results["split"] == split),
            "ROC_AUC"
        ].iloc[0]

        values.append(value)

    bars = ax.bar(
        x + (i - 0.5) * width,
        values,
        width,
        color=["#2563EB", "#D97706"][i],
        label=split
    )

    ax.bar_label(
        bars,
        fmt="%.3f",
        padding=4
    )

ax.axhline(
    0.5,
    color="gray",
    linestyle=":"
)

ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylim(0, 1.1)
ax.set_ylabel("ROC–AUC")

ax.set_title(
    "Effect of Feature Reduction on ROC–AUC",
    fontweight="bold",
    fontsize=19
)

ax.legend()
ax.grid(axis="y", alpha=0.2)

save(fig, "Training_Validation_AUC_Comparison")





summary = results.pivot(
    index=["model", "features", "parameter_value"],
    columns="split",
    values="ROC_AUC"
).reset_index()

summary["AUC_gap"] = (
    summary["Training"]
    - summary["Validation"]
)

summary.to_csv(
    OUT / "ROC_AUC_summary.tsv",
    sep="\t",
    index=False
)

print("\n=== FINAL ROC-AUC SUMMARY ===")

print(
    summary.round(6).to_string(index=False)
)

(OUT / "ROC_AUC_SUCCESS").touch()

print("\n=== ROC ANALYSIS COMPLETE ===")
print("Models evaluated: 4")
print("Figures: 3")
print("Test PSI accessed: NO")

