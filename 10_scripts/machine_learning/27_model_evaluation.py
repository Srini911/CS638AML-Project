from pathlib import Path
import sys
import json
import importlib.util

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve
)

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Circle

BASE = Path.cwd()

SCRIPTS = BASE / "10_scripts/machine_learning"
RAW = BASE / "06_feature_matrix/production_raw"
FEATURE = BASE / "07_ml/feature_selection"

MODEL = BASE / "07_ml/machine_learning/final"
OUT = BASE / "08_results/machine_learning/final_test"
FIG = BASE / "09_figures/machine_learning/final_test"

for folder in [MODEL, OUT, FIG]:
    folder.mkdir(parents=True, exist_ok=True)

if (OUT / "FINAL_TEST_STARTED").exists():
    raise RuntimeError(
        "Final test evaluation already started. "
        "Inspect existing results before rerunning."
    )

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
    "lecture_models", "01_classifiers.py"
)

fast = load_module(
    "fast_lecture_models",
    "05_gradient_descent.py"
)





settings = [
    {
        "model": "Logistic_Regression",
        "short": "LR",
        "features": 10,
        "parameter": "lambda",
        "parameter_value": 0.01,
        "color": "#2563EB"
    },
    {
        "model": "Linear_SVM",
        "short": "SVM",
        "features": 50,
        "parameter": "C",
        "parameter_value": 10.0,
        "color": "#9333EA"
    }
]

config = {
    "settings": settings,
    "feature_selection": "Welch",
    "training_patients": 173,
    "validation_patients": 58,
    "test_patients": 58,
    "positive_class": "Alzheimer's disease",
    "class_weighting": False,
    "synthetic_samples": False,
    "decision_threshold": 0.0,
    "refit_on_validation": False,
    "previous_test_exposure": True
}

(MODEL / "final_configuration.json").write_text(
    json.dumps(config, indent=2)
)





X_train = np.load(
    FEATURE / "X_training_ranked_scaled.npy"
)[:, :50].astype(np.float64)

y_train = np.load(
    FEATURE / "y_training.npy"
).ravel().astype(int)

params = np.load(
    FEATURE / "moderate_ranked_preprocessing.npz"
)

columns = params["columns"][:50].astype(int)
medians = params["medians"][:50]
means = params["means"][:50]
scales = params["scales"][:50]

assert X_train.shape == (173, 50)
assert np.isfinite(X_train).all()
assert np.all(scales > 0)

np.savez(
    MODEL / "final_preprocessing.npz",
    columns=columns,
    medians=medians,
    means=means,
    scales=scales,
    minimum_coverage=10
)

meta = pd.read_csv(
    RAW / "patient_metadata.tsv",
    sep="\t"
)

splits = {
    split: meta.loc[
        meta["split"] == split
    ].sort_values("matrix_row").copy()
    for split in [
        "training", "validation", "test"
    ]
}

assert [
    len(splits[s])
    for s in splits
] == [173, 58, 58]

assert meta["case_id"].nunique() == 289

for a, b in [
    ("training", "validation"),
    ("training", "test"),
    ("validation", "test")
]:

    assert not (
        set(splits[a]["case_id"])
        & set(splits[b]["case_id"])
    )

assert np.array_equal(
    splits["training"]["label"].to_numpy(),
    y_train
)





PSI = np.load(
    RAW / "PSI.npy", mmap_mode="r"
)

IJC = np.load(
    RAW / "IJC.npy", mmap_mode="r"
)

SJC = np.load(
    RAW / "SJC.npy", mmap_mode="r"
)


def reconstruct(split):

    rows = splits[split][
        "matrix_row"
    ].to_numpy(dtype=int)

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

    X = (X - means) / scales

    assert np.isfinite(X).all()

    return X


assert np.allclose(
    reconstruct("training"),
    X_train,
    atol=1e-5,
    rtol=1e-5
)

X_val = reconstruct("validation")

y_val = splits["validation"][
    "label"
].to_numpy(dtype=int)

assert X_val.shape == (58, 50)

assert np.bincount(y_train).tolist() == [42, 131]
assert np.bincount(y_val).tolist() == [14, 44]





models = {}

old = pd.read_csv(
    BASE /
    "08_results/machine_learning/roc_auc/"
    "ROC_AUC_results.tsv",
    sep="\t"
)

reproducibility = []

for s in settings:

    name = s["model"]
    k = s["features"]
    value = s["parameter_value"]

    if name == "Logistic_Regression":

        model = fast.FastLectureLogisticRegression(
            lambda_=value,
            max_iter=200000,
            tol=1e-6
        )

    else:

        model = original.LectureLinearSVM(
            C=value
        )

        model.model.set_params(
            max_iter=1000000,
            tol=1e-6
        )

    model.fit(
        X_train[:, :k],
        y_train
    )

    assert model.converged_

    models[name] = model

    for split, X, y in [
        ("Training", X_train, y_train),
        ("Validation", X_val, y_val)
    ]:

        score = np.asarray(
            model.decision_function(X[:, :k])
        ).ravel()

        auc = roc_auc_score(y, score)

        match = old.loc[
            (old["model"] == name)
            & (old["features"] == k)
            & (old["split"] == split)
            & np.isclose(
                old["parameter_value"], value
            )
        ]

        assert len(match) == 1

        previous = float(
            match.iloc[0]["ROC_AUC"]
        )

        difference = abs(auc - previous)

        reproducibility.append({
            "model": name,
            "features": k,
            "split": split,
            "AUC": auc,
            "previous_AUC": previous,
            "difference": difference
        })

        assert difference < 1e-5





    intercept = float(
        np.asarray(
            model.decision_function(
                np.zeros((1, k))
            )
        ).ravel()[0]
    )

    weights = np.asarray(
        model.decision_function(np.eye(k))
    ).ravel() - intercept

    assert np.allclose(
        X_train[:, :k] @ weights + intercept,
        model.decision_function(
            X_train[:, :k]
        ).ravel(),
        atol=1e-5
    )

    np.savez(
        MODEL / f"{name}_coefficients.npz",
        weights=weights,
        intercept=intercept,
        raw_columns=columns[:k]
    )

pd.DataFrame(reproducibility).to_csv(
    OUT / "model_reproducibility.tsv",
    sep="\t",
    index=False
)

print("=== FINAL MODELS VERIFIED ===")
print("Both models converged.")
print("Previous AUC values reproduced.")
print("Test PSI not accessed yet.")

feature_meta = pd.read_csv(
    RAW / "feature_metadata.tsv.gz",
    sep="\t"
).set_index("matrix_column")

manifests = []

for s in settings:

    d = feature_meta.loc[
        columns[:s["features"]]
    ].reset_index()

    d.insert(0, "model", s["model"])
    d.insert(
        1, "feature_rank",
        np.arange(1, len(d) + 1)
    )

    manifests.append(d)

pd.concat(
    manifests,
    ignore_index=True
).to_csv(
    OUT / "final_selected_features.tsv",
    sep="\t",
    index=False
)

(OUT / "FINAL_MODELS_LOCKED").touch()





(OUT / "FINAL_TEST_STARTED").touch()

X_test = reconstruct("test")

y_test = splits["test"][
    "label"
].to_numpy(dtype=int)

assert X_test.shape == (58, 50)
assert np.bincount(y_test).tolist() == [14, 44]

print("\n=== TEST DATA ===")
print("Patients:", len(y_test))
print("AD:", int(y_test.sum()))
print("Controls:", int((y_test == 0).sum()))





metrics = []
predictions = []
roc_points = []
pr_points = []

for s in settings:

    name = s["model"]
    k = s["features"]
    model = models[name]

    for split, X, y in [
        ("training", X_train, y_train),
        ("validation", X_val, y_val),
        ("test", X_test, y_test)
    ]:

        score = np.asarray(
            model.decision_function(X[:, :k])
        ).ravel()

        pred = np.asarray(
            model.predict(X[:, :k])
        ).ravel().astype(int)

        assert np.isfinite(score).all()

        tn, fp, fn, tp = confusion_matrix(
            y, pred, labels=[0, 1]
        ).ravel()

        if name == "Logistic_Regression":

            loss = np.mean(
                np.logaddexp(0, score)
                - y * score
            )

        else:

            loss = np.mean(
                np.maximum(
                    0, 1 - (2*y-1)*score
                )
            )

        row = {
            "model": name,
            "features": k,
            "split": split,
            "patients": len(y),
            "loss": loss,
            "accuracy": accuracy_score(y, pred),
            "balanced_accuracy":
                balanced_accuracy_score(y, pred),
            "precision":
                precision_score(
                    y, pred, zero_division=0
                ),
            "recall":
                recall_score(
                    y, pred, zero_division=0
                ),
            "specificity": tn / (tn + fp),
            "f1":
                f1_score(
                    y, pred, zero_division=0
                ),
            "ROC_AUC":
                roc_auc_score(y, score),
            "Average_Precision":
                average_precision_score(y, score),
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "TN": tn
        }

        metrics.append(row)

        d = splits[split].copy()

        d["model"] = name
        d["features"] = k
        d["decision_score"] = score
        d["prediction"] = pred
        d["correct"] = pred == y

        d["error_type"] = np.where(
            pred == y,
            "Correct",
            np.where(
                y == 1,
                "False Negative",
                "False Positive"
            )
        )

        predictions.append(d)

        if split == "test":

            fpr, tpr, thresholds = roc_curve(
                y, score,
                drop_intermediate=False
            )

            roc_points.append(
                pd.DataFrame({
                    "model": name,
                    "FPR": fpr,
                    "TPR": tpr,
                    "threshold": thresholds
                })
            )

            precision, recall, _ = (
                precision_recall_curve(y, score)
            )

            pr_points.append(
                pd.DataFrame({
                    "model": name,
                    "precision": precision,
                    "recall": recall
                })
            )

metrics = pd.DataFrame(metrics)

predictions = pd.concat(
    predictions, ignore_index=True
)

roc_points = pd.concat(
    roc_points, ignore_index=True
)

pr_points = pd.concat(
    pr_points, ignore_index=True
)

test = metrics.loc[
    metrics["split"] == "test"
].copy()

test_pred = predictions.loc[
    predictions["split"] == "test"
].copy()

metrics.to_csv(
    OUT / "all_split_metrics.tsv",
    sep="\t",
    index=False
)

test.to_csv(
    OUT / "final_test_metrics.tsv",
    sep="\t",
    index=False
)

test_pred.to_csv(
    OUT / "test_patient_predictions.tsv",
    sep="\t",
    index=False
)

roc_points.to_csv(
    OUT / "test_ROC_coordinates.tsv",
    sep="\t",
    index=False
)

pr_points.to_csv(
    OUT / "test_PR_coordinates.tsv",
    sep="\t",
    index=False
)

print("\n=== FINAL TEST RESULTS ===")

print(
    test.round(6).to_string(index=False)
)





wrong = test_pred.loc[
    ~test_pred["correct"]
].copy()

wrong.to_csv(
    OUT / "misclassified_patients.tsv",
    sep="\t",
    index=False
)

lr_wrong = set(
    wrong.loc[
        wrong["model"] == "Logistic_Regression",
        "case_id"
    ]
)

svm_wrong = set(
    wrong.loc[
        wrong["model"] == "Linear_SVM",
        "case_id"
    ]
)

overlap = {
    "LR_only_wrong":
        len(lr_wrong - svm_wrong),
    "Both_wrong":
        len(lr_wrong & svm_wrong),
    "SVM_only_wrong":
        len(svm_wrong - lr_wrong),
    "Both_correct":
        58 - len(lr_wrong | svm_wrong)
}

pd.DataFrame([overlap]).to_csv(
    OUT / "misclassification_overlap.tsv",
    sep="\t",
    index=False
)

print("\n=== MISCLASSIFICATION OVERLAP ===")
print(overlap)



groups = []

for name, d in test_pred.groupby("model"):

    for error, g in d.groupby("error_type"):

        row = {
            "model": name,
            "error_type": error,
            "patients": len(g)
        }

        if "age" in g:

            age = pd.to_numeric(
                g["age"], errors="coerce"
            )

            row["mean_age"] = age.mean()
            row["median_age"] = age.median()
            row["age_observed"] = age.notna().sum()

        groups.append(row)

pd.DataFrame(groups).to_csv(
    OUT / "error_characteristics.tsv",
    sep="\t",
    index=False
)





plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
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





fig, ax = plt.subplots(figsize=(9, 8))

for s in settings:

    name = s["model"]

    d = roc_points.loc[
        roc_points["model"] == name
    ]

    auc = test.loc[
        test["model"] == name,
        "ROC_AUC"
    ].iloc[0]

    ax.plot(
        d["FPR"], d["TPR"],
        color=s["color"],
        linewidth=2.7,
        label=(
            f'{s["short"]} | '
            f'{s["features"]} features '
            f'(AUC = {auc:.3f})'
        )
    )

ax.plot(
    [0, 1], [0, 1],
    linestyle=":",
    color="gray",
    label="Random classifier (AUC = 0.5)"
)

ax.set(
    xlim=(0, 1),
    ylim=(0, 1.02),
    xlabel="False Positive Rate",
    ylabel="True Positive Rate",
    title="Test ROC Curves\n"
          "Alzheimer's Disease Classification"
)

ax.set_aspect("equal")
ax.legend(loc="lower right")
ax.grid(alpha=0.2)

save(fig, "Final_Test_ROC")





fig, ax = plt.subplots(figsize=(9, 8))

for s in settings:

    name = s["model"]

    d = pr_points.loc[
        pr_points["model"] == name
    ]

    ap = test.loc[
        test["model"] == name,
        "Average_Precision"
    ].iloc[0]

    ax.step(
        d["recall"],
        d["precision"],
        where="post",
        color=s["color"],
        linewidth=2.5,
        label=(
            f'{s["short"]} | '
            f'{s["features"]} features '
            f'(AP = {ap:.3f})'
        )
    )

prevalence = y_test.mean()

ax.axhline(
    prevalence,
    linestyle=":",
    color="gray",
    label=f"AD prevalence = {prevalence:.3f}"
)

ax.set(
    xlim=(0, 1),
    ylim=(0, 1.05),
    xlabel="Recall",
    ylabel="Precision",
    title="Test Precision–Recall Curves"
)

ax.legend(loc="lower left")
ax.grid(alpha=0.2)

save(fig, "Final_Test_Precision_Recall")





fig, axes = plt.subplots(
    1, 2, figsize=(12, 5.5)
)

vmax = max(
    test[["TP", "FP", "FN", "TN"]]
    .to_numpy().ravel()
)

for ax, s in zip(axes, settings):

    r = test.loc[
        test["model"] == s["model"]
    ].iloc[0]

    cm = np.array([
        [r["TN"], r["FP"]],
        [r["FN"], r["TP"]]
    ], dtype=int)

    ax.imshow(
        cm, cmap="Blues",
        vmin=0, vmax=vmax
    )

    for i in range(2):

        for j in range(2):

            ax.text(
                j, i, str(cm[i, j]),
                ha="center",
                va="center",
                fontsize=23,
                fontweight="bold",
                color=(
                    "white"
                    if cm[i, j] > vmax / 2
                    else "black"
                )
            )

    ax.set_xticks(
        [0, 1], ["Control", "AD"]
    )

    ax.set_yticks(
        [0, 1], ["Control", "AD"]
    )

    ax.set_xlabel("Predicted diagnosis")
    ax.set_ylabel("Actual diagnosis")

    ax.set_title(
        f'{s["model"].replace("_", " ")}\n'
        f'{s["features"]} features'
    )

fig.suptitle(
    "Final Test Confusion Matrices",
    fontsize=19,
    fontweight="bold"
)

save(fig, "Final_Test_Confusion_Matrices")





fig, axes = plt.subplots(
    1, 2, figsize=(13, 6)
)

for ax, metric, title in [
    (axes[0], "ROC_AUC", "ROC–AUC"),
    (
        axes[1],
        "balanced_accuracy",
        "Balanced Accuracy"
    )
]:

    x = np.arange(3)

    for i, s in enumerate(settings):

        d = metrics.loc[
            metrics["model"] == s["model"]
        ].set_index("split")

        values = d.loc[
            ["training", "validation", "test"],
            metric
        ].to_numpy()

        bars = ax.bar(
            x + (i-0.5)*0.34,
            values,
            0.34,
            color=s["color"],
            label=(
                f'{s["short"]} '
                f'({s["features"]} features)'
            )
        )

        ax.bar_label(
            bars, fmt="%.3f", padding=3
        )

    ax.set_xticks(
        x,
        ["Training", "Validation", "Test"]
    )

    ax.set_ylim(0, 1.13)
    ax.set_title(title)
    ax.axhline(0.5, color="gray", linestyle=":")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="lower center")

fig.suptitle(
    "Training, Validation and Test Performance",
    fontsize=19,
    fontweight="bold"
)

save(fig, "Final_Generalization_Comparison")





fig, ax = plt.subplots(figsize=(10, 7))

ax.add_patch(
    Circle(
        (0.39, 0.50), 0.29,
        color="#2563EB", alpha=0.28
    )
)

ax.add_patch(
    Circle(
        (0.61, 0.50), 0.29,
        color="#9333EA", alpha=0.28
    )
)

for x, value in [
    (0.25, overlap["LR_only_wrong"]),
    (0.50, overlap["Both_wrong"]),
    (0.75, overlap["SVM_only_wrong"])
]:

    ax.text(
        x, 0.50, str(value),
        ha="center",
        va="center",
        fontsize=28,
        fontweight="bold"
    )

ax.text(
    0.25, 0.85,
    "Logistic Regression",
    ha="center"
)

ax.text(
    0.75, 0.85,
    "Linear SVM",
    ha="center"
)

ax.text(
    0.50, 0.10,
    f'Both correct: {overlap["Both_correct"]}'
    ' / 58 patients',
    ha="center",
    fontsize=15
)

ax.set(
    xlim=(0, 1),
    ylim=(0, 1),
    title="Overlap of Incorrectly Classified Patients"
)

ax.set_aspect("equal")
ax.axis("off")

save(fig, "Final_Misclassification_Venn")





print("\n=== ALL SPLIT METRICS ===")

print(
    metrics[[
        "model", "features", "split",
        "accuracy", "balanced_accuracy",
        "precision", "recall", "specificity",
        "f1", "ROC_AUC", "Average_Precision"
    ]].round(6).to_string(index=False)
)

(OUT / "FINAL_TEST_SUCCESS").touch()

print("\n=== FINAL TEST EVALUATION COMPLETE ===")
print("Final models: 2")
print("Test patients: 58")
print("Additional tuning: NO")
print("Figures generated: 5")
print("Results:", OUT)
print("Figures:", FIG)

