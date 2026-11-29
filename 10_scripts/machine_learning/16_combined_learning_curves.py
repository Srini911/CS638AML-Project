from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

BASE = Path(
    "08_results/machine_learning/learning_curves"
)

OUT = Path(
    "09_figures/machine_learning/combined"
)

OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    BASE / "learning_curve_summary.tsv",
    sep="\t"
)

df["feature_setting"] = (
    df["feature_setting"].astype(str)
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.spines.top": False,
    "axes.spines.right": False
})

TRAIN = "#2457A6"
VAL = "#D97706"

fig, axes = plt.subplots(
    2, 2,
    figsize=(15, 10),
    sharex=True,
    sharey="row"
)

settings = [
    ("Logistic_Regression", "50", "A", 0, 0),
    ("Logistic_Regression", "10", "B", 0, 1),
    ("Linear_SVM", "50", "C", 1, 0),
    ("Linear_SVM", "10", "D", 1, 1)
]

for model, k, panel, row, col in settings:

    ax = axes[row, col]

    d = df.loc[
        (df["model"] == model)
        & (df["feature_setting"] == k)
    ].sort_values("training_size")

    assert len(d) == 5

    x = d["training_size"].to_numpy()

    for split, color, marker, label in [
        ("train", TRAIN, "o", "Training"),
        ("validation", VAL, "s", "Validation")
    ]:

        mean = d[
            f"{split}_cost_mean"
        ].to_numpy()

        std = d[
            f"{split}_cost_std"
        ].to_numpy()

        ax.plot(
            x, mean,
            color=color,
            marker=marker,
            linewidth=2.5,
            markersize=7,
            label=label
        )

        ax.fill_between(
            x,
            np.maximum(0, mean - std),
            mean + std,
            where=np.isfinite(std),
            color=color,
            alpha=0.15
        )

    parameter = (
        r"$\lambda = 0.01$"
        if model == "Logistic_Regression"
        else "C = 10"
    )

    condition = (
        "Before feature reduction"
        if k == "50"
        else "After feature reduction"
    )

    ax.set_title(
        f"{panel}. {model.replace('_', ' ')}\n"
        f"{k} features | {parameter}\n"
        f"{condition}",
        fontsize=13,
        fontweight="semibold",
        pad=12
    )

    ax.set_xticks([35, 69, 104, 138, 173])

    ax.set_ylim(bottom=0)

    ax.grid(alpha=0.18)

    if col == 0:

        ax.set_ylabel(
            "Cross-entropy loss"
            if row == 0
            else "Hinge loss"
        )

    if row == 1:

        ax.set_xlabel(
            "Number of training patients"
        )

    final = d.iloc[-1]

    gap = (
        final["validation_cost_mean"]
        - final["train_cost_mean"]
    )

    ax.text(
        0.97, 0.95,
        f"Final loss gap: {gap:.4f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=11,
        bbox=dict(
            facecolor="white",
            edgecolor="#DDDDDD",
            boxstyle="round,pad=0.4"
        )
    )

handles, labels = (
    axes[0, 0].get_legend_handles_labels()
)

fig.legend(
    handles,
    labels,
    loc="upper center",
    bbox_to_anchor=(0.5, 0.925),
    ncol=2,
    frameon=False,
    fontsize=13
)

fig.suptitle(
    "Effect of Feature Reduction on Overfitting",
    fontsize=21,
    fontweight="bold",
    y=0.985
)

fig.text(
    0.5, 0.945,
    "Alzheimer's disease classification using "
    "alternative RNA splicing profiles",
    ha="center",
    fontsize=13
)

fig.text(
    0.5, 0.015,
    "Shaded regions represent ±1 SD across five "
    "repetitions. Full training size: one fit. "
    "Regularization held constant within each model.",
    ha="center",
    fontsize=10
)

fig.tight_layout(
    rect=[0.025, 0.045, 0.985, 0.875],
    h_pad=3,
    w_pad=2
)

stem = OUT / "Combined_Overfitting_Reduction_Learning_Curves"

fig.savefig(
    str(stem) + ".png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

fig.savefig(
    str(stem) + ".pdf",
    bbox_inches="tight",
    facecolor="white"
)

plt.close(fig)

print("=== COMBINED FIGURE GENERATED ===")
print(str(stem) + ".png")
print(str(stem) + ".pdf")
print("Models retrained: 0")
print("Test PSI accessed: NO")

