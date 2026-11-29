from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

BASE = Path("08_results/machine_learning/consolidated")

OUT = Path(
    "09_figures/machine_learning"
)

REG = OUT / "regularization"
COMP = OUT / "feature_complexity"

REG.mkdir(parents=True, exist_ok=True)
COMP.mkdir(parents=True, exist_ok=True)

assert (BASE / "CONSOLIDATION_SUCCESS").exists()

df = pd.read_csv(
    BASE / "all_converged_configurations.tsv",
    sep="\t"
)

best = pd.read_csv(
    BASE / "best_parameter_per_feature_count.tsv",
    sep="\t"
)

assert len(df) == 144
assert df["converged"].all()
assert len(best) == 16

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150
})

TRAIN_COLOR = "#2457A6"
VAL_COLOR = "#D97706"

figure_count = 0

def save(fig, target):

    global figure_count

    fig.tight_layout()

    fig.savefig(
        Path(str(target) + ".png"),
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        Path(str(target) + ".pdf"),
        bbox_inches="tight"
    )

    plt.close(fig)

    figure_count += 1





for model, model_df in df.groupby("model"):

    pretty = model.replace("_", " ")

    param = (
        "λ"
        if model == "Logistic_Regression"
        else "C"
    )

    loss = (
        "Cross-entropy loss"
        if model == "Logistic_Regression"
        else "Hinge loss"
    )

    for k, d in model_df.loc[model_df["actual_features"].isin([10, 50])].groupby("actual_features"):

        d = d.sort_values("parameter_value")

        assert len(d) == 9



        fig, ax = plt.subplots(figsize=(8, 5))

        ax.plot(
            d["parameter_value"],
            d["train_cost"],
            "o-",
            color=TRAIN_COLOR,
            label="Training"
        )

        ax.plot(
            d["parameter_value"],
            d["validation_cost"],
            "s-",
            color=VAL_COLOR,
            label="Validation"
        )

        ax.set_xscale("log")

        ax.set_xlabel(
            f"Regularization parameter ({param})"
        )

        ax.set_ylabel(loss)

        ax.set_title(
            f"{pretty}: {k:,} features\n"
            "Regularization and model cost"
        )

        ax.set_ylim(bottom=0)

        ax.grid(alpha=0.2)
        ax.legend()

        save(
            fig,
            REG / f"{model}_k_{k}_cost"
        )



        fig, ax = plt.subplots(figsize=(8, 5))

        ax.plot(
            d["parameter_value"],
            d["train_balanced_accuracy"],
            "o-",
            color=TRAIN_COLOR,
            label="Training"
        )

        ax.plot(
            d["parameter_value"],
            d["validation_balanced_accuracy"],
            "s-",
            color=VAL_COLOR,
            label="Validation"
        )

        ax.axhline(
            0.5,
            color="gray",
            linestyle="--",
            label="Chance-level BA"
        )

        ax.set_xscale("log")
        ax.set_ylim(0, 1.05)

        ax.set_xlabel(
            f"Regularization parameter ({param})"
        )

        ax.set_ylabel("Balanced accuracy")

        ax.set_title(
            f"{pretty}: {k:,} features\n"
            "Effect of regularization"
        )

        ax.grid(alpha=0.2)
        ax.legend()

        save(
            fig,
            REG / f"{model}_k_{k}_BA"
        )





def plot_complexity(model, d, suffix, subtitle):

    d = d.sort_values("actual_features")

    x = np.arange(len(d))

    labels = [
        f"{int(k):,}"
        for k in d["actual_features"]
    ]

    pretty = model.replace("_", " ")

    loss = (
        "Cross-entropy loss"
        if model == "Logistic_Regression"
        else "Hinge loss"
    )

    settings = [
        ("cost", loss),
        ("balanced_accuracy", "Balanced accuracy")
    ]

    for metric, ylabel in settings:

        fig, ax = plt.subplots(figsize=(9, 5))

        ax.plot(
            x,
            d[f"train_{metric}"],
            "o-",
            color=TRAIN_COLOR,
            label="Training"
        )

        ax.plot(
            x,
            d[f"validation_{metric}"],
            "s-",
            color=VAL_COLOR,
            label="Validation"
        )

        if metric == "balanced_accuracy":

            ax.set_ylim(0, 1.05)

            ax.axhline(
                0.5,
                color="gray",
                linestyle="--",
                label="Chance-level BA"
            )

        else:

            ax.set_ylim(bottom=0)

        ax.set_xticks(x, labels)

        ax.set_xlabel(
            "Number of splicing features"
        )

        ax.set_ylabel(ylabel)

        ax.set_title(
            f"{pretty}: Feature complexity\n"
            f"{subtitle}"
        )

        ax.grid(alpha=0.2)
        ax.legend()

        save(
            fig,
            COMP / f"{model}_{suffix}_{metric}"
        )

for model, d in best.groupby("model"):

    plot_complexity(
        model,
        d,
        "tuned",
        "Best validation-selected parameter "
        "for each feature count"
    )




for model, d in df.groupby("model"):

    parameter = (
        "lambda"
        if model == "Logistic_Regression"
        else "C"
    )

    for value, subset in d.loc[np.isclose(d["parameter_value"], 0.01 if model == "Logistic_Regression" else 10)].groupby("parameter_value"):

        assert len(subset) == 8

        plot_complexity(
            model,
            subset,
            f"fixed_{parameter}_{value:g}",
            f"Fixed {parameter} = {value:g}"
        )

print("=== FIGURE GENERATION COMPLETE ===")
print("Figure designs:", figure_count)
print("PNG files:", len(list(OUT.rglob("*.png"))))
print("PDF files:", len(list(OUT.rglob("*.pdf"))))
print("Test PSI accessed: NO")

(OUT / "TUNING_FIGURES_SUCCESS").touch()
