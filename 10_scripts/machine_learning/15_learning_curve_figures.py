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
    "09_figures/machine_learning/learning_curves"
)

OUT.mkdir(parents=True, exist_ok=True)

assert (BASE / "LEARNING_SUMMARY_SUCCESS").exists()

df = pd.read_csv(
    BASE / "learning_curve_summary.tsv",
    sep="\t"
)

assert len(df) == 80

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False
})

TRAIN = "#2457A6"
VAL = "#D97706"

count = 0

for (model, setting), d in df.loc[df["feature_setting"].astype(str).isin(["10", "50"])].groupby(
    ["model", "feature_setting"]
):

    d = d.sort_values("training_size")

    assert len(d) == 5

    x = d["training_size"].to_numpy()

    loss = (
        "Cross-entropy loss"
        if model == "Logistic_Regression"
        else "Hinge loss"
    )

    param = (
        "Lambda"
        if model == "Logistic_Regression"
        else "C"
    )

    value = d["parameter_value"].iloc[0]

    feature_label = (
        "All eligible features"
        if str(setting) == "all"
        else f"{setting} features"
    )

    for metric, ylabel in [
        ("cost", loss),
        ("balanced_accuracy", "Balanced accuracy")
    ]:

        fig, ax = plt.subplots(
            figsize=(8.5, 5.5)
        )

        for split, color, marker, label in [
            ("train", TRAIN, "o", "Training"),
            ("validation", VAL, "s", "Validation")
        ]:

            mean = d[
                f"{split}_{metric}_mean"
            ].to_numpy()

            std = d[
                f"{split}_{metric}_std"
            ].to_numpy()

            ax.plot(
                x,
                mean,
                marker=marker,
                linewidth=2,
                color=color,
                label=label
            )




            repeated = np.isfinite(std)

            lower = np.maximum(
                0, mean - std
            )

            upper = mean + std

            if metric == "balanced_accuracy":
                upper = np.minimum(1, upper)

            ax.fill_between(
                x,
                lower,
                upper,
                where=repeated,
                color=color,
                alpha=0.15
            )

        if metric == "balanced_accuracy":

            ax.set_ylim(0, 1.05)

            ax.axhline(
                0.5,
                linestyle="--",
                color="gray",
                label="Chance-level BA"
            )

        else:

            ax.set_ylim(bottom=0)

        ax.set_xticks(x)

        ax.set_xlabel("Number of training patients")

        ax.set_ylabel(ylabel)

        ax.set_title(
            f"{model.replace('_', ' ')}\n"
            f"{feature_label} | {param} = {value:g}"
        )

        ax.grid(alpha=0.2)

        ax.legend()

        fig.text(
            0.5,
            0.01,
            "Shaded area: ±1 SD across five repetitions. "
            "Full training size: one fit.",
            ha="center",
            fontsize=8
        )

        fig.tight_layout(
            rect=[0, 0.04, 1, 1]
        )

        stem = OUT / (
            f"{model}_k_{setting}_{metric}"
        )

        fig.savefig(
            str(stem) + ".png",
            dpi=300,
            bbox_inches="tight"
        )

        fig.savefig(
            str(stem) + ".pdf",
            bbox_inches="tight"
        )

        plt.close(fig)

        count += 1

assert count == 8

print("=== LEARNING CURVE FIGURES COMPLETE ===")

print("Figure designs:", count)
print("PNG files:", len(list(OUT.glob("*.png"))))
print("PDF files:", len(list(OUT.glob("*.pdf"))))
print("Test PSI accessed: NO")

