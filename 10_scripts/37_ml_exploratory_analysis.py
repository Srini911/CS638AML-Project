from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

BASE = Path.cwd().resolve()

PREP = BASE / "07_ml/preprocessing"
RAW = BASE / "06_feature_matrix/production_raw"
RESULTS = BASE / "08_results/ml_eda"
FIGURES = BASE / "09_figures/ml_eda"

RESULTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

CONFIGS = ["relaxed", "moderate", "strict"]

SEED = 42
rng = np.random.default_rng(SEED)

COLORS = {
    "relaxed": "#4472C4",
    "moderate": "#26966C",
    "strict": "#D97706"
}

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150
})

PSI = np.load(RAW / "PSI.npy", mmap_mode="r")
IJC = np.load(RAW / "IJC.npy", mmap_mode="r")
SJC = np.load(RAW / "SJC.npy", mmap_mode="r")

summary = pd.read_csv(
    BASE / "08_results/ml_preprocessing/"
    "preprocessing_summary.tsv",
    sep="\t"
)

missingness = pd.read_csv(
    BASE / "08_results/ml_preprocessing/"
    "patient_missingness.tsv",
    sep="\t"
)

records = []
correlation_records = []
variance_records = []
duplicate_records = []


def save_figure(fig, name):

    fig.tight_layout()

    fig.savefig(
        FIGURES / f"{name}.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        FIGURES / f"{name}.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)


def pair_correlations(X, a, b, batch=2000):

    result = np.empty(len(a), dtype=np.float64)

    for start in range(0, len(a), batch):

        end = min(start + batch, len(a))

        result[start:end] = np.mean(
            X[:, a[start:end]] *
            X[:, b[start:end]],
            axis=0,
            dtype=np.float64
        )

    return np.clip(result, -1, 1)


for config in CONFIGS:

    print(
        f"\n=== EXPLORATORY ANALYSIS: {config.upper()} ===",
        flush=True
    )

    root = PREP / config

    assert (root / "PREPROCESSING_SUCCESS").is_file()

    X = np.load(
        root / "X_train_scaled.npy"
    )

    X_imp = np.load(
        root / "X_train_imputed.npy"
    )

    features = pd.read_csv(
        root / "selected_features.tsv.gz",
        sep="\t",
        low_memory=False
    )

    y = np.load(root / "y_train.npy")

    train_meta = pd.read_csv(
        root / "training_metadata.tsv",
        sep="\t"
    )

    cols = np.load(
        root / "selected_columns.npy"
    )

    train_rows = train_meta[
        "matrix_row"
    ].to_numpy(dtype=int)

    min_support = int(
        summary.loc[
            summary["configuration"] == config,
            "minimum_junction_support"
        ].iloc[0]
    )

    assert X.shape == X_imp.shape
    assert X.shape[0] == 173
    assert X.shape[1] == len(features)
    assert np.isfinite(X).all()


    X_observed = np.asarray(
        PSI[np.ix_(train_rows, cols)]
    ).copy()

    coverage = (
        np.asarray(
            IJC[np.ix_(train_rows, cols)],
            dtype=np.int64
        )
        +
        np.asarray(
            SJC[np.ix_(train_rows, cols)],
            dtype=np.int64
        )
    )

    X_observed[coverage < min_support] = np.nan

    observed_values = X_observed[
        np.isfinite(X_observed)
    ]

    print("Training dimensions:", X.shape)





    fig, axes = plt.subplots(
        1, 3, figsize=(15, 4.5)
    )

    axes[0].hist(
        observed_values,
        bins=np.linspace(0, 1, 51),
        color=COLORS[config],
        density=True
    )

    axes[0].set_title("Observed PSI")
    axes[0].set_xlabel("PSI")
    axes[0].set_ylabel("Density")

    axes[1].hist(
        X_imp.ravel(),
        bins=np.linspace(0, 1, 51),
        color=COLORS[config],
        density=True
    )

    axes[1].set_title("After median imputation")
    axes[1].set_xlabel("PSI")

    axes[2].hist(
        X.ravel(),
        bins=100,
        color=COLORS[config],
        density=True
    )

    axes[2].set_title("After standardization")
    axes[2].set_xlabel("Standardized PSI")

    fig.suptitle(
        f"{config.capitalize()} training configuration"
    )

    save_figure(
        fig,
        f"{config}_feature_distributions"
    )





    variance = np.var(
        X_imp,
        axis=0,
        dtype=np.float64
    )

    quantiles = np.quantile(
        variance,
        [0, .01, .05, .25, .5, .75, .95, .99, 1]
    )

    print("Variance quantiles:", quantiles)

    for threshold in [
        1e-6, 1e-5, 1e-4, 1e-3, 1e-2
    ]:

        variance_records.append({
            "configuration": config,
            "variance_threshold": threshold,
            "below_threshold": int(
                (variance < threshold).sum()
            ),
            "above_or_equal": int(
                (variance >= threshold).sum()
            )
        })

    fig, ax = plt.subplots(figsize=(7, 4.5))

    ax.hist(
        np.log10(np.maximum(variance, 1e-15)),
        bins=70,
        color=COLORS[config]
    )

    ax.set_xlabel("log10 training PSI variance")
    ax.set_ylabel("Number of features")
    ax.set_title(
        f"{config.capitalize()} — feature variance"
    )

    save_figure(
        fig,
        f"{config}_feature_variance"
    )





    p = X.shape[1]
    pair_count = 200000

    a = rng.integers(0, p, size=pair_count)
    b = rng.integers(0, p, size=pair_count)

    unequal = a != b

    a = a[unequal]
    b = b[unequal]

    pairs = np.unique(
        np.column_stack([
            np.minimum(a, b),
            np.maximum(a, b)
        ]),
        axis=0
    )

    global_corr = pair_correlations(
        X,
        pairs[:, 0],
        pairs[:, 1]
    )





    groups = features.groupby(
        "GeneID",
        dropna=True
    ).indices

    groups = [
        np.asarray(g, dtype=int)
        for g in groups.values()
        if len(g) >= 2
    ]

    gene_pairs = []

    if groups:

        sampled = rng.integers(
            0,
            len(groups),
            size=50000
        )

        for group_idx in sampled:

            positions = rng.choice(
                groups[group_idx],
                size=2,
                replace=False
            )

            gene_pairs.append(
                sorted(positions)
            )

    if gene_pairs:

        gene_pairs = np.unique(
            np.asarray(gene_pairs),
            axis=0
        )

        gene_corr = pair_correlations(
            X,
            gene_pairs[:, 0],
            gene_pairs[:, 1]
        )

    else:

        gene_corr = np.array([])

    for name, corr in [
        ("random_global", global_corr),
        ("within_gene", gene_corr)
    ]:

        if not len(corr):
            continue

        abs_corr = np.abs(corr)

        record = {
            "configuration": config,
            "pair_type": name,
            "pairs": len(corr),
            "mean_abs_correlation": abs_corr.mean(),
            "median_abs_correlation": np.median(abs_corr),
            "p95_abs_correlation": np.quantile(abs_corr, .95),
            "p99_abs_correlation": np.quantile(abs_corr, .99)
        }

        for threshold in [0.5, 0.8, 0.9, 0.95, 0.99]:

            record[
                f"abs_corr_ge_{threshold}"
            ] = float(
                (abs_corr >= threshold).mean()
            )

        correlation_records.append(record)

        print(name, record, flush=True)

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.hist(
        global_corr,
        bins=np.linspace(-1, 1, 81),
        density=True,
        alpha=0.65,
        color="#4472C4",
        label="Random feature pairs"
    )

    if len(gene_corr):

        ax.hist(
            gene_corr,
            bins=np.linspace(-1, 1, 81),
            density=True,
            alpha=0.5,
            color="#D97706",
            label="Within-gene feature pairs"
        )

    ax.set_xlabel("Pearson correlation")
    ax.set_ylabel("Density")

    ax.set_title(
        f"{config.capitalize()} — feature correlation"
    )

    ax.legend(frameon=False)

    save_figure(
        fig,
        f"{config}_feature_correlations"
    )





    _, inverse, counts = np.unique(
        X.T,
        axis=0,
        return_inverse=True,
        return_counts=True
    )

    inverse = np.asarray(inverse).ravel()

    unique_profiles = len(counts)

    duplicate_features = (
        X.shape[1] - unique_profiles
    )

    print("Unique profiles:", unique_profiles)
    print("Redundant exact copies:", duplicate_features)

    duplicate_records.append({
        "configuration": config,
        "features": X.shape[1],
        "unique_profiles": unique_profiles,
        "duplicate_groups": int((counts > 1).sum()),
        "redundant_exact_copies": duplicate_features
    })

    pd.DataFrame({
        "feature_id": features["feature_id"],
        "profile_group": inverse,
        "group_size": counts[inverse]
    }).to_csv(
        RESULTS / f"{config}_duplicate_profiles.tsv.gz",
        sep="\t",
        index=False,
        compression="gzip"
    )

    records.append({
        "configuration": config,
        "training_patients": X.shape[0],
        "features": X.shape[1],
        "observed_psi_mean": observed_values.mean(),
        "observed_psi_zero_pct":
            100 * (observed_values == 0).mean(),
        "observed_psi_one_pct":
            100 * (observed_values == 1).mean(),
        "median_variance": np.median(variance),
        "minimum_variance": variance.min(),
        "maximum_variance": variance.max(),
        "duplicate_features": duplicate_features,
        "test_accessed": False
    })

    del X, X_imp, X_observed, coverage
    del observed_values





fig, axes = plt.subplots(
    1, 3, figsize=(14, 4.5),
    sharey=True
)

for ax, config in zip(axes, CONFIGS):

    df = missingness[
        (missingness["configuration"] == config)
        &
        (missingness["split"] == "training")
    ]

    data = [
        df.loc[
            df["diagnosis"] == "Alzheimer's disease",
            "missing_pct"
        ],
        df.loc[
            df["diagnosis"] == "control",
            "missing_pct"
        ]
    ]

    bp = ax.boxplot(
        data,
        patch_artist=True
    )

    for patch, color in zip(
        bp["boxes"],
        ["#4472C4", "#26966C"]
    ):

        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.set_xticks([1, 2])
    ax.set_xticklabels(["AD", "Control"])
    ax.set_title(config.capitalize())

axes[0].set_ylabel(
    "Patient missingness before imputation (%)"
)

save_figure(
    fig,
    "training_patient_missingness"
)





fig, ax = plt.subplots(figsize=(7, 4.5))

ax.bar(
    summary["configuration"],
    summary["final_features"],
    color=[
        COLORS[c]
        for c in summary["configuration"]
    ]
)

ax.set_ylabel("Retained features")
ax.set_title("Feature retention by coverage threshold")

for i, n in enumerate(summary["final_features"]):

    ax.text(
        i, n,
        f"{n:,}",
        ha="center",
        va="bottom"
    )

ax.set_ylim(
    0,
    summary["final_features"].max() * 1.15
)

save_figure(
    fig,
    "feature_retention"
)





tables = {
    "eda_summary": records,
    "correlation_summary": correlation_records,
    "variance_threshold_summary": variance_records,
    "duplicate_feature_summary": duplicate_records
}

for name, data in tables.items():

    df = pd.DataFrame(data)

    df.to_csv(
        RESULTS / f"{name}.tsv",
        sep="\t",
        index=False
    )

    print(f"\n=== {name.upper()} ===")

    print(df.to_string(index=False))

(RESULTS / "EDA_SUCCESS").touch()

print("\n=== EXPLORATORY ANALYSIS COMPLETE ===")
print("No test PSI accessed.")
print("No features removed.")
print("Results:", RESULTS)
print("Figures:", FIGURES)
