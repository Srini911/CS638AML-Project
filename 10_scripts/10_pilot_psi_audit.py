import pandas as pd
import numpy as np
from pathlib import Path

BASE = Path.cwd()
RMATS = BASE / "05_rmats/pilot/output"
OUT = BASE / "06_feature_matrix/pilot"

OUT.mkdir(parents=True, exist_ok=True)

EVENT_TYPES = ["SE", "A5SS", "A3SS", "MXE", "RI"]

samples = [
    "SRR8482663",
    "SRR8482865",
    "SRR8482897",
    "SRR8482757"
]

def parse_vector(value):
    parts = str(value).split(",")

    if len(parts) != 2:
        raise ValueError(f"Unexpected vector: {value}")

    return [
        np.nan if x.strip() in ["NA", "NaN", "nan", ""]
        else float(x)
        for x in parts
    ]

summary = []
sample_summary = []
matrices = []

for event in EVENT_TYPES:

    print("\n" + "=" * 65)
    print("EVENT TYPE:", event)
    print("=" * 65)

    df = pd.read_csv(
        RMATS / f"{event}.MATS.JC.txt",
        sep="\t",
        dtype=str,
        keep_default_na=False
    )

    required = [
        "ID",
        "IJC_SAMPLE_1", "SJC_SAMPLE_1",
        "IJC_SAMPLE_2", "SJC_SAMPLE_2",
        "IncLevel1", "IncLevel2"
    ]

    assert all(c in df.columns for c in required)
    assert df["ID"].is_unique

    def combine(c1, c2):
        a = np.array(
            df[c1].map(parse_vector).tolist(),
            dtype=float
        )
        b = np.array(
            df[c2].map(parse_vector).tolist(),
            dtype=float
        )
        return np.concatenate([a, b], axis=1)

    psi = combine("IncLevel1", "IncLevel2")

    inclusion = combine(
        "IJC_SAMPLE_1", "IJC_SAMPLE_2"
    )

    skipping = combine(
        "SJC_SAMPLE_1", "SJC_SAMPLE_2"
    )

    coverage = inclusion + skipping

    valid = np.isfinite(psi)

    assert not (
        (psi[valid] < 0) |
        (psi[valid] > 1)
    ).any()

    complete = valid.all(axis=1)

    complete_psi = psi[complete]

    if len(complete_psi):
        psi_range = np.ptp(
            complete_psi, axis=1
        )
    else:
        psi_range = np.array([])

    variable = np.zeros(len(df), dtype=bool)

    variable[complete] = psi_range > 0

    result = {
        "event_type": event,
        "total_events": len(df),
        "valid_psi_percent": valid.mean() * 100,
        "missing_psi_percent": (
            1 - valid.mean()
        ) * 100,
        "psi_all_4_samples": complete.sum(),
        "psi_at_least_3_samples": (
            valid.sum(axis=1) >= 3
        ).sum(),
        "variable_complete_events": variable.sum()
    }

    for threshold in [5, 10, 20]:

        sufficient = (
            complete &
            (coverage >= threshold).all(axis=1)
        )

        result[f"all4_coverage_ge{threshold}"] = (
            sufficient.sum()
        )

        result[f"variable_all4_ge{threshold}"] = (
            sufficient & variable
        ).sum()

    summary.append(result)

    for key, value in result.items():

        if isinstance(value, (float, np.floating)):
            print(f"{key}: {value:.2f}")
        else:
            print(f"{key}: {value}")

    print("\n=== PER-SAMPLE QUALITY ===")

    for i, sample in enumerate(samples):

        covered = valid[:, i]

        sample_result = {
            "event_type": event,
            "sample": sample,
            "valid_psi": covered.sum(),
            "missing_psi_percent": (
                1 - covered.mean()
            ) * 100,
            "coverage_ge5": (
                covered & (coverage[:, i] >= 5)
            ).sum(),
            "coverage_ge10": (
                covered & (coverage[:, i] >= 10)
            ).sum(),
            "coverage_ge20": (
                covered & (coverage[:, i] >= 20)
            ).sum()
        }

        sample_summary.append(sample_result)

        print(
            sample,
            "valid PSI:", covered.sum(),
            "missing %:",
            round((1-covered.mean())*100, 2)
        )

    feature_ids = (
        event + "_" + df["ID"]
    ).tolist()

    matrix = pd.DataFrame(
        psi.T,
        index=samples,
        columns=feature_ids
    )

    matrices.append(matrix)

    matrix.to_csv(
        OUT / f"{event}_pilot_PSI.tsv",
        sep="\t",
        na_rep="NA"
    )

summary = pd.DataFrame(summary)

summary.to_csv(
    OUT / "pilot_psi_quality_summary.tsv",
    sep="\t",
    index=False
)

pd.DataFrame(sample_summary).to_csv(
    OUT / "pilot_sample_quality.tsv",
    sep="\t",
    index=False
)

combined = pd.concat(matrices, axis=1)

combined.to_csv(
    OUT / "all_events_pilot_PSI.tsv.gz",
    sep="\t",
    compression="gzip",
    na_rep="NA"
)

print("\n=== FINAL EVENT SUMMARY ===")
print(summary.to_string(index=False))

print("\n=== TOTAL FEATURE COUNTS ===")

for col in [
    "total_events",
    "psi_all_4_samples",
    "psi_at_least_3_samples",
    "variable_complete_events",
    "all4_coverage_ge5",
    "all4_coverage_ge10",
    "all4_coverage_ge20",
    "variable_all4_ge10",
    "variable_all4_ge20"
]:
    print(col, ":", summary[col].sum())

print("\n=== COMBINED PSI MATRIX ===")
print("Samples:", combined.shape[0])
print("Features:", combined.shape[1])
print("Missing PSI %:", round(
    combined.isna().to_numpy().mean()*100, 2
))

print("\nSaved results:", OUT)
print("\nPILOT PSI AUDIT COMPLETED")
