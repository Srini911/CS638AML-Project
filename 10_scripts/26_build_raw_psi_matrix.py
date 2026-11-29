from pathlib import Path
import csv
import hashlib
import numpy as np
import pandas as pd

BASE = Path.cwd().resolve()
ROOT = BASE / "05_rmats/production"
FINAL = BASE / "06_feature_matrix/production_raw"
OUT = BASE / "06_feature_matrix/production_raw.partial"

TYPES = {
    "SE": 245724,
    "A5SS": 30659,
    "A3SS": 51045,
    "MXE": 44003,
    "RI": 17771
}

SPLITS = {
    "training": 173,
    "validation": 58,
    "test": 58
}

N = sum(SPLITS.values())
P = sum(TYPES.values())

assert not FINAL.exists(), FINAL
assert not OUT.exists(), OUT

assert (ROOT / "training/TRAINING_POST_SUCCESS").is_file()

for split in ["validation", "test"]:
    assert (ROOT / split / "FIXED_POST_SUCCESS").is_file()

print("=== VERIFY FROZEN EVENT CATALOGUE ===", flush=True)

fixed = ROOT / "fixed_events"

with open(fixed / "SHA256SUMS") as f:
    for line in f:
        expected, name = line.strip().split(maxsplit=1)

        observed = hashlib.sha256(
            (fixed / name).read_bytes()
        ).hexdigest()

        assert observed == expected, name
        print(name, "PASS", flush=True)

print("\n=== PATIENT ORDER ===", flush=True)

tasks = pd.read_csv(
    ROOT / "input/prep_tasks.tsv",
    sep="\t"
)

patients = []
sample_ranges = {}
offset = 0

for split, size in SPLITS.items():

    df = pd.read_csv(
        ROOT / "input" / f"{split}_manifest.tsv",
        sep="\t"
    ).sort_values("rmats_column_index")

    execution = tasks[
        tasks["split"] == split
    ].sort_values("rmats_column_index")

    assert len(df) == size
    assert len(execution) == size

    assert df["rmats_column_index"].tolist() == list(range(size))
    assert df["run_accession"].tolist() == execution["run_accession"].tolist()

    bam_order = (
        ROOT / "input" / f"{split}_execution_bam.txt"
    ).read_text().strip().split(",")

    assert bam_order == execution["bam_path"].tolist()

    df = df.copy()
    df["matrix_row"] = np.arange(offset, offset + size)

    patients.append(df)

    sample_ranges[split] = slice(offset, offset + size)

    offset += size

    print(split, size, "PASS", flush=True)

patients = pd.concat(patients, ignore_index=True)

assert len(patients) == N
assert patients["case_id"].is_unique
assert patients["run_accession"].is_unique

OUT.mkdir(parents=True)

patients.to_csv(
    OUT / "patient_metadata.tsv",
    sep="\t",
    index=False
)

print("\n=== ALLOCATING RAW MATRICES ===", flush=True)

PSI = np.lib.format.open_memmap(
    OUT / "PSI.npy",
    mode="w+",
    dtype=np.float32,
    shape=(N, P)
)

IJC = np.lib.format.open_memmap(
    OUT / "IJC.npy",
    mode="w+",
    dtype=np.int32,
    shape=(N, P)
)

SJC = np.lib.format.open_memmap(
    OUT / "SJC.npy",
    mode="w+",
    dtype=np.int32,
    shape=(N, P)
)

PSI[:] = np.nan

feature_metadata = []
feature_offset = 0
qc_records = []
global_max_error = 0.0

for event_type, expected_n in TYPES.items():

    print(
        f"\n=== PROCESSING {event_type} ===",
        flush=True
    )

    catalogue = pd.read_csv(
        fixed / f"fromGTF.{event_type}.txt",
        sep="\t",
        dtype=str,
        keep_default_na=False
    )

    assert len(catalogue) == expected_n
    assert catalogue["ID"].is_unique

    columns = catalogue.columns.tolist()

    definitions = {
        row[0]: tuple(row)
        for row in catalogue.itertuples(
            index=False,
            name=None
        )
    }

    event_positions = {
        event_id: feature_offset + i
        for i, event_id in enumerate(catalogue["ID"])
    }

    metadata = catalogue.copy()

    metadata.insert(0, "event_type", event_type)

    metadata.insert(
        0,
        "feature_id",
        event_type + "_" + catalogue["ID"]
    )

    metadata.insert(
        0,
        "matrix_column",
        np.arange(
            feature_offset,
            feature_offset + expected_n
        )
    )

    feature_metadata.append(metadata)

    for split, size in SPLITS.items():

        source = (
            ROOT / split /
            f"{event_type}.MATS.JC.txt"
        )

        seen = set()
        sample_slice = sample_ranges[split]
        max_error = 0.0
        missing = 0

        with open(source) as f:

            reader = csv.reader(f, delimiter="\t")

            header = next(reader)

            assert header[:len(columns)] == columns

            i_idx = header.index("IJC_SAMPLE_1")
            s_idx = header.index("SJC_SAMPLE_1")
            p_idx = header.index("IncLevel1")
            il_idx = header.index("IncFormLen")
            sl_idx = header.index("SkipFormLen")

            for row in reader:

                assert len(row) == len(header)

                event_id = row[0]

                assert event_id in definitions
                assert event_id not in seen

                assert tuple(
                    row[:len(columns)]
                ) == definitions[event_id], (
                    split,
                    event_type,
                    event_id,
                    "Event definition mismatch"
                )

                seen.add(event_id)

                inc = np.array(
                    row[i_idx].split(","),
                    dtype=np.int64
                )

                skip = np.array(
                    row[s_idx].split(","),
                    dtype=np.int64
                )

                psi = np.array([
                    np.nan if x == "NA" else float(x)
                    for x in row[p_idx].split(",")
                ], dtype=np.float64)

                assert len(inc) == size
                assert len(skip) == size
                assert len(psi) == size

                assert np.all(inc >= 0)
                assert np.all(skip >= 0)

                assert np.all(
                    inc <= np.iinfo(np.int32).max
                )

                assert np.all(
                    skip <= np.iinfo(np.int32).max
                )

                valid = ~np.isnan(psi)

                assert np.all(np.isfinite(psi[valid]))
                assert np.all(psi[valid] >= 0)
                assert np.all(psi[valid] <= 1)

                inc_len = float(row[il_idx])
                skip_len = float(row[sl_idx])

                assert inc_len > 0
                assert skip_len > 0

                norm_inc = inc / inc_len
                norm_skip = skip / skip_len

                denominator = norm_inc + norm_skip

                supported = denominator > 0

                assert np.array_equal(
                    valid,
                    supported
                ), (split, event_type, event_id, "Missing PSI mismatch")

                if supported.any():

                    calculated = (
                        norm_inc[supported] /
                        denominator[supported]
                    )

                    error = np.max(
                        np.abs(
                            calculated - psi[supported]
                        )
                    )

                    assert error <= 0.00051, (
                        split,
                        event_type,
                        event_id,
                        "PSI calculation mismatch",
                        error
                    )

                    max_error = max(
                        max_error,
                        float(error)
                    )

                col = event_positions[event_id]

                PSI[sample_slice, col] = psi
                IJC[sample_slice, col] = inc
                SJC[sample_slice, col] = skip

                missing += int(np.isnan(psi).sum())

        assert seen == set(definitions)

        global_max_error = max(
            global_max_error,
            max_error
        )

        qc_records.append({
            "split": split,
            "event_type": event_type,
            "patients": size,
            "events": expected_n,
            "missing_psi": missing,
            "max_psi_error": max_error,
            "status": "PASS"
        })

        print(
            f"{split}: {len(seen):,} events PASS",
            flush=True
        )

    feature_offset += expected_n

    PSI.flush()
    IJC.flush()
    SJC.flush()

assert feature_offset == P

features = pd.concat(
    feature_metadata,
    ignore_index=True,
    sort=False
)

assert len(features) == P
assert features["feature_id"].is_unique

features.to_csv(
    OUT / "feature_metadata.tsv.gz",
    sep="\t",
    index=False,
    compression="gzip"
)

pd.DataFrame(qc_records).to_csv(
    OUT / "matrix_integrity_qc.tsv",
    sep="\t",
    index=False
)

print("\n=== FINAL MATRIX DIMENSIONS ===", flush=True)

print("PSI:", PSI.shape)
print("IJC:", IJC.shape)
print("SJC:", SJC.shape)

print("Maximum PSI rounding error:", global_max_error)

print("Unique patients: PASS")
print("Unique feature IDs: PASS")
print("Event identity matching: PASS")
print("Patient order matching: PASS")
print("PSI range validation: PASS")
print("Junction count validation: PASS")
print("PSI calculation validation: PASS")

PSI.flush()
IJC.flush()
SJC.flush()

del PSI, IJC, SJC

(OUT / "RAW_MATRIX_SUCCESS").touch()

OUT.rename(FINAL)

print("\n=== OUTPUT DIRECTORY ===")
print(FINAL)

print("\n=== RAW FEATURE MATRIX COMPLETE ===")
