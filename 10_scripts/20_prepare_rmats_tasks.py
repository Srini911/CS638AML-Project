from pathlib import Path
import pandas as pd
import os

BASE = Path.cwd().resolve()

SCRATCH = Path(
    f"/scratch3/workspace/{os.environ['USER']}-ad_star_overnight"
)

ROOT = SCRATCH / "rmats_production"
INPUT = ROOT / "input"

assert SCRATCH.is_dir()

for folder in [
    INPUT,
    ROOT / "prep",
    ROOT / "post",
    ROOT / "fixed_events"
]:
    folder.mkdir(parents=True, exist_ok=True)

source = BASE / "05_rmats/production/input"

rows = []

for split in ["training", "validation", "test"]:

    df = pd.read_csv(
        source / f"{split}_manifest.tsv",
        sep="\t"
    )

    df = df.sort_values("rmats_column_index")

    for _, row in df.iterrows():

        srr = row["run_accession"]

        scratch_bam = (
            SCRATCH / "04_alignment" / srr /
            "Aligned.sortedByCoord.out.bam"
        )

        project_bam = Path(row["bam_path"])

        if scratch_bam.is_file() and scratch_bam.stat().st_size > 0:
            bam = scratch_bam
        else:
            bam = project_bam

        assert bam.is_file() and bam.stat().st_size > 0
        assert Path(str(bam) + ".bai").is_file()

        task_id = len(rows)

        bam_list = INPUT / f"{srr}.txt"
        bam_list.write_text(str(bam) + "\n")

        rows.append({
            "task_id": task_id,
            "run_accession": srr,
            "split": split,
            "bam_path": str(bam),
            "bam_list": str(bam_list),
            "rmats_column_index": row["rmats_column_index"]
        })

manifest = pd.DataFrame(rows)

assert len(manifest) == 289
assert manifest["run_accession"].is_unique

manifest.to_csv(
    INPUT / "prep_tasks.tsv",
    sep="\t",
    index=False
)

manifest.to_csv(
    source / "prep_tasks.tsv",
    sep="\t",
    index=False
)

for split, group in manifest.groupby("split"):

    group = group.sort_values("rmats_column_index")

    text = ",".join(group["bam_path"]) + "\n"

    (INPUT / f"{split}_bam.txt").write_text(text)

    (source / f"{split}_execution_bam.txt").write_text(text)

print("\n=== PREPARATION TASKS ===")
print(manifest.groupby("split").size())

print("\n=== BAM STORAGE DISTRIBUTION ===")
print(
    manifest["bam_path"]
    .str.startswith(str(SCRATCH))
    .value_counts()
    .rename(index={True: "scratch", False: "project"})
)

print("\n=== FIRST FOUR BENCHMARK TASKS ===")
print(manifest.head(4).to_string(index=False))

print("\n=== TOTAL TASKS ===")
print(len(manifest))

print("\n=== INPUT PREPARATION COMPLETE ===")
