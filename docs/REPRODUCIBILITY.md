# Reproduction notes

## Prerequisites

Use GSE125583 (GEO), PRJNA516886 / SRP181886 (ENA), Ensembl GRCh38 release 115. The original workflow used STAR 2.7.11b, rMATS 4.4.0, FastQC, MultiQC, SAMtools, RSeQC and Python with NumPy, pandas, scikit-learn, SciPy and matplotlib. Original Conda environment names are retained in SLURM scripts. Exact environment exports were not supplied. Unity scratch paths and the RNA QC environment path remain cluster-specific. Set PROJECT_ROOT or submit jobs from the intended project root; create 11_logs before sbatch.

## Upstream stages

Obtain GEO SOFT, ENA run metadata and FASTQ link/checksum manifests and reference FASTA/GTF before running scripts 01–06. The archive does not include the original download commands for those inputs. Use the pilot download/alignment scripts, full FASTQ download, and full or scratch alignment workflow as appropriate. The original scratch run used selected array ranges; inspect manifests before submission. Complete alignment QC and strandedness (14–18), freeze the stratified split (17), prepare rMATS inputs and tasks (19–20), stage GTF (22), run prep (21), collect (23), discover training events (24), quantify fixed validation/test events (25), build matrix (26–27), feature QC (28–29), preprocessing and EDA (35–38). Wait for each dependency to finish before launching dependent jobs. Original pilot rMATS scripts are retained as technical QC, not final inputs.

## ML stages

Starting with the original validated `06_feature_matrix/production_raw/` containing PSI.npy, IJC.npy, SJC.npy, patient_metadata.tsv, feature_metadata.tsv.gz and RAW_MATRIX_SUCCESS:

1. Run `python 10_scripts/39_rank_training_features.py` on a compute node with sufficient memory (original ranking job requested 16 GB). This extracts the full-training ranking portion of the original CV script without fitting legacy classifiers.
2. Run `python 10_scripts/machine_learning/02_classifier_validation.py`, submit 04_hyperparameter_tuning.slurm, and verify completion. Submit 07_optimizer_validation.slurm for optimizer verification. For the original recovery schedule, submit `sbatch --array=0-7,9,10 10_scripts/machine_learning/09_convergence_analysis.slurm` after initial tuning. Recovery and consolidation scripts expect the original failure pattern; if numerical library versions change, inspect results rather than forcing expected counts.
3. Run 10_model_selection.py and 11_parameter_visualization.py in the machine_learning directory (invoke using paths from project root).
4. Submit 13_learning_curve_analysis.slurm; after all 21 tasks complete, run 14_learning_curve_summary.py, 15_learning_curve_figures.py and 16_combined_learning_curves.py. The learning curves retain all original settings in summary tables; detailed figures focus on 10/50 features.
5. Submit 26_roc_analysis.slurm and verify the AUC reproducibility checks.
6. In a fresh reproduction workspace only, submit 28_model_evaluation.slurm after the final configurations are fixed. It writes coefficients, metrics, predictions and five final figures. Do not tune on test results.


All paths in the above sequence are relative to project root. Patient-level outputs and raw data are excluded from Git. 

