# CS638AML-Project

Alzheimer’s disease classification using alternative RNA splicing profiles from human fusiform gyrus (GSE125583).

## Final models

- Logistic regression: 10 Welch-ranked PSI features, L2 regularization, lambda = 0.01.
- Linear SVM: 50 Welch-ranked PSI features, standard hinge loss, C = 10.
- 289 patients: 173 training, 58 validation, 58 test; AD is the positive class.

The aggregate test metrics in `results/` are transcribed from the completed Unity job, not recomputed in this repository. Both models retain generalization gaps. The test set had been used in earlier experiments; no independent external validation was performed. These are research classifiers, not clinical diagnostic tools.

## Scope

This source-only repository retains upstream data preparation, training-only ranking, lecture-based model tuning, convergence recovery, learning curves, ROC and final evaluation. The full tuning grids are retained to reproduce model selection; detailed visualizations are limited to the 10/50-feature comparisons and aggregate complexity curves. Original experiments remain in the Unity workspace.

## Reproduction

The classification scripts are in `10_scripts/machine_learning/`. Generated model parameters, results and figures use the corresponding `machine_learning/` subdirectories under `07_ml/`, `08_results/` and `09_figures/`.

Run from the project root. See [execution notes](docs/REPRODUCIBILITY.md) for prerequisites and order. This repository is a curated source snapshot, not a self-contained runnable dataset. Do not run the final test script again on the completed original workspace.

